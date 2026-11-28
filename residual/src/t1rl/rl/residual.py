"""每步 residual（spec §7、plan §3.8–3.9）。residual 專用的新檔：共用的 env、階段機、reward、Φ、VLA、評估判定、SAC 都 import，不改。

a = clip(b + s ⊙ tanh(u))：b = SmolVLA chunk 這一步的 target（方案 a 的雜訊：訓練用 run 的 RNG、評估以條件 id 播種，同 m02_eval_sft）；
s = 修正量上限（rad，configs/sac.yaml residual.correction_limit_rad，前 100k env steps 線性放寬）；
clip 只擋修正量把 target 推得比 b 更超出關節軟限位：a ∈ [min(b, lo), max(b, hi)]，所以 tanh(u) = 0 時 a 與 b 逐位元相同。
actor 輸入：features_v1（960）+ 低維 131 = 19（q、qd、剩餘秒數、上一個 target）+ 這個 chunk 執行的 16×6 個 b + 16 維 phase one-hot。
critic 輸入：actor 輸入 + critic_priv 38 + 階段 one-hot 5，評估實際執行的 a（plan §3.9：1,091 / 1,134）。
輸出層權重與 bias 全為 0（std = 1）；actor 損失另加 0.01 × ‖tanh(u)‖²。reward 與 Φ：同 DSRL（t1rl.rl.reward，寫法二 offset），
每步一筆 transition（k = 1）。chunk 中途 reset 的 env 在下一個邊界前保持 reset 後的關節位置（同 DSRL），這些步不是 transition（valid = 0）。
訓練迴圈、log、episode 統計、run() 繼承 t1rl.rl.dsrl.DSRL；只覆寫和接法有關的部分。
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import t1rl.envs.t1_env_cfg as envcfg
from t1rl import frozen
from t1rl.analysis.stats import wilson
from t1rl.app import heartbeat
from t1rl.envs.stages import OUTCOMES, PRIV_DIM, StageCfg, StageMachine, outcome
from t1rl.rl import reward as R
from t1rl.rl.budget import boundary as budget_boundary
from t1rl.rl.eval_metrics import legacy_from_priv
from t1rl.rl.recovery import save_checkpoint_pair, read_checkpoint_pair, archive_resume, new_attempt
from t1rl.app import ROOT
from t1rl.rl.dsrl import CH, CHUNK, DSRL, HZ, LOW_DIM, N_STAGES, T_EP, reset_state, stage_stats
from t1rl.rl.residual_core import ACT, LOW_R, REM_IDX, MaskedResidualBuffer, ResidualSAC, compose, limit_at, load_cfg, low_r
from t1rl.vla import shm as S
from t1rl.vla.features import DIM as FEAT_DIM
from t1rl.vla.features import features_v1

assert (LOW_DIM, CH) == (19, 16)  # residual_core 裡寫死的值
SAT = 0.93  # 修正量貼邊門檻 |tanh(μ)| > 0.93（PI 2026-11-05 M8 決定 5 的明文；v1 smoke 用的是 1.4/1.5 = 0.9333…）


class Residual(DSRL):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", demos=None):
        self.env, self.client, self.dev, self.run_dir = env, client, device, run_dir
        import yaml

        self.arm, y = yaml.safe_load(open(os.path.join(ROOT, "configs", "arms", f"{arm_name}.yaml"))), envcfg.load_env_yaml()
        self.cfg = d = load_cfg()  # configs/residual.yaml；不讀 configs/sac.yaml
        sc, net = d["sac"], d["network"]
        assert net["feature_proj_dim"] == 256  # t1rl.rl.sac 的投影維度固定 256（不改共用的 SAC）
        self.robot, self.tm, self.N = env.scene["robot"], env.termination_manager, env.num_envs
        self.term = self.tm.get_term_cfg("strict_success").func
        # reward 與 Φ：和 DSRL 同一份程式（t1rl.rl.reward），Φ 表從主工作樹讀並核對 sha256
        self.phi, self.mode, self.gamma, self.lam = R.make_phi(self.arm, frozen.MAIN), self.arm["pbrs_mode"], sc["gamma_per_step"], 1.0
        assert self.mode == "offset" and self.arm.get("reward") != "r3", "residual 只跑 R0、R2-frozen（寫法二）"
        # TD target 的 f 空間裁切（PI 2026-11-06 M8 決定 1，同 preregistration A+ (a) 的範圍）：
        # [−λ·Φ_max − margin, 1 + λ + margin]，Φ_max = 這個 arm 凍結 Φ 表各階段的最大值（終端成功另由 λγ^k 項給，不算在內）
        assert self.arm["phi"] in ("zero", "r2_table"), self.arm["phi"]
        tc = d["td_target_clip_f"]
        self.phi_max = float(self.phi(torch.arange(N_STAGES, device=device), torch.full((N_STAGES,), T_EP / HZ, device=device)).max())
        f_clip = (-self.lam * self.phi_max - tc["margin"], 1 + self.lam + tc["margin"]) if tc["enabled"] else None
        self.sac = ResidualSAC(FEAT_DIM, LOW_R, LOW_R + PRIV_DIM + N_STAGES, ACT, hidden=net["hidden"], layers=net["layers"],
                               n_critics=sc["n_critics"], critic_subset=sc["critic_subset"],
                               lr_actor=sc["lr_actor"], lr_critic=sc["lr_critic"], lr_alpha=sc["lr_alpha"], polyak=sc["polyak"],
                               target_entropy=sc["target_entropy"], gamma=self.gamma, lam=self.lam,
                               zero_init_actor=sc["zero_init_actor"], init_alpha=sc["init_alpha"],
                               penalty=d["correction_penalty"], f_clip=f_clip, device=device, seed=seed)
        self.buf = MaskedResidualBuffer(d["replay_size_steps"] // self.N, self.N, device)
        self.demos = demos  # RLPD：dict of tensors（scripts/m08_demo_residual.py），None = 純 SAC
        self.B, self.utd, self.warmup = d["rlpd"]["batch"], sc["utd"], d["warmup_steps"]
        self.n_demo = d["rlpd"]["demo_per_batch"] if demos is not None else 0
        lim = self.robot.data.soft_joint_pos_limits[0]
        self.lo, self.hi = lim[:, 0].clone(), lim[:, 1].clone()
        self.stage_cfg = StageCfg(**envcfg.stage_cfg_from_yaml(y))
        self.c = {"env_steps": 0, "n_critic": 0, "n_actor": 0, "n_episodes": 0, "wall_s": 0.0, "next_eval": 0,
                  "next_ckpt": 0, "segments": 0, "phi_lo": 0}
        self.trace, self.trace_rows = None, []
        self.deadline, self.on_timeout = float("inf"), lambda: None
        self.noise_rng = np.random.default_rng([seed, 7])  # 訓練時 VLA 的雜訊（方案 a 的分布）
        for sub in ("logs", "ckpt", "eval"):
            os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
        self._sys = {"t": time.time(), "steps": 0, "vla_ms": 0.0, "vla_n": 0, "upd_s": 0.0, "upd_dec": 0, "rollout_s": 0.0}
        self._acc, self.new_rows = {}, 0
        self.max_abs_ab = 0.0  # 評估時 |a − b| 的最大值（初始一致性檢查用）

    def s(self):
        return limit_at(self.cfg, self.c["env_steps"], self.dev)

    def _low19(self):
        rem = (T_EP - self.env.episode_length_buf).float() / HZ
        return torch.cat([self.robot.data.joint_pos, self.robot.data.joint_vel, rem[:, None], self.last_target], 1)

    def _act(self, img, q, low, deterministic, during=None, noise=None):
        """VLA：PREFIX（特徵）→ DENOISE（方案 a 的雜訊）→ 這個 chunk 執行的 16 步 b。low、deterministic 不用（介面同 DSRL）。"""
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(features_v1(feats)).to(self.dev)
        if noise is None:
            noise = self.noise_rng.standard_normal((len(feat), CHUNK, 32)).astype(np.float32)
        self.client.send(None, None, noise, phase=S.DENOISE, n=len(feat))
        chunk, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        return feat, torch.from_numpy(chunk[:, :CH]).to(self.dev)

    # ---------- SAC ----------
    def _batch(self):
        b_ = self.buf
        tt, ee, nx = b_.sample(self.B - self.n_demo, self.sac.gen)
        f = lambda t, e: b_.feat[b_.dec_row[t, e].long(), e].float()  # noqa: E731
        lc = lambda t, e: torch.cat([b_.low[t, e], b_.priv[t, e], F.one_hot(b_.stage[t, e].long(), N_STAGES).float()], 1)  # noqa: E731
        b = {"feat": f(tt, ee), "low_a": b_.low[tt, ee], "low_c": lc(tt, ee), "act": b_.act[tt, ee],
             "feat2": f(nx, ee), "low_a2": b_.low[nx, ee], "low_c2": lc(nx, ee), "r": b_.r[tt, ee][:, None],
             "success": b_.success[tt, ee], "done": b_.done[tt, ee], "stage": b_.stage[tt, ee].long(),
             "stage2": b_.stage[nx, ee].long(), "rem": b_.low[tt, ee, REM_IDX], "rem2": b_.low[nx, ee, REM_IDX]}
        if self.n_demo:
            D = self.demos
            i = D["idx"][torch.randint(len(D["idx"]), (self.n_demo,), generator=self.sac.gen, device=self.dev)]
            i2 = D["next"][i]
            dc = lambda j: torch.cat([D["low"][j], D["priv"][j], F.one_hot(D["stage"][j], N_STAGES).float()], 1)  # noqa: E731
            dm = {"feat": D["feat"][i].float(), "low_a": D["low"][i], "low_c": dc(i), "act": D["act"][i],
                  "feat2": D["feat"][i2].float(), "low_a2": D["low"][i2], "low_c2": dc(i2), "r": D["r"][i][:, None],
                  "success": D["success"][i], "done": D["done"][i], "stage": D["stage"][i], "stage2": D["stage"][i2],
                  "rem": D["low"][i, REM_IDX], "rem2": D["low"][i2, REM_IDX]}
            b = {k: torch.cat([b[k], dm[k]]) for k in b}
        b["k"] = torch.ones(len(b["r"]), dtype=torch.long, device=self.dev)
        j2 = lambda la: la[:, LOW_DIM + CH * ACT:].argmax(1)  # noqa: E731  phase one-hot → chunk 內第幾步
        base = lambda la: la[:, LOW_DIM: LOW_DIM + CH * ACT].view(-1, CH, ACT)  # noqa: E731
        ar = torch.arange(len(b["r"]), device=self.dev)
        b["base"], b["base2"] = base(b["low_a"])[ar, j2(b["low_a"])], base(b["low_a2"])[ar, j2(b["low_a2"])]
        b["s"], b["lo"], b["hi"] = self.s(), self.lo, self.hi
        if self.n_demo:  # 示範的目標照當下的上限 clip（PI 2026-11-05 M8 決定 4）
            d0, bd = len(b["r"]) - self.n_demo, b["base"][-self.n_demo:]
            b["act"][d0:] = compose(bd, ((b["act"][d0:] - bd) / b["s"]).clamp(-1, 1), b["s"], self.lo, self.hi)
        return b, self.phi(b.pop("stage"), b.pop("rem")), self.phi(b.pop("stage2"), b.pop("rem2"))

    def _update(self, n_new):
        if n_new == 0 or self.buf.n_valid() < self.warmup:
            return
        t0 = time.perf_counter()
        for _ in range(self.utd * n_new):
            b, ps, ps2 = self._batch()
            for k, v in self.sac.critic_step(b, self.mode, ps, ps2).items():
                self._acc[k] = self._acc.get(k, 0) + v
            for k, v in self.sac.actor_step(b, self.mode, ps).items():  # residual：每次 critic 更新都更新 actor（spec §7.2 未分頻）
                self._acc[k] = self._acc.get(k, 0) + v
            self.c["n_critic"] += 1
            self.c["n_actor"] += 1
            self._acc["_na"] = self._acc.get("_na", 0) + 1
        torch.cuda.synchronize()
        self._sys["upd_s"] += time.perf_counter() - t0
        self._sys["upd_dec"] += n_new
        self._acc["_nc"] = self._acc.get("_nc", 0) + self.utd * n_new

    def _flush_train_log(self):
        a = self._acc
        if not a.get("_nc"):
            return
        nc, n_act = a["_nc"], a.get("_na", 0)
        f = lambda k, n: float(a[k]) / n if k in a and n else None  # noqa: E731
        self.log("train", {"step": self.c["n_critic"], "env_steps": self.c["env_steps"], "n_critic_updates": nc,
                           "critic_loss": f("critic_loss", nc), "q_mean": f("q_mean", nc), "q_min": f("q_min", nc),
                           "grad_norm": f("grad_norm", nc), "actor_loss": f("actor_loss", n_act), "entropy": f("entropy", n_act),
                           "correction_penalty": f("penalty", n_act), "td_clip_frac": f("td_clip_frac", nc),
                           "td_clip_f": list(self.sac.f_clip) if self.sac.f_clip else None, "alpha": float(self.sac.alpha),
                           "correction_limit": self.s().tolist(), "wall_s": self.c["wall_s"] + time.time() - self._t_seg})
        self._acc = {}

    # ---------- training chunk ----------
    def train_chunk(self):
        N, t_chunk = self.N, time.perf_counter()
        img, q, _, _, _, _ = self._observe()
        n_new, self.new_rows = self.new_rows, 0
        feat, bchunk = self._act(img, q, None, False, during=lambda: self._update(n_new))
        self._flush_train_log()
        row = self.buf.add_decision_features(feat)
        holding = np.zeros(N, bool)
        s = self.s()
        for j in range(CH):
            la = low_r(self._low19(), bchunk, j)
            priv, stage = self.priv.clone(), self.term.machine.stage.clone()
            with torch.no_grad():
                tu, _ = self.sac.actor(feat, la, generator=self.sac.gen)
            act = compose(bchunk[:, j], tu, s, self.lo, self.hi)
            valid = ~holding.copy()
            if holding.any():
                h = torch.as_tensor(holding, device=self.dev)
                act[h] = self.hold_target[h]
            obs, reason_t = self._step(act)
            self.c["env_steps"] += N
            reason = reason_t.cpu().numpy()
            st = self.term.last_stage.cpu().numpy()
            legacy = (obs["metrics"][:, 0] > 0.5).cpu().numpy()
            self.buf.add_step(la, priv, act, stage, torch.as_tensor(reason == 1, dtype=torch.float32), reason != 0, reason == 1,
                              row, valid)
            self.new_rows += int(valid.sum())
            for i in range(N):
                e = self.ep[i]
                e["t"] += 1
                if st[i] != e["stages"][-1][1]:
                    e["stages"].append([e["t"], int(st[i])])
                if valid[i]:
                    if e["rows"] == 0:
                        e["t_first"], e["phi_first"] = e["t"] - 1, float(self.phi(stage[i:i + 1], la[i:i + 1, REM_IDX])[0])
                    e["rows"] += 1
                if reason[i]:
                    self._end_episode(i, int(reason[i]))
                    self._new_episode(i)
                    holding[i], self.rerender = True, True
                    self.hold_target[i] = self.robot.data.joint_pos[i]
                elif legacy[i]:
                    e["legacy"] = True
            assert all(self.ep[i]["t"] == int(self.env.episode_length_buf[i]) for i in range(N)), "episode 步數對不上"
        self._sys["steps"] += N * CH
        self._sys["rollout_s"] += time.perf_counter() - t_chunk

    # ---------- evaluation（判定與 DSRL.evaluate 相同；動作改成每步 a = clip(b + s·tanh(μ))，雜訊以條件 id 播種）----------
    def evaluate(self, conds, tag):
        t0, N, dev = time.time(), self.N, self.dev
        for i in range(N):
            if self.ep[i]["t"] > 0:
                self._end_episode(i, 0)
        self.buf.cut()
        recs, mismatch, s, max_ab = [], [], self.s(), 0.0
        for s0 in range(0, len(conds), N):
            batch = conds[s0: s0 + N]
            b = len(batch)
            obs, _ = self.env.reset_to(reset_state(batch, dev), torch.arange(b, device=dev), is_relative=True)
            self.priv, self.rerender = obs["critic_priv"].clone(), True
            self.last_target = self.robot.data.joint_pos.clone()
            rngs = [np.random.default_rng(c["id"]) for c in batch]  # 方案 a：同 m02_eval_sft
            m = StageMachine(b, self.stage_cfg)
            rec = [{"cond": c["id"], "outcome": "timeout", "length": T_EP, "legacy": False, "stages": [[0, 0]], "env_outcome": None,
                    "env_length": None} for c in batch]
            for r in rec:
                r.update(legacy_observed=False, legacy_terminal=None, legacy_predicate=False)
            done = np.zeros(b, bool)
            for t in range(T_EP):
                if t % CH == 0:
                    budget_boundary(self.run_dir)
                    img, q, *_ = self._observe()
                    noise = np.zeros((N, CHUNK, 32), np.float32)
                    noise[:b] = np.stack([r.standard_normal((CHUNK, 32)).astype(np.float32) for r in rngs])
                    feat, bchunk = self._act(img, q, None, True, noise=noise)
                j = t % CH
                with torch.no_grad():
                    tu, _ = self.sac.actor(feat, low_r(self._low19(), bchunk, j), deterministic=True)
                a = compose(bchunk[:, j], tu, s, self.lo, self.hi)
                max_ab = max(max_ab, float((a[:b] - bchunk[:b, j]).abs().max()))
                act = self.last_target.clone()
                act[:b] = a[:b]
                obs, r_env = self._step(act)
                terminal_priv = self.term.last_priv[:b].cpu()
                m.step(terminal_priv)
                legacy_pre = legacy_from_priv(terminal_priv, **envcfg._LEGACY_SUCCESS_PARAMS).numpy()
                r_loop = outcome(m.success, m.fall, torch.full((b,), t + 1 >= T_EP)).numpy()
                r_env = r_env[:b].cpu().numpy()
                legacy, st = (obs["metrics"][:b, 0] > 0.5).cpu().numpy(), m.stage.numpy()
                for i in np.nonzero(~done)[0]:
                    r = rec[i]
                    r["legacy_predicate"] = r["legacy_predicate"] or bool(legacy_pre[i])
                    if st[i] != r["stages"][-1][1]:
                        r["stages"].append([t + 1, int(st[i])])
                    if r_env[i] or r_loop[i]:
                        r["outcome"], r["length"] = OUTCOMES[r_loop[i]], t + 1
                        r["env_outcome"] = OUTCOMES[r_env[i]]
                        r["legacy_terminal"] = bool(legacy_pre[i])
                        done[i] = True
                        if r_env[i] != r_loop[i]:
                            mismatch.append({"cond": r["cond"], "t": t + 1, "env": OUTCOMES[r_env[i]], "loop": OUTCOMES[r_loop[i]]})
                    elif legacy[i]:
                        r["legacy"] = True
                heartbeat(f"eval {tag} batch {s0} t {t}")
                if done.all():
                    break
            recs += rec
        for r in recs:
            r["legacy_observed"] = r["legacy"]
            r["first_entry_steps"], r["drop_count"] = stage_stats(r["stages"])
            r["shaped_return"] = self._shaped_return(r["stages"], r["outcome"] == "strict", r["length"], 0,
                                                     float(self.phi(torch.zeros(1, dtype=torch.long), torch.full((1,), T_EP / HZ))[0]))
        n, k = len(recs), sum(r["outcome"] == "strict" for r in recs)
        kl = sum(r["legacy"] or r["outcome"] == "strict" for r in recs)
        self.max_abs_ab = max_ab
        summ = {"env_steps": self.c["env_steps"], "eval_point": tag, "checkpoint": f"step_{self.c['env_steps']:08d}",
                "success_strict": k / n, "success_legacy": kl / n, "wilson_ci": list(wilson(k, n)),
                "legacy_metric": "legacy_or_strict", "success_legacy_or_strict": kl / n,
                "success_legacy_observed": sum(r["legacy_observed"] for r in recs) / n,
                "success_legacy_predicate": sum(r["legacy_predicate"] for r in recs) / n,
                "legacy_predicate_source": "pre_reset_critic_priv_v1",
                "drop_rate": sum(r["outcome"] == "fall" for r in recs) / n,
                "stage_reach_rate": [sum(r["first_entry_steps"][j] >= 0 for r in recs) / n for j in range(N_STAGES)],
                "mean_length": float(np.mean([r["length"] for r in recs])),
                "mean_shaped_return": float(np.mean([r["shaped_return"] for r in recs])),
                "per_condition_outcome": [r["outcome"] for r in recs], "termination_mismatch": len(mismatch),
                "max_abs_a_minus_b": max_ab, "correction_limit": s.tolist(), "n": n, "wall_s": time.time() - t0}
        self.log("eval", summ)
        json.dump({"summary": summ, "mismatch": mismatch, "episodes": recs},
                  open(os.path.join(self.run_dir, "eval", f"eval_{self.c['env_steps']:08d}.json"), "w"))
        obs, _ = self.env.reset()
        self._reset_all(obs)
        return summ

    # ---------- logs / checkpoint ----------
    def stability_log(self, lo, hi):
        """視窗 lo < env_steps < hi 的 train 列（在評估點、下一個 chunk 之前呼叫，hi 那一列尚未寫入；v1 的 (lo, hi] 寫法在當時等價，
        事後重算要用 < hi）：Q 平均、critic loss、熵、α、修正量懲罰、TD target 被裁比例；確定性 actor 在最近寫入的 valid 狀態
        （最多 4096 個 env-step）上 |tanh(μ)| > SAT 的分量比例（分母 = 狀態數 × 6）。"""
        tr = [r for r in map(json.loads, open(self._path("train"))) if lo < r["env_steps"] < hi]
        mean = lambda k: float(np.mean([r[k] for r in tr if r.get(k) is not None])) if tr else None  # noqa: E731
        b = self.buf
        n_t = max(1, min(b.filled, (hi - lo) // self.N, 4096 // self.N))
        tt = (torch.arange(b.t - n_t, b.t, device=self.dev) % b.T).repeat_interleave(self.N)
        ee = torch.arange(self.N, device=self.dev).repeat(n_t)
        keep = b.valid[tt, ee]
        tt, ee = tt[keep], ee[keep]
        with torch.no_grad():
            tu, _ = self.sac.actor(b.feat[b.dec_row[tt, ee].long(), ee].float(), b.low[tt, ee], deterministic=True)
        self.log("stability", {"env_steps": hi, "window": [lo, hi], "q_mean": mean("q_mean"), "critic_loss": mean("critic_loss"),
                               "entropy": mean("entropy"), "alpha": float(self.sac.alpha), "correction_penalty": mean("correction_penalty"),
                               "td_clip_frac": mean("td_clip_frac"),
                               "states": int(len(tt)), "w_sat_threshold": SAT,
                               "w_sat_frac": float((tu.abs() > SAT).float().mean()) if len(tt) else None,
                               "tanh_abs_mean": float(tu.abs().mean()) if len(tt) else None})

    def system_log(self, force=False):
        import subprocess

        s, now = self._sys, time.time()
        if not force and now - s["t"] < 60:
            return
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        b = self.buf
        self.log("system", {"env_steps": self.c["env_steps"], "wall_s": self.c["wall_s"] + now - self._t_seg,
                            "steps_per_s": s["steps"] / (now - s["t"]),
                            "train_steps_per_s": s["steps"] / s["rollout_s"] if s["rollout_s"] else None,
                            "vla_latency_ms": s["vla_ms"] / s["vla_n"] if s["vla_n"] else None,
                            "update_ms_per_step": 1000 * s["upd_s"] / s["upd_dec"] if s["upd_dec"] else None,
                            "update_share": s["upd_s"] / (now - s["t"]),
                            "gpu_mem_mb": int(used.splitlines()[0]) if used else None,
                            "sim_proc_torch_max_mb": int(torch.cuda.max_memory_allocated() / 2 ** 20),
                            "buffer_mb": round((b.bytes() + b.valid.nelement()) / 2 ** 20, 1),
                            "demo_mb": round(sum(v.element_size() * v.nelement() for v in self.demos.values()) / 2 ** 20, 1)
                            if self.demos is not None else 0.0,
                            "buffer_valid_steps": b.n_valid()})
        self._sys = {"t": now, "steps": 0, "vla_ms": 0.0, "vla_n": 0, "upd_s": 0.0, "upd_dec": 0, "rollout_s": 0.0}

    def save(self):
        sac, b = self.sac, self.buf
        self.c["wall_s"] += time.time() - self._t_seg
        self._t_seg = time.time()
        ck = os.path.join(self.run_dir, "ckpt")
        state = {"counters": dict(self.c), "log_lines": self._line_counts(),
                 "actor": sac.actor.state_dict(), "critic": sac.critic.state_dict(), "target": sac.target.state_dict(),
                 "log_alpha": sac.log_alpha.detach().clone(), "oa": sac.oa.state_dict(), "oc": sac.oc.state_dict(),
                 "oal": sac.oal.state_dict(), "gen": sac.gen.get_state(), "noise_rng": self.noise_rng.bit_generator.state}
        bs = {k: getattr(b, k).cpu() for k in b.FIELDS}
        bs.update(t=b.t, dec_t=b.dec_t, filled=b.filled, env_steps=self.c["env_steps"])
        return save_checkpoint_pair(ck, state, bs, attempt_id=getattr(self, "attempt_id", None))

    def load_latest(self):
        ck = os.path.join(self.run_dir, "ckpt")
        st, bs, path, manifest = read_checkpoint_pair(ck, map_location=self.dev, allow_legacy=True)
        # Legacy mismatches fail closed; inspect_recovery.py supplies a read-only inventory.
        if not hasattr(self, "attempt_id"):
            attempt = new_attempt(self.run_dir, {"entrypoint": "direct_load_latest"}, resume=True)
            self.attempt_id, self.attempt_segment = attempt["attempt_id"], attempt["segment"]
        archive_resume(self.run_dir, st["log_lines"], self.attempt_id,
                       {"model_path": path, "manifest": manifest})
        sac, b = self.sac, self.buf
        for k in ("actor", "critic", "target"):
            getattr(sac, k).load_state_dict(st[k])
        with torch.no_grad():
            sac.log_alpha.copy_(st["log_alpha"])
        for k in ("oa", "oc", "oal"):
            getattr(sac, k).load_state_dict(st[k])
        sac.gen.set_state(st["gen"].cpu() if hasattr(st["gen"], "cpu") else st["gen"])
        self.noise_rng.bit_generator.state = st["noise_rng"]
        for k in b.FIELDS:
            getattr(b, k).copy_(bs[k])
        b.t, b.dec_t, b.filled = bs["t"], bs["dec_t"], bs["filled"]
        b.cut()  # resume 後 env 重新 reset，最新一步沒有 s'
        self.c = dict(st["counters"])
        self.c["segments"] = self.attempt_segment
        return path
