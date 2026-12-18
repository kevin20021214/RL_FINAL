"""DSRL 訓練迴圈（§3.7、§4.3、§4.6、§4.7）。在 sim process（env_isaaclab）裡、Isaac Sim 啟動之後 import；SmolVLA 在 VLA server。

每個決策點（16 個 env 同步，每 16 步一次）：
  1. 邊界渲染：上一個 chunk 有 env reset 就渲染 3 次（取代 Isaac Lab 的 num_rerenders_on_reset，訓練 env 設 0），否則 1 次。
  2. VLA PREFIX → SmolVLA 特徵 → features_v1（960）。等 server 的這段時間做上一個 chunk 新資料的 SAC 更新。
  3. actor 出 w（訓練：取樣；評估：平均值），沿 50 個位置重複當雜訊 → VLA DENOISE → 50 步 target，執行前 16 步。
chunk 中途終止：env 內建終止（StrictSuccessTerm、cup_fell 讀同一台 StageMachine，time_out 592 步）觸發後 Isaac Lab 自動 reset。
  這筆 transition 的 k = 實際執行步數、done = 1、不 bootstrap；成功的終端在 critic target 裡加 λγ^k（t1rl.rl.reward）。
  該 env 這個 chunk 剩下的步數保持 reset 後的關節位置，下一個邊界才做新 episode 的第一個決策（新 episode 開頭最多 15 步靜止，
  長度上限仍是 592 步，剩餘時間照實進觀測）。reset 後的觀測只會是新 episode 的 s，buffer 不會把它接成上一筆的 s'。
評估：同一個 env。進行中的訓練 episode 中斷（episodes.jsonl 記 interrupted，最後一筆沒有 s'，不會被抽到）。E_wide 100 個條件
  16 個一批，w = 平均值。評估迴圈另外跑一台自己的 StageMachine（同一份程式），餵 env 那一步的 priv，用 stages.outcome
  判定終止，逐 episode 和 env 內建終止比對步數與原因，不一致的數目記進 eval.jsonl。
shaped_return（episodes.jsonl、eval.jsonl）：從第一個決策點起每步折扣 γ。PBRS 的 arm：raw + λ(γ^L Φ_終端 − Φ(s_第一個決策))，
  Φ_終端 = 成功 1、其他 0（寫法一逐筆相加後的 telescoping 結果）。R3：raw + 第一個決策點之後首次進入階段 1..4 與成功各 1/K。
"""
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import t1rl.envs.t1_env_cfg as envcfg
from t1rl.analysis.stats import wilson
from t1rl.app import ROOT, hard_exit, heartbeat
from t1rl.data import conditions as C
from t1rl.envs.stages import OUTCOMES, PRIV, PRIV_DIM, StageCfg, StageMachine, outcome, step_outcome
from t1rl.rl import reward as R
from t1rl.rl.budget import BudgetStopRequested, boundary as budget_boundary, finish_stop
from t1rl.rl.eval_metrics import legacy_from_priv
from t1rl.rl.recovery import save_checkpoint_pair, read_checkpoint_pair, archive_resume, new_attempt
from t1rl.rl.buffer import DSRLBuffer
from t1rl.rl.sac import SAC
from t1rl.vla import shm as S
from t1rl.vla.features import DIM as FEAT_DIM
from t1rl.vla.features import features_v1

T_EP, CH, HZ, CHUNK, LOW_DIM, N_STAGES = 592, 16, 60, 50, 19, 5

LOGS = ("train", "episodes", "eval", "phi_window", "system", "stability")


def load_cfgs(arm):
    sac = yaml.safe_load(open(os.path.join(ROOT, "configs", "sac.yaml")))
    return sac, yaml.safe_load(open(os.path.join(ROOT, "configs", "arms", f"{arm}.yaml"))), envcfg.load_env_yaml()


def make_env(n_env, seed):
    import gymnasium as gym

    cfg = envcfg.T1EnvCfg()
    cfg.scene.num_envs, cfg.seed = n_env, seed
    # Diagnostic escape hatch for hosts where the bundled Isaac-Sim Warp is
    # incompatible with the installed CUDA driver. Official runs leave this
    # unset and therefore retain the frozen GPU-PhysX configuration.
    if sim_device := os.environ.get("T1RL_SIM_DEVICE"):
        cfg.sim.device = sim_device
    cfg.observations.rgb_camera = None  # 相機直接讀，只在 chunk 邊界渲染（M3）
    training_render_interval = 10 ** 6
    # Isaac Lab 2.3 / Isaac Sim 5.1 initializes TiledCamera poses through an
    # application update during gym.make().  Giving that update the training
    # value (10**6 physics ticks, or 8333 s) can leave the RTX/Fabric sync
    # waiting indefinitely.  With the guarded startup workaround, construct
    # the scene at the environment's normal render cadence and restore the
    # boundary-only training cadence immediately after construction.
    defer_training_render_interval = os.environ.get("T1RL_INIT_NO_RENDERER_WAIT_IDLE") == "1"
    cfg.sim.render_interval = cfg.decimation if defer_training_render_interval else training_render_interval
    cfg.num_rerenders_on_reset = 0  # 改成在下一個邊界補渲染，見 DSRL._observe
    # On some Isaac Sim 5 / R580 hosts, the first stage update waits forever
    # for the RTX/Hydra renderer to become idle.  Allow launchers to disable
    # that wait only while constructing the environment, then restore the
    # synchronous-rendering settings before any rollout or camera observation.
    if defer_training_render_interval:
        import carb

        settings = carb.settings.get_settings()
        keys = ("/app/renderer/waitIdle", "/app/hydraEngine/waitIdle")
        previous = tuple(settings.get_as_bool(key) for key in keys)
        try:
            for key in keys:
                settings.set_bool(key, False)
            env = gym.make("T1-SO101-RL-v0", cfg=cfg).unwrapped
        finally:
            for key, value in zip(keys, previous):
                settings.set_bool(key, value)
        # ManagerBasedEnv.step() consults this field for implicit rendering.
        # Keep SimulationContext's normal rendering dt so explicit boundary
        # renders do not inherit the 8333-second initialization cadence.
        env.cfg.sim.render_interval = training_render_interval
        return env
    return gym.make("T1-SO101-RL-v0", cfg=cfg).unwrapped


def reset_state(conds, dev):
    tree = [C.state_arrays(c) for c in conds]
    return {k: {n: {a: torch.as_tensor(np.stack([s[k][n][a] for s in tree]), device=dev) for a in tree[0][k][n]}
                for n in tree[0][k]} for k in tree[0]}


def stage_stats(stages):
    seq = [s for _, s in stages]
    return ([next((t for t, s in stages if s == k), -1) for k in range(N_STAGES)],
            sum(1 for a, b in zip(seq, seq[1:]) if a >= 1 and b == 0))  # first_entry_steps、drop_count（從 ≥1 掉回 0 的次數）


class DSRL:
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", dsrl_overrides=None):
        self.env, self.client, self.dev, self.run_dir = env, client, device, run_dir
        sac_cfg, self.arm, y = load_cfgs(arm_name)
        d, net = {**sac_cfg["dsrl"], **(dsrl_overrides or {})}, sac_cfg["network"]  # overrides 只給診斷 run，記在 config.yaml
        self.robot, self.tm, self.N = env.scene["robot"], env.termination_manager, env.num_envs
        self.term = self.tm.get_term_cfg("strict_success").func
        self.phi, self.mode, self.gamma, self.lam = R.make_phi(self.arm, ROOT), self.arm["pbrs_mode"], d["gamma_per_step"], 1.0
        self.sac = SAC(FEAT_DIM, LOW_DIM, LOW_DIM + PRIV_DIM + N_STAGES, d["w_dim"], hidden=net["hidden"], layers=net["layers"],
                       n_critics=d["n_critics"], critic_subset=d["critic_subset"], lr_actor=d["lr_actor"],
                       lr_critic=d["lr_critic"], lr_alpha=d["lr_alpha"], polyak=d["polyak"],
                       target_entropy=d["target_entropy"], gamma=self.gamma, lam=self.lam, scale=d["w_scale"],
                       zero_init_actor=d["zero_init_actor"], log_std_init=d["log_std_init"], init_alpha=d["init_alpha"], device=device, seed=seed)
        self.buf = DSRLBuffer(d["replay_size_decisions"], self.N, FEAT_DIM, LOW_DIM, device=device)
        self.B, self.utd, self.actor_every, self.warmup = d["batch"], d["critic_updates_per_datum"], \
            d["actor_every_n_critic_updates"], d["warmup_decisions"]
        self.stage_cfg = StageCfg(**envcfg.stage_cfg_from_yaml(y))
        self.c = {"env_steps": 0, "n_critic": 0, "n_actor": 0, "n_episodes": 0, "wall_s": 0.0, "next_eval": 0,
                  "next_ckpt": 0, "segments": 0, "phi_lo": 0}
        self.trace, self.trace_rows = None, []
        self.deadline, self.on_timeout = float("inf"), lambda: None  # 整合測試設成 list：逐步記錄 priv、終止原因與 buffer 列
        os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "ckpt"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "eval"), exist_ok=True)
        self._sys = {"t": time.time(), "steps": 0, "vla_ms": 0.0, "vla_n": 0, "upd_s": 0.0, "upd_dec": 0, "rollout_s": 0.0}
        self._acc, self.new_rows = {}, 0

    # ---------- logs ----------
    def _path(self, name):
        return os.path.join(self.run_dir, "logs", f"{name}.jsonl")

    def log(self, name, rec):
        with open(self._path(name), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _line_counts(self):
        return {n: sum(1 for _ in open(self._path(n))) if os.path.exists(self._path(n)) else 0 for n in LOGS}

    # ---------- episodes ----------
    def _new_episode(self, i):
        p = self.priv[i].cpu().numpy()
        self.ep[i] = {"episode_id": self.c["n_episodes"], "t": 0, "stages": [[0, 0]], "legacy": False, "rows": 0,
                      "t_first": None, "phi_first": None,
                      "initial_condition": {k: np.round(p[PRIV[k]], 4).tolist() for k in ("cup_pos", "wall_pos", "tray_pos")}}
        self.c["n_episodes"] += 1

    def _reset_all(self, obs):
        self.priv = obs["critic_priv"].clone()
        self.ep = [None] * self.N
        for i in range(self.N):
            self._new_episode(i)
        self.last_target = self.robot.data.joint_pos.clone()
        self.hold_target = self.last_target.clone()
        self.rerender = True
        self.buf.last_row = [-1] * self.N  # 新 episode 不接舊列

    def _end_episode(self, i, reason):
        e = self.ep[i]
        fe, drops = stage_stats(e["stages"])
        succ = reason == 1
        shaped = self._shaped_return(e["stages"], succ, e["t"], e["t_first"], e["phi_first"]) if reason and e["rows"] else None
        self.log("episodes", {"episode_id": e["episode_id"], "env_id": i, "env_steps_at_end": self.c["env_steps"],
                              "initial_condition": e["initial_condition"], "stage_sequence": e["stages"],
                              "first_entry_steps": fe, "outcome": OUTCOMES[reason] if reason else "interrupted",
                              "legacy": e["legacy"], "drop_count": drops, "length": e["t"], "raw_return": float(succ),
                              "shaped_return": shaped, "n_decisions": e["rows"], "first_decision_step": e["t_first"],
                              "during_warmup": self.c["n_critic"] == 0})

    def _shaped_return(self, stages, succ, L, t_first, phi_first):
        g = lambda t: self.gamma ** (t - t_first)  # noqa: E731
        if self.arm.get("reward") == "r3":
            fe, _ = stage_stats(stages)
            return float(sum(g(fe[m]) for m in range(1, N_STAGES) if fe[m] > t_first) / N_STAGES
                         + succ * (1 + 1 / N_STAGES) * g(L))
        return float((1 + self.lam) * g(L) * succ - self.lam * phi_first)

    # ---------- policy ----------
    def _observe(self):
        for _ in range(3 if self.rerender else 1):
            self.env.sim.render()
        self.rerender = False
        img = np.stack([self.env.scene[f"{c}_camera"].data.output["rgb"].cpu().numpy() for c in ("wrist", "table")], 1)
        q, qd = self.robot.data.joint_pos, self.robot.data.joint_vel
        rem = (T_EP - self.env.episode_length_buf).float() / HZ
        low = torch.cat([q, qd, rem[:, None], self.last_target], 1)
        return img, q.cpu().numpy(), low, self.priv.clone(), self.term.machine.stage.clone(), rem

    def _act(self, img, q, low, deterministic, during=None):
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(features_v1(feats)).to(self.dev)
        with torch.no_grad():
            w, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=deterministic)
        self.client.send(None, None, w[:, None, :].expand(-1, CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
        chunk, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        return feat, w, torch.from_numpy(chunk).to(self.dev)

    def _step(self, act):
        obs, _, terminated, truncated, _ = self.env.step(act)
        self.last_target = act
        self.priv = obs["critic_priv"].clone()
        reason = step_outcome(self.term.last_success, self.term.last_fall, terminated, truncated)
        return obs, reason

    # ---------- SAC ----------
    def _batch(self):
        b_ = self.buf
        sel, nxt = b_.sample(self.B, self.sac.gen)
        low_c = lambda i: torch.cat([b_.low[i], b_.priv[i], F.one_hot(b_.stage[i], N_STAGES).float()], 1)  # noqa: E731
        succ = b_.success[sel]
        b = {"feat": b_.feat[sel].float(), "low_a": b_.low[sel], "low_c": low_c(sel), "act": b_.w[sel],
             "feat2": b_.feat[nxt].float(), "low_a2": b_.low[nxt], "low_c2": low_c(nxt), "r": b_.r[sel], "k": b_.k[sel],
             "success": succ, "done": succ | b_.fall[sel] | b_.timeout[sel]}
        if self.arm.get("reward") == "r3":  # 寫法一：critic 直接學 R3 的 reward（Φ ≡ 0）
            b["r_shaped"] = R.r3_reward(b["r"], b_.first_entry[sel], b["k"], succ, self.gamma)
        return b, self.phi(b_.stage[sel], b_.remaining[sel]), self.phi(b_.stage[nxt], b_.remaining[nxt])

    def _update(self, n_new):
        if n_new == 0 or self.buf.writes < self.warmup:
            return
        t0 = time.perf_counter()
        for _ in range(self.utd * n_new):
            b, ps, ps2 = self._batch()
            for k, v in self.sac.critic_step(b, self.mode, ps, ps2).items():
                self._acc[k] = self._acc.get(k, 0) + v
            self.c["n_critic"] += 1
            if self.c["n_critic"] % self.actor_every == 0:
                for k, v in self.sac.actor_step(b, self.mode, ps).items():
                    self._acc[k] = self._acc.get(k, 0) + v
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
        rec = {"step": self.c["n_critic"], "env_steps": self.c["env_steps"], "n_critic_updates": nc,
               "critic_loss": float(a["critic_loss"]) / nc, "q_mean": float(a["q_mean"]) / nc,
               "q_min": float(a["q_min"]) / nc, "grad_norm": float(a["grad_norm"]) / nc,
               "actor_loss": float(a["actor_loss"]) / n_act if "actor_loss" in a else None,
               "entropy": float(a["entropy"]) / n_act if "entropy" in a else None,
               "alpha": float(self.sac.alpha), "wall_s": self.c["wall_s"] + time.time() - self._t_seg}
        self.log("train", rec)
        self._acc = {}

    # ---------- training chunk ----------
    def train_chunk(self):
        N, t_chunk = self.N, time.perf_counter()
        img, q, low, priv, stage, rem = self._observe()
        n_new, self.new_rows = self.new_rows, 0
        feat, w, chunk = self._act(img, q, low, deterministic=False, during=lambda: self._update(n_new))
        self._flush_train_log()
        phi_s = self.phi(stage, rem).cpu().numpy()
        pend = []
        for i in range(N):
            e = self.ep[i]
            if e["rows"] == 0:
                e["t_first"], e["phi_first"] = e["t"], float(phi_s[i])
            e["rows"] += 1
            pend.append({"t0": e["t"], "ep": e["episode_id"], "k": 0, "r": torch.zeros(CH), "fe": torch.zeros(CH, N_STAGES, dtype=torch.bool)})
        holding = np.zeros(N, bool)
        for j in range(CH):
            act = chunk[:, j].clone()
            if holding.any():
                h = torch.as_tensor(holding, device=self.dev)
                act[h] = self.hold_target[h]
            obs, reason_t = self._step(act)
            self.c["env_steps"] += N
            reason = reason_t.cpu().numpy()
            st, new = self.term.last_stage.cpu().numpy(), self.term.last_new.cpu()
            legacy = (obs["metrics"][:, 0] > 0.5).cpu().numpy()
            rows_this_step = [-1] * N
            ep_ids, t_ep = [e["episode_id"] for e in self.ep], [e["t"] + 1 for e in self.ep]  # 這一步屬於哪個 episode 的第幾步
            for i in range(N):
                e = self.ep[i]
                e["t"] += 1
                if st[i] != e["stages"][-1][1]:
                    e["stages"].append([e["t"], int(st[i])])
                if not holding[i]:
                    p = pend[i]
                    p["fe"][p["k"]] = new[i]
                    p["r"][p["k"]] = float(reason[i] == 1)
                    p["k"] += 1
                if reason[i]:
                    if not holding[i]:
                        rows_this_step[i] = self._add_row(i, feat, low, priv, stage, rem, w, pend[i], int(reason[i]))
                    self._end_episode(i, int(reason[i]))
                    self._new_episode(i)
                    holding[i], self.rerender = True, True
                    self.hold_target[i] = self.robot.data.joint_pos[i]
                elif legacy[i]:  # 終止的 env 這一步的觀測已是 reset 後，不算 legacy
                    e["legacy"] = True
            if self.trace is not None:
                self.trace.append({"env_steps": self.c["env_steps"], "priv": self.term.last_priv.cpu().numpy(),
                                   "reason": reason, "ep": ep_ids, "t": t_ep, "rows": rows_this_step,
                                   "obs_priv": self.priv.cpu().numpy(),
                                   "ep_len_buf": self.env.episode_length_buf.cpu().numpy()})
            assert all(self.ep[i]["t"] == int(self.env.episode_length_buf[i]) for i in range(N)), "episode 步數對不上"
        for i in range(N):
            if not holding[i]:
                r = self._add_row(i, feat, low, priv, stage, rem, w, pend[i], 0)
                if self.trace is not None:
                    self.trace[-1]["rows"][i] = r
        self._sys["steps"] += N * CH
        self._sys["rollout_s"] += time.perf_counter() - t_chunk

    def _add_row(self, i, feat, low, priv, stage, rem, w, p, reason):
        row = self.buf.add(i, feat[i], low[i], priv[i], stage[i], rem[i], w[i], p["r"], p["k"], p["fe"],
                           reason == 1, reason == 2, reason == 3)
        self.new_rows += 1
        if self.trace is not None:
            self.trace_rows.append({"row": row, "env": i, "ep": p["ep"], "t0": p["t0"], "k": p["k"], "reason": reason})
        return row

    # ---------- evaluation ----------
    def evaluate(self, conds, tag):
        t0, N, dev = time.time(), self.N, self.dev
        for i in range(N):
            if self.ep[i]["t"] > 0:
                self._end_episode(i, 0)
        recs, mismatch = [], []
        for s0 in range(0, len(conds), N):
            batch = conds[s0: s0 + N]
            b = len(batch)
            obs, _ = self.env.reset_to(reset_state(batch, dev), torch.arange(b, device=dev), is_relative=True)
            self.priv, self.rerender = obs["critic_priv"].clone(), True
            self.last_target = self.robot.data.joint_pos.clone()
            m = StageMachine(b, self.stage_cfg)
            rec = [{"cond": c["id"], "outcome": "timeout", "length": T_EP, "legacy": False, "stages": [[0, 0]], "env_outcome": None,
                    "env_length": None} for c in batch]
            for r in rec:
                r.update(legacy_observed=False, legacy_terminal=None, legacy_predicate=False)
            done = np.zeros(b, bool)
            for t in range(T_EP):
                if t % CH == 0:
                    budget_boundary(self.run_dir)
                    img, q, low, *_ = self._observe()
                    _, _, chunk = self._act(img, q, low, deterministic=True)
                act = self.last_target.clone()
                act[:b] = chunk[:b, t % CH]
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
                "n": n, "wall_s": time.time() - t0}
        self.log("eval", summ)
        json.dump({"summary": summ, "mismatch": mismatch, "episodes": recs},
                  open(os.path.join(self.run_dir, "eval", f"eval_{self.c['env_steps']:08d}.json"), "w"))
        obs, _ = self.env.reset()
        self._reset_all(obs)
        return summ

    def phi_window(self, lo, hi):
        """(lo, hi] 視窗內結束的線上 episode（不含 interrupted）：每段 P(成功 | 到過該段)。從 episodes.jsonl 算，resume 後也一致。"""
        reach, succ, n = np.zeros(N_STAGES, int), np.zeros(N_STAGES, int), 0
        for line in open(self._path("episodes")):
            e = json.loads(line)
            if lo < e["env_steps_at_end"] <= hi and e["outcome"] != "interrupted":
                n += 1
                r = np.array(e["first_entry_steps"]) >= 0
                reach += r
                succ += r & (e["outcome"] == "strict")
        self.log("phi_window", {"env_steps": hi, "window": [lo, hi], "n_episodes": n, "n_reached": reach.tolist(),
                                "n_success": succ.tolist(),
                                "p_success_given_reached": [float(s / r) if r else None for s, r in zip(succ, reach)]})

    def stability_log(self, lo, hi):
        """(lo, hi] 視窗的穩定性指標（PI M5 決定 2，修正 1）：train.jsonl 的 Q 平均、critic loss、熵、α；
        actor 的確定性 w 在這個視窗寫入 buffer 的狀態上 |w| > (1.4 / 1.5) × w_scale 的分量比例（w_scale 1.5 → 1.4，1.0 → 0.933）。"""
        tr = [r for r in map(json.loads, open(self._path("train"))) if lo < r["env_steps"] <= hi]
        mean = lambda k: float(np.mean([r[k] for r in tr if r[k] is not None])) if tr else None  # noqa: E731
        b = self.buf
        n = min(b.writes, b.cap, max(1, (hi - lo) // CH))
        idx = torch.arange(b.ptr - n, b.ptr, device=self.dev) % b.cap
        with torch.no_grad():
            w, _ = self.sac.actor(b.feat[idx].float(), b.low[idx], deterministic=True)
        self.log("stability", {"env_steps": hi, "window": [lo, hi], "q_mean": mean("q_mean"), "critic_loss": mean("critic_loss"),
                               "entropy": mean("entropy"), "alpha": float(self.sac.alpha), "w_states": n,
                               "w_sat_threshold": self.sac.actor.scale * 1.4 / 1.5,
                               "w_sat_frac": float((w.abs() > self.sac.actor.scale * 1.4 / 1.5).float().mean()),
                               "w_abs_mean": float(w.abs().mean())})

    # ---------- system / checkpoint ----------
    def system_log(self, force=False):
        s, now = self._sys, time.time()
        if not force and now - s["t"] < 60:
            return
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        b = self.buf
        buf_mb = sum(x.element_size() * x.nelement() for x in (b.feat, b.low, b.priv, b.stage, b.remaining, b.w, b.r, b.k,
                                                                b.first_entry, b.success, b.fall, b.timeout, b.next_idx,
                                                                b.next_stamp, b.stamp)) / 2 ** 20
        self.log("system", {"env_steps": self.c["env_steps"], "wall_s": self.c["wall_s"] + now - self._t_seg,
                            "steps_per_s": s["steps"] / (now - s["t"]),
                            "train_steps_per_s": s["steps"] / s["rollout_s"] if s["rollout_s"] else None,
                            "vla_latency_ms": s["vla_ms"] / s["vla_n"] if s["vla_n"] else None,
                            "update_ms_per_decision": 1000 * s["upd_s"] / s["upd_dec"] if s["upd_dec"] else None,
                            "update_share": s["upd_s"] / (now - s["t"]),
                            "gpu_mem_mb": int(used.splitlines()[0]) if used else None,
                            "sim_proc_torch_max_mb": int(torch.cuda.max_memory_allocated() / 2 ** 20),
                            "buffer_mb": round(buf_mb, 1), "buffer_rows": min(b.writes, b.cap)})
        self._sys = {"t": now, "steps": 0, "vla_ms": 0.0, "vla_n": 0, "upd_s": 0.0, "upd_dec": 0, "rollout_s": 0.0}

    def save(self):
        sac, b = self.sac, self.buf
        self.c["wall_s"] += time.time() - self._t_seg
        self._t_seg = time.time()
        ck = os.path.join(self.run_dir, "ckpt")
        state = {"counters": dict(self.c), "log_lines": self._line_counts(),
                 "actor": sac.actor.state_dict(), "critic": sac.critic.state_dict(), "target": sac.target.state_dict(),
                 "log_alpha": sac.log_alpha.detach().clone(), "oa": sac.oa.state_dict(), "oc": sac.oc.state_dict(),
                 "oal": sac.oal.state_dict(), "gen": sac.gen.get_state()}
        bs = {k: getattr(b, k).cpu() for k in ("feat", "low", "priv", "stage", "remaining", "w", "r", "k", "first_entry",
                                               "success", "fall", "timeout", "next_idx", "next_stamp", "stamp")}
        bs.update(ptr=b.ptr, writes=b.writes, env_steps=self.c["env_steps"])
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
        for k, v in bs.items():
            if isinstance(v, torch.Tensor):
                getattr(b, k).copy_(v)
        b.ptr, b.writes = bs["ptr"], bs["writes"]
        self.c = dict(st["counters"])
        self.c["segments"] = self.attempt_segment
        return path

    # ---------- main loop ----------
    def run(self, conds, total, max_hours, eval_every, ckpt_every, crash_at=0):
        self._budget_eval_state = None
        self.budget_stop = None
        try:
            return self._run_training_loop(conds, total, max_hours, eval_every, ckpt_every, crash_at)
        except BudgetStopRequested as stop:
            return finish_stop(self, stop.request)

    def _run_training_loop(self, conds, total, max_hours, eval_every, ckpt_every, crash_at=0):
        self._t_seg = time.time()
        obs, _ = self.env.reset()
        self._reset_all(obs)
        while True:
            budget_boundary(self.run_dir)
            es = self.c["env_steps"]
            wall = self.c["wall_s"] + time.time() - self._t_seg
            if es >= self.c["next_eval"]:
                self._budget_eval_state = {"counters": dict(self.c), "log_lines": self._line_counts()}
                tag = self.c["next_eval"]
                if tag > 0:
                    self.phi_window(self.c["phi_lo"], es)
                    self.stability_log(self.c["phi_lo"], es)
                    self.c["phi_lo"] = es
                self.system_log(force=True)
                s = self.evaluate(conds, tag)
                self._sys["t"] = time.time()
                print(f"[dsrl] eval @{es}: strict {s['success_strict']:.2f} {s['wilson_ci']} mismatch {s['termination_mismatch']}",
                      flush=True)
                self.c["next_eval"] += eval_every
                self._budget_eval_state = None
            if es >= self.c["next_ckpt"] and es > 0:
                self.c["next_ckpt"] += ckpt_every
                self.save()
            if es >= total or wall >= max_hours * 3600:
                break
            if time.time() > self.deadline:  # run 層級 watchdog：超過獨占時數 × 2 ÷ 干擾係數就停（不存檔，從最近 checkpoint resume）
                print(f"[dsrl] watchdog timeout at {es}", flush=True)
                self.on_timeout()
                hard_exit(4, "run watchdog timeout")
            if crash_at and es >= crash_at:
                print(f"[dsrl] simulated crash at {es}", flush=True)
                self.on_crash()
                hard_exit(17, "simulated crash")
            self.train_chunk()
            self.system_log()
            heartbeat(f"env_steps {self.c['env_steps']}")
        self.system_log(force=True)
        if not os.path.exists(os.path.join(self.run_dir, "ckpt", f"step_{self.c['env_steps']:08d}.pt")):
            self.save()
        return self.c
