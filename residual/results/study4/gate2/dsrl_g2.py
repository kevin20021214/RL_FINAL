"""Study 4 gate 2: the second-stage runners (reports/S4_gate2_design_20261203.md sections 2-5; the user's authorisation
reviews/S4_gate2_request_20261203.md, transcript line 17420). Nothing under src/ or results/study3/ changes: dsrl_x / dsrl_m6
/ dsrl_ronly are imported and subclassed. Built like dsrl_ronly.DSRLRonly (5-dim actor and critic action, scale 1.5, target
entropy -2.5, alpha 0.20, buffer of 5 dims); the noise sent to the VLA is the frozen Stage 1's deterministic w*(s) instead
of zeros, and the residual gate is a hook (_gate).
  det_mean        scale * tanh(mu) straight from the network, no random draw; = Actor.forward(deterministic=True) bitwise.
  FrozenStage1    the actor of a Stage 1 checkpoint (recovery.read_checkpoint_pair, read-only, sha256 checked), frozen.
  Stage2Prog (B)     gate = dsrl_x's progressive eps on this run's own env_steps (gate_rng as dsrl_x).
  Stage2Warmup (W)   gate = one coin per episode (default_rng([seed, 50]), p 0.5); critic-only updates; the save at
                     flush_at first consumes the last chunk's new rows (critic-only), so the checkpoint has new_rows 0.
  Stage2NoFilter (C) gate = always on, frozen updates.
  Stage2Filter (D)   gate = forced (default_rng([seed, 90]), p 0.10) or A_mean > 0, A_i = Q_i(s, a_r) - Q_i(s, 0) with the
                     online critic under no_grad, inputs as in training (feat through bf16, low + priv + stage one-hot,
                     5-dim a_r in scale-1.5 units).
In evaluation the residual is always on and the critic is never called (counted by a forward pre-hook; asserted per
evaluate()). critic_step (TD target) is the frozen one in every class.
J6: every evaluation decision asserts w sent == an independently rebuilt Stage 1 actor's w (all classes); an evaluation
before any actor update (B step 0, W both) also asserts r == 0 and exec == raw on every decision (self.j6 -> status j6).
Zones use the full-precision cup_x of self.priv at _new_episode. The classes do not resume (warm_rng / filter_rng are not in the
frozen checkpoint): the one read of a checkpoint is the W -> C / D fork (load_shared). Reviewer's decisions: reviews/
S4_gate2_design_decision_20261203.md.
Logs besides dsrl_x's (no NaN / Inf; undefined = null):
  eval_mu.jsonl (B W C D)  per evaluation and zone ||mu|| = ||a_r|| / 1.5 over the decisions before each condition's episode end
  warmup_episodes.jsonl (W)  one row per episode, interrupted ones too: episode_id, env_id, mode "zero" | "actor", cup_x, zone,
                        outcome, length, rows (decisions stored), first_entry_steps, env_steps_at_end
  filter_dec.jsonl (D)  one row per training chunk, raw values of every env (lists): env_steps (at the decision), zone, phase
                        "lt2" | "ge2" (stage < 2 / >= 2), on, forced, pass_by_adv, a_mean, snr_paired, snr_unpaired, n_pos,
                        n_same_sign_max, shadow_pass, a_r_abs_max
  filter.jsonl (D)      every LOG_EVERY chunks and before every save (so the counts sum to all training decisions):
    {"env_steps", "chunks", "buf_rows", "buf_rows_ar_zero", "cells": {zone: {phase: {"n", "passed", "rejected", "forced",
     "shadow_pass", "a_mean_q10", "a_mean_q50", "a_mean_q90", "snr_paired", "snr_unpaired", "agree_frac",
     "n_same_sign_max_median"}}}}; counts are per-env decisions, n = passed + rejected + forced; snr_* / agree_frac = means over
    the decisions (std over the 10 critics, ddof 1; std 0 = undefined, left out).
"""
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("../../study3/ronly", "../gate1b", "../gate1b_v3"):
    sys.path.insert(0, os.path.join(HERE, _p))
import dsrl_ronly as RO  # noqa: E402
import run_s4b as V1  # noqa: E402
from f5b_env import INNER_MAX, OUTER_MIN  # noqa: E402

from t1rl.rl.recovery import read_checkpoint_pair, sha256  # noqa: E402
from t1rl.rl.sac import Actor  # noqa: E402

X, D, dsrl_m6 = RO.X, RO.D, RO.dsrl_m6
R_DIM, V, OVERRIDES = RO.R_DIM, RO.V, RO.OVERRIDES
P_WARM, P_FORCE, N_CHECK = 0.5, 0.10, 4096
ZONES, PHASES = ("inner", "bridge", "outer"), ("lt2", "ge2")
BUF_KEYS = ("feat", "low", "priv", "stage", "remaining", "w", "r", "k", "first_entry", "success", "fall", "timeout",
            "next_idx", "next_stamp", "stamp")  # = D.DSRL.save's


def zone_of(x):
    return "inner" if x <= INNER_MAX else "outer" if x >= OUTER_MIN else "bridge"


def det_mean(actor, feat, low):
    """Actor.forward(deterministic=True)'s action without its randn draw."""
    mu, _ = actor.head(actor.body(torch.cat([actor.proj(feat), low], -1))).chunk(2, -1)
    return actor.scale * torch.tanh(mu)


def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def actor_sha256(sd):
    """reviews/S4_gate2_J8_decision_20261203.md: sha256 over (key, dtype, shape, bytes) of a state dict, keys sorted."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k]
        h.update(k.encode("utf-8") + b"\0" + str(t.dtype).encode() + b"\0" + repr(tuple(t.shape)).encode() + b"\0"
                 + t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cross_boundary(buf, boundary):
    """number of valid links (next_idx whose stamp matches) between a row written at or before `boundary` and one after it."""
    n = min(buf.writes, buf.cap)
    nxt = buf.next_idx[:n]
    ok = (nxt >= 0) & (buf.stamp[nxt.clamp(min=0)] == buf.next_stamp[:n])
    return int((ok & ((buf.stamp[:n] <= boundary) != (buf.next_stamp[:n] <= boundary))).sum())


def rng_states(runner):
    """run_s4b's streams plus the gate-2 generators."""
    out = V1.rng_states(runner)
    for k in ("warm_rng", "filter_rng"):
        g = getattr(runner, k, None)
        out[k] = g.bit_generator.state if g is not None else None
    return out


def record_saves(runner, rec):
    """Every save() recorded in rec["save_rng"] (as run_s4b.guarded's, all streams of rng_states). W: around the frozen write
    only, i.e. the before-snapshot is taken after the flush, which draws from sac.gen by design."""
    cls_save = lambda: type(runner).save(runner)  # noqa: E731
    inner = runner._write if hasattr(runner, "_write") else cls_save

    def write():
        before = rng_states(runner)
        out = inner()
        after = rng_states(runner)
        differ = [k for k in before if not V1.same(before[k], after[k])]
        rec["save_rng"].append({"env_steps": runner.c["env_steps"], "all_equal": not differ, "differ": differ,
                                "streams": sorted(k for k in before if before[k] is not None)})
        return out

    if hasattr(runner, "_write"):
        runner._write, runner.save = write, cls_save
    else:
        runner.save = write


def ckpt_sha(run_dir):
    """{relative path: sha256} of every file under <run_dir>/ckpt."""
    ck = Path(run_dir) / "ckpt"
    return {str(p.relative_to(ck)): sha256(p) for p in sorted(ck.rglob("*")) if p.is_file()}


def read_pair(run_dir, expected):
    """-> (model, buffer, source dict) of the newest committed pair, refused unless its env_steps == expected."""
    ck = Path(run_dir) / "ckpt"
    model, buf, path, man = read_checkpoint_pair(ck)
    assert not man["recovery_rejected"], f"{ck}: rejected commits {man['recovery_rejected']}"
    assert model["counters"]["env_steps"] == expected, f"{ck}: env_steps {model['counters']['env_steps']}, not {expected}"
    return model, buf, {"run_dir": str(run_dir), "generation": man["generation"], "env_steps": expected, "model_path": path,
                        "model_sha256": man["model"]["sha256"], "buffer_path": str(ck / man["buffer"]["path"]),
                        "buffer_sha256": man["buffer"]["sha256"]}


class FrozenStage1:
    def __init__(self, run_dir, expected, device):
        model, _, self.source = read_pair(run_dir, expected)
        c = D.load_cfgs("R0")[0]
        d, net = c["dsrl"], c["network"]
        assert (d["w_scale"], net["hidden"], net["layers"]) == (1.5, 512, 2)
        with torch.random.fork_rng(devices=[]):  # the init draws of a network that is overwritten must not move the RNG
            a = Actor(D.FEAT_DIM, D.LOW_DIM, X.W_DIM, hidden=net["hidden"], layers=net["layers"], scale=d["w_scale"],
                      zero_init=d["zero_init_actor"], log_std_init=d["log_std_init"])
        a.load_state_dict(model["actor"], strict=True)
        self.actor = a.to(device).eval().requires_grad_(False)
        self.source["actor_state_sha256"] = actor_sha256(self.actor.state_dict())

    def w(self, feat, low):
        with torch.no_grad():
            return det_mean(self.actor, feat, low)

    def base_id(self, when):
        """J8: {actor_sha256_<when>, probe_input_sha256, probe_w_sha256_<when>} of the in-memory actor, on CPU, 1 thread."""
        g = torch.Generator("cpu").manual_seed(20261203)
        feat = torch.randn(64, D.FEAT_DIM, generator=g, dtype=torch.float32)
        low = torch.randn(64, D.LOW_DIM, generator=g, dtype=torch.float32)
        probe = copy.copy(self)
        probe.actor = copy.deepcopy(self.actor).cpu().float()
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            w = probe.w(feat, low)
        finally:
            torch.set_num_threads(threads)
        assert w.shape == (64, X.W_DIM) and w.dtype == torch.float32
        h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
        return {f"actor_sha256_{when}": actor_sha256(self.actor.state_dict()),
                "probe_input_sha256": h(feat.numpy().tobytes() + low.numpy().tobytes()),
                f"probe_w_sha256_{when}": h(w.numpy().tobytes())}

    def verify(self):
        """the source files still hash as when they were read."""
        s = self.source
        for k in ("model", "buffer"):
            assert sha256(s[f"{k}_path"]) == s[f"{k}_sha256"], f"stage 1 {k} file changed: {s[f'{k}_path']}"
        return True


def eval_mu(run_dir, steps, conds):
    """{zone: {n, mean, q50, max}} of ||a_r|| / 1.5 over the decisions before each condition's episode end."""
    ev = json.loads(Path(run_dir, "eval", f"eval_{steps:08d}.json").read_text())["episodes"]
    a = np.load(Path(run_dir, "eval", f"actions_{steps:08d}.npz"))["a"]
    N, row, out = a.shape[1], 0, {z: [] for z in ZONES}
    for s0 in range(0, len(ev), N):
        nd = [math.ceil(e["length"] / D.CH) for e in ev[s0:s0 + N]]
        for i, (n, c) in enumerate(zip(nd, conds[s0:s0 + N])):
            out[zone_of(c["cup_x"])] += list(np.linalg.norm(a[row:row + n, i, X.W_DIM:] / V["w_scale"], axis=1))
        row += max(nd)
    assert row == len(a), f"actions npz has {len(a)} decisions, the eval json {row}"
    return {z: {"n": len(v), "mean": float(np.mean(v)), "q50": float(np.median(v)), "max": float(np.max(v))} if v
            else {"n": 0, "mean": None, "q50": None, "max": None} for z, v in out.items()}


class Stage2(dsrl_m6.DSRLM6):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", stage1=None):
        D.DSRL.__init__(self, env, client, arm_name, seed, run_dir, device=device, dsrl_overrides=OVERRIDES)
        self.buf = D.DSRLBuffer(self.buf.cap, self.N, D.FEAT_DIM, D.LOW_DIM, w_dim=R_DIM, device=device)
        self.setup_variant(RO.VARIANT, seed)
        self.v, self.stage1, self.critic_calls, self.s4g2_rec, self.j6 = V, stage1, 0, [], {}
        self.check1 = FrozenStage1(stage1.source["run_dir"], stage1.source["env_steps"], device)  # rebuilt independently
        self.sac.critic.register_forward_pre_hook(self._count_critic)

    def _count_critic(self, *_):
        self.critic_calls += 1

    def _new_episode(self, i):
        super()._new_episode(i)
        self.ep[i]["cup_x"] = float(self.priv[i, D.PRIV["cup_pos"].start])  # full precision

    def log_strict(self, name, rec):
        json.dumps(rec, allow_nan=False)
        self.log(name, rec)

    def _gate(self, a_r, r, feat, low, deterministic):
        if deterministic:
            return np.ones(len(r), bool), {"eps": 1.0}
        return self._train_gate(a_r, r, feat, low)

    def _act(self, img, q, low, deterministic, during=None):
        S, v, scale = D.S, self.v, self.sac.actor.scale
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
        with torch.no_grad():
            a_r, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=deterministic)
        w = self.stage1.w(feat, low)
        self.sent = w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
        if deterministic:
            want = self.check1.w(feat, low)[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
            assert self.sent.tobytes() == want.tobytes(), "w sent differs from the independently rebuilt Stage 1 actor"
        self.client.send(None, None, self.sent, phase=S.DENOISE, n=len(w))
        raw, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        an = torch.cat([w, a_r], 1).cpu().numpy()
        stat = {"w_abs": float(np.abs(an[:, :X.W_DIM]).mean()),
                "w_gt15": float((np.abs(an[:, :X.W_DIM]) > 1.5).sum(1).mean())}
        r = an[:, X.W_DIM:].astype(np.float64) / scale
        on, gate_stat = self._gate(a_r, r, feat, low, deterministic)
        ex = X.apply_res(raw, r, v["alpha"], on, D.CH)
        if not on.all():  # the buffer stores the executed action: no residual on these rows
            a_r = a_r.clone()
            a_r[torch.from_numpy(~on).to(a_r.device)] = 0.0
        stat.update(eps=gate_stat.pop("eps"), res_on=float(on.mean()),
                    res_rad=float(np.linalg.norm(v["alpha"] * r[on], axis=1).mean()) if on.any() else 0.0, **gate_stat)
        if deterministic and self._ev is not None:
            self._ev.append({"t": int(self.env.episode_length_buf[0]), "a": an.astype(np.float32),
                             "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                             "exec": np.array(ex[:, :D.CH], np.float32, copy=True)})
        elif not deterministic:
            self._train_log(stat)
        return feat, a_r, torch.from_numpy(ex).to(self.dev)

    def evaluate(self, conds, tag):
        calls, steps = self.critic_calls, self.c["env_steps"]
        summ = super().evaluate(conds, tag)
        n = self.critic_calls - calls
        self.s4g2_rec.append({"tag": tag, "env_steps": steps, "eval_critic_calls": n})
        assert n == 0, f"{n} critic forward calls during evaluation"
        if self.c["n_actor"] == 0:  # J6: every decision of every batch
            z = np.load(Path(self.run_dir, "eval", f"actions_{steps:08d}.npz"))
            assert not z["a"][..., X.W_DIM:].any(), "evaluation before any actor update: r != 0"
            assert z["raw"].tobytes() == z["exec"].tobytes(), "evaluation before any actor update: exec != raw"
            self.j6["tag0" if tag == 0 else "tag50k" if tag == 50000 else f"tag{tag}"] = {
                "env_steps": steps, "vla_calls": len(z["a"]), "decisions": int(z["a"].shape[0] * z["a"].shape[1]),
                "r_zero": True, "exec_eq_raw": True, "w_eq_stage1": True}
        self.log_strict("eval_mu", {"env_steps": steps, "eval_point": tag, "zones": eval_mu(self.run_dir, steps, conds)})
        return summ


class Stage2Prog(Stage2):
    def _train_gate(self, a_r, r, feat, low):
        eps = X.eps_of(self.c["env_steps"])
        return self.gate_rng.random(len(r)) < eps, {"eps": eps}


class Stage2NoFilter(Stage2):
    def _train_gate(self, a_r, r, feat, low):
        return np.ones(len(r), bool), {"eps": 1.0}


class Stage2Warmup(Stage2):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", stage1=None, flush_at=None):
        super().__init__(env, client, arm_name, seed, run_dir, device=device, stage1=stage1)
        self.warm_rng, self.warm_flags = np.random.default_rng([seed, 50]), {"on": 0, "off": 0}
        self.flush_at, self.flush = flush_at, None
        self.init = copy.deepcopy({"actor": self.sac.actor.state_dict(), "critic": self.sac.critic.state_dict(),
                                   "log_alpha": self.sac.log_alpha.detach()})

    def _new_episode(self, i):
        super()._new_episode(i)
        on = bool(self.warm_rng.random() < P_WARM)
        self.ep[i]["warm_on"] = on
        self.warm_flags["on" if on else "off"] += 1

    def _end_episode(self, i, reason):
        super()._end_episode(i, reason)
        e = self.ep[i]
        self.log_strict("warmup_episodes", {
            "episode_id": e["episode_id"], "env_id": i, "mode": "actor" if e["warm_on"] else "zero", "cup_x": e["cup_x"],
            "zone": zone_of(e["cup_x"]), "outcome": D.OUTCOMES[reason] if reason else "interrupted", "length": e["t"],
            "rows": e["rows"], "first_entry_steps": D.stage_stats(e["stages"])[0], "env_steps_at_end": self.c["env_steps"]})

    def _train_gate(self, a_r, r, feat, low):
        return np.array([e["warm_on"] for e in self.ep]), {"eps": P_WARM}

    def log(self, name, rec):
        if name == "stability" and self.c["n_actor"] == 0:  # no actor update: the frozen mean over no rows is NaN
            rec = {**rec, "entropy": None}
        super().log(name, rec)

    def _update(self, n_new):
        if n_new == 0 or len(self.buf.valid()) < self.B:
            return
        t0 = D.time.perf_counter()
        for _ in range(self.utd * n_new):
            b, ps, ps2 = self._batch()
            for k, v in self.sac.critic_step(b, self.mode, ps, ps2).items():
                self._acc[k] = self._acc.get(k, 0) + v
            self.c["n_critic"] += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._sys["upd_s"] += D.time.perf_counter() - t0
        self._sys["upd_dec"] += n_new
        self._acc["_nc"] = self._acc.get("_nc", 0) + self.utd * n_new

    def save(self):
        if self.c["env_steps"] >= self.flush_at and self.flush is None:
            n, self.new_rows = self.new_rows, 0
            before = self.c["n_critic"]
            self._update(n)
            self._flush_train_log()
            self.flush = {"flushed_rows": n, "flush_critic_updates": self.c["n_critic"] - before,
                          "new_rows_after_flush": self.new_rows}
        return self._write()

    def _write(self):
        return super().save()

    def verify_warmup(self):
        s, b = self.sac, self.buf
        n = min(b.writes, b.cap, N_CHECK)  # shortcut: 3,136 rows exist at 50,176 steps, so all of them
        f, low = b.feat[:n].float(), b.low[:n]
        out = {"actor_unchanged": same_state(self.init["actor"], s.actor.state_dict()),
               "log_alpha_unchanged": bool(torch.equal(self.init["log_alpha"], s.log_alpha.detach())),
               "critic_changed": any(not torch.equal(v, s.critic.state_dict()[k]) for k, v in self.init["critic"].items()),
               "actor_optimisers_empty": not s.oa.state and not s.oal.state, "n_actor_zero": self.c["n_actor"] == 0,
               "w_buffer_equal": bool(torch.equal(self.stage1.w(f, low), self.check1.w(f, low))),
               "flushed": self.flush is not None and self.new_rows == 0}
        bad = [k for k, v in out.items() if not v]
        assert not bad, f"warm-up verification failed: {bad}"
        return {**out, **self.flush, "n_critic_updates": self.c["n_critic"], "valid_at_end": len(b.valid()),
                "buf_writes": b.writes,
                "w_buffer_states": n, "warm_flags": dict(self.warm_flags)}


class Stage2Filter(Stage2):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", stage1=None):
        super().__init__(env, client, arm_name, seed, run_dir, device=device, stage1=stage1)
        self.filter_rng = np.random.default_rng([seed, 90])
        self._filter_decisions = {"seen": 0, "passed": 0, "rejected": 0, "forced": 0}
        self._fl = []

    def _train_gate(self, a_r, r, feat, low):
        N = len(a_r)
        stage = self.term.machine.stage.to(self.dev).long()
        f = feat.to(torch.bfloat16).float()
        low_c = torch.cat([low, self.priv, F.one_hot(stage, D.N_STAGES).float()], 1)
        with torch.no_grad():
            acts = torch.cat([a_r, torch.zeros_like(a_r), det_mean(self.sac.actor, feat, low)])
            q, q0, qm = self.sac.critic(f.repeat(3, 1), low_c.repeat(3, 1), acts).split(N, 1)  # each [10, N]
            A = q - q0
            am = A.mean(0)
            cols = torch.stack([am, am.abs() / A.std(0), am.abs() / q.std(0), (qm - q0).mean(0), a_r.abs().amax(1)]).cpu().numpy()
            n_pos = (A > 0).sum(0).tolist()
        forced = self.filter_rng.random(N) < P_FORCE
        adv = cols[0] > 0
        on = forced | adv
        num = lambda v: [float(x) if np.isfinite(x) else None for x in v]  # noqa: E731
        rec = {"env_steps": self.c["env_steps"], "zone": [zone_of(e["cup_x"]) for e in self.ep],
               "phase": [PHASES[int(x >= 2)] for x in stage.tolist()], "on": on.tolist(), "forced": forced.tolist(),
               "pass_by_adv": adv.tolist(), "a_mean": num(cols[0]), "snr_paired": num(cols[1]), "snr_unpaired": num(cols[2]),
               "n_pos": n_pos, "n_same_sign_max": [max(x, len(q) - x) for x in n_pos], "shadow_pass": (cols[3] > 0).tolist(),
               "a_r_abs_max": num(cols[4])}
        self.log_strict("filter_dec", rec)
        self._fl.append(rec)
        for k, m in (("seen", np.ones(N, bool)), ("passed", adv & ~forced), ("rejected", ~on), ("forced", forced)):
            self._filter_decisions[k] += int(m.sum())
        if len(self._fl) == X.LOG_EVERY:
            self._flush_filter()
        return on, {"eps": 1.0, "forced": float(forced.mean())}

    def _flush_filter(self):
        if not self._fl:
            return
        keys = [k for k in self._fl[0] if k != "env_steps"]
        rows = [dict(zip(keys, v)) for d in self._fl for v in zip(*(d[k] for k in keys))]
        cells = {}
        for z in ZONES:
            for p in PHASES:
                c = [x for x in rows if (x["zone"], x["phase"]) == (z, p)]
                col = lambda k: [x[k] for x in c if x[k] is not None]  # noqa: E731
                mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
                qs = [float(v) for v in np.quantile(col("a_mean"), (0.1, 0.5, 0.9))] if col("a_mean") else [None] * 3
                cells.setdefault(z, {})[p] = {
                    "n": len(c), "passed": sum(x["pass_by_adv"] and not x["forced"] for x in c), "rejected": sum(not x["on"] for x in c),
                    "forced": sum(x["forced"] for x in c), "shadow_pass": sum(x["shadow_pass"] for x in c), "a_mean_q10": qs[0],
                    "a_mean_q50": qs[1], "a_mean_q90": qs[2], "snr_paired": mean(col("snr_paired")),
                    "snr_unpaired": mean(col("snr_unpaired")), "agree_frac": mean([x["n_pos"] / self.sac.E for x in c]),
                    "n_same_sign_max_median": float(np.median(col("n_same_sign_max"))) if c else None}
        n = min(self.buf.writes, self.buf.cap)
        self.log_strict("filter", {"env_steps": self.c["env_steps"], "chunks": len(self._fl), "buf_rows": n,
                                   "buf_rows_ar_zero": int((self.buf.w[:n] == 0).all(1).sum()), "cells": cells})
        self._fl = []

    def save(self):
        self._flush_filter()
        return super().save()


def step0_head(runner):
    """J8: the actor head right after construction: mean exactly zero."""
    head, n = runner.sac.actor.head, runner.buf.w.shape[1]
    out = {"n_actor": runner.c["n_actor"], "head_weight_abs_max": float(head.weight.abs().max()),
           "head_mu_bias_abs_max": float(head.bias[:n].abs().max())}
    return out, all(v == 0 for v in out.values())


def read_shared(w_run, expected, stage1):
    """The W run's shared checkpoint, read-only: refused unless W completed, every warm-up flag is true and W used the same
    frozen Stage 1 file. -> {model, buffer, source, ckpt_sha (before)}."""
    before = ckpt_sha(w_run)
    st = json.loads(Path(w_run, "status.json").read_text())
    wu = st.get("warmup") or {}
    flags = ("actor_unchanged", "log_alpha_unchanged", "critic_changed", "actor_optimisers_empty", "n_actor_zero",
             "w_buffer_equal", "flushed")
    bad = [k for k in flags if wu.get(k) is not True]
    assert st.get("stopped") == "complete" and not bad and wu["new_rows_after_flush"] == 0, f"{w_run}: warm-up flags {bad}"
    assert st["stage1"]["model_sha256"] == stage1.source["model_sha256"], f"{w_run}: another Stage 1 checkpoint"
    wid = st["base_id"]["stage1"]
    mine = stage1.base_id("loaded")
    assert all(wid[k] == mine[k] for k in mine), f"{w_run}: base_id differs from this run's Stage 1"
    model, buf, source = read_pair(w_run, expected)
    source["w_base_id"] = wid
    return {"model": model, "buffer": buf, "source": source, "ckpt_sha": before}


def load_shared(runner, shared, total):
    """The shared checkpoint into a fresh C / D runner (DSRL.load_latest's steps without its writes) -> provenance. The
    counters, next_eval and next_ckpt included, are W's as saved."""
    st, bs, sac, b = shared["model"], shared["buffer"], runner.sac, runner.buf
    assert runner.c["env_steps"] == 0 and not sac.oa.state and not sac.oc.state, "not a fresh runner"
    assert same_state(sac.actor.state_dict(), st["actor"]), "W's actor is not this seed's initial actor"
    assert not st["oa"]["state"] and not st["oal"]["state"], "W's actor / alpha optimisers are not empty"
    for k in ("actor", "critic", "target"):
        getattr(sac, k).load_state_dict(st[k], strict=True)
    with torch.no_grad():
        sac.log_alpha.copy_(st["log_alpha"])
    for k in ("oa", "oc", "oal"):
        getattr(sac, k).load_state_dict(copy.deepcopy(st[k]))
    sac.gen.set_state(st["gen"].cpu())
    assert set(BUF_KEYS) == {k for k, v in bs.items() if isinstance(v, torch.Tensor)}
    for k in BUF_KEYS:
        getattr(b, k).copy_(bs[k])
    b.ptr, b.writes = bs["ptr"], bs["writes"]
    runner.c = dict(st["counters"])
    runner.new_rows = 0
    assert_loaded(runner, shared)
    assert total >= runner.c["next_eval"] and runner.c["next_eval"] == runner.c["next_ckpt"], \
        f"total {total} is below the shared checkpoint's next_eval {runner.c['next_eval']}: no evaluation would run"
    return {**shared["source"], "buffer_rows": min(b.writes, b.cap), "buf_writes": b.writes, "new_rows": runner.new_rows,
            "n_critic": runner.c["n_critic"], "n_actor": 0, "next_eval": runner.c["next_eval"]}


def assert_loaded(runner, shared):
    st, bs, sac, b = shared["model"], shared["buffer"], runner.sac, runner.buf
    for k in ("actor", "critic", "target"):
        assert same_state(getattr(sac, k).state_dict(), st[k]), k
    got, want = sac.oc.state_dict()["state"], st["oc"]["state"]
    assert got and got.keys() == want.keys() and all(same_state(got[i], want[i]) for i in want), "oc"
    assert torch.equal(sac.log_alpha.detach().cpu(), st["log_alpha"].cpu()), "log_alpha"
    assert torch.equal(sac.gen.get_state(), st["gen"].cpu()), "gen"
    bad = [k for k in BUF_KEYS if not torch.equal(getattr(b, k).cpu(), bs[k])]
    assert not bad and (b.ptr, b.writes) == (bs["ptr"], bs["writes"]), f"buffer {bad}"
    assert not sac.oa.state and not sac.oal.state, "actor / alpha optimiser state"
    assert runner.new_rows == 0 and runner.c["n_actor"] == 0 and runner.c["n_critic"] % runner.actor_every == 0, "counters"
    assert b.last_row == [-1] * runner.N, "last_row"
