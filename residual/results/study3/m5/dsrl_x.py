"""Study 3 M4/M5 short runs (reviews/S3_M4M5_prep_request_20261122.md section 2): three actor interfaces on the
study-2 DSRL trainer. t1rl.rl.dsrl.DSRL is imported and subclassed; nothing under src/ changes.

The SAC, critic ensemble (ONE critic ensemble Q(s, a) on the actor's whole output; study 2 has no separate
noise-aliasing critic), buffer logic, reward R0, training loop, evaluation loop and checkpoints are the frozen ones.
What differs per variant is the actor's output size / scale, the target entropy (-0.5 per output dimension, as study 2:
OURS -16.5, WIDE -16, RES -18.5) and how a decision becomes the 16 executed targets:
  WIDE      a = w [32], scale 3.5 (study 2: 1.5). Executed = the VLA chunk, as study 2.
  OURS      a = (w [32], a_m [1]), scale 1.5. m = 3 cm * (a_m / 1.5 + 1) = 3 (tanh(u) + 1) cm in (0, 6) cm; the 16
            executed targets = ik3.TCP.shift(chunk, (m, 0, 0)) (joints 0-4, gripper untouched; the screens' IK).
            m == 0 leaves the chunk bit-identical.
  RES_axxx  a = (w [32], a_r [5]), scale 1.5. r = a_r / 1.5 in (-1, 1)^5; joints 0-4 of the 16 executed targets
            += alpha * r (the same on the 16 steps; gripper untouched). Progressive exploration (USR): in training a
            decision adds the residual with probability eps = min(1, env_steps / 100,000), else it runs the VLA chunk
            and the row stored in the buffer has a_r = 0 (the executed action); evaluation always adds it.
All actor dimensions share the SAC's one tanh scale (the frozen Actor has a single scale), so the buffer stores the
actor's output a and log pi is the frozen formula. The actor's zero-initialised head gives a = 0 at step 0:
w = 0, m = 3 cm (OURS), r = 0 (RES).
Evaluation (deterministic actor) also records, per decision: the batch step t, a [N, act], the VLA's 16 raw targets and
the 16 executed targets -> eval/actions_<env_steps>.npz. Training writes logs/m5_train.jsonl every LOG_EVERY chunks
(mean m, |alpha r|, share of decisions with the residual on, |w|, components beyond +-1.5).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "m1_screen"))
from ik3 import TCP  # noqa: E402

from t1rl.rl import dsrl as D  # noqa: E402
from t1rl.rl.buffer import DSRLBuffer  # noqa: E402

W_DIM, M_HALF, EPS_STEPS, LOG_EVERY = 32, 0.03, 100000, 50
# target entropy = -0.5 per actor dimension, study 2's rule (32 dims -> -16): reviewer's deployment decision 2.1
VARIANTS = {"OURS": {"extra": 1, "w_scale": 1.5, "target_entropy": -16.5},
            "WIDE": {"extra": 0, "w_scale": 3.5, "target_entropy": -16.0},
            **{f"RES_a{int(round(a * 100)):03d}": {"extra": 5, "w_scale": 1.5, "alpha": a, "target_entropy": -18.5}
               for a in (0.05, 0.10, 0.20, 0.30)}}


def m_of(a_m, scale):
    """Actor output a_m = scale * tanh(u) -> push m = 3 (tanh(u) + 1) cm, in metres."""
    return M_HALF * (a_m / scale + 1.0)


def eps_of(env_steps):
    return min(1.0, env_steps / EPS_STEPS)


def apply_ours(tcp, chunk, m, ch):
    """chunk float32 [N, 50, 6] (numpy), m metres [N] -> a copy whose first ch targets are pushed +x by m."""
    out = chunk.copy()
    d = np.zeros((len(m) * ch, 3))
    d[:, 0] = np.repeat(m, ch)
    out[:, :ch] = tcp.shift(chunk[:, :ch].reshape(-1, 6), d).reshape(len(m), ch, 6)
    return out


def apply_res(chunk, r, alpha, on, ch):
    """chunk float32 [N, 50, 6], r [N, 5] in (-1, 1), on bool [N] -> a copy with joints 0-4 of the first ch targets
    += alpha * r on the rows that are on and have a non-zero r (other rows stay bit-identical)."""
    out = chunk.copy()
    rows = on & (r != 0).any(1)
    out[rows, :ch, :5] = (chunk[rows, :ch, :5].astype(np.float64) + alpha * r[rows, None, :]).astype(np.float32)
    return out


class DSRLX(D.DSRL):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", variant="WIDE"):
        v = VARIANTS[variant]
        super().__init__(env, client, arm_name, seed, run_dir, device=device,
                         dsrl_overrides={"w_dim": W_DIM + v["extra"], "w_scale": v["w_scale"],
                                         "target_entropy": v["target_entropy"]})
        cap = self.buf.cap  # the base buffer was built for 32 dims: rebuild it for this actor's output
        self.buf = DSRLBuffer(cap, self.N, D.FEAT_DIM, D.LOW_DIM, w_dim=W_DIM + v["extra"], device=device)
        self.setup_variant(variant, seed)

    def setup_variant(self, variant, seed):
        self.variant, self.v, self.tcp = variant, VARIANTS[variant], TCP()
        self.gate_rng = np.random.default_rng([seed, 5])  # the residual on / off draws (training only)
        self._ev, self._tr, self._n_chunks = None, [], 0

    def _act(self, img, q, low, deterministic, during=None):
        S, v, scale = D.S, self.v, self.sac.actor.scale
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
        with torch.no_grad():
            a, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=deterministic)
        w = a[:, :W_DIM]
        self.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
        raw, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        an = a.cpu().numpy()
        ex, stat = raw, {"w_abs": float(np.abs(an[:, :W_DIM]).mean()), "w_gt15": float((np.abs(an[:, :W_DIM]) > 1.5).sum(1).mean())}
        if self.variant == "OURS":
            m = m_of(an[:, W_DIM].astype(np.float64), scale)
            ex = apply_ours(self.tcp, raw, m, D.CH)
            stat["m_cm"] = float(m.mean() * 100)
        elif "alpha" in v:
            r = an[:, W_DIM:].astype(np.float64) / scale
            eps = 1.0 if deterministic else eps_of(self.c["env_steps"])
            on = np.ones(len(r), bool) if deterministic else self.gate_rng.random(len(r)) < eps
            ex = apply_res(raw, r, v["alpha"], on, D.CH)
            if not on.all():  # the buffer stores the executed action: no residual on these rows
                a = a.clone()
                a[torch.from_numpy(~on).to(a.device), W_DIM:] = 0.0
            stat.update(eps=eps, res_on=float(on.mean()), res_rad=float(np.linalg.norm(v["alpha"] * r[on], axis=1).mean())
                        if on.any() else 0.0)
        if deterministic and self._ev is not None:
            self._ev.append({"t": int(self.env.episode_length_buf[0]), "a": an.astype(np.float32),
                             "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                             "exec": np.array(ex[:, :D.CH], np.float32, copy=True)})
        elif not deterministic:
            self._train_log(stat)
        return feat, a, torch.from_numpy(ex).to(self.dev)

    def _train_log(self, stat):
        self._tr.append(stat)
        self._n_chunks += 1
        if self._n_chunks % LOG_EVERY == 0:
            rec = {"env_steps": self.c["env_steps"], "chunks": len(self._tr),
                   **{k: float(np.mean([s[k] for s in self._tr])) for k in self._tr[0]}}
            with open(os.path.join(self.run_dir, "logs", "m5_train.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            self._tr = []

    def evaluate(self, conds, tag):
        self._ev = []
        steps = self.c["env_steps"]
        try:
            summ = super().evaluate(conds, tag)
        finally:
            ev, self._ev = self._ev, None
        np.savez_compressed(os.path.join(self.run_dir, "eval", f"actions_{steps:08d}.npz"),
                            t=np.array([e["t"] for e in ev]), cond=np.array([c["id"] for c in conds]),
                            **{k: np.stack([e[k] for e in ev]) for k in ("a", "raw", "exec")})
        return summ
