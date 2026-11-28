"""Study 3 RONLY (reviews/S3_RONLY_request_20261124.md section 1): M6's RES-R0 with the learnt noise taken out.
dsrl_m6.DSRLM6 / dsrl_x.DSRLX imported and subclassed; dsrl_x.py, dsrl_m6.py and src/ are unchanged.

Three rows differ from RES_a020 (dsrl_x.VARIANTS):
  actor output   5 dims = RES's r part only (scale 1.5 tanh, r = a / 1.5, initial log-std -1, zero-initialised head:
                 the frozen SAC built with w_dim 5); the critic takes these 5 dims; the buffer stores them (0 on the
                 training decisions where the progressive gate left the residual off, as RES).
  VLA noise      w = exact zeros [N, 50, 32] at every decision, training and evaluation.
  target entropy -2.5 (-0.5 per actor dimension, RES's rule).
How: dsrl_x's _act runs unchanged on a view of the SAC whose actor returns (zeros [N, 32], the 5-dim output), i.e. RES's
37-column layout with w = 0; so the noise sent, the gate (same gate_rng draws), apply_res (alpha 0.20, joints 0-4 of
the 16 executed targets, gripper untouched), the stats and the evaluation record (eval/actions_<steps>.npz: a has 37
columns, the first 32 = the w sent = 0) are dsrl_x's own. The runner keeps the last 5 columns as its action. Every
other SAC attribute of the view is the real SAC's, so the updates that run inside _act use the real 5-dim actor.
Hard check: the client wrapper asserts every DENOISE noise is all zeros of shape [N, 50, 32]; logs/m5_train.jsonl
records gain w_abs_max = the max over the record's chunks of max |w sent|.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m6"))
import dsrl_m6  # noqa: E402

X = dsrl_m6.X
D = X.D
VARIANT, R_DIM = "RES_a020", 5
V = {**X.VARIANTS[VARIANT], "target_entropy": -0.5 * R_DIM}  # extra 5, w_scale 1.5, alpha 0.2, target entropy -2.5
OVERRIDES = {"w_dim": R_DIM, "w_scale": V["w_scale"], "target_entropy": V["target_entropy"]}


class ZeroNoise:
    """The VLA client as the runner sees it: every DENOISE noise must be exact zeros [N, 50, 32]."""

    def __init__(self, client):
        self.client, self.w_max = client, None

    def send(self, images, state, noise=None, **kw):
        if noise is not None:
            self.w_max = float(np.abs(noise).max())
            assert self.w_max == 0 and noise.shape[1:] == (D.CHUNK, X.W_DIM), f"RONLY: w sent {noise.shape}, max |w| {self.w_max}"
        return self.client.send(images, state, noise, **kw)

    def __getattr__(self, k):
        return getattr(self.client, k)


class Padded:
    """The 5-dim actor as RES's 37-dim one: (zeros [N, 32], a [N, 5]); log pi is the 5-dim actor's."""

    def __init__(self, actor):
        self.actor, self.scale = actor, actor.scale

    def __call__(self, feat, low, **kw):
        a, logp = self.actor(feat, low, **kw)
        return torch.cat([a.new_zeros(len(a), X.W_DIM), a], 1), logp


class SacView:
    def __init__(self, sac):
        self.sac, self.actor = sac, Padded(sac.actor)

    def __getattr__(self, k):
        return getattr(self.sac, k)


class DSRLRonly(dsrl_m6.DSRLM6):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", variant=VARIANT):
        assert variant == VARIANT, variant  # eval_final_m6 passes the variant it parsed
        D.DSRL.__init__(self, env, ZeroNoise(client), arm_name, seed, run_dir, device=device, dsrl_overrides=OVERRIDES)
        cap = self.buf.cap  # as DSRLX: the base buffer was built for 32 dims
        self.buf = D.DSRLBuffer(cap, self.N, D.FEAT_DIM, D.LOW_DIM, w_dim=R_DIM, device=device)
        self.setup_variant(VARIANT, seed)
        self.v = V

    def _act(self, img, q, low, deterministic, during=None):
        sac, self.sac = self.sac, SacView(self.sac)
        try:
            feat, a, ex = super()._act(img, q, low, deterministic, during)
        finally:
            self.sac = sac
        assert a.shape[1] == X.W_DIM + R_DIM and not a[:, :X.W_DIM].any()
        return feat, a[:, X.W_DIM:], ex

    def _train_log(self, stat):
        """dsrl_x's record (means over LOG_EVERY chunks) plus w_abs_max, the max (not the mean) of max |w sent|."""
        self._tr.append({**stat, "w_abs_max": self.client.w_max})
        self._n_chunks += 1
        if self._n_chunks % X.LOG_EVERY == 0:
            rec = {"env_steps": self.c["env_steps"], "chunks": len(self._tr),
                   **{k: float(np.mean([s[k] for s in self._tr])) for k in stat},
                   "w_abs_max": max(s["w_abs_max"] for s in self._tr)}
            with open(os.path.join(self.run_dir, "logs", "m5_train.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            self._tr = []
