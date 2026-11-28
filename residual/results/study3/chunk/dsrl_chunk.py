"""Study 3 CHUNK: two new conditions = RONLY-R0 (results/study3/ronly/dsrl_ronly.DSRLRonly, imported and subclassed;
nothing existing changes) with ONE change, the residual's output.
Decision (session c18c8ac2 transcript line 18251, the user, verbatim): 「排在後面」, replying to the executor's proposal at
line 18243 to run two chunked-residual versions, 1 seed each, 600k steps, after the current GPU chain. The user's request
before that (line ~18239): 「可以做一個每16步看一次 一次吐接下來16步的修正量」.

RONLY: actor 5 numbers a in (-1.5, 1.5) (1.5 tanh), r = a / 1.5, the same r on all 16 executed steps.
  CHUNK80   (「完全自由版」) actor 80 = 16 x 5 numbers, step-major: a[:, 5 t + j] = step t, joint j. r = a / 1.5 as
            [N, 16, 5]; target entropy -40.
  CHUNKLIN  (「平滑版」) actor 10 numbers = (start[5], end[5]); r[t] = (1 - t / 15) r_start + (t / 15) r_end, t = 0..15
            (= r_start + (r_end - r_start) t / 15, written so that step 0 is r_start and step 15 is r_end bit for bit);
            target entropy -5.
Both: executed target at step t, joint j (0-4) = raw[t, j] + 0.20 r[t, j] (float64 sum, cast to float32, as dsrl_x.apply_res);
gripper (joint 5) and targets after step 16 untouched; every correction within +-0.20 rad. The critic takes the actor's
numbers (80 / 10); the replay stores them, zeros on the training decisions where the progressive gate eps =
min(1, env_steps / 100,000) left the residual off (one gate_rng draw per env per 16-step chunk, RONLY's stream
[seed, 5]). VLA noise w = exact zeros [N, 50, 32] (RONLY's ZeroNoise check). Zero-initialised head, initial log-std -1,
scale 1.5: step 0's deterministic action is exactly the VLA's (exec == raw bit for bit).
_act is written out here (the RONLY one goes through dsrl_x's 5-dim apply_res); it is dsrl_x's RES branch with
apply_chunk in place of apply_res and the same call / RNG order (PREFIX, during, actor sample, DENOISE, gate draw).
Evaluation record eval/actions_<steps>.npz keeps RONLY's layout: a = [w sent (32 zeros) | actor output (80 / 10)].
logs/m5_train.jsonl rows: RONLY's keys (w_abs, w_gt15, eps, res_on, res_rad = mean per-step L2 norm of 0.20 r, w_abs_max)
plus corr_abs_j0..corr_abs_j4 (mean |0.20 r| per joint) and step_change (mean |r[t+1] - r[t]|), means over the decisions
with the residual on (0 when none).
Locked reading (per run, dev set, raw counts): far lift (C + D lift) summed over the 500k / 550k / 600k points >= 36/180
-> 「這個版本練得起來」, else 「這個版本練不起來」; also reported: near A lift at the last three points vs step 0, strict
success at 600k, the first point with far >= 30/60.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ronly"))
sys.path.insert(0, HERE)
import dsrl_ronly as RO  # noqa: E402
from chunk_map import ALPHA, CHUNK80, CHUNKLIN, DIMS, SCALE, apply_chunk, corr  # noqa: E402,F401

X, D = RO.X, RO.D
assert D.CH == 16 and (ALPHA, SCALE) == (RO.V["alpha"], RO.V["w_scale"])


class DSRLChunk(RO.DSRLRonly):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", variant=CHUNK80):
        dim = DIMS[variant]
        over = {"w_dim": dim, "w_scale": SCALE, "target_entropy": -0.5 * dim}
        D.DSRL.__init__(self, env, RO.ZeroNoise(client), arm_name, seed, run_dir, device=device, dsrl_overrides=over)
        cap = self.buf.cap  # as DSRLRonly: the base buffer was built for 32 dims
        self.buf = D.DSRLBuffer(cap, self.N, D.FEAT_DIM, D.LOW_DIM, w_dim=dim, device=device)
        self.setup_variant(RO.VARIANT, seed)  # gate_rng [seed, 5], record lists: RONLY's
        self.variant, self.v = variant, {**RO.V, "extra": dim, "target_entropy": -0.5 * dim}

    def _act(self, img, q, low, deterministic, during=None):
        S = D.S
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
        with torch.no_grad():
            a, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=deterministic)
        self.client.send(None, None, np.zeros((len(a), D.CHUNK, X.W_DIM), np.float32), phase=S.DENOISE, n=len(a))
        raw, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        an = a.cpu().numpy()
        r = corr(an, self.variant)
        eps = 1.0 if deterministic else X.eps_of(self.c["env_steps"])
        on = np.ones(len(r), bool) if deterministic else self.gate_rng.random(len(r)) < eps
        ex = apply_chunk(raw, r, ALPHA, on)
        if not on.all():  # the buffer stores the executed action: no residual on these rows
            a = a.clone()
            a[torch.from_numpy(~on).to(a.device)] = 0.0
        ro = r[on]
        k = on.any()
        stat = {"w_abs": 0.0, "w_gt15": 0.0, "eps": eps, "res_on": float(on.mean()),
                "res_rad": float(np.linalg.norm(ALPHA * ro, axis=2).mean()) if k else 0.0,
                **{f"corr_abs_j{j}": float(np.abs(ALPHA * ro[..., j]).mean()) if k else 0.0 for j in range(5)},
                "step_change": float(np.abs(np.diff(ro, axis=1)).mean()) if k else 0.0}
        if deterministic and self._ev is not None:
            self._ev.append({"t": int(self.env.episode_length_buf[0]),
                             "a": np.concatenate([np.zeros((len(an), X.W_DIM), np.float32), an.astype(np.float32)], 1),
                             "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                             "exec": np.array(ex[:, :D.CH], np.float32, copy=True)})
        elif not deterministic:
            self._train_log(stat)
        return feat, a, torch.from_numpy(ex).to(self.dev)
