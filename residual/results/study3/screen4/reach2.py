"""Study 3 screen 4, REACH2 (reviews/S3_screen4_request_20261123.md section 3 "做法"): the scripted reach, pure numpy.
Steps 0 .. T-1 replace the model's targets; from step T the model's targets run untouched (the caller's job).
  a(s) = min(1, (s + 1) / (T - 7)), s = 0 .. T-1  ->  a = 1 first at s = T - 8, then held (same convention as the third
         screen's REACH: step 0 already moves 1 / (T - 7) of the way; "step -1" is the start reading q0)
  line(s)  = p0 + a(s) (goal - p0), p0 = ik3 FK(q0), goal = cup centre + o_pre
  wrist(s) = q0[3:5] + a(s) (wrist_pre - q0[3:5])                         (joints 3 wrist_flex, 4 wrist_roll)
  goal pose qg: joints 0-2 solved at the goal with the wrist at wrist_pre, from 9 shoulder_pan seeds (goal_pose)
  joints 0-2 at step s: damped least squares on FK with joints 3, 4 set to wrist(s), seeded at q0 + a(s) (qg - q0)
         (independent per step), ik3's LAM / ITERS / H / TOL, clipped to the URDF limits widened to q0 (as ik3.shift);
         where line(s) is not reachable with wrist(s) the result is the DLS's best effort (dev_max reports it);
         steps T-8 .. T-1 copy step T-8 exactly (no further iterations), so the hold is constant bit for bit
  gripper  = grip_pre (reach2_constants.json, the executed target 8 steps before the first close in lifted REF0 A)
Targets are float32 (what the sim executes); `tcp` = FK of those float32 targets (float64), so the caller can compare it
with the line and record |FK - goal| at hand-over.
Cup centre: true = critic_priv cup root + cup_centre_rel; probe = (x_hat, y_hat, cup_root_z) + cup_centre_rel, with
cup_root_z = the third screen's "table height" for REACH_probe (constants.json, median cup root z of 120 REF0 episodes).
ik3.py is imported, not changed.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m1_screen"))
import ik3  # noqa: E402

CONST = HERE / "reach2_constants.json"
PRE = 8
PAN_SEEDS = np.linspace(-1.9, 1.9, 9)  # inside the shoulder_pan limits +-1.91986


def load(path=CONST):
    return json.loads(Path(path).read_text())


def centre_true(cup_root, K):
    """cup root [N, 3] (critic_priv cup_pos at step 0) -> cup centre [N, 3]."""
    return np.asarray(cup_root, float) + np.array(K["cup_centre_rel"])


def centre_probe(x_hat, y_hat, K):
    """probe v1 x and probe_y v1 y estimates of the cup root [N] -> cup centre [N, 3] (z from the table height)."""
    x = np.asarray(x_hat, float)
    root = np.stack([x, np.asarray(y_hat, float), np.full_like(x, K["cup_root_z"])], -1)
    return root + np.array(K["cup_centre_rel"])


def ik012(tcp, q, goal, lo, hi):
    """q float [n, >= 5] (joints 3, 4 prescribed), goal [n, 3] -> q with joints 0-2 solved (copy)."""
    q = q.copy()
    eye = np.eye(q.shape[1])
    lam = ik3.LAM ** 2 * np.eye(3)
    for _ in range(ik3.ITERS):
        p = tcp(q)
        e = goal - p
        if np.abs(e).max() < ik3.TOL:
            break
        J = np.stack([(tcp(q + ik3.H * eye[k]) - p) / ik3.H for k in range(3)], -1)  # [n, 3, 3]
        Jt = J.transpose(0, 2, 1)
        q[:, :3] = np.clip(q[:, :3] + (Jt @ np.linalg.solve(J @ Jt + lam, e[..., None]))[..., 0], lo, hi)
    return q


def goal_pose(tcp, q0, goal, K, lo, hi):
    """Joints 0-2 at the goal with the wrist at wrist_pre: DLS from PAN_SEEDS (shoulder_pan; lift, elbow from q0), the
    smallest residual wins (first on ties). From q0 alone the DLS folds into the lift / elbow limits (start TCP is ~35 cm
    to the side, pan has to turn ~1 rad)."""
    n, m = len(q0), len(PAN_SEEDS)
    q = np.repeat(q0, m, 0)
    q[:, 0], q[:, 3:5] = np.tile(PAN_SEEDS, n), K["wrist_pre"]
    q = ik012(tcp, q, np.repeat(goal, m, 0), np.repeat(lo, m, 0), np.repeat(hi, m, 0))
    r = np.linalg.norm(tcp(q) - np.repeat(goal, m, 0), axis=1).reshape(n, m)
    return q.reshape(n, m, -1)[np.arange(n), r.argmin(1)]


def plan(tcp, q0, centre, T, K):
    """q0 [N, 6] start joint reading, centre [N, 3] cup centre, T hand-over step -> {"targets" float32 [N, T, 6],
    "tcp" [N, T, 3] FK of the targets, "line" [N, T, 3], "goal" [N, 3], "a" [T], per row: "dev_max" (max |tcp - line|),
    "hold_res" (|tcp[T-8] - goal|), "jump_max" (max per-step change of joints 0-2, from q0)}."""
    assert T > PRE
    q0 = np.asarray(q0, np.float32).astype(float)
    goal = np.asarray(centre, float) + np.array(K["o_pre"])
    p0 = tcp(q0)
    a = np.minimum(1.0, np.arange(1, T + 1) / (T - PRE + 1))
    line = p0[:, None] + a[None, :, None] * (goal - p0)[:, None]
    wrist = q0[:, None, 3:5] + a[None, :, None] * (np.array(K["wrist_pre"]) - q0[:, None, 3:5])
    lo, hi = np.minimum(tcp.lo[:3], q0[:, :3]), np.maximum(tcp.hi[:3], q0[:, :3])
    qg = goal_pose(tcp, q0, goal, K, lo, hi)
    out = np.zeros((len(q0), T, 6), np.float32)
    for s in range(T - PRE + 1):
        q = q0 + a[s] * (qg - q0)  # seed: joint-space interpolation toward the goal pose (no warm-start drift)
        q[:, 3:5] = wrist[:, s]
        out[:, s, :3] = ik012(tcp, q, line[:, s], lo, hi)[:, :3]
    out[:, T - PRE + 1:, :3] = out[:, T - PRE:T - PRE + 1, :3]
    out[:, :, 3:5] = wrist.astype(np.float32)  # the prescription itself (equal to what the IK used, cast once)
    out[:, :, 5] = np.float32(K["grip_pre"])
    p = tcp(out.astype(float))
    path = np.concatenate([q0[:, None, :3], out[:, :, :3].astype(float)], 1)
    return {"targets": out, "tcp": p, "line": line, "goal": goal, "a": a,
            "dev_max": np.linalg.norm(p - line, axis=-1).max(1), "hold_res": np.linalg.norm(p[:, T - PRE] - goal, axis=1),
            "jump_max": np.abs(np.diff(path, axis=1)).max((1, 2))}
