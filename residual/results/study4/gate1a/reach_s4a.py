"""Study 4 gate 1 stage 1A: the reachability pre-check (CPU, numpy; reports/S4_gate1a_design_20261202.md 流程 2).
results/study3/m1_screen/ik3.py and results/study3/screen4/reach2.py are imported, not changed.
Per condition the grasp goal = (cup_x, wall_y + cup_clearance, K["cup_root_z"]) + K["cup_centre_rel"] + K["o_pre"]
(K = reach2.load()); two residuals |FK(q) - goal| (m):
  same_pose  reach2.goal_pose: joints 0-2 solved with the wrist (joints 3, 4) fixed at wrist_pre, 9 shoulder_pan seeds,
             URDF limits (tcp.lo / tcp.hi joints 0-2, not widened), q0 = 0.
  workspace  damped least squares over joints 0-4 (reach2.ik012's loop with 5 joints, ik3 LAM / ITERS / H / TOL), clipped
             to the URDF limits (not widened), from every reach2.PAN_SEEDS x wrist_flex (0.0, 0.5, 1.0, 1.5) seed (other
             joints 0, wrist_roll = wrist_pre[1]); the smallest residual wins.
Reachable iff residual < 0.005 m. Also the fixed tray goal (0.85, -0.345, cup_root_z) + cup_centre_rel + o_pre + (0, 0, 0.03).
Writes results/study4/gate1a/conds/C{k}_reach.json (never overwritten): per condition {id, zone, same_pose_m, workspace_m,
same_pose_ok, workspace_ok}, a per-zone summary, the tray numbers and the candidates file's sha256.
usage (repo root): CUDA_VISIBLE_DEVICES= <lerobot_so101 python> results/study4/gate1a/reach_s4a.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))
sys.path.insert(0, str(ROOT / "results/study3/screen4"))
import ik3  # noqa: E402
import reach2  # noqa: E402

TOL_M = 0.005
FLEX_SEEDS = (0.0, 0.5, 1.0, 1.5)
TRAY = (0.85, -0.345)
TRAY_LIFT = (0.0, 0.0, 0.03)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def goals(conds, K):
    root = np.array([[c["cup_x"], c["wall_y"] + c["cup_clearance"], K["cup_root_z"]] for c in conds])
    return root + np.array(K["cup_centre_rel"]) + np.array(K["o_pre"])


def same_pose(tcp, goal, K):
    n = len(goal)
    lo, hi = np.tile(tcp.lo[:3], (n, 1)), np.tile(tcp.hi[:3], (n, 1))  # [n, 3]: goal_pose repeats them per seed
    q = reach2.goal_pose(tcp, np.zeros((n, 6)), goal, K, lo, hi)
    return np.linalg.norm(tcp(q) - goal, axis=1)


def workspace(tcp, goal, K):
    seeds = np.array([[p, 0.0, 0.0, f, K["wrist_pre"][1], 0.0] for p in reach2.PAN_SEEDS for f in FLEX_SEEDS])
    n, m = len(goal), len(seeds)
    q, g = np.tile(seeds, (n, 1)), np.repeat(goal, m, 0)
    eye, lam = np.eye(6), ik3.LAM ** 2 * np.eye(3)
    for _ in range(ik3.ITERS):
        p = tcp(q)
        e = g - p
        if np.abs(e).max() < ik3.TOL:
            break
        J = np.stack([(tcp(q + ik3.H * eye[k]) - p) / ik3.H for k in range(5)], -1)  # [n m, 3, 5]
        Jt = J.transpose(0, 2, 1)
        q[:, :5] = np.clip(q[:, :5] + (Jt @ np.linalg.solve(J @ Jt + lam, e[..., None]))[..., 0], tcp.lo, tcp.hi)
    return np.linalg.norm(tcp(q) - g, axis=1).reshape(n, m).min(1)


def reach(cand_path, tcp=None, K=None):
    tcp, K = tcp or ik3.TCP(), K or reach2.load()
    conds = json.loads(Path(cand_path).read_text())["conditions"]
    g = goals(conds, K)
    sp, ws = same_pose(tcp, g, K), workspace(tcp, g, K)
    rows = [{"id": c["id"], "zone": c["zone"], "same_pose_m": float(a), "workspace_m": float(b),
             "same_pose_ok": bool(a < TOL_M), "workspace_ok": bool(b < TOL_M)} for c, a, b in zip(conds, sp, ws)]
    summ = {z: {"n": sum(r["zone"] == z for r in rows),
                "same_pose_ok": sum(r["zone"] == z and r["same_pose_ok"] for r in rows),
                "workspace_ok": sum(r["zone"] == z and r["workspace_ok"] for r in rows)} for z in ("inner", "outer")}
    tg = np.array([[*TRAY, K["cup_root_z"]]]) + np.array(K["cup_centre_rel"]) + np.array(K["o_pre"]) + np.array(TRAY_LIFT)
    tray = {"goal": tg[0].tolist(), "same_pose_m": float(same_pose(tcp, tg, K)[0]),
            "workspace_m": float(workspace(tcp, tg, K)[0])}
    return {"candidates": str(cand_path), "candidates_sha256": sha(cand_path), "tol_m": TOL_M,
            "goal": "(cup_x, wall_y + cup_clearance, cup_root_z) + cup_centre_rel + o_pre", "flex_seeds": FLEX_SEEDS,
            "code_sha256": {f: sha(ROOT / f) for f in ("results/study4/gate1a/reach_s4a.py", "results/study3/m1_screen/ik3.py",
                                                       "results/study3/screen4/reach2.py",
                                                       "results/study3/screen4/reach2_constants.json")},
            "summary": summ, "tray": tray, "conditions": rows}


if __name__ == "__main__":
    tcp, K = ik3.TCP(), reach2.load()
    for c in ("C1", "C2", "C3", "C4"):
        r = reach(HERE / "conds" / f"{c}_candidates.json", tcp, K)
        with open(HERE / "conds" / f"{c}_reach.json", "x") as f:  # never overwritten
            json.dump(r, f, indent=1)
        print(c, json.dumps(r["summary"]), "tray", round(r["tray"]["same_pose_m"], 4), round(r["tray"]["workspace_m"], 4))
