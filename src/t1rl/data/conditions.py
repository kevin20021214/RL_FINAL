"""評估初始條件集（E：seed 1000、T：seed 2000；Φ rollout 3000 起、探針 4000 起）。只依賴 numpy。

每個條件對應 env 的 reset 隨機化（events.reset_divided_workspace 與 reset_joints_by_offset）的一次抽樣。
NARROW 是示範的分布（t1_env_cfg.py 的常數）；寬分布 ranges(f) 以窄分布每個維度的中心為中心、寬度乘 f
（只放寬杯子 x、杯牆距離、牆 y、牆高；手臂初始關節偏移不變），f ≥ 1 時必為窄分布的超集。
窄的 E.json、T.json（M2 v1 產生）不重產，hash 不變。
"""
import hashlib
import json

import numpy as np

from t1rl.envs.isaaclab_compat import to_isaaclab

NARROW = {
    "wall_y": (-0.195, -0.185),
    "wall_height": (0.08, 0.10),
    "cup_x": (0.85, 0.89),
    "cup_clearance": (0.08, 0.10),
    "joint_offset": (-0.1, 0.1),
}
RANGES = NARROW  # 舊名稱，相容 M2 v1
WIDENED = ("wall_y", "wall_height", "cup_x", "cup_clearance")
TABLE_Z, WALL_CENTER_X, WALL_SIZE_Z = 0.74, 0.85, 0.20


def ranges(f: float) -> dict:
    out = dict(NARROW)
    if f != 1:
        for k in WIDENED:
            lo, hi = NARROW[k]
            c, h = (lo + hi) / 2, (hi - lo) / 2 * f
            out[k] = (round(c - h, 6), round(c + h, 6))
    return out


def norm_distance(c: dict) -> float:
    """離窄分布中心的正規化距離（L∞）：各維度 |x − 中心| / 窄分布半寬 的最大值；≤ 1 表示在窄分布內。"""
    return max(abs(c[k] - sum(NARROW[k]) / 2) / ((NARROW[k][1] - NARROW[k][0]) / 2) for k in WIDENED)


TRAY_POS = (0.85, -0.345, 0.743)
ROBOT_BASE = (0.70, 0.03, 0.74)
GRIPPER_LIMITS = (-0.17453, 1.74533)
IDENT = [1.0, 0.0, 0.0, 0.0]


def sample(seed: int, n: int, f: float = 1) -> list:
    rng, R = np.random.default_rng(seed), ranges(f)
    out = []
    for i in range(n):
        c = {k: float(rng.uniform(*R[k])) for k in ("wall_y", "wall_height", "cup_x", "cup_clearance")}
        c["joint_offset"] = [float(v) for v in rng.uniform(*R["joint_offset"], size=6)]
        out.append({"id": i, **c})
    return out


def state_arrays(c: dict) -> dict:
    """reset_to 用的 env-local 狀態（numpy）。預設關節位置全為 0；夾爪截到關節極限（同 reset_joints_by_offset）。"""
    q = np.array(c["joint_offset"], np.float32)
    q[5] = np.clip(q[5], *GRIPPER_LIMITS)
    z6 = np.zeros(6, np.float32)
    pose = lambda p: np.array([*p, *to_isaaclab(IDENT)], np.float32)  # noqa: E731  (Isaac Lab 3.x: XYZW)
    return {
        "articulation": {"robot": {"joint_position": q, "joint_velocity": z6, "root_pose": pose(ROBOT_BASE),
                                   "root_velocity": z6}},
        "rigid_object": {
            "cup": {"root_pose": pose((c["cup_x"], c["wall_y"] + c["cup_clearance"], TABLE_Z)), "root_velocity": z6},
            "wall": {"root_pose": pose((WALL_CENTER_X, c["wall_y"], TABLE_Z + c["wall_height"] - 0.5 * WALL_SIZE_Z)),
                     "root_velocity": z6},
            "tray": {"root_pose": pose(TRAY_POS), "root_velocity": z6},
        },
    }


def save(path: str, seed: int, conds: list, f: float = 1) -> str:
    body = json.dumps({"seed": seed, "n": len(conds), "f": f, "ranges": ranges(f), "conditions": conds}, indent=1)
    with open(path, "w") as fh:
        fh.write(body)
    return hashlib.sha256(body.encode()).hexdigest()


def check_ranges_match_cfg(cfg_module) -> None:
    m = cfg_module
    RANGES = NARROW
    assert RANGES["wall_y"] == m.WALL_Y_RANGE and RANGES["wall_height"] == m.WALL_HEIGHT_RANGE
    assert RANGES["cup_x"] == m.CUP_X_RANGE and RANGES["cup_clearance"] == m.CUP_WALL_CLEARANCE_RANGE
    assert TABLE_Z == m.TABLE_TOP_Z and WALL_SIZE_Z == m.WALL_SIZE[2] and WALL_CENTER_X == m.WALL_CENTER_X
    assert TRAY_POS == (m.TRAY_CENTER[0], m.TRAY_CENTER[1], m.TABLE_TOP_Z + m.TRAY_SIZE[2] / 2)
    assert ROBOT_BASE == m.ROBOT_BASE_POS
    assert m.EventCfg().reset_robot_joints.params["position_range"] == RANGES["joint_offset"]
