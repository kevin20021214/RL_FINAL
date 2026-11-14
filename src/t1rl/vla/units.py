"""sim（rad）與 lerobot 資料集單位（前五關節 degree、夾爪 0–100）的換算。只依賴 numpy，兩個環境都能 import。

sim_to_lerobot 與 src/t1rl/data/convert_skillgen_to_lerobot.py 的 to_lerobot_joint_units（lerobot 模式）相同：
夾爪的 sim 範圍 −10°..100° 線性對到 0..100 並截斷。全程都是絕對 joint target，沒有任何累加。
"""
import numpy as np

GRIPPER_DEG_MIN, GRIPPER_DEG_SPAN = -10.0, 110.0


def sim_to_lerobot(q_rad):
    q = np.rad2deg(np.asarray(q_rad, dtype=np.float32)).astype(np.float32)
    q[..., 5] = np.clip((q[..., 5] - GRIPPER_DEG_MIN) * (100.0 / GRIPPER_DEG_SPAN), 0.0, 100.0)
    return q


def lerobot_to_sim(a):
    a = np.array(a, dtype=np.float32, copy=True)
    a[..., 5] = a[..., 5] * (GRIPPER_DEG_SPAN / 100.0) + GRIPPER_DEG_MIN
    return np.deg2rad(a).astype(np.float32)
