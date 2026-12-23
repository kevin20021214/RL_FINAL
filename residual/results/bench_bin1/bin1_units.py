"""Sim joint radians <-> the dataset's LeRobot `.pos` units ([-100, 100] arm, [0, 100] gripper). numpy only: used in the
simulator process and in the VLA process. Same formulas as the benchmark's utils/groot.py SO101JointMapper, with its
calibration file imported by path (tests/test_bin1_cpu.py compares the two). Absolute joint positions, nothing accumulates.
"""
import importlib.util

import numpy as np

from bin1_common import BENCH_PKG

_spec = importlib.util.spec_from_file_location("lerobot_calibration", BENCH_PKG / "so101_bench/utils/lerobot_calibration.py")
_c = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["lerobot_calibration"] = _c  # dataclasses needs the module registered
_spec.loader.exec_module(_c)

JOINTS = _c.LEROBOT_JOINT_ORDER
SIM_JOINTS = [_c.LEROBOT_TO_USD_JOINT_NAMES[j] for j in JOINTS]
_cal = [_c.REAL_SO101_CALIBRATION[j] for j in JOINTS]
_lo = np.array([c.range_min for c in _cal], np.float64)
_hi = np.array([c.range_max for c in _cal], np.float64)
_ulo, _uhi = np.array([_c.USD_SIM_JOINT_LIMITS_DEG[j] for j in JOINTS], np.float64).T
_blo, _bhi = np.array([_c.lerobot_position_bounds(j) for j in JOINTS], np.float64).T
_m = _c.SIM_LIMIT_MARGIN_DEG
_grip = np.array([j == "gripper" for j in JOINTS])
INITIAL_LEROBOT = np.array([_c.LEROBOT_INITIAL_JOINT_POS[j] for j in JOINTS], np.float32)


def sim_to_lerobot(q_rad):
    deg = np.clip(np.rad2deg(np.asarray(q_rad, np.float64)), _ulo, _uhi)
    ticks = deg / _c.STS3215_DEGREES_PER_TICK + _c.STS3215_CENTER_POSITION
    arm = (ticks - _lo) / (_hi - _lo) * 200.0 - 100.0
    grip = (deg - _ulo) / (_uhi - _ulo) * 100.0
    return np.clip(np.where(_grip, grip, arm), _blo, _bhi).astype(np.float32)


def lerobot_to_sim(a):
    a = np.clip(np.asarray(a, np.float64), _blo, _bhi)
    arm = ((a + 100.0) / 200.0 * (_hi - _lo) + _lo - _c.STS3215_CENTER_POSITION) * _c.STS3215_DEGREES_PER_TICK
    grip = a / 100.0 * (_uhi - _ulo) + _ulo
    return np.deg2rad(np.clip(np.where(_grip, grip, arm), _ulo + _m, _uhi - _m)).astype(np.float32)
