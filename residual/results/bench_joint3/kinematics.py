"""Forward kinematics of the SO-101 arm in the scene of the benchmark (numpy), and the import paths for this folder. No Isaac import."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("bench_joint2", "bench_bin1", "study3/m1_screen"))]
from ik3 import TCP  # noqa: E402

# URDF base frame -> env-local frame of this scene, fitted on 5,000 logged states (max error 0.005 mm); collect_pose.py and probe_teacher.py check it again
R_ENV = np.array([[0.10791312, 0.99416033, 5.38e-06], [-0.99416033, 0.10791312, 7.3e-07], [1.4e-07, -5.43e-06, 1.0]])
T_ENV = np.array([0.07105804, 0.19852238, 0.0014617])
ORIGINS = TCP().O  # fixed transforms: base to joint 0, joint j to j + 1 (the last one: the TCP)


def gripper_body(q):
    """q [n, >= 5] rad -> origin of the gripper body [n, 3] in the env-local frame."""
    q = np.asarray(q, float)
    M = np.broadcast_to(ORIGINS[0], (len(q), 4, 4))
    for j in range(5):
        c, s, Z = np.cos(q[:, j]), np.sin(q[:, j]), np.zeros((len(q), 4, 4))
        Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2], Z[:, 3, 3] = c, -s, s, c, 1, 1
        body = M @ Z
        M = body @ ORIGINS[j + 1]
    return body[:, :3, 3] @ R_ENV.T + T_ENV
