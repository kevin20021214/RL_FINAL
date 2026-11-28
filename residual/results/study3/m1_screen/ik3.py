"""SO-101 TCP forward kinematics (batched numpy) and the output-end TCP shift used by the study-3 M1 screen.

Copied from the pilot experiment 2 (interface probe 2), branch probe/interface-probe2, commit ca3a57a4,
experiments/interface_probe2/ik.py (sha256 95941387...). TCP, _origin and shift_x are unchanged; the only addition is
shift(q, d), the same damped-least-squares loop with a 3-D TCP displacement d instead of (dx, 0, 0), for the M1 items
that push along -z, +z and (+x -z)/sqrt(2). test_m1.py checks shift(q, (dx, 0, 0)) == shift_x(q, dx) bit for bit and
that TCP() equals the pilot's FK.

TCP = URDF frame gripper_frame_link, in the env-local frame of critic_priv (x = cup_x direction, larger = farther from the
base), URDF->env-local transform R_ENV, T_ENV fitted in the first probe (sim gripper body reproduced to 0.0016 mm).
Joints 0-4 only; the gripper column is copied bit-for-bit; rows with a zero displacement are returned bit-identical; the
URDF limits are widened to the raw target where the policy itself commands beyond a limit (such targets are never pulled
in). numpy + stdlib only, so it runs inside the Isaac process.
"""
import xml.etree.ElementTree as ET

import numpy as np

URDF = "so101_isaaclab/so101_urdf/so101_new_calib.urdf"  # RL_FINAL copy: set to the absolute path of the SO-101 URDF on your machine
R_ENV = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_ENV = np.array([0.72079177, 0.04576091, 0.77248136])
CHAIN = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper_frame_joint")
LAM, ITERS, H, TOL = 0.01, 60, 1e-6, 1e-7  # damping (m), max iterations, FD step (rad), stop when |error| < TOL (m)


def _origin(j):
    o = j.find("origin")
    x, y, z = map(float, o.get("xyz").split())
    r, p, w = map(float, o.get("rpy").split())
    c, s = np.cos([r, p, w]), np.sin([r, p, w])
    Rx = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
    Ry = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
    Rz = np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rz @ Ry @ Rx, (x, y, z)  # URDF rpy = fixed-axis roll, pitch, yaw
    return T


class TCP:
    def __init__(self):
        J = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
        for a, b in zip(CHAIN, CHAIN[1:]):  # a serial chain from base_link to gripper_frame_link
            assert J[a].find("child").get("link") == J[b].find("parent").get("link"), (a, b)
        assert all(J[n].get("type") == "revolute" and J[n].find("axis").get("xyz") == "0 0 1" for n in CHAIN[:5])
        self.O = [_origin(J[n]) for n in CHAIN]
        self.lo = np.array([float(J[n].find("limit").get("lower")) for n in CHAIN[:5]])
        self.hi = np.array([float(J[n].find("limit").get("upper")) for n in CHAIN[:5]])

    def __call__(self, q):
        """q rad [..., >= 5] (sim joint order) -> TCP env-local position [..., 3]."""
        q = np.asarray(q, float)
        shp, q = q.shape[:-1], q.reshape(-1, q.shape[-1])
        M = np.broadcast_to(self.O[0], (len(q), 4, 4))
        for j in range(5):
            c, s = np.cos(q[:, j]), np.sin(q[:, j])
            Rz = np.zeros((len(q), 4, 4))
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2], Rz[:, 3, 3] = c, -s, s, c, 1, 1
            M = M @ Rz @ self.O[j + 1]
        return (M[:, :3, 3] @ R_ENV.T + T_ENV).reshape(shp + (3,))

    def shift_x(self, q, dx):
        """q float32 [n, 6], dx m [n] -> float32 [n, 6] (the pilot's function, unchanged)."""
        q = np.asarray(q, np.float32)
        dx = np.asarray(dx, float)
        out = q.copy()
        rows = dx != 0
        if not rows.any():
            return out
        x = q[rows, :5].astype(float)
        # limits widened to the raw target: the policy's own out-of-range targets (first chunk) are never pulled in
        lo, hi = np.minimum(self.lo, x), np.maximum(self.hi, x)
        goal = self(x) + np.stack([dx[rows], 0 * dx[rows], 0 * dx[rows]], -1)
        eye5, eye3 = np.eye(5), LAM ** 2 * np.eye(3)
        for _ in range(ITERS):
            p = self(x)
            e = goal - p
            if np.abs(e).max() < TOL:
                break
            Jm = np.stack([(self(x + H * eye5[k]) - p) / H for k in range(5)], -1)  # [n, 3, 5]
            Jt = Jm.transpose(0, 2, 1)
            x = np.clip(x + (Jt @ np.linalg.solve(Jm @ Jt + eye3, e[..., None]))[..., 0], lo, hi)
        out[rows, :5] = x.astype(np.float32)
        return out

    def shift(self, q, d):
        """q float32 [n, 6], d m [n, 3] (env-local TCP displacement) -> float32 [n, 6]; shift_x with goal + d."""
        q = np.asarray(q, np.float32)
        d = np.asarray(d, float).reshape(len(q), 3)
        out = q.copy()
        rows = (d != 0).any(1)
        if not rows.any():
            return out
        x = q[rows, :5].astype(float)
        lo, hi = np.minimum(self.lo, x), np.maximum(self.hi, x)
        goal = self(x) + d[rows]
        eye5, eye3 = np.eye(5), LAM ** 2 * np.eye(3)
        for _ in range(ITERS):
            p = self(x)
            e = goal - p
            if np.abs(e).max() < TOL:
                break
            Jm = np.stack([(self(x + H * eye5[k]) - p) / H for k in range(5)], -1)
            Jt = Jm.transpose(0, 2, 1)
            x = np.clip(x + (Jt @ np.linalg.solve(Jm @ Jt + eye3, e[..., None]))[..., 0], lo, hi)
        out[rows, :5] = x.astype(np.float32)
        return out
