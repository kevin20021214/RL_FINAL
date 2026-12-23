"""The teacher for the arm: a batched torch rule for an object with one narrow handle on its long axis (the toothbrush). No Isaac import.

At every 16-step decision before the grasp it returns one joint offset r, |r_j| <= BOUND on joints 0-4, that moves the end of SmolVLA's chunk towards the grasp
point. SmolVLA plans from the pose that it observes, so the offsets of successive decisions add up.
  grasp point  along position inside ALONG (around the middle of the mass); the handle lies SHIFT on the side of the moving jaw, so that the fixed jaw does not
               land on it
  height       the plan's own; at least min(distance to the side - 1.5 cm, 3.5 cm), and at least CROSS_Z until the gripper is at the grasp point; there, with an
               open gripper, at most DOWN_Z; at least LIFT_Z when the gripper is closed on nothing
  angle        the closing direction of the jaws goes to 90 deg from the long axis (mod 180 deg); the tilt of the gripper is kept
  active       while the plan's end is under 6 cm and the gripper does not close or hold something; else r = 0
r = argmin |M r - e|^2 in the box, M from the position and angle Jacobians at the plan's end.
"""
import numpy as np
import torch

import kinematics as K

BOUND, ALONG, SHIFT = 0.05, (0.0, 0.045), 0.003  # rad; m
Z_ON, CLEAR, CLEAR_AT = 0.06, 0.035, 0.015
DOWN_AT, DOWN_RAD, DOWN_Z, LIFT_Z, CROSS_Z = 0.007, np.radians(30), 0.009, 0.025, 0.032
AIR = -0.10  # rad; the target of the gripper joint is closed below it; if the measured joint is also below it, there is nothing between the jaws
W_KEEP, W_ROLL, W_TILT = 0.1 ** 0.5, 0.03, 0.05  # along position when already in range; m per rad


def on_nothing(q5, t5):
    """Measured gripper joint [n], its last target [n] -> closed on nothing [n]."""
    return (q5 < AIR) & (t5 < AIR)


def holding(q5, t5):
    """The target is closed, but something is between the jaws, or they still move [n]."""
    return (q5 >= AIR) & (t5 < AIR)


class Teacher:
    def __init__(self, device="cpu"):
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=device)  # noqa: E731
        O = torch.stack([t(o) for o in K.ORIGINS])
        self.R, self.T = t(K.R_ENV), t(K.T_ENV)
        # rotation about z by q, then O[j + 1] = cos q * C[j] + sin q * S[j] + K[j]
        self.O0, self.C, self.S, self.K = O[0], (t(np.diag([1, 1, 0, 0])) @ O[1:]), t([[0, -1, 0, 0], [1, 0, 0, 0], [0] * 4, [0] * 4]) @ O[1:], t(np.diag([0, 0, 1, 1])) @ O[1:]

    def fk(self, q):
        """q [n, >=5] -> TCP [n, 3], axes of the gripper [n, 3, 3] (columns: closing direction, side, approach), joint axes and origins; env-local frame."""
        q = q[:, :5, None, None].to(self.R)
        step = torch.cos(q) * self.C + torch.sin(q) * self.S + self.K  # [n, 5, 4, 4]
        M = [self.O0.expand(len(q), 4, 4)]
        for j in range(5):
            M.append(M[-1] @ step[:, j])
        J, M = torch.stack(M[:5], 1), M[5]
        return M[:, :3, 3] @ self.R.T + self.T, self.R @ M[:, :3, :3], self.R @ J[:, :, :3, 2].transpose(1, 2), J[:, :, :3, 3].transpose(1, 2), M[:, :3, 3]

    @staticmethod
    def rel(p, obj, yaw):
        """Position p in the frame of the object: along, across [m]."""
        d, c, s = p[:, :2] - obj[:, :2], torch.cos(yaw), torch.sin(yaw)
        return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]

    @staticmethod
    def jaws(A, yaw):
        """Cosine between the closing direction (it points from the moving to the fixed jaw) and the across direction of the object."""
        return (torch.cos(yaw) * A[:, 1, 0] - torch.sin(yaw) * A[:, 0, 0]) / torch.hypot(A[:, 0, 0], A[:, 1, 0])

    def error(self, p, A, obj, yaw):
        """Of a TCP p with axes A: along and across error [m], angle error [rad]."""
        a, c = self.rel(p, obj, yaw)
        h = torch.atan2(A[:, 1, 0], A[:, 0, 0])
        return a.clamp(*ALONG) - a, torch.copysign(torch.full_like(c, SHIFT), self.jaws(A, yaw)) - c, torch.remainder(yaw - h + np.pi, np.pi) - np.pi / 2

    def __call__(self, q, obj, yaw, q5, t5, sweeps=100):
        """q [n, 6]: last raw target of the chunk; obj [n, >=2], yaw [n]; q5, t5 [n]: gripper joint now, measured and target -> r [n, 5] rad."""
        obj, yaw, q5, t5 = (x.to(self.R) for x in (obj, yaw, q5, t5))
        p, A, W, org, p0 = self.fk(q)
        J = torch.cross(W, self.R @ (p0[:, :, None] - org), dim=1)
        ea, ec, eh = self.error(p, A, obj, yaw)
        d = torch.hypot(ea, ec)
        z = torch.maximum(p[:, 2], (d - CLEAR_AT).clamp(CROSS_Z, CLEAR))
        z = torch.where((d < DOWN_AT) & (eh.abs() < DOWN_RAD) & (t5 >= AIR), p[:, 2].clamp(max=DOWN_Z), z)
        z = torch.where(on_nothing(q5, t5), z.clamp(min=LIFT_Z), z)
        co, si, keep = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None], torch.where(ea == 0, W_KEEP, 1.0)
        tilt = torch.cross(W.transpose(1, 2), A[:, None, :, 2].expand(-1, 5, -1), dim=2)  # d(approach axis) / d(joint)
        M = torch.stack([-si * J[:, 0] + co * J[:, 1], keep[:, None] * (co * J[:, 0] + si * J[:, 1]), J[:, 2], W_ROLL * W[:, 2],
                         W_TILT * tilt[:, :, 0], W_TILT * tilt[:, :, 1]], 1)
        e = torch.stack([ec, keep * ea, z - p[:, 2], W_ROLL * eh, 0 * ec, 0 * ec], 1)
        H, g, x = M.transpose(1, 2) @ M + 1e-6 * torch.eye(5).to(M), (M * e[:, :, None]).sum(1), torch.zeros(len(p), 5).to(M)
        for _ in range(sweeps):  # coordinate descent on the convex box problem
            for j in range(5):
                x[:, j] = ((g[:, j] - (H[:, j] * x).sum(1)) / H[:, j, j] + x[:, j]).clamp(-BOUND, BOUND)
        return x * ((p[:, 2] <= Z_ON) & ~holding(q5, t5))[:, None]
