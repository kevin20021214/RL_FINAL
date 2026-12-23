"""State layout and network inputs of stage 2. No Isaac import.

Buffer column `low` [LOW]: the trainer's 19 values | EST object pose read by the pose head (x, y, cos yaw, sin yaw; env-local, m) |
LAB the teacher's action for that reading, in units of the policy's range (noise 6, residual 5, both in [-0.9, 0.9]) | VALID 0, 1 or 2 (label.label).
The policy never sees LAB. The actor gets the joints and EST only; the critics also get the simulator's state.
geom: where the gripper is relative to the object.
critic() ends with RAW columns that only dsrl_joint3.AfterCritic reads: the last joint target [6] and the true pose [4], not normalised.
"""
import torch

from bin1_stages import PRIV
from input_norm import LOW_DIM, Norm
from teacher import Teacher

EST, LAB, VALID = slice(19, 23), slice(23, 34), 34
LOW, GEOM, N_STAGES, RAW = 35, 14, 5, 10
A_DIM, C_DIM = LOW_DIM + 2 * GEOM, LOW_DIM + 38 + N_STAGES + 3 * GEOM  # C_DIM without RAW
Q, TARGET = slice(0, 6), slice(13, 19)


def true_pose(priv):
    """priv [n, 38] -> object x, y, cos yaw, sin yaw."""
    yaw = 2 * torch.atan2(priv[:, 6], priv[:, 3])
    return torch.stack([priv[:, PRIV["obj_pos"]][:, 0], priv[:, PRIV["obj_pos"]][:, 1], torch.cos(yaw), torch.sin(yaw)], 1)


class Inputs:
    def __init__(self, device):
        assert LOW_DIM == 19
        self.norm, self.teach = Norm(device), Teacher(device)

    def geom(self, q, pose):
        """Arm joints q [n, 6], object pose [n, 4] -> [n, GEOM]: along and across at two scales, height, relative angle, side of the long axis, the teacher's
        error to its grasp point (along, across, angle), and the height on a fine scale around the height for closing."""
        yaw = torch.atan2(pose[:, 3], pose[:, 2]).double()
        p, A = self.teach.fk(q)[:2]
        a, c = self.teach.rel(p, pose[:, :2].double(), yaw)
        d = yaw - torch.atan2(A[:, 1, 0], A[:, 0, 0])
        ea, ec, eh = self.teach.error(p, A, pose[:, :2].double(), yaw)
        return torch.stack([(a / 0.03).clamp(-3, 3), (c / 0.03).clamp(-3, 3), (a / 0.15).clamp(-2, 2), (c / 0.15).clamp(-2, 2), (p[:, 2] / 0.03).clamp(0, 4),
                            torch.cos(2 * d), torch.sin(2 * d), torch.cos(d), torch.sin(d), torch.tanh(c / 0.004),
                            (ea / 0.01).clamp(-3, 3), (ec / 0.01).clamp(-3, 3), eh, ((p[:, 2] - 0.0125) / 0.005).clamp(-3, 3)], 1).float()

    def actor(self, low):
        return torch.cat([self.norm.low(low[:, :LOW_DIM]), self.geom(low[:, Q], low[:, EST]), self.geom(low[:, TARGET], low[:, EST])], 1)

    def critic(self, low, priv, stage):
        x, pose = self.norm.low(torch.cat([low[:, :LOW_DIM], priv], 1)), true_pose(priv)
        return torch.cat([x, torch.nn.functional.one_hot(stage, N_STAGES).float(), self.geom(low[:, Q], pose), self.geom(low[:, TARGET], pose),
                          self.geom(low[:, Q], low[:, EST]), low[:, TARGET], pose], 1)
