"""The teacher's action for one decision before the lift. Used by probe_teacher.py, by teach.py, while acting, and when the rows of stage 1 are put into the replay
buffer. Residual (joints 0-4): teacher.py. Noise 0-4: 0, because each of these values moves one arm joint, as the residual does. Noise 5 moves the gripper:
gripper_noise. No Isaac import."""
import numpy as np
import torch

from inputs import EST, TARGET, Q
from teacher import BOUND, holding, on_nothing

NEAR_M, NEAR_RAD, NEAR_Z, FLAT = 0.005, np.radians(30), 0.0125, 0.1
LAB_MAX = 0.9  # two thirds of the teacher's offsets are at the bound; a tanh policy that copies +-1 has no gradient left for RL
CLOSE, HOLD, OPEN = -LAB_MAX, 0.2, 0.6  # values of noise 5
WIDE = 1.0  # rad; with a closed target and the measured gripper joint above it, the jaws are stopped by something too wide to grasp


def at_grasp_point(teach, target, obj, yaw):
    """Joint target [n, 6], object at obj [n, >= 2] with direction yaw [n] -> the TCP stands at the grasp point [n]."""
    p, A = teach.fk(target)[:2]
    ea, ec, eh = teach.error(p, A, obj, yaw)
    return (torch.hypot(ea, ec) < NEAR_M) & (eh.abs() < NEAR_RAD) & (p[:, 2] < NEAR_Z)


def gripper_noise(teach, q, target, obj, yaw):
    """Noise 5 [n]: open again after a close on nothing or on something too wide, 0 (SmolVLA decides) while the jaws close or hold the handle, close at the grasp
    point, else stay open."""
    q5, t5 = q[:, 5], target[:, 5]
    again, hold = on_nothing(q5, t5) | (holding(q5, t5) & (q5 >= WIDE)), holding(q5, t5)
    return torch.where(again, OPEN, torch.where(hold, 0.0, torch.where(at_grasp_point(teach, target, obj, yaw), CLOSE, HOLD)))


def res_on(stage, low):
    """Where the residual acts [n]: before the lift, but not while the gripper closes or holds something."""
    return (stage <= 1) & ~holding(low[:, 5], low[:, TARGET][:, 5])


def label(teach, raw_end, low, priv, stage):
    """raw_end [n, 6]: last executed step of SmolVLA's own chunk -> label [n, 11] in [-LAB_MAX, LAB_MAX] (0 where not valid), valid [n]: 0 no label, 1 taught,
    2 taught (all 0) only until RL starts, because the jaws close or hold the handle and RL is free there. The teacher gets the pose that the head read (low[:, EST]):
    with the true pose as label the policy learns to correct too little."""
    pose = low[:, EST].double()
    obj, yaw = pose[:, :2], torch.atan2(pose[:, 3], pose[:, 2])
    q5, t5 = low[:, 5], low[:, TARGET][:, 5]
    valid = ((stage <= 1) & (priv[:, 4:6].abs() < FLAT).all(1)) * (1 + (holding(q5, t5) & (q5 < WIDE)).long())
    lab = torch.zeros(len(low), 11, device=low.device)
    lab[:, 5] = gripper_noise(teach, low[:, Q], low[:, TARGET], obj, yaw)
    lab[:, 6:] = (teach(raw_end, obj, yaw, q5, t5) / BOUND).clamp(-LAB_MAX, LAB_MAX).float()
    return lab * (valid > 0)[:, None], valid
