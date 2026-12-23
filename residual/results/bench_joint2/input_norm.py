"""Fixed normalisation of the inputs of the actor and the critics. input_stats.npz: mean and standard deviation of the camera feature, the joints and the simulator's
state."""
from pathlib import Path

import numpy as np
import torch

from bin1_stages import PRIV, PRIV_DIM

PATH = Path(__file__).resolve().parent / "input_stats.npz"
LOW_DIM, CLIP, FEAT_EPS, LOW_EPS = 19, 5.0, 1e-3, 1e-2
N_CONT = LOW_DIM + PRIV_DIM  # the stage one-hot that follows is left as it is
SYMLOG = [slice(6, 12)] + [slice(LOW_DIM + PRIV[k].start, LOW_DIM + PRIV[k].stop) for k in
                           ("cup_lin_vel", "cup_ang_vel", "force_gripper", "force_jaw", "force_norms", "robot_force")]


def squash(low):
    """Symlog of the velocities and forces. low = [low 19] (actor) or [low 19 | priv 38 | ...] (critic)."""
    x = low.clone()
    for s in SYMLOG:
        x[:, s] = x[:, s].sign() * x[:, s].abs().log1p()
    return x


class Norm:
    def __init__(self, device):
        z = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in np.load(PATH).items()}
        self.fm, self.fs, self.lm, self.ls = z["feat_mean"], z["feat_std"] + FEAT_EPS, z["low_mean"], z["low_std"] + LOW_EPS

    def feat(self, x):
        x = x.bfloat16().float()  # the buffer stores bf16: acting must see the same rounded value as learning
        return ((x - self.fm) / self.fs).clamp(-CLIP, CLIP)

    def low(self, x):
        x, n = squash(x), min(N_CONT, x.shape[1])
        x[:, :n] = ((x[:, :n] - self.lm[:n]) / self.ls[:n]).clamp(-CLIP, CLIP)
        return x
