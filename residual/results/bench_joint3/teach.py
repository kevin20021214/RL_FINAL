"""Offline teaching of the stage 2 actor: imitate the teacher (label.py) from the joints and the object pose. No simulator, no critic.
States: arm_states.npz (97,878 decisions before the lift from two earlier training runs on the blue pliers with the same frozen SmolVLA: joints, object pose and
the end of SmolVLA's own chunk), and the path that the teacher itself takes from 15,000 of them. SmolVLA is assumed to hold each new pose. Without the path states a student fails in closed
loop. Pose input and label use the same pose, without noise: with a noisy input and the true label the student learns to correct too little.
    scripts/env_sim.sh python results/bench_joint3/teach.py --out DIR/taught.pt
"""
import argparse

import numpy as np
import torch

import kinematics as K  # first: it sets the import paths
import inputs as I
from label import LAB_MAX, gripper_noise
from t1rl.rl.sac import Actor
from teacher import AIR, BOUND, on_nothing

PATH_STARTS, PATH_STEPS, JITTER = 15_000, 14, 0.015  # JITTER (rad): the states lie around the path, so that the edges of the closing region are in the data
OPENED = (0.05, 0.20)  # target of the gripper joint right after it opens again (rad; 5 % and 95 % of the logged rows)
HELD, STOPPED = 0.2, ((AIR, 0.30), (-0.30, -0.12))  # share of path states where the jaws close or hold something; there: measured gripper joint and its target
STEPS, BATCH, LR = 8000, 512, 2e-3


def yaw_of(pose):
    return torch.atan2(pose[:, 3], pose[:, 2]).double()


def grip(t, low, pose):
    """The teacher's gripper noise for rows of low."""
    return gripper_noise(t, low[:, I.Q], low[:, I.TARGET], pose[:, :2].double(), yaw_of(pose))


def clipped(t, x, pose, low):
    """The teacher's offset for the chunk end x within the label limit [rad]; the state of the gripper comes from low."""
    return t(x, pose[:, :2].double(), yaw_of(pose), low[:, 5], low[:, 18]).clamp(-LAB_MAX * BOUND, LAB_MAX * BOUND)


def path(t, low, pose, g):
    """The teacher's own path from given states: the arm stands still at each new pose. Half of the grippers that are closed on nothing start open again;
    in HELD of the states something stops the jaws (label 0, or open again)."""
    low = low.clone()
    again = on_nothing(low[:, 5], low[:, 18]) & (torch.as_tensor(g.random(len(low))) < 0.5)
    low[again, 18] = torch.as_tensor(g.uniform(*OPENED, int(again.sum()))).float()
    low[:, 5] = low[:, 18]  # the gripper has reached its target, as the arm
    x, L, Y = low[:, I.TARGET].double().clone(), [], []
    for _ in range(PATH_STEPS):
        x = torch.cat([x[:, :5] + clipped(t, x, pose, low), x[:, 5:]], 1)
        lw, y = low.clone(), x.clone()
        y[:, :5] += JITTER * torch.as_tensor(g.normal(size=(len(x), 5)))
        lw[:, I.TARGET] = y.float()
        lw[:, I.Q] = (y + 0.01 * torch.as_tensor(g.normal(size=x.shape))).float()  # measured joints lag the target a little
        lw[:, 6:12] *= 0.1
        h = torch.as_tensor(g.random(len(lw)) < HELD)
        for k, (lo, hi) in zip((5, 18), STOPPED):
            lw[h, k] = torch.as_tensor(g.uniform(lo, hi, int(h.sum()))).float()
        L.append(lw)
        Y.append(clipped(t, y, pose, lw) / BOUND)
    return torch.cat(L), torch.cat(Y), pose.repeat(PATH_STEPS, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev, g = torch.device("cuda" if torch.cuda.is_available() else "cpu"), np.random.default_rng(0)
    torch.manual_seed(0)
    inp, t = I.Inputs(dev), I.Teacher("cpu")
    z = np.load(K.HERE / "arm_states.npz")
    low, pose, end = (torch.from_numpy(z[k]) for k in ("low", "pose", "end"))
    s0 = torch.as_tensor(g.permutation(len(low))[:PATH_STARTS])
    pl, py, pp = path(t, low[s0], pose[s0], g)
    Y, G = torch.cat([clipped(t, end, pose, low) / BOUND, py]), torch.cat([grip(t, low, pose), grip(t, pl, pp)])
    Y = torch.cat([torch.zeros(len(G), 5), G[:, None], Y.float()], 1).to(dev)
    L = torch.nn.functional.pad(torch.cat([low, pl]), (0, I.LOW - low.shape[1])).to(dev)
    L[:, I.EST] = torch.cat([pose, pp]).to(dev)

    actor = Actor(1, I.A_DIM, 11, scale=1.5, zero_init=True).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), LR, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS)
    for _ in range(STEPS):
        i = torch.randint(len(L), (BATCH,), device=dev)
        out = actor(torch.zeros(BATCH, 1, device=dev), inp.actor(L[i]), deterministic=True)[0] / 1.5
        loss = (out - Y[i]).abs().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    torch.save({"actor": {k: v.cpu() for k, v in actor.state_dict().items()}}, a.out)
    print(f"{len(L)} states, final loss {float(loss.detach()):.3f}")


if __name__ == "__main__":
    main()
