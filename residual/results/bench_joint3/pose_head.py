"""The pose head: position and direction of the object from the cameras and the joints. It is fitted once on collect_pose.py's pictures (the true pose is the label)
and then frozen. At run time it reads only the two camera images at 1/4 size and the joint angles.
It predicts the pose relative to the gripper (heading frame of the gripper), then goes back to the env-local frame with the arm's kinematics. The head averages ENS
networks. Its error is measured on real rollouts (probe_teacher.py's rows: before the touch, object within 5 cm of the gripper), which are never used for the fit.
    scripts/env_sim.sh python results/bench_joint3/pose_head.py --data DIR/teleport/rows --rollouts DIR/teacher/rows --out DIR/pose_head.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kinematics  # noqa: F401  (first: it sets the import paths)
import recording
from bin1_stages import PRIV
from teacher import Teacher

UNIT, ARM, ENS, STEPS, BATCH, LR = 0.03, 11, 3, 6000, 256, 1e-3  # UNIT: m per output unit


def cnn():
    s = [3, 32, 64, 96, 128]
    c = [m for i in range(4) for m in (nn.Conv2d(s[i], s[i + 1], 5 if i == 0 else 3, 2, 2 if i == 0 else 1), nn.GroupNorm(8, s[i + 1]), nn.ReLU())]
    return nn.Sequential(*c, nn.Flatten(), nn.Linear(128 * 8 * 10, 256), nn.ReLU())


class Net(nn.Module):
    def __init__(self, h=512):
        super().__init__()
        self.cams = nn.ModuleList([cnn(), cnn()])
        self.body = nn.Sequential(nn.Linear(ARM + 512, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 4))

    def forward(self, img, arm):
        return self.body(torch.cat([arm, *(c(img[:, i].permute(0, 3, 1, 2).float() / 255 - 0.5) for i, c in enumerate(self.cams))], 1))


class Frame:
    """Joint angles -> network input and the change between the gripper's heading frame and the env-local frame."""

    def __init__(self, device):
        self.t = Teacher(device)

    def arm(self, q):
        p, A = self.t.fk(q)[:2]
        h = torch.atan2(A[:, 1, 0], A[:, 0, 0])
        return p, h, torch.cat([q.double(), p * 5, torch.cos(h)[:, None], torch.sin(h)[:, None]], 1).float()

    def label(self, p, h, xy, yaw):
        d, c, s = xy - p[:, :2], torch.cos(h), torch.sin(h)
        return torch.stack([(c * d[:, 0] + s * d[:, 1]) / UNIT, (-s * d[:, 0] + c * d[:, 1]) / UNIT, torch.cos(yaw - h), torch.sin(yaw - h)], 1).float()

    def pose(self, p, h, y):
        """Network output -> x, y, cos yaw, sin yaw."""
        y, c, s = y.double(), torch.cos(h), torch.sin(h)
        yaw = h + torch.atan2(y[:, 3], y[:, 2])
        return torch.stack([p[:, 0] + UNIT * (c * y[:, 0] - s * y[:, 1]), p[:, 1] + UNIT * (s * y[:, 0] + c * y[:, 1]), torch.cos(yaw), torch.sin(yaw)], 1).float()


class PoseHead:
    def __init__(self, states, sd_xy, sd_yaw, device):
        self.sd_xy, self.sd_yaw, self.frame, self.nets = sd_xy, sd_yaw, Frame(device), [Net().to(device).eval() for _ in states]
        for n, s in zip(self.nets, states):
            n.load_state_dict(s)

    @classmethod
    def load(cls, path, device):
        d = torch.load(path, map_location=device, weights_only=False)
        return cls(d["nets"], d["meta"]["sd_xy"], d["meta"]["sd_yaw"], device)

    @torch.no_grad()
    def rows(self, img, q):
        p, h, arm = self.frame.arm(q)
        return self.frame.pose(p, h, torch.stack([n(img, arm) for n in self.nets]).mean(0))

    def __call__(self, img, q):
        """img uint8 [N, 2, 480, 640, 3], q [N, 6] -> [N, 4] on q's device."""
        return self.rows(recording.small(img, q.device), q)


class Data:
    """Rows on the device with labels. Rows after the touch or with a tilted object are dropped."""

    def __init__(self, folder, device, keep=slice(None)):
        z = recording.load(folder)
        priv = torch.tensor(np.asarray(z["priv"])).double()
        i = np.flatnonzero(((torch.tensor(np.asarray(z["stage"])) == 0) & (priv[:, 4:6].abs() < 0.1).all(1)).numpy())[keep]
        self.img, self.q = (torch.tensor(np.asarray(z[k])[i], device=device) for k in ("img", "q"))
        self.frame, pr = Frame(device), priv[i].to(device)
        self.xy, self.yaw = pr[:, PRIV["obj_pos"]][:, :2], 2 * torch.atan2(pr[:, 6], pr[:, 3])
        self.p, self.h, self.arm = self.frame.arm(self.q)
        self.y, self.dist = self.frame.label(self.p, self.h, self.xy, self.yaw), (self.xy - self.p[:, :2]).norm(dim=1)

    def error(self, head):
        """Robust standard deviation of the pose error within 5 cm of the object: position (m, per axis), direction (rad)."""
        est = torch.cat([head.rows(self.img[i], self.q[i]) for i in torch.arange(len(self.q)).split(1024)])
        d, e, near = est[:, :2].double() - self.xy, torch.atan2(est[:, 3], est[:, 2]).double() - self.yaw, self.dist < 0.05
        e = torch.atan2(torch.sin(e), torch.cos(e))
        return 1.4826 * float(d[near].abs().median()), 1.4826 * float(e[near].abs().median())


def train(D, seed):
    dev = D.q.device
    torch.manual_seed(seed)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.1)
    w = 0.1 + 1 / (1 + (D.dist / 0.06) ** 2)  # the near rows decide the grasp
    for _ in range(STEPS):
        i = torch.randint(len(D.q), (BATCH,), device=dev)
        img = D.img[i].float()  # small changes of brightness and pixel noise
        img = (img * (1 + 0.05 * torch.randn(BATCH, 1, 1, 1, 1, device=dev)) + 3 * torch.randn_like(img)).clamp(0, 255)
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            y = net(img, D.arm[i])
        l = F.smooth_l1_loss(y.float(), D.y[i], beta=0.1, reduction="none")
        l = ((l[:, :2].sum(1) + 0.5 * l[:, 2:].sum(1)) * w[i]).mean()
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sch.step()
    return net.state_dict()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--rollouts", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = json.loads((Path(a.data) / "meta.json").read_text())["n"]
    D, R = Data(a.data, dev, slice(0, 16 * int(0.95 * n // 16))), Data(a.rollouts, dev)
    nets = [train(D, s) for s in range(ENS)]
    sd_xy, sd_yaw = R.error(PoseHead(nets, 0, 0, dev))
    torch.save({"nets": [{k: v.cpu() for k, v in s.items()} for s in nets], "meta": {"sd_xy": sd_xy, "sd_yaw": sd_yaw}}, a.out)
    print(f"pictures {len(D.q)}, error on rollouts: {100 * sd_xy:.2f} cm per axis, {np.degrees(sd_yaw):.1f} deg")
