"""Storage of camera pictures with the true state, one row per decision and env. Written by collect_pose.py and probe_teacher.py, read by pose_head.py."""
import json
from pathlib import Path

import numpy as np
import torch

SMALL = (120, 160)  # both cameras are 480 x 640: 4 x 4 pixels are averaged
FIELDS = {"img": ((2, *SMALL, 3), np.uint8), "q": ((6,), np.float32), "priv": ((38,), np.float32), "stage": ((), np.int8)}


def small(img, device="cpu"):
    """Camera images uint8 [N, 2, 480, 640, 3] -> uint8 tensor [N, 2, 120, 160, 3]. The policy uses this function too."""
    x = torch.as_tensor(img, device=device).float()
    n, c, h, w, _ = x.shape
    return x.reshape(n, c, h // 4, 4, w // 4, 4, 3).mean((3, 5)).round().byte()


class Recorder:
    def __init__(self, folder, cap):
        self.dir, self.n = Path(folder), 0
        self.dir.mkdir(parents=True)
        self.a = {k: np.lib.format.open_memmap(self.dir / f"{k}.npy", "w+", dt, (cap, *s)) for k, (s, dt) in FIELDS.items()}

    def add(self, img, q, priv, stage):
        rows = {"img": small(img, "cuda" if torch.cuda.is_available() else "cpu").cpu().numpy(), "q": q, "priv": priv, "stage": stage}
        for k, v in rows.items():
            self.a[k][self.n: self.n + len(img)] = v
        self.n += len(img)

    def close(self):
        for v in self.a.values():
            v.flush()
        (self.dir / "meta.json").write_text(json.dumps({"n": self.n}))


def load(folder):
    n = json.loads((Path(folder) / "meta.json").read_text())["n"]
    return {k: np.load(Path(folder) / f"{k}.npy", mmap_mode="r")[:n] for k in FIELDS}
