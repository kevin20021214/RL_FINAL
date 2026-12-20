"""Offline check of a BC checkpoint (VLA training venv). usage (residual/): T1RL_VLA_VENV=<main>/.venv/vla_train scripts/env_vla.sh python
results/bench_bin1/diag_bc.py <pretrained_model dir> [n frames] [cmp image dir of sim_check replay]
Mean absolute error of the predicted joint targets (LeRobot units) over the next 16 and 50 steps on training frames: zero noise, random noise,
wrong images (from another frame), swapped cameras, and "stay at the current state". Then the same states with recorded and simulated images."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from bin1_common import DATA, HERE, OBJECTS, TASK

ckpt, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256
cmp_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

pol = SmolVLAPolicy.from_pretrained(ckpt).cuda().eval()
pre, post = make_pre_post_processors(pol.config, ckpt)
W, O, ST = "observation.images.wrist", "observation.images.overhead", "observation.state"


def pred(w, o, s, task, noise=None):
    out = []
    for k in range(0, len(s), 32):
        b = {W: w[k:k + 32].cuda(), O: o[k:k + 32].cuda(), ST: s[k:k + 32].cuda(), "task": task[k:k + 32]}
        z = torch.zeros(len(b["task"]), 50, 32, device="cuda") if noise is None else torch.randn(len(b["task"]), 50, 32, device="cuda", generator=noise)
        out.append(post(pol.predict_action_chunk(pre(b), noise=z)).float().cpu())
    return torch.cat(out)


M = DATA / "dataset/meta"
lay = list(map(json.loads, open(M / "episode_layouts.jsonl")))
single = [k for k, l in enumerate(lay) if l["task_family"] == "bin" and len(l["objects"]) == 1 and l["objects"][0]["name"] in OBJECTS]
ds = LeRobotDataset("local/so101_bench_sim", root=str(DATA / "dataset"), video_backend="pyav", delta_timestamps={"action": [i / 30 for i in range(50)]})
ep = ds.meta.episodes
rng = np.random.default_rng(0)
fr = []
for _ in range(n):
    k = int(rng.choice(single))
    a, b = int(ep[k]["dataset_from_index"]), int(ep[k]["dataset_to_index"])
    fr.append((int(rng.integers(a, b - 50)), a))
x = [ds[i] for i, _ in fr]
w, o, s, act = (torch.stack([r[k] for r in x]) for k in (W, O, ST, "action"))
task = [r["task"] for r in x]
print("image range", float(w.min()), float(w.max()), w.shape, "task", task[0])
perm = torch.roll(torch.arange(n), 1)
g = torch.Generator("cuda").manual_seed(0)
P = {"zero noise": pred(w, o, s, task), "random noise": pred(w, o, s, task, g), "wrong images": pred(w[perm], o[perm], s, task),
     "swapped cameras": pred(o, w, s, task), "fixed eval task string": pred(w, o, s, [TASK] * n), "stay": s[:, None].expand(-1, 50, -1)}
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for k, p in P.items():
    e = (p - act).abs()
    print(f"{k:24s} MAE16 {e[:, :16].mean():.2f} per joint {e[:, :16].mean((0, 1)).numpy()} | MAE50 {e.mean():.2f} {e.mean((0, 1)).numpy()}")
d = (act[:, 49] - s)[:, :5]
q = (P["zero noise"][:, 49] - s)[:, :5]
print("motion kept (predicted displacement projected on the recorded one, 50 steps)", float((d * q).sum() / (d * d).sum()))
early = torch.tensor([i - a < 100 for i, a in fr])
print("first 100 steps only: zero", float((P["zero noise"] - act).abs()[early].mean()), "wrong images", float((P["wrong images"] - act).abs()[early].mean()))
if cmp_dir:
    import cv2

    z = np.load(HERE / "demos16.npz")
    info = json.loads(str(z["info"]))
    R, S_, st, gt, name = [], [], [], [], []
    for i in range(16):
        for k, f in enumerate(info[i]["frames"]):
            c = cv2.imread(str(cmp_dir / f"cmp_{i:02d}_{k}.jpg"))[..., ::-1]
            h, ww = c.shape[0] // 2, c.shape[1] // 2
            t = lambda a: torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255  # noqa: E731
            R.append((t(c[:h, :ww]), t(c[h:, :ww])))
            S_.append((t(c[:h, ww:]), t(c[h:, ww:])))
            st.append(z[f"state_{i}"][f])
            gt.append(z[f"action_{i}"][np.minimum(np.arange(f, f + 50), len(z[f"action_{i}"]) - 1)])
            name.append((OBJECTS[i], k))
    st, gt = torch.tensor(np.stack(st)), torch.tensor(np.stack(gt))
    out = [pred(torch.stack([a for a, _ in q]), torch.stack([b for _, b in q]), st, [TASK] * 48) for q in (R, S_)]
    canon = torch.tensor([i != "blue bowl" for i, _ in name])
    for nm, p in zip(("recorded images", "simulated images"), out):
        e = (p - gt).abs()[canon]
        print(f"demos16 {nm:18s} MAE16 {e[:, :16].mean():.2f} MAE50 {e.mean():.2f} by phase", [round(float(e[j::3].mean()), 2) for j in range(3)])
    print("difference between the two predictions", float((out[0] - out[1]).abs()[canon].mean()))
