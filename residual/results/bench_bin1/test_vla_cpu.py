"""The VLA server's inference on a checkpoint written by train_bc.sh, with recorded frames and no GPU:
  scripts/env_vla.sh python results/bench_bin1/test_vla_cpu.py <pretrained_model folder>
Two-phase (PREFIX + DENOISE, zero noise) = lerobot's own predict_action_chunk on the dataset's keys, in the benchmark's units."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

import bin1_vla_server as B
from bin1_common import HERE, TASK
from bin1_features import D, pool
from bin1_units import lerobot_to_sim, sim_to_lerobot

S, V = B.S, B.V
d, n = np.load(HERE / "demos16.npz"), 2
img = np.stack([d[f"img_{i}"][1] for i in range(n)])  # [n, (wrist, overhead), H, W, 3]
k = json.loads(str(d["info"]))[0]["frames"][1]
state = np.stack([d[f"state_{i}"][min(k, len(d[f"state_{i}"]) - 1)] for i in range(n)])
policy, pre, post = V.load(sys.argv[1], "cpu")
hdr = np.zeros(32, np.int64)
ch = SimpleNamespace(hdr=hdr, img=img, state=lerobot_to_sim(state), noise=np.zeros((n, S.CHUNK, S.NOISE_DIM), np.float32), feat=np.zeros((n, V.FEAT_DIM), np.float32))
assert np.abs(sim_to_lerobot(ch.state) - state).max() < 1.0, "the recorded state is outside the simulator's joint range"
cache = {}
hdr[S.PHASE] = S.PREFIX
B.infer(policy, pre, post, ch, n, TASK, "cpu", cache)
hdr[S.PHASE] = S.DENOISE
two = B.infer(policy, pre, post, ch, n, TASK, "cpu", cache)
with torch.no_grad():
    b = pre({"observation.images.wrist": torch.from_numpy(img[:, 0]).permute(0, 3, 1, 2) / 255.0, "observation.images.overhead": torch.from_numpy(img[:, 1]).permute(0, 3, 1, 2) / 255.0,
             "observation.state": torch.from_numpy(state).float(), "task": [TASK] * n})
    ref = lerobot_to_sim(post(policy.predict_action_chunk(b, noise=torch.zeros(n, S.CHUNK, S.NOISE_DIM))).float().numpy())
print("image keys the policy sees", sorted(x for x in b if "image" in x), "task text", TASK)
print("max |two-phase - lerobot| rad", float(np.abs(two - ref).max()), "actions", two.shape, "feature norm", np.linalg.norm(pool(ch.feat, np.zeros(D), np.zeros(D), np.ones(D)), axis=1))
assert np.abs(two - ref).max() < 2e-2 and np.isfinite(two).all() and {"observation.images.camera1", "observation.images.camera2"} <= set(b)
print("vla ok")
