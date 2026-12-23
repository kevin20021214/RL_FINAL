"""VLA server for bench_bin1 (VLA env): t1rl.vla.server unchanged except the units and the observation keys of so101_bench_sim.
Started by bin1_patch.Bin1VLAClient. Image order in shared memory stays (wrist, table); "table" is the benchmark's overhead camera."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import t1rl.vla.server as V  # noqa: E402
from bin1_units import lerobot_to_sim, sim_to_lerobot  # noqa: E402

S = V.S


@torch.no_grad()
def infer(policy, pre, post, ch, n, task, device, cache):
    """V.infer with sim_to_lerobot / lerobot_to_sim of bin1_units and the key observation.images.overhead."""
    phase = int(ch.hdr[S.PHASE])
    if phase == S.DENOISE:
        assert cache.get("n") == n, "DENOISE must follow a PREFIX of the same n"
        return lerobot_to_sim(post(V.denoise(policy, cache, torch.from_numpy(ch.noise[:n]).to(device))).float().cpu().numpy())
    img = torch.from_numpy(ch.img[:n]).permute(0, 1, 4, 2, 3).float().div_(255.0)
    batch = pre({"observation.images.wrist": img[:, 0], "observation.images.overhead": img[:, 1],
                 "observation.state": torch.from_numpy(sim_to_lerobot(ch.state[:n])), "task": [task] * n})
    if phase == S.PREFIX:
        V.prefix_only(policy, batch, cache)
        cache["n"] = n
        a = None
    else:
        noise = torch.from_numpy(ch.noise[:n]).to(device) if ch.hdr[S.HAS_NOISE] else None
        a = post(policy.predict_action_chunk(batch, noise=noise))
    if ch.hdr[S.WANT_FEAT] or phase == S.PREFIX:
        cap = policy.t1rl_capture
        ch.feat[:n, :V.FEAT_DIM] = V.pool_features(cap["prefix_out"], cap["pad_mask"]).cpu().numpy()
        ch.hdr[S.FEAT_DIM] = V.FEAT_DIM
    return np.zeros((n, S.CHUNK, S.ADIM), np.float32) if a is None else lerobot_to_sim(a.float().cpu().numpy())


V.infer = infer
if __name__ == "__main__":
    V.main()
