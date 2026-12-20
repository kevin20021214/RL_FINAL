"""One single-object bin demonstration per object -> demos16.npz (training venv: T1RL_VLA_VENV=.../vla_train scripts/env_vla.sh python ...).
Canonical appearance preferred (so the recorded frames can be compared with this environment's). Actions / states stay in LeRobot units."""
import json

import numpy as np

from bin1_common import DATA, HERE, OBJECTS

M = DATA / "dataset/meta"
lay = {r["trial_id"]: r for r in map(json.loads, open(M / "episode_layouts.jsonl"))}
task = {r["trial_id"]: r for r in map(json.loads, open(M / "episode_tasks.jsonl"))}
order = [json.loads(ln)["trial_id"] for ln in open(M / "episode_layouts.jsonl")]


def canonical(t):
    d = task[t].get("domain_randomization") or {}
    return d.get("background_mesh_index", 1.0) == 1.0 and abs(d.get("robot_color_b", 0.0)) < 0.2


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/so101_bench_sim", root=str(DATA / "dataset"), video_backend="pyav", return_uint8=True)
    ep = ds.meta.episodes
    out, info = {}, []
    for i, name in enumerate(OBJECTS):
        c = [k for k, t in enumerate(order) if lay[t]["task_family"] == "bin" and [o["name"] for o in lay[t]["objects"]] == [name]]
        c.sort(key=lambda k: (not canonical(order[k]), k))
        k = c[0]
        a, b = int(ep[k]["dataset_from_index"]), int(ep[k]["dataset_to_index"])
        assert "plastic bin" in ds[a]["task"], ds[a]["task"]
        rows = ds.hf_dataset[a:b]
        out[f"action_{i}"], out[f"state_{i}"] = (np.stack([np.asarray(v, np.float32) for v in rows[f]]) for f in ("action", "observation.state"))
        fr = [0, (b - a) // 3, 2 * (b - a) // 3]
        out[f"img_{i}"] = np.stack([np.stack([ds[a + f][f"observation.images.{cam}"].permute(1, 2, 0).numpy() for cam in ("wrist", "overhead")]) for f in fr])
        L = lay[order[k]]
        o, bn = L["objects"][0], L["bin"]
        info.append({"id": i, "env": i, "object": name, "pose": bn["pose_index"], "bin_pos": bn["position"], "bin_rpy": bn["rpy"], "obj_pos": o["position"],
                     "obj_yaw": o["yaw"], "bin_half": bn["footprint_half_extents"], "bin_center": bn["footprint_center_offset"], "episode": k,
                     "trial_id": order[k], "length": b - a, "frames": fr, "canonical": canonical(order[k])})
        print(i, name, "episode", k, "len", b - a, "canonical", canonical(order[k]), "state0", out[f"state_{i}"][0].round(1), flush=True)
    np.savez_compressed(HERE / "demos16.npz", info=json.dumps(info), **out)


main()
