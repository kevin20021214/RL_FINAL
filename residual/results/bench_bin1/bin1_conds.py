"""Placements: one object and one of the benchmark's six bin poses, drawn with the benchmark's own layout sampler.

A condition is env-local: {"id", "env", "object", "pose", "bin_pos", "bin_rpy", "obj_pos", "obj_yaw", "bin_half", "bin_center"}.
Condition k of a set belongs to env k % 16, so every block of 16 is one parallel evaluation batch.
usage (any Python with numpy): python bin1_conds.py   # writes conds_{curve,dev,test}.json; refuses to change existing files
"""
import hashlib
import json
import random
import sys

from bin1_common import HERE, N_ENV, OBJECTS, ONLY, TASK, bench_scripts

# seed, placements per object. probe: rollouts for the attention-pool fit only. curve: every 50k steps. dev: base selection. test: final results only
SETS = {"curve": (41001, 4), "dev": (42001, 8), "test": (43001, 16), "probe": (44001, 8)}
if ONLY:
    SETS = {"curve": (61001, 4), "test": (63001, 16)}
_tg = bench_scripts()
K = _tg.env_cfg_constants()
N_POSES = len(K["BIN_RANDOM_POSES"])


def modules():
    """benchmark, layouts: the real package if it is imported (simulator process), else the Isaac-free stub."""
    if "so101_bench.layouts" not in sys.modules and "so101_bench" not in sys.modules:
        _tg.load_modules()
    import so101_bench.benchmark as benchmark
    import so101_bench.layouts as layouts

    return benchmark, layouts


def sample(env_id, rng, pose=None):
    """One placement for env env_id's object. pose=None: the sampler's own random bin pose (training)."""
    benchmark, layouts = modules()
    name = OBJECTS[env_id]
    spec = benchmark.episode_spec_from_json({"objects": [name], "instruction": TASK})
    sel = range(N_POSES) if pose is None else [pose]
    lay = layouts.generate_episode_layout(
        spec, episode_index=0, rng=rng, bin_random_poses=tuple(K["BIN_RANDOM_POSES"][p] for p in sel),
        valid_spawn_regions=[K["VALID_OBJECT_SPAWN_REGIONS"][p] for p in sel], table_object_z=K["TABLE_OBJECT_Z"],
        seed=0, generated_at="", robot_bounding_box=K["SO101_BOUNDING_BOX"])
    o, b = lay["objects"][0], lay["bin"]
    return {"env": env_id, "object": name, "pose": b["pose_index"] if pose is None else pose, "bin_pos": b["position"],
            "bin_rpy": b["rpy"], "obj_pos": o["position"], "obj_yaw": o["yaw"], "bin_half": b["footprint_half_extents"],
            "bin_center": b["footprint_center_offset"]}


def build(name):
    """Bin poses are balanced over a set (pose = (rep + object) % 6), placements are independent draws."""
    seed, reps = SETS[name]
    out = []
    for r in range(reps):
        for i in range(N_ENV):
            c = sample(i, random.Random(f"{seed}:{r}:{i}"), pose=(r + i) % N_POSES)
            out.append({"id": len(out), **c})
    return out


def path(name):
    return HERE / f"conds_{name}{'_' + ONLY.replace(' ', '_') if ONLY else ''}.json"


def load(name):
    d = json.loads(path(name).read_text())
    assert all(c["object"] == OBJECTS[c["env"]] for c in d["conditions"])
    assert [c["env"] for c in d["conditions"]] == [i % N_ENV for i in range(len(d["conditions"]))]
    return d["conditions"]


def sha(name):
    return hashlib.sha256(path(name).read_bytes()).hexdigest()


if __name__ == "__main__":
    for name, (seed, reps) in SETS.items():
        p = path(name)
        text = json.dumps({"seed": seed, "objects": OBJECTS, "conditions": build(name)}, indent=0) + "\n"
        if p.exists():
            assert p.read_text() == text, f"{p} exists and differs"
        else:
            p.write_text(text)
        print(name, len(json.loads(text)["conditions"]), sha(name)[:16])
