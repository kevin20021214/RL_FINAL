"""The residual-bound probe on T1 (2026-12-21, why-no-learning diagnosis E1): no training, no critic, no bin1 patch.
The T1 frozen base that study6 RONLY used (smolvla_weak_n10_study2, zero noise) runs on T1's 120 development placements
(results/study3/m5/dev_conds.json, the set of the study6 RONLY curves); at every 16-step chunk each env adds a random residual
r ~ Uniform(-1, 1)^5 times the bound b (rad) to joints 0-4 of the executed targets (probe_common.py, dsrl_x.apply_res).
Question: does T1's base tolerate random corrections that wipe out SO-101 bin1's base (probe_bound.py)?
    scripts/gpu_isolate.sh <gpu> scripts/env_sim.sh python results/bench_bin1/probe_bound_t1.py --out runs/bench_bin1/probe_t1
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for q in (HERE, HERE.parent / "study3/m1_screen", HERE.parent / "study3/ronly"):
    sys.path.insert(0, str(q))
import probe_common as P  # noqa: E402
from bin1_common import ROOT, fresh_kit  # noqa: E402

CKPT = Path("/tmp2/b11902073/RL_FINAL/residual/results/study2/jobs/s1_sft_n10/training/checkpoints/010000/pretrained_model")
CKPT_SHA = "6a5b66b59c57256a47028bb44f02f73a4ae3d73d9e9a53d001d1fa02c28c463e"  # study6 RONLY config.yaml sft_ckpt.model_sha256
CONDS = ROOT / "results/study3/m5/dev_conds.json"
CONDS_SHA = "145ad6c5820c22cd1e0ea82886f8de16ebeabf242b7b3f81a69732e3aee505df"  # study6 RONLY config.yaml eval_conditions.sha256


def sha(p):
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--bounds", default="0,0.05,0.1,0.2")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--limit", type=int, default=0, help="first n placements only (smoke test, a multiple of 16)")
    p.add_argument("--mask", choices=P.MASKS, default="all")
    p.add_argument("--mode", choices=P.MODES, default="random")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--vec", default="", help="mode vec: 5 offsets in rad, comma separated (use --vec=...); --bounds is then ignored")
    a = p.parse_args()
    out = ROOT / a.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    assert sha(CKPT / "model.safetensors") == CKPT_SHA and sha(CONDS) == CONDS_SHA
    conds = json.loads(CONDS.read_text())["conditions"]
    assert [c["id"] for c in conds] == list(range(120))
    if a.limit:
        conds = conds[: a.limit]
    bounds = [float(x) for x in a.bounds.split(",")]
    vec = [float(x) for x in a.vec.split(",")] if a.mode == "vec" else None
    if vec:
        assert len(vec) == 5
        bounds = [max(abs(x) for x in vec)]
    status = {"vec": vec, "command": "probe_bound_t1", "checkpoint": str(CKPT), "model_sha256": CKPT_SHA, "conds": str(CONDS), "n": len(conds),
              "bounds": bounds, "seed": a.seed, "mask": a.mask, "mode": a.mode, "repeats": a.repeats, "start": time.time(),
              "stopped": None, "results": {}}
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    os.environ["T1RL_ENV_CONFIG"] = str(ROOT / "configs/env.yaml")  # run_ronly's "original" distribution (evaluation resets to conds anyway)
    import screen_m1 as M

    M.KIT_ROOT = fresh_kit(f"t1probe_{out.name}")
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        import dsrl_ronly  # imports t1rl.rl.dsrl, which needs the running app
        from t1rl.rl.vla_client import VLAClient

        D = dsrl_ronly.D
        env = D.make_env(16, 0)
        # Under scripts/gpu_isolate.sh only one GPU exists (CUDA device 0); VLAClient would set the server's
        # CUDA_VISIBLE_DEVICES to T1RL_PHYSICAL_GPU (the nvidia-smi index), which does not exist inside the namespace.
        # bin1's client (bin1_patch.Bin1VLAClient) inherits CUDA_VISIBLE_DEVICES=0; do the same here.
        status["physical_gpu"] = os.environ.pop("T1RL_PHYSICAL_GPU", None)
        put()
        client = VLAClient(str(CKPT), str(out / "logs/vla_server.log"))
        r = dsrl_ronly.DSRLRonly(env, client, "R0", 0, str(out), device=env.device)
        assert not r.sac.actor.head.weight.any()
        cur = {}
        P.wrap_act(r, cur, dsrl_ronly.X.apply_res, D.CH)
        obs, _ = env.reset()
        r._reset_all(obs)
        for k in range(a.repeats):
            for i, b in enumerate(bounds):
                name = P.run_name(b, a.mask, a.mode, k)
                d = out / name
                f = d / "eval/eval_00000000.json"
                if not f.exists():
                    for sub in ("eval", "logs"):
                        (d / sub).mkdir(parents=True, exist_ok=True)
                    cur.update(b=b, mask=a.mask, mode=a.mode, rng=P.rng_for(a.seed, i, a.mask, a.mode, k), dev=[], on=[0, 0], held=None, vec=vec, added=[])
                    r.run_dir = str(d)
                    t0 = time.time()
                    r.evaluate(conds, f"probe_{name}")
                    if cur["added"]:
                        np.savez(d / "added.npz", added=np.stack(cur["added"]))
                    assert not cur["dev"] or max(cur["dev"]) <= b + 1e-5, max(cur["dev"])
                    json.dump({"max_abs_added": max(cur["dev"], default=0.0), "on_decisions": cur["on"], "wall_s": time.time() - t0},
                              open(d / "probe.json", "w"))
                summ = json.loads(f.read_text())["summary"]
                assert summ["termination_mismatch"] == 0, summ["termination_mismatch"]
                status["results"][name] = {k_: summ[k_] for k_ in ("success_strict", "wilson_ci", "drop_rate", "stage_reach_rate", "n")}
                put()
                print(f"[probe_t1] {name}: strict {summ['success_strict']:.3f} stages {summ['stage_reach_rate']}", flush=True)
        status["stopped"] = "complete"
        code = 0
    except BaseException:
        status.update(stopped="error", error=traceback.format_exc())
        traceback.print_exc()
    finally:
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
