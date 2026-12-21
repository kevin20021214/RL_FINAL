"""Residual-bound probe (2026-12-18, approved by the user after seed 1 collapsed to ~0%): no training, no critic.
The frozen base SmolVLA (base.json, zero noise) runs on the curve placements; at every 16-step chunk each env adds a random residual
r ~ Uniform(-1, 1)^5, scaled by the bound b (rad), to joints 0-4 of the 16 executed targets, gripper untouched: dsrl_x.apply_res, the
same function and the same place as in training. b = 0 is the base itself in the same session. Question answered: how much success and
grasping the base loses under random corrections of each size, i.e. which bound leaves room for the sparse reward to be found.
    scripts/gpu_isolate.sh <gpu> scripts/env_sim.sh python results/bench_bin1/probe_bound.py --out runs/bench_bin1/probe_bound [--bounds 0,0.05,0.1,0.2]
A bound whose eval file exists is skipped, so an interrupted probe can be started again with the same --out.
2026-12-21 (why-no-learning diagnosis): --mask pre_grasp|post_grasp adds the residual only before / after the grasp, --mode const
holds one random offset per episode, --repeats K runs each bound K times with different draws (probe_common.py). The default
configuration (all, random, 1 repeat) is the probe above, with the same directory names and random draws.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_common as P  # noqa: E402
import run_bin1 as RB  # noqa: E402  (its own path setup)
from bin1_common import ROOT  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--set", default="curve")
    p.add_argument("--bounds", default="0,0.05,0.1,0.2")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--limit", type=int, default=0, help="first n placements only (smoke test)")
    p.add_argument("--mask", choices=P.MASKS, default="all")
    p.add_argument("--mode", choices=P.MODES, default="random")
    p.add_argument("--repeats", type=int, default=1)
    a = p.parse_args()
    import bin1_conds

    out = ROOT / a.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    base = json.loads((HERE / "base.json").read_text())
    ckpt = Path(base["checkpoint"]).resolve()
    conds = bin1_conds.load(a.set)
    if a.limit:
        conds = conds[: a.limit]
    bounds = [float(x) for x in a.bounds.split(",")]
    S = RB.Session(f"probe_{out.name}", out / "status.json", {
        "command": "probe_bound", "checkpoint": str(ckpt), "model_sha256": RB.sha(ckpt / "model.safetensors"), "set": a.set, "n": len(conds),
        "set_sha256": bin1_conds.sha(a.set), "bounds": bounds, "seed": a.seed, "mask": a.mask, "mode": a.mode, "repeats": a.repeats, "start": time.time(), "stopped": None, "results": {},
        "code_sha256": RB.code_sha()})
    assert S.status["model_sha256"] == base["model_sha256"]

    def body(S):
        S.start(ckpt, out / "logs/vla_server.log", 0)
        D = S.D
        r = S.R.DSRLRonly(S.env, S.client, "R0", 0, str(out), device=S.env.device)
        assert not r.sac.actor.head.weight.any()
        cur = {}
        P.wrap_act(r, cur, S.R.X.apply_res, D.CH)
        obs, _ = S.env.reset()
        r._reset_all(obs)
        for k in range(a.repeats):
            for i, b in enumerate(bounds):
                name = P.run_name(b, a.mask, a.mode, k)
                d = out / name
                f = d / "eval/eval_00000000.json"
                if not f.exists():
                    for sub in ("eval", "logs"):
                        (d / sub).mkdir(parents=True, exist_ok=True)
                    cur.update(b=b, mask=a.mask, mode=a.mode, rng=P.rng_for(a.seed, i, a.mask, a.mode, k), dev=[], on=[0, 0], held=None)
                    r.run_dir = str(d)
                    t0 = time.time()
                    r.evaluate(conds, f"probe_{name}")
                    assert not cur["dev"] or max(cur["dev"]) <= b + 1e-5, max(cur["dev"])
                    json.dump({"max_abs_added": max(cur["dev"], default=0.0), "on_decisions": cur["on"], "wall_s": time.time() - t0},
                              open(d / "probe.json", "w"))
                summ = json.loads(f.read_text())["summary"]
                assert summ["termination_mismatch"] == 0, summ["termination_mismatch"]
                S.status["results"][name] = {k_: summ[k_] for k_ in ("success_strict", "wilson_ci", "success_legacy", "drop_rate", "bin_moved_rate",
                                                                      "stage_reach_rate", "n")}
                S.status["results"][name]["per_object"] = RB.per_object(f)
                S.put()
                print(f"[probe] {name}: strict {summ['success_strict']:.3f} stages {summ['stage_reach_rate']}", flush=True)

    S.run(body)


if __name__ == "__main__":
    main()
