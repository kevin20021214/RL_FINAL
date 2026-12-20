"""Residual-bound probe (2026-12-18, approved by the user after seed 1 collapsed to ~0%): no training, no critic.
The frozen base SmolVLA (base.json, zero noise) runs on the curve placements; at every 16-step chunk each env adds a random residual
r ~ Uniform(-1, 1)^5, scaled by the bound b (rad), to joints 0-4 of the 16 executed targets, gripper untouched: dsrl_x.apply_res, the
same function and the same place as in training. b = 0 is the base itself in the same session. Question answered: how much success and
grasping the base loses under random corrections of each size, i.e. which bound leaves room for the sparse reward to be found.
    scripts/gpu_isolate.sh <gpu> scripts/env_sim.sh python results/bench_bin1/probe_bound.py --out runs/bench_bin1/probe_bound [--bounds 0,0.05,0.1,0.2]
A bound whose eval file exists is skipped, so an interrupted probe can be started again with the same --out.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_bin1 as RB  # noqa: E402  (its own path setup)
from bin1_common import ROOT  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--set", default="curve")
    p.add_argument("--bounds", default="0,0.05,0.1,0.2")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--limit", type=int, default=0, help="first n placements only (smoke test)")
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
        "set_sha256": bin1_conds.sha(a.set), "bounds": bounds, "seed": a.seed, "start": time.time(), "stopped": None, "results": {},
        "code_sha256": RB.code_sha()})
    assert S.status["model_sha256"] == base["model_sha256"]

    def body(S):
        import numpy as np
        import torch

        S.start(ckpt, out / "logs/vla_server.log", 0)
        D = S.D
        r = S.R.DSRLRonly(S.env, S.client, "R0", 0, str(out), device=S.env.device)
        assert not r.sac.actor.head.weight.any()
        act, cur = r._act, {}

        def noisy(img, q, low, deterministic, during=None):
            feat, a_, ex = act(img, q, low, deterministic, during)
            raw = ex.cpu().numpy()
            if cur["b"] > 0:
                rr = cur["rng"].uniform(-1.0, 1.0, (len(raw), 5))
                ex2 = S.R.X.apply_res(raw, rr, cur["b"], np.ones(len(raw), bool), D.CH)
                cur["dev"].append(float(np.abs(ex2[:, :D.CH, :5] - raw[:, :D.CH, :5]).max()))
                ex = torch.from_numpy(ex2).to(ex.device)
            return feat, a_, ex

        r._act = noisy
        obs, _ = S.env.reset()
        r._reset_all(obs)
        for i, b in enumerate(bounds):
            d = out / f"b{b:.3f}"
            f = d / "eval/eval_00000000.json"
            if not f.exists():
                for sub in ("eval", "logs"):
                    (d / sub).mkdir(parents=True, exist_ok=True)
                cur.update(b=b, rng=np.random.default_rng([a.seed, i]), dev=[])
                r.run_dir = str(d)
                t0 = time.time()
                r.evaluate(conds, f"probe_b{b:.3f}")
                assert not cur["dev"] or max(cur["dev"]) <= b + 1e-5, max(cur["dev"])
                json.dump({"max_abs_added": max(cur["dev"], default=0.0), "wall_s": time.time() - t0}, open(d / "probe.json", "w"))
            summ = json.loads(f.read_text())["summary"]
            assert summ["termination_mismatch"] == 0, summ["termination_mismatch"]
            S.status["results"][f"{b:.3f}"] = {k: summ[k] for k in ("success_strict", "wilson_ci", "success_legacy", "drop_rate", "bin_moved_rate",
                                                                    "stage_reach_rate", "n")}
            S.status["results"][f"{b:.3f}"]["per_object"] = RB.per_object(f)
            S.put()
            print(f"[probe] b {b:.3f}: strict {summ['success_strict']:.3f} stages {summ['stage_reach_rate']}", flush=True)

    S.run(body)


if __name__ == "__main__":
    main()
