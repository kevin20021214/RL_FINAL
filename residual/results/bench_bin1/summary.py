"""Numbers of the finished runs for go_nogo.py and the report. Pure reading, no simulator."""
import json
import os

import numpy as np

from bin1_common import OBJECTS, ROOT

R = ROOT / "runs/bench_bin1"
# residual bound of the runs read: "" = the When-gate 0.20 rad (train/, final/, go.json); "_a005" = 0.05 rad (train_a005/, final_a005/, go_a005.json),
# chosen after the bound probe of 2026-12-18 (probe_bound.py). run_queue.py --alpha sets BIN1_TAG for the CPU steps it starts.
TAG = os.environ.get("BIN1_TAG", "")
TRAIN, FINAL, GO = f"train{TAG}", f"final{TAG}", f"go{TAG}.json"
ARMS = ("progressive", "critic-value-target-floor", "critic-lcb-target-floor")
TOTAL, HANDOFF = 1_000_000, 100_000


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def curve(run):
    """[(env steps, success)] of the 64-placement evaluations, and the normalised area under it over 0..1M."""
    e = [(r["env_steps"], r["success_strict"]) for r in rows(run / "logs/eval.jsonl")]
    x, y = (np.array(v, float) for v in zip(*e))
    return x, y, float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum() / (x[-1] - x[0]))


def train_gate(run):
    """Mean over the training records after the hand-off. res_on includes the 20 % coverage samples; confident is the critic's own choice.
    m5_train.jsonl is not cut back on a resume, so a step logged twice counts once (the later line)."""
    d = {r["env_steps"]: r for r in rows(run / "logs/m5_train.jsonl") if r["env_steps"] > HANDOFF}
    f = lambda k: float(np.mean([r[k] for r in d.values()])) if d and all(k in r for r in d.values()) else None  # noqa: E731
    return {"on": f("res_on"), "confident": f("gate_confident_on")}


def eval_gate(d, step):
    """Share of decisions with the residual executed, over the decisions of the scored episodes only (an env that finishes early keeps running)."""
    z = np.load(d / f"eval/critic_gate_{step:08d}.npz")
    ep = json.loads((d / f"eval/eval_{step:08d}.json").read_text())["episodes"]
    on, n = z["on"], z["on"].shape[1]
    # decisions of one batch of n placements: as many as its longest episode needs
    k, tot, hit = 0, 0, 0
    for b in range(0, len(ep), n):
        L = [-(-e["length"] // 16) for e in ep[b: b + n]]
        for i, c in enumerate(L):
            hit, tot = hit + int(on[k: k + c, i].sum()), tot + c
        k += max(L)
    assert k == len(on), (k, len(on))
    return hit / tot


def final(arm, seed):
    d = R / f"{FINAL}/{arm}_s{seed}"
    s = json.loads((d / "status.json").read_text())
    assert s["stopped"] == "complete", d
    out = {g: {"success": v["summary"]["success_strict"], "ci": v["summary"]["wilson_ci"], "instant": v["summary"]["success_legacy"],
               "mismatch": v["summary"]["termination_mismatch"], "per_object": v["per_object"], "on": eval_gate(d / g, s["step"])} for g, v in s["gates"].items()}
    if "own" not in out:
        out["own"] = out["always"]
    return out


def base():
    s = json.loads((R / "base/test/status.json").read_text())
    assert s["stopped"] == "complete" and s["set"] == "test"
    return {"success": s["summary"]["success_strict"], "ci": s["summary"]["wilson_ci"], "per_object": {o: s["per_object"][o] for o in OBJECTS}}


def run_status(arm, seed):
    return json.loads((R / f"{TRAIN}/{arm}_s{seed}/status.json").read_text())
