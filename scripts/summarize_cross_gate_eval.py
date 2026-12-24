#!/usr/bin/env python3
"""Summarize completed cross-gate evaluation artifacts."""

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

GATES = ("always", "qadv_m010", "qadv_000", "qadv_p005", "unc050")
GROUP_ORDER = ("RONLY-R0", "RONLY-QADV-R0", "RONLY-UNC050-R0")
STEP = 600064


def mean_sd(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values}


def pct(value):
    return f"{100 * value:.1f}%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    rows, placements = [], []
    for policy_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        status_path = policy_dir / "status.json"
        if not status_path.is_file():
            continue
        status = json.loads(status_path.read_text())
        if status.get("stopped") != "complete":
            raise ValueError(f"incomplete policy: {policy_dir}")
        group, seed, policy = status["source_group"], int(status["seed"]), status["policy_name"]
        for gate in GATES:
            gate_dir = policy_dir / gate
            artifact = gate_dir / "eval" / f"critic_gate_{STEP:08d}.npz"
            eval_path = gate_dir / "eval" / f"eval_{STEP:08d}.json"
            z, ev = np.load(artifact, allow_pickle=False), json.loads(eval_path.read_text())
            summary = ev["summary"]
            row = {"source_group": group, "policy": policy, "seed": seed, "gate": gate,
                   "success_strict": summary["success_strict"], "successes": int(round(summary["success_strict"] * summary["n"])),
                   "n": summary["n"], "wilson_lo": summary["wilson_ci"][0], "wilson_hi": summary["wilson_ci"][1],
                   "gate_on": float(np.mean(z["on"])), "q_adv": float(np.mean(z["q_adv"])),
                   "q_unc": float(np.mean(z["q_unc"])), "drop_rate": summary["drop_rate"],
                   "mean_length": summary["mean_length"], "termination_mismatch": summary["termination_mismatch"],
                   "run_dir": str(policy_dir)}
            rows.append(row)
            for episode in ev["episodes"]:
                placements.append({"source_group": group, "policy": policy, "seed": seed, "gate": gate,
                                   "cond": episode["cond"], "success": int(episode["outcome"] == "strict"),
                                   "outcome": episode["outcome"], "length": episode["length"],
                                   "max_stage": max(s for _, s in episode["stages"])})

    expected = {(g, s, gate) for g in GROUP_ORDER for s in (1, 2, 3) for gate in GATES}
    got = {(r["source_group"], r["seed"], r["gate"]) for r in rows}
    if got != expected:
        raise ValueError(f"matrix mismatch missing={sorted(expected-got)} extra={sorted(got-expected)}")
    if any(r["n"] != 120 or r["termination_mismatch"] for r in rows):
        raise ValueError("invalid evaluation count or termination mismatch")

    grouped = {}
    for group in GROUP_ORDER:
        grouped[group] = {}
        for gate in GATES:
            rr = sorted((r for r in rows if r["source_group"] == group and r["gate"] == gate), key=lambda x: x["seed"])
            grouped[group][gate] = {
                "success": mean_sd([r["success_strict"] for r in rr]),
                "gate_on": mean_sd([r["gate_on"] for r in rr]),
                "paired_delta_vs_always": [r["success_strict"] - next(
                    x["success_strict"] for x in rows if x["source_group"] == group and x["seed"] == r["seed"] and
                    x["gate"] == "always") for r in rr],
            }

    with (root / "per_policy_gate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with (root / "per_condition.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(placements[0]))
        w.writeheader(); w.writerows(placements)
    payload = {"created_at": time.time(), "step": STEP, "gates": list(GATES), "groups": grouped, "runs": rows}
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Cross-gate evaluation results", "",
        "All cells use the same final 600,064-step policy/critic checkpoint and the same 120 conditions.",
        "Values are mean ± sample SD over seeds 1–3. This is evaluation-only; no weights were updated.", "",
        "## Strict success / actual gate-on rate", "",
        "| Trained policy | Always | QADV > -0.01 | QADV > 0 | QADV > 0.005 | UNC > 0.05 |", "|---|---:|---:|---:|---:|---:|",
    ]
    for group in GROUP_ORDER:
        cells=[]
        for gate in GATES:
            cell=grouped[group][gate]
            cells.append(f"{pct(cell['success']['mean'])} ± {pct(cell['success']['sd'])} / on {pct(cell['gate_on']['mean'])}")
        lines.append("| " + group + " | " + " | ".join(cells) + " |")
    lines += ["", "## Seed-paired success difference versus Always", "",
              "| Trained policy | QADV > -0.01 | QADV > 0 | QADV > 0.005 | UNC > 0.05 |", "|---|---:|---:|---:|---:|"]
    for group in GROUP_ORDER:
        cells=[]
        for gate in GATES[1:]:
            d=grouped[group][gate]["paired_delta_vs_always"]
            cells.append(f"{100*statistics.mean(d):+.1f} pp ({', '.join(f'{100*x:+.1f}' for x in d)})")
        lines.append("| " + group + " | " + " | ".join(cells) + " |")
    lines += ["", "Artifacts: `summary.json`, `per_policy_gate.csv`, and condition-paired `per_condition.csv`.", ""]
    (root / "SUMMARY.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
