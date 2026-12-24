#!/usr/bin/env python3
"""Summarize always-residual versus frozen-QADV evaluation for five policies."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np


STEP = 600064
GATES = ("always", "frozen_qadv_000")


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "residual/runs/study3/frozen_score_gate_ablation"
    rows, conditions = [], []
    for seed in range(1, 6):
        policy = f"RONLY-QADV-FSC1M-R0_s{seed}"
        policy_dir = root / policy
        status = json.loads((policy_dir / "status.json").read_text())
        if status.get("stopped") != "complete" or status.get("gate_set") != "frozen_ablation":
            raise ValueError(f"incomplete policy: {policy_dir}")
        for gate in GATES:
            gate_dir = policy_dir / gate
            artifact = gate_dir / "eval" / f"critic_gate_{STEP:08d}.npz"
            ev = json.loads((gate_dir / "eval" / f"eval_{STEP:08d}.json").read_text())
            summary = ev["summary"]
            with np.load(artifact, allow_pickle=False) as trace:
                gate_on = float(trace["on"].mean())
                q_adv = float(trace["q_adv"].mean())
            rows.append({"policy": policy, "seed": seed, "gate": gate,
                         "success_strict": summary["success_strict"],
                         "successes": int(round(summary["success_strict"] * summary["n"])),
                         "n": summary["n"], "gate_on": gate_on, "q_adv": q_adv,
                         "drop_rate": summary["drop_rate"], "mean_length": summary["mean_length"],
                         "termination_mismatch": summary["termination_mismatch"],
                         "eval_order": status["gate_order"].index(gate)})
            for episode in ev["episodes"]:
                conditions.append({"policy": policy, "seed": seed, "gate": gate,
                                   "cond": episode["cond"],
                                   "success": int(episode["outcome"] == "strict"),
                                   "outcome": episode["outcome"], "length": episode["length"]})

    if len(rows) != 10 or any(r["n"] != 120 or r["termination_mismatch"] for r in rows):
        raise ValueError("invalid evaluation matrix")
    by_gate = {}
    for gate in GATES:
        selected = sorted((row for row in rows if row["gate"] == gate), key=lambda row: row["seed"])
        success_mean, success_sd = mean_sd([row["success_strict"] for row in selected])
        on_mean, on_sd = mean_sd([row["gate_on"] for row in selected])
        by_gate[gate] = {"success_mean": success_mean, "success_sd": success_sd,
                         "gate_on_mean": on_mean, "gate_on_sd": on_sd,
                         "success_by_seed": [row["success_strict"] for row in selected],
                         "gate_on_by_seed": [row["gate_on"] for row in selected]}

    always = {row["seed"]: row for row in rows if row["gate"] == "always"}
    gated = {row["seed"]: row for row in rows if row["gate"] == "frozen_qadv_000"}
    deltas = [gated[seed]["success_strict"] - always[seed]["success_strict"] for seed in range(1, 6)]
    paired = {(row["seed"], row["cond"]): row for row in conditions if row["gate"] == "always"}
    gains = losses = 0
    for row in (row for row in conditions if row["gate"] == "frozen_qadv_000"):
        baseline = paired[(row["seed"], row["cond"])]["success"]
        gains += row["success"] > baseline
        losses += row["success"] < baseline

    with (root / "per_policy_gate.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (root / "per_condition.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(conditions[0]))
        writer.writeheader(); writer.writerows(conditions)
    payload = {"created_at": time.time(), "step": STEP, "gates": list(GATES), "by_gate": by_gate,
               "paired_delta_gated_minus_always": deltas, "condition_gains": gains,
               "condition_losses": losses, "runs": rows}
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    pct = lambda value: f"{100 * value:.1f}%"  # noqa: E731
    lines = [
        "# Frozen-scoring-critic deployment ablation", "",
        "Same five final 600,064-step actors are evaluated on the same 120 conditions.",
        "`always` means no critic gate (always execute residual); `frozen_qadv_000` uses the pinned gate-only critic.",
        "Evaluation order is counterbalanced by seed. No weights or replay are updated.", "",
        "| Gate | Strict success (mean ± sample SD) | Actual residual-on |", "|---|---:|---:|",
        f"| Always residual | {pct(by_gate['always']['success_mean'])} ± {pct(by_gate['always']['success_sd'])} | "
        f"{pct(by_gate['always']['gate_on_mean'])} |",
        f"| Frozen QADV > 0 | {pct(by_gate['frozen_qadv_000']['success_mean'])} ± "
        f"{pct(by_gate['frozen_qadv_000']['success_sd'])} | {pct(by_gate['frozen_qadv_000']['gate_on_mean'])} |", "",
        "Seed-paired gated − always differences: " + ", ".join(f"{100 * value:+.1f} pp" for value in deltas) + ".",
        f"Mean paired difference: {100 * statistics.mean(deltas):+.1f} pp.",
        f"Across 600 seed-condition pairs: {gains} fail→success, {losses} success→fail.", "",
        "Artifacts: `summary.json`, `per_policy_gate.csv`, and `per_condition.csv`.", "",
    ]
    (root / "SUMMARY.md").write_text("\n".join(lines))

    # Replace only the preregistered pending marker; this keeps the long-lived
    # experiment record synchronized without touching any other prose.
    results_path = Path(__file__).resolve().parents[1] / "RESULTS.md"
    pending = "本節數值在 queue 完成前保持 pending，避免用部分 seeds 下結論。"
    if results_path.is_file() and pending in results_path.read_text():
        per_seed = []
        for seed in range(1, 6):
            a, g = always[seed], gated[seed]
            per_seed.append(
                f"| {seed} | {pct(a['success_strict'])} | {pct(g['success_strict'])} | "
                f"{100 * (g['success_strict'] - a['success_strict']):+.1f} pp | "
                f"{pct(g['gate_on'])} |"
            )
        mean_delta = statistics.mean(deltas)
        direction = (
            "平均方向支持部署時使用 frozen critic gate，但 n=5 且仍是 development conditions，不能當作 held-out 結論。"
            if mean_delta > 0 else
            "平均方向不支持部署時使用這個 frozen critic gate；固定 scorer 的拒絕沒有轉化為較高成功率。"
            if mean_delta < 0 else
            "平均成功率相同；需要看 condition gains/losses 與 intervention reduction，而不能宣稱 gate 改善成功率。"
        )
        generated = "\n".join([
            "### 13.1 結果（queue 自動回填）", "",
            "| Seed | Always residual | Frozen QADV > 0 | Gated − always | Gated residual-on |",
            "|---:|---:|---:|---:|---:|", *per_seed, "",
            f"五-seed mean ± sample SD：always `{pct(by_gate['always']['success_mean'])} ± "
            f"{pct(by_gate['always']['success_sd'])}`；frozen QADV `{pct(by_gate['frozen_qadv_000']['success_mean'])} ± "
            f"{pct(by_gate['frozen_qadv_000']['success_sd'])}`；paired mean difference `{100 * mean_delta:+.1f} pp`。",
            f"Frozen gate 的 actual residual-on 為 `{pct(by_gate['frozen_qadv_000']['gate_on_mean'])} ± "
            f"{pct(by_gate['frozen_qadv_000']['gate_on_sd'])}`；600 個 matched seed-condition pairs 中有 "
            f"{gains} 個 fail→success、{losses} 個 success→fail。", "",
            direction,
        ])
        results_path.write_text(results_path.read_text().replace(pending, generated, 1))
    print(f"wrote frozen-score gate ablation summary under {root}")


if __name__ == "__main__":
    main()
