#!/usr/bin/env python3
"""Validate, summarize, and plot the three-seed target-QADV coverage-floor arm."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "residual/runs/study3/when_gate_floor"
OUT = ROOT / "docs/figures/qadv_floor"
POINTS = np.arange(0, 600_001, 50_000)
PROGRESSIVE = [
    "residual/runs/study3/ronly/RONLY-R0_s1_20261129_112840",
    "residual/runs/study3/ronly/RONLY-R0_s2_20261129_130104",
    "residual/runs/study3/ronly/RONLY-R0_s3_20261130_180700_matrix_s3_a1",
]


def complete_run(seed: int) -> Path:
    valid = []
    for run in BASE.glob(f"RONLY-QADV-FLOOR020-R0_s{seed}_*"):
        status_file, config_file = run / "status.json", run / "config.yaml"
        if not status_file.is_file() or not config_file.is_file():
            continue
        status = json.loads(status_file.read_text())
        cfg = yaml.safe_load(config_file.read_text())
        timing = cfg.get("residual_timing", {})
        if (status.get("stopped") == "complete"
                and status.get("counters", {}).get("env_steps") == 600064
                and status.get("nonfinite") == 0 and status.get("termination_mismatch") == 0
                and 600000 in status.get("eval_points", [])
                and cfg.get("group") == "RONLY-QADV-FLOOR020-R0" and cfg.get("seed") == seed
                and timing.get("score_source") == "target" and timing.get("handoff_steps") == 100000
                and timing.get("coverage_floor") == 0.2):
            valid.append(run)
    if not valid:
        raise FileNotFoundError(f"no valid complete QADV-floor run for seed {seed}")
    return max(valid, key=lambda path: path.stat().st_mtime)


def curve(run: Path) -> np.ndarray:
    records = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
    records = [row for row in records if row["eval_point"] <= 600000]
    points = np.asarray([row["eval_point"] for row in records])
    if not np.array_equal(points, POINTS):
        raise ValueError(f"{run}: invalid eval grid {points.tolist()}")
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in records):
        raise ValueError(f"{run}: invalid eval record")
    return np.asarray([row["success_strict"] for row in records], dtype=float)


def weighted(rows: list[dict], key: str) -> float:
    usable = [row for row in rows if key in row]
    if not usable:
        raise ValueError(f"no telemetry for {key}")
    weights = np.asarray([row.get("chunks", 1) for row in usable], dtype=float)
    values = np.asarray([row[key] for row in usable], dtype=float)
    return float(np.average(values, weights=weights))


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def style(ax: plt.Axes) -> None:
    ax.set_xlim(0, 600); ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, 601, 100)); ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("Environment steps (k)"); ax.set_ylabel("Strict success")
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [complete_run(seed) for seed in range(1, 4)]
    curves = np.stack([curve(run) for run in runs])
    rows = []
    for seed, (run, values) in enumerate(zip(runs, curves), 1):
        telemetry = [json.loads(line) for line in (run / "logs/m5_train.jsonl").read_text().splitlines()]
        post = [row for row in telemetry if row["env_steps"] >= 100000 and row.get("gate_handoff_active") == 1.0]
        final_trace = run / "eval/critic_gate_00600064.npz"
        if not final_trace.is_file():
            raise FileNotFoundError(final_trace)
        with np.load(final_trace, allow_pickle=False) as trace:
            final_on = float(trace["on"].mean())
        best_idx = int(np.argmax(values))
        rows.append({
            "seed": seed, "run_dir": str(run.relative_to(ROOT)), "final_success": float(values[-1]),
            "auc_0_600k": float(np.trapz(values, POINTS) / 600000),
            "best_success": float(values[best_idx]), "best_step": int(POINTS[best_idx]),
            "final_eval_on": final_on, "train_on_100k_600k": weighted(post, "res_on"),
            "train_confident_on_100k_600k": weighted(post, "gate_confident_on"),
            "train_coverage_sample_100k_600k": weighted(post, "gate_coverage_sample"),
        })

    keys = ["final_success", "auc_0_600k", "best_success", "final_eval_on",
            "train_on_100k_600k", "train_confident_on_100k_600k", "train_coverage_sample_100k_600k"]
    aggregate = {key: dict(zip(("mean", "sample_sd"), mean_sd([row[key] for row in rows]))) for key in keys}
    payload = {"created_at": time.time(), "group": "RONLY-QADV-FLOOR020-R0", "runs": rows,
               "aggregate": aggregate, "preregistered": {"handoff_steps": 100000,
               "score_source": "target", "coverage_floor": 0.2, "threshold": 0.0}}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (OUT / "per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (OUT / "training_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "eval_point", "success_strict", "run_dir"])
        writer.writeheader()
        for seed, (run, values) in enumerate(zip(runs, curves), 1):
            writer.writerows({"seed": seed, "eval_point": int(point), "success_strict": float(value),
                              "run_dir": str(run.relative_to(ROOT))}
                             for point, value in zip(POINTS, values))

    progressive = np.stack([curve(ROOT / rel) for rel in PROGRESSIVE])
    fig, ax = plt.subplots(figsize=(7.8, 5.0), constrained_layout=True)
    for values, color, label in ((progressive, "#0072B2", "Progressive baseline"),
                                 (curves, "#E69F00", "Target-QADV + 20% rejected coverage")):
        mean, sd = values.mean(0), values.std(0, ddof=1)
        ax.fill_between(POINTS / 1000, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=color, alpha=0.16)
        ax.plot(POINTS / 1000, mean, color=color, linewidth=2.6, marker="o", markersize=4,
                label=f"{label} (n=3)")
    ax.set_title("Does delayed target-QADV with a coverage floor improve training?")
    style(ax); ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUT / "comparison_600k.png", dpi=200); fig.savefig(OUT / "comparison_600k.pdf")
    plt.close(fig)

    pct = lambda value: f"{100 * value:.1f}%"  # noqa: E731
    lines = ["# Target-QADV + rejected-proposal coverage floor", "",
             "Formal setting: 100k progressive handoff, Polyak target critic QADV > 0, training-only floor 0.20.", "",
             "| Seed | Final | 0–600k AUC | Best | Final eval on | Train on | Confident | Coverage |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['seed']} | {pct(row['final_success'])} | {pct(row['auc_0_600k'])} | "
                     f"{pct(row['best_success'])} @{row['best_step'] // 1000}k | {pct(row['final_eval_on'])} | "
                     f"{pct(row['train_on_100k_600k'])} | {pct(row['train_confident_on_100k_600k'])} | "
                     f"{pct(row['train_coverage_sample_100k_600k'])} |")
    lines += ["", f"Final mean ± SD: **{pct(aggregate['final_success']['mean'])} ± "
              f"{pct(aggregate['final_success']['sample_sd'])}**.",
              f"AUC mean ± SD: **{pct(aggregate['auc_0_600k']['mean'])} ± "
              f"{pct(aggregate['auc_0_600k']['sample_sd'])}**.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines))

    result_file = ROOT / "RESULTS.md"
    marker = "<!-- QADV_FLOOR_RESULTS_PENDING -->"
    if marker in result_file.read_text():
        a = aggregate
        generated = "\n".join([
            "### 14.5 Formal 結果（queue 自動回填）", "",
            "| Seed | Final | 0–600k AUC | Best | Final eval on | 100k–600k train on | Confident | Coverage sample |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[f"| {r['seed']} | {pct(r['final_success'])} | {pct(r['auc_0_600k'])} | "
              f"{pct(r['best_success'])} @{r['best_step'] // 1000}k | {pct(r['final_eval_on'])} | "
              f"{pct(r['train_on_100k_600k'])} | {pct(r['train_confident_on_100k_600k'])} | "
              f"{pct(r['train_coverage_sample_100k_600k'])} |" for r in rows], "",
            f"三-seed final 為 **{pct(a['final_success']['mean'])} ± {pct(a['final_success']['sample_sd'])}**，"
            f"AUC 為 **{pct(a['auc_0_600k']['mean'])} ± {pct(a['auc_0_600k']['sample_sd'])}**。"
            f"100k 後 confident gate 本身接受 {pct(a['train_confident_on_100k_600k']['mean'])}，coverage floor "
            f"額外打開 {pct(a['train_coverage_sample_100k_600k']['mean'])} decisions，最後 training on-rate "
            f"為 {pct(a['train_on_100k_600k']['mean'])}。", "",
            "完整 summary、CSV 與曲線：[`docs/figures/qadv_floor/`](docs/figures/qadv_floor/)。",
        ])
        result_file.write_text(result_file.read_text().replace(marker, generated, 1))
    print(f"wrote QADV-floor summary and plots under {OUT}")


if __name__ == "__main__":
    main()
