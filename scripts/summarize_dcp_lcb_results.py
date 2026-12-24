#!/usr/bin/env python3
"""Validate and summarize the three-seed DCP-LCB controlled comparison."""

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

import summarize_qadv_floor_results as Q  # shared validated curve/telemetry helpers


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "residual/runs/study3/when_gate_dcp_lcb"
OUT = ROOT / "docs/figures/dcp_lcb"


def complete_run(seed: int) -> Path:
    valid = []
    for run in BASE.glob(f"RONLY-DCP-LCB050-FLOOR020-R0_s{seed}_*"):
        sf, cf = run / "status.json", run / "config.yaml"
        if not sf.is_file() or not cf.is_file():
            continue
        status, cfg = json.loads(sf.read_text()), yaml.safe_load(cf.read_text())
        timing = cfg.get("residual_timing", {})
        if (status.get("stopped") == "complete" and status.get("counters", {}).get("env_steps") == 600064
                and status.get("nonfinite") == 0 and status.get("termination_mismatch") == 0
                and 600000 in status.get("eval_points", [])
                and cfg.get("group") == "RONLY-DCP-LCB050-FLOOR020-R0" and cfg.get("seed") == seed
                and timing.get("mode") == "lcb" and timing.get("score_source") == "target"
                and timing.get("handoff_steps") == 100000 and timing.get("coverage_floor") == 0.2
                and timing.get("uncertainty_beta") == 0.5):
            valid.append(run)
    if not valid:
        raise FileNotFoundError(f"no valid complete DCP-LCB run for seed {seed}")
    return max(valid, key=lambda path: path.stat().st_mtime)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [complete_run(seed) for seed in range(1, 4)]
    curves = np.stack([Q.curve(run) for run in runs])
    rows = []
    for seed, (run, values) in enumerate(zip(runs, curves), 1):
        telemetry = [json.loads(line) for line in (run / "logs/m5_train.jsonl").read_text().splitlines()]
        post = [row for row in telemetry if row["env_steps"] >= 100000 and row.get("gate_handoff_active") == 1.0]
        trace_path = run / "eval/critic_gate_00600064.npz"
        with np.load(trace_path, allow_pickle=False) as trace:
            if float(trace["beta"]) != 0.5 or str(trace["mode"]) != "lcb":
                raise ValueError(f"invalid final DCP-LCB trace: {trace_path}")
            final_on = float(trace["on"].mean())
        best = int(np.argmax(values))
        rows.append({
            "seed": seed, "run_dir": str(run.relative_to(ROOT)), "final_success": float(values[-1]),
            "auc_0_600k": float(np.trapz(values, Q.POINTS) / 600000),
            "best_success": float(values[best]), "best_step": int(Q.POINTS[best]),
            "final_eval_on": final_on, "train_on_100k_600k": Q.weighted(post, "res_on"),
            "train_lcb_accept_100k_600k": Q.weighted(post, "gate_confident_on"),
            "train_coverage_sample_100k_600k": Q.weighted(post, "gate_coverage_sample"),
            "train_qadv_100k_600k": Q.weighted(post, "q_adv"),
            "train_qunc_100k_600k": Q.weighted(post, "q_unc"),
            "train_lcb_100k_600k": Q.weighted(post, "gate_score"),
        })
    metric_keys = [key for key in rows[0] if key not in ("seed", "run_dir", "best_step")]
    aggregate = {key: dict(zip(("mean", "sample_sd"), mean_sd([row[key] for row in rows])))
                 for key in metric_keys}
    payload = {"created_at": time.time(), "group": "RONLY-DCP-LCB050-FLOOR020-R0", "runs": rows,
               "aggregate": aggregate, "preregistered": {"handoff_steps": 100000, "score_source": "target",
               "mode": "lcb", "uncertainty_beta": 0.5, "coverage_floor": 0.2, "threshold": 0.0}}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (OUT / "per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (OUT / "training_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "eval_point", "success_strict", "run_dir"])
        writer.writeheader()
        for seed, (run, values) in enumerate(zip(runs, curves), 1):
            writer.writerows({"seed": seed, "eval_point": int(point), "success_strict": float(value),
                              "run_dir": str(run.relative_to(ROOT))}
                             for point, value in zip(Q.POINTS, values))

    progressive = np.stack([Q.curve(ROOT / rel) for rel in Q.PROGRESSIVE])
    floor_runs = [Q.complete_run(seed) for seed in range(1, 4)]
    floor_curves = np.stack([Q.curve(run) for run in floor_runs])
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    groups = ((progressive, "#0072B2", "Progressive baseline"),
              (floor_curves, "#E69F00", "Target-QADV + floor"),
              (curves, "#009E73", "DCP-LCB beta=0.5 + floor"))
    for values, color, label in groups:
        mean, sd = values.mean(0), values.std(0, ddof=1)
        ax.fill_between(Q.POINTS / 1000, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=color, alpha=0.14)
        ax.plot(Q.POINTS / 1000, mean, color=color, linewidth=2.5, marker="o", markersize=3.8,
                label=f"{label} (n=3)")
    ax.set_title("Does an uncertainty penalty improve the coverage-preserving QADV gate?")
    Q.style(ax); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.savefig(OUT / "comparison_600k.png", dpi=200); fig.savefig(OUT / "comparison_600k.pdf")
    plt.close(fig)

    pct = lambda value: f"{100 * value:.1f}%"  # noqa: E731
    lines = ["# DCP-LCB beta=0.5 + rejected-proposal coverage floor", "",
             "Controlled difference from T-QADV-FLOOR: score is mu - 0.5 sigma instead of mu; all other settings match.", "",
             "| Seed | Final | AUC | Best | Eval on | Train on | LCB accept | Coverage |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['seed']} | {pct(row['final_success'])} | {pct(row['auc_0_600k'])} | "
                     f"{pct(row['best_success'])} @{row['best_step']//1000}k | {pct(row['final_eval_on'])} | "
                     f"{pct(row['train_on_100k_600k'])} | {pct(row['train_lcb_accept_100k_600k'])} | "
                     f"{pct(row['train_coverage_sample_100k_600k'])} |")
    lines += ["", f"Final mean ± SD: **{pct(aggregate['final_success']['mean'])} ± "
              f"{pct(aggregate['final_success']['sample_sd'])}**.",
              f"AUC mean ± SD: **{pct(aggregate['auc_0_600k']['mean'])} ± "
              f"{pct(aggregate['auc_0_600k']['sample_sd'])}**.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines))

    results = ROOT / "RESULTS.md"; marker = "<!-- DCP_LCB_RESULTS_PENDING -->"
    if marker in results.read_text():
        a = aggregate
        generated = "\n".join([
            "### 15.3 Formal 結果（queue 自動回填）", "",
            "| Seed | Final | 0–600k AUC | Best | Final eval on | Train on | LCB accept | Coverage sample |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[f"| {r['seed']} | {pct(r['final_success'])} | {pct(r['auc_0_600k'])} | "
              f"{pct(r['best_success'])} @{r['best_step']//1000}k | {pct(r['final_eval_on'])} | "
              f"{pct(r['train_on_100k_600k'])} | {pct(r['train_lcb_accept_100k_600k'])} | "
              f"{pct(r['train_coverage_sample_100k_600k'])} |" for r in rows], "",
            f"Final 為 **{pct(a['final_success']['mean'])} ± {pct(a['final_success']['sample_sd'])}**；"
            f"AUC 為 **{pct(a['auc_0_600k']['mean'])} ± {pct(a['auc_0_600k']['sample_sd'])}**；"
            f"100k 後 LCB confident accept {pct(a['train_lcb_accept_100k_600k']['mean'])}，coverage 額外 "
            f"{pct(a['train_coverage_sample_100k_600k']['mean'])}，總 training on {pct(a['train_on_100k_600k']['mean'])}。",
            "", "完整 summary/CSV/curves：[`docs/figures/dcp_lcb/`](docs/figures/dcp_lcb/)。",
        ])
        results.write_text(results.read_text().replace(marker, generated, 1))
    print(f"wrote DCP-LCB summary and plots under {OUT}")


if __name__ == "__main__":
    main()
