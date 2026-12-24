#!/usr/bin/env python3
"""Validate and summarize a completed 1M x 5 gate scale-up."""

from __future__ import annotations

import argparse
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
POINTS = np.arange(0, 1_000_001, 50_000)
PROGRESSIVE = [
    "residual/runs/study3/ronly/RONLY-R0_s1_20261129_112840",
    "residual/runs/study3/ronly/RONLY-R0_s2_20261129_130104",
    "residual/runs/study3/ronly/RONLY-R0_s3_20261130_180700_matrix_s3_a1",
]
ARMS = {
    "qadv_floor": {
        "base": "residual/runs/study3/when_gate_floor",
        "out": "docs/figures/qadv_floor",
        "prefix": "RONLY-QADV-FLOOR020-R0",
        "label": "Target-QADV + floor",
        "color": "#E69F00",
        "accept_key": "gate_confident_on",
        "accept_name": "QADV accept",
        "marker": "<!-- QADV_FLOOR_1M5_PENDING -->",
    },
    "dcp_lcb": {
        "base": "residual/runs/study3/when_gate_dcp_lcb",
        "out": "docs/figures/dcp_lcb",
        "prefix": "RONLY-DCP-LCB050-FLOOR020-R0",
        "label": "DCP-LCB beta=0.5 + floor",
        "color": "#009E73",
        "accept_key": "gate_confident_on",
        "accept_name": "LCB accept",
        "marker": "<!-- DCP_LCB_1M5_PENDING -->",
    },
}


def valid_config(cfg: dict, arm: str, seed: int) -> bool:
    spec = ARMS[arm]
    timing = cfg.get("residual_timing", {})
    common = (
        cfg.get("group") == spec["prefix"]
        and cfg.get("seed") == seed
        and timing.get("score_source") == "target"
        and timing.get("handoff_steps") == 100_000
        and timing.get("coverage_floor") == 0.2
    )
    if arm == "dcp_lcb":
        return common and timing.get("mode") == "lcb" and timing.get("uncertainty_beta") == 0.5
    return common


def complete_run(arm: str, seed: int) -> Path:
    spec = ARMS[arm]
    candidates = []
    base = ROOT / spec["base"]
    for run in base.glob(f"{spec['prefix']}_s{seed}_*"):
        status_file, config_file = run / "status.json", run / "config.yaml"
        if not status_file.is_file() or not config_file.is_file():
            continue
        status = json.loads(status_file.read_text())
        cfg = yaml.safe_load(config_file.read_text())
        if (
            status.get("stopped") == "complete"
            and status.get("counters", {}).get("env_steps", 0) >= 1_000_000
            and status.get("nonfinite") == 0
            and status.get("termination_mismatch") == 0
            and 1_000_000 in status.get("eval_points", [])
            and valid_config(cfg, arm, seed)
        ):
            candidates.append(run)
    if not candidates:
        raise FileNotFoundError(f"no valid complete 1M {arm} run for seed {seed}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def eval_records(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
    by_point = {row["eval_point"]: row for row in rows if row["eval_point"] <= 1_000_000}
    if sorted(by_point) != POINTS.tolist():
        raise ValueError(f"{run}: invalid 1M eval grid {sorted(by_point)}")
    selected = [by_point[int(point)] for point in POINTS]
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in selected):
        raise ValueError(f"{run}: invalid evaluation record")
    return selected


def curve(run: Path) -> np.ndarray:
    return np.asarray([row["success_strict"] for row in eval_records(run)], dtype=float)


def weighted(rows: list[dict], key: str) -> float:
    usable = [row for row in rows if key in row]
    if not usable:
        raise ValueError(f"no telemetry for {key}")
    weights = np.asarray([row.get("chunks", 1) for row in usable], dtype=float)
    values = np.asarray([row[key] for row in usable], dtype=float)
    return float(np.average(values, weights=weights))


def aggregate(rows: list[dict], keys: list[str]) -> dict:
    return {
        key: {
            "mean": statistics.mean(row[key] for row in rows),
            "sample_sd": statistics.stdev(row[key] for row in rows),
        }
        for key in keys
    }


def arm_curves(arm: str) -> np.ndarray:
    return np.stack([curve(complete_run(arm, seed)) for seed in range(1, 6)])


def plot(arm: str, values: np.ndarray, out: Path) -> None:
    spec = ARMS[arm]
    fig, ax = plt.subplots(figsize=(8.4, 5.3), constrained_layout=True)
    for index, seed_curve in enumerate(values, 1):
        ax.plot(POINTS / 1000, seed_curve, color=spec["color"], alpha=0.23,
                linewidth=1.0, label="individual seed" if index == 1 else None)
    groups = [(values, spec["color"], spec["label"], 5)]
    progressive = np.stack([curve(ROOT / rel) for rel in PROGRESSIVE])
    groups.insert(0, (progressive, "#0072B2", "Progressive baseline", 3))
    if arm == "dcp_lcb":
        groups.insert(1, (arm_curves("qadv_floor"), ARMS["qadv_floor"]["color"],
                          ARMS["qadv_floor"]["label"], 5))
    for group, color, label, n in groups:
        mean, sd = group.mean(0), group.std(0, ddof=1)
        ax.fill_between(POINTS / 1000, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=color, alpha=0.13)
        ax.plot(POINTS / 1000, mean, color=color, linewidth=2.5, marker="o", markersize=3.3,
                label=f"{label} mean +/- SD (n={n})")
    ax.set(xlim=(0, 1000), ylim=(0, 1), xlabel="Environment steps (k)", ylabel="Strict success",
           title=f"1M-step training: {spec['label']} (5 seeds)")
    ax.set_xticks(np.arange(0, 1001, 100)); ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "comparison_1m_5seeds.png", dpi=200)
    fig.savefig(out / "comparison_1m_5seeds.pdf")
    plt.close(fig)


def update_results(arm: str, rows: list[dict], stats: dict) -> None:
    spec = ARMS[arm]
    pct = lambda value: f"{100 * value:.1f}%"  # noqa: E731
    table = [
        "| Seed | 1M final | 0-1M AUC | Best | 1M eval on | 100k-1M train on | "
        f"{spec['accept_name']} | Coverage |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        table.append(
            f"| {row['seed']} | {pct(row['final_success'])} | {pct(row['auc_0_1m'])} | "
            f"{pct(row['best_success'])} @{row['best_step']//1000}k | {pct(row['final_eval_on'])} | "
            f"{pct(row['train_on_100k_1m'])} | {pct(row['train_accept_100k_1m'])} | "
            f"{pct(row['train_coverage_100k_1m'])} |"
        )
    table += [
        "",
        f"1M final = **{pct(stats['final_success']['mean'])} +/- "
        f"{pct(stats['final_success']['sample_sd'])}**；0-1M AUC = "
        f"**{pct(stats['auc_0_1m']['mean'])} +/- {pct(stats['auc_0_1m']['sample_sd'])}**。"
        f"完整 CSV、JSON 與曲線位於 [`{spec['out']}/`]({spec['out']}/)。",
    ]
    path = ROOT / "RESULTS.md"
    content = path.read_text()
    if spec["marker"] not in content:
        raise ValueError(f"RESULTS.md marker missing: {spec['marker']}")
    path.write_text(content.replace(spec["marker"], "\n".join(table), 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    args = parser.parse_args()
    arm, spec = args.arm, ARMS[args.arm]
    out = ROOT / spec["out"]; out.mkdir(parents=True, exist_ok=True)
    runs = [complete_run(arm, seed) for seed in range(1, 6)]
    curves = np.stack([curve(run) for run in runs])
    rows = []
    for seed, run, values in zip(range(1, 6), runs, curves):
        telemetry = [json.loads(line) for line in (run / "logs/m5_train.jsonl").read_text().splitlines()]
        post = [row for row in telemetry if 100_000 <= row["env_steps"] <= 1_000_192
                and row.get("gate_handoff_active") == 1.0]
        final_record = eval_records(run)[-1]
        trace_path = run / "eval" / f"critic_gate_{final_record['env_steps']:08d}.npz"
        if not trace_path.is_file():
            raise FileNotFoundError(trace_path)
        with np.load(trace_path, allow_pickle=False) as trace:
            final_on = float(trace["on"].mean())
            if arm == "dcp_lcb" and (str(trace["mode"]) != "lcb" or float(trace["beta"]) != 0.5):
                raise ValueError(f"invalid DCP-LCB trace: {trace_path}")
        best = int(np.argmax(values))
        rows.append({
            "seed": seed, "run_dir": str(run.relative_to(ROOT)),
            "final_success": float(values[-1]),
            "auc_0_1m": float(np.trapz(values, POINTS) / 1_000_000),
            "best_success": float(values[best]), "best_step": int(POINTS[best]),
            "final_eval_on": final_on,
            "train_on_100k_1m": weighted(post, "res_on"),
            "train_accept_100k_1m": weighted(post, spec["accept_key"]),
            "train_coverage_100k_1m": weighted(post, "gate_coverage_sample"),
        })
    metric_keys = ["final_success", "auc_0_1m", "best_success", "final_eval_on",
                   "train_on_100k_1m", "train_accept_100k_1m", "train_coverage_100k_1m"]
    stats = aggregate(rows, metric_keys)
    payload = {"created_at": time.time(), "protocol": "1M_steps_x_5_seeds", "arm": arm,
               "group": spec["prefix"], "runs": rows, "aggregate": stats,
               "fixed_settings": {"handoff_steps": 100_000, "score_source": "target",
                                  "coverage_floor": 0.2, "uncertainty_beta": 0.5 if arm == "dcp_lcb" else None}}
    (out / "summary_1m_5seeds.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (out / "per_seed_1m_5seeds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (out / "training_curves_1m_5seeds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "eval_point", "success_strict", "run_dir"])
        writer.writeheader()
        for seed, run, values in zip(range(1, 6), runs, curves):
            writer.writerows({"seed": seed, "eval_point": int(point), "success_strict": float(value),
                              "run_dir": str(run.relative_to(ROOT))}
                             for point, value in zip(POINTS, values))
    plot(arm, curves, out)
    pct = lambda value: f"{100 * value:.1f}%"  # noqa: E731
    summary = [f"# {spec['label']}: 1M steps x 5 seeds", "", "Fixed final checkpoint is primary; best is diagnostic only.", "",
               f"Final: **{pct(stats['final_success']['mean'])} +/- {pct(stats['final_success']['sample_sd'])}**.",
               f"AUC: **{pct(stats['auc_0_1m']['mean'])} +/- {pct(stats['auc_0_1m']['sample_sd'])}**.", ""]
    (out / "SUMMARY_1M_5SEEDS.md").write_text("\n".join(summary))
    update_results(arm, rows, stats)
    print(f"validated and summarized {arm}: 1M x 5 under {out}")


if __name__ == "__main__":
    main()
