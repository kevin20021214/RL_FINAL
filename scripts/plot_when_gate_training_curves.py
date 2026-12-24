#!/usr/bin/env python3
"""Plot the completed 3-seed when-to-add training curves.

The curves use the preregistered evaluation points (0, 50k, ..., 600k),
not the slightly overshooting environment-step counters.  Each evaluation is
the strict success rate over the same 120 development conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "baseline": {
        "title": "Baseline (progressive training gate)",
        "short": "Baseline",
        "color": "#0072B2",
        "runs": [
            "residual/runs/study3/ronly/RONLY-R0_s1_20261129_112840",
            "residual/runs/study3/ronly/RONLY-R0_s2_20261129_130104",
            "residual/runs/study3/ronly/RONLY-R0_s3_20261130_180700_matrix_s3_a1",
        ],
    },
    "qadv": {
        "title": "QADV training gate",
        "short": "QADV",
        "color": "#D55E00",
        "runs": [
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s1_20261129_202439",
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s2_20261130_141047_matrix_s2_a1",
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s3_20261130_200145_matrix_s3_a1",
        ],
    },
    "uncertainty": {
        "title": "Uncertainty-high training gate (UNC050)",
        "short": "Uncertainty-high",
        "color": "#009E73",
        "runs": [
            "residual/runs/study3/when_gate/RONLY-UNC050-R0_s1_20261129_223444",
            "residual/runs/study3/when_gate/RONLY-UNC050-R0_s2_20261130_160658_matrix_s2_a1",
            "residual/runs/study3/when_gate/RONLY-UNC050-R0_s3_20261130_215856_matrix_s3_a1",
        ],
    },
}


def load_run(path: Path, points: np.ndarray) -> list[dict]:
    records = [json.loads(line) for line in (path / "logs/eval.jsonl").read_text().splitlines()]
    actual = np.array([row["eval_point"] for row in records])
    if len(records) != len(points) or not np.array_equal(actual, points):
        raise ValueError(f"{path}: expected evaluation points {points.tolist()}, got {actual.tolist()}")
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in records):
        raise ValueError(f"{path}: invalid n or termination mismatch")
    return records


def style_axis(ax: plt.Axes, points: np.ndarray) -> None:
    xmax = int(points[-1] // 1000)
    tick = 100 if xmax <= 600 else 200
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(0, xmax + 1, tick))
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_xlabel("Environment steps (k)")
    ax.set_ylabel("Strict success (%)")
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)


def save_group_plot(key: str, cfg: dict, values: np.ndarray, points: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    x = points / 1000
    for seed, curve in enumerate(values, start=1):
        ax.plot(x, curve, linewidth=1.35, alpha=0.58, marker="o", markersize=3,
                label=f"seed {seed}")
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    color = cfg["color"]
    ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                    color=color, alpha=0.18, label="mean ± 1 SD")
    ax.plot(x, mean, color=color, linewidth=3.0, marker="o", markersize=4.5, label="3-seed mean")
    ax.set_title(cfg["title"])
    style_axis(ax, points)
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="lower right")
    fig.savefig(out / f"{key}.png", dpi=200)
    fig.savefig(out / f"{key}.pdf")
    plt.close(fig)


def save_comparison_plot(data: dict[str, np.ndarray], points: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.7, 5.0), constrained_layout=True)
    x = points / 1000
    for key, values in data.items():
        cfg = GROUPS[key]
        mean = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1)
        color = cfg["color"]
        ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                        color=color, alpha=0.14)
        ax.plot(x, mean, color=color, linewidth=2.7, marker="o", markersize=4,
                label=f'{cfg["short"]} (mean ± 1 SD)')
    ax.set_title("When-to-add residual: training curves")
    style_axis(ax, points)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(out / "comparison.png", dpi=200)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=ROOT / "docs/figures/when_gate_training_curves")
    parser.add_argument("--max-point", type=int, default=600_000,
                        help="required final evaluation point; formal extensions use 1000000")
    args = parser.parse_args()
    if args.max_point < 0 or args.max_point % 50_000:
        raise ValueError("--max-point must be a nonnegative multiple of 50,000")
    points = np.arange(0, args.max_point + 1, 50_000)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    all_data: dict[str, np.ndarray] = {}
    csv_rows = []
    for key, cfg in GROUPS.items():
        curves = []
        for seed, run_rel in enumerate(cfg["runs"], start=1):
            run = ROOT / run_rel
            records = load_run(run, points)
            curves.append([100.0 * row["success_strict"] for row in records])
            for row in records:
                csv_rows.append({
                    "group": key,
                    "seed": seed,
                    "eval_point": row["eval_point"],
                    "env_steps": row["env_steps"],
                    "success_strict": row["success_strict"],
                    "n": row["n"],
                    "run_dir": run_rel,
                })
        values = np.asarray(curves, dtype=float)
        all_data[key] = values
        save_group_plot(key, cfg, values, points, out)

    save_comparison_plot(all_data, points, out)
    with (out / "training_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"wrote {len(csv_rows)} curve points through {args.max_point} and 8 figures to {out}")


if __name__ == "__main__":
    main()
