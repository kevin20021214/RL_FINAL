#!/usr/bin/env python3
"""Plot the five-seed pretrained-critic QADV experiment."""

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
    "progressive": {
        "label": "Progressive baseline (n=3)", "color": "#0072B2",
        "runs": [
            "residual/runs/study3/ronly/RONLY-R0_s1_20261129_112840",
            "residual/runs/study3/ronly/RONLY-R0_s2_20261129_130104",
            "residual/runs/study3/ronly/RONLY-R0_s3_20261130_180700_matrix_s3_a1",
        ],
    },
    "qadv": {
        "label": "QADV, scratch critic (n=3)", "color": "#D55E00",
        "runs": [
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s1_20261129_202439",
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s2_20261130_141047_matrix_s2_a1",
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s3_20261130_200145_matrix_s3_a1",
        ],
    },
    "qadv_ptc1m": {
        "label": "QADV, pinned 1M critic (n=5)", "color": "#CC79A7",
        "runs": [
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s1_20261203_111545_ptc1m_s1_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s2_20261203_124638_ptc1m_s2_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s3_20261203_141600_ptc1m_s3_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s4_20261203_154822_ptc1m_s4_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s5_20261203_172608_ptc1m_s5_a1",
        ],
    },
}


def load_curve(run_rel: str, points: np.ndarray, max_point: int) -> np.ndarray:
    run = ROOT / run_rel
    records = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
    records = [row for row in records if row["eval_point"] <= max_point]
    actual = np.asarray([row["eval_point"] for row in records])
    if not np.array_equal(actual, points):
        raise ValueError(f"{run}: invalid evaluation grid {actual.tolist()}")
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in records):
        raise ValueError(f"{run}: invalid evaluation record")
    return 100 * np.asarray([row["success_strict"] for row in records], dtype=float)


def style(ax: plt.Axes, max_point: int) -> None:
    max_k = max_point // 1000
    ax.set_xlim(0, max_k)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(0, max_k + 1, 100))
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_xlabel("Environment steps (k)")
    ax.set_ylabel("Strict success (%)")
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-point", type=int, choices=(600_000, 1_000_000), default=600_000)
    args = parser.parse_args()
    points = np.arange(0, args.max_point + 1, 50_000)
    suffix = "600k" if args.max_point == 600_000 else "1m"
    out = ROOT / "docs/figures/qadv_pretrained_critic"
    out.mkdir(parents=True, exist_ok=True)
    data = {
        key: np.stack([load_curve(run, points, args.max_point) for run in cfg["runs"]])
        for key, cfg in GROUPS.items()
    }
    x = points / 1000

    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    values = data["qadv_ptc1m"]
    color = GROUPS["qadv_ptc1m"]["color"]
    for seed, curve in enumerate(values, 1):
        ax.plot(x, curve, linewidth=1.3, alpha=0.55, marker="o", markersize=3, label=f"seed {seed}")
    mean, sd = values.mean(0), values.std(0, ddof=1)
    ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                    color=color, alpha=0.2, label="mean ± 1 SD")
    ax.plot(x, mean, color=color, linewidth=3, marker="o", markersize=4.5, label="5-seed mean")
    ax.set_title("QADV training with a pinned 1M critic")
    style(ax, args.max_point)
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="lower right")
    figure_stem = "qadv_pretrained_5seeds" if args.max_point == 600_000 else "qadv_pretrained_5seeds_1m"
    fig.savefig(out / f"{figure_stem}.png", dpi=200)
    fig.savefig(out / f"{figure_stem}.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.7, 5.0), constrained_layout=True)
    for key, values in data.items():
        cfg = GROUPS[key]
        mean, sd = values.mean(0), values.std(0, ddof=1)
        ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                        color=cfg["color"], alpha=0.14)
        ax.plot(x, mean, color=cfg["color"], linewidth=2.7, marker="o", markersize=4,
                label=cfg["label"])
    ax.set_title("Effect of pretrained critic on QADV training")
    style(ax, args.max_point)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(out / f"comparison_{suffix}.png", dpi=200)
    fig.savefig(out / f"comparison_{suffix}.pdf")
    plt.close(fig)

    rows = []
    for key, values in data.items():
        for seed, curve in enumerate(values, 1):
            for point, success in zip(points, curve):
                rows.append({"group": key, "seed": seed, "eval_point": int(point),
                             "success_strict": success / 100, "run_dir": GROUPS[key]["runs"][seed - 1]})
    with (out / f"training_curves_{suffix}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} curve points and 4 figures to {out}")


if __name__ == "__main__":
    main()
