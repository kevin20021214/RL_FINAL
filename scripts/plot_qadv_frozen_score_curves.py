#!/usr/bin/env python3
"""Plot the frozen-scoring-critic QADV ablation against 600k controls."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
POINTS = np.arange(0, 600_001, 50_000)
GROUPS = {
    "progressive": {
        "label": "Progressive baseline (n=3)", "color": "#0072B2",
        "runs": [
            "residual/runs/study3/ronly/RONLY-R0_s1_20261129_112840",
            "residual/runs/study3/ronly/RONLY-R0_s2_20261129_130104",
            "residual/runs/study3/ronly/RONLY-R0_s3_20261130_180700_matrix_s3_a1",
        ],
    },
    "qadv_scratch": {
        "label": "QADV, scratch critic (n=3)", "color": "#D55E00",
        "runs": [
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s1_20261129_202439",
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s2_20261130_141047_matrix_s2_a1",
            "residual/runs/study3/when_gate/RONLY-QADV-R0_s3_20261130_200145_matrix_s3_a1",
        ],
    },
    "qadv_pretrained": {
        "label": "QADV, coupled pretrained critic (n=5)", "color": "#CC79A7",
        "runs": [
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s1_20261203_111545_ptc1m_s1_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s2_20261203_124638_ptc1m_s2_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s3_20261203_141600_ptc1m_s3_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s4_20261203_154822_ptc1m_s4_a1",
            "residual/runs/study3/when_gate_pretrained/RONLY-QADV-PTC1M-R0_s5_20261203_172608_ptc1m_s5_a1",
        ],
    },
    "qadv_frozen_score": {
        "label": "QADV, frozen scorer + fresh learner (n=5)", "color": "#009E73",
        "runs": [],
    },
}


def separated_runs() -> list[str]:
    base = ROOT / "residual/runs/study3/when_gate_separated"
    found = []
    for seed in range(1, 6):
        candidates = sorted(base.glob(f"RONLY-QADV-FSC1M-R0_s{seed}_*"), key=lambda p: p.stat().st_mtime)
        complete = []
        for run in candidates:
            status_file = run / "status.json"
            if not status_file.is_file():
                continue
            status = json.loads(status_file.read_text())
            if (status.get("stopped") == "complete" and status.get("counters", {}).get("env_steps", 0) >= 600_000
                    and 600_000 in status.get("eval_points", [])):
                complete.append(run)
        if not complete:
            raise FileNotFoundError(f"no complete frozen-score run for seed {seed}")
        found.append(str(complete[-1].relative_to(ROOT)))
    return found


def load_curve(run_rel: str) -> np.ndarray:
    run = ROOT / run_rel
    records = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
    records = [row for row in records if row["eval_point"] <= 600_000]
    actual = np.asarray([row["eval_point"] for row in records])
    if not np.array_equal(actual, POINTS):
        raise ValueError(f"{run}: invalid evaluation grid {actual.tolist()}")
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in records):
        raise ValueError(f"{run}: invalid evaluation record")
    return 100 * np.asarray([row["success_strict"] for row in records], dtype=float)


def style(ax: plt.Axes) -> None:
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(0, 601, 100))
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_xlabel("Environment steps (k)")
    ax.set_ylabel("Strict success (%)")
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    GROUPS["qadv_frozen_score"]["runs"] = separated_runs()
    out = ROOT / "docs/figures/qadv_frozen_score"
    out.mkdir(parents=True, exist_ok=True)
    data = {key: np.stack([load_curve(run) for run in cfg["runs"]]) for key, cfg in GROUPS.items()}
    x = POINTS / 1000

    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    values = data["qadv_frozen_score"]
    color = GROUPS["qadv_frozen_score"]["color"]
    for seed, curve in enumerate(values, 1):
        ax.plot(x, curve, linewidth=1.3, alpha=0.55, marker="o", markersize=3, label=f"seed {seed}")
    mean, sd = values.mean(0), values.std(0, ddof=1)
    ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                    color=color, alpha=0.2, label="mean ± 1 SD")
    ax.plot(x, mean, color=color, linewidth=3, marker="o", markersize=4.5, label="5-seed mean")
    ax.set_title("QADV with a frozen scoring critic and fresh SAC critic")
    style(ax)
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="lower right")
    fig.savefig(out / "qadv_frozen_score_5seeds.png", dpi=200)
    fig.savefig(out / "qadv_frozen_score_5seeds.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    for key, values in data.items():
        cfg = GROUPS[key]
        mean, sd = values.mean(0), values.std(0, ddof=1)
        ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                        color=cfg["color"], alpha=0.12)
        ax.plot(x, mean, color=cfg["color"], linewidth=2.5, marker="o", markersize=3.8,
                label=cfg["label"])
    ax.set_title("Does separating the gate scorer from the SAC critic help?")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.savefig(out / "comparison_600k.png", dpi=200)
    fig.savefig(out / "comparison_600k.pdf")
    plt.close(fig)

    rows = []
    for key, values in data.items():
        for seed, curve in enumerate(values, 1):
            for point, success in zip(POINTS, curve):
                rows.append({"group": key, "seed": seed, "eval_point": int(point),
                             "success_strict": success / 100, "run_dir": GROUPS[key]["runs"][seed - 1]})
    with (out / "training_curves_600k.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} curve points and 4 figures to {out}")


if __name__ == "__main__":
    main()
