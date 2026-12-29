#!/usr/bin/env python3
"""Summarize the paired 1M x 5 primary training comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from experiments._summary import RESIDUAL, STEP, breakdown, conditions, mean_sd, pct, policy_name, write_csv
from experiments.run_when_gate import GATES

POINTS = np.arange(0, 1_000_001, 50_000)
COLORS = {"progressive": "#0072B2", "mean": "#E69F00", "lcb": "#009E73", "lcb_b100": "#CC79A7"}


def complete_training_run(run_root, name, group, seed):
    legacy = {"mean": "qadv_floor", "lcb": "dcp_lcb", "lcb_b100": "dcp_lcb_b100"}
    base = run_root / name
    if not base.exists():
        base = run_root / legacy.get(name, name)
    if not base.exists():
        base = run_root
    valid = []
    for run in base.glob(f"{group}_s{seed}_*"):
        sf, cf = run / "status.json", run / "config.yaml"
        if not sf.is_file() or not cf.is_file():
            continue
        status, cfg = json.loads(sf.read_text()), yaml.safe_load(cf.read_text())
        if (status.get("stopped") == "complete" and status.get("counters", {}).get("env_steps") == STEP
                and status.get("nonfinite") == 0 and status.get("termination_mismatch") == 0
                and 1_000_000 in status.get("eval_points", [])
                and cfg.get("group") == group and cfg.get("seed") == seed):
            valid.append((run, cfg))
    if not valid:
        raise FileNotFoundError(f"no complete {group} 1M run for seed {seed}")
    if len(valid) > 1:
        raise ValueError(f"multiple complete runs for {group} seed {seed} in {base}")
    return valid[0]


def eval_records(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
    by_point = {row["eval_point"]: row for row in rows if row["eval_point"] <= 1_000_000}
    if sorted(by_point) != POINTS.tolist():
        raise ValueError(f"{run}: invalid evaluation grid")
    rows = [by_point[int(point)] for point in POINTS]
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in rows):
        raise ValueError(f"{run}: invalid evaluation record")
    return rows


def training_summary(run_root, out, hard, names):
    groups = {}
    for name in names:
        group = GATES[name][1]
        if hard:
            group = group.removesuffix("-R0") + "-HARD-F5B-R0"
        groups[group] = {"key": name, "label": policy_name(group), "color": COLORS[name]}
    if hard:
        env_sha = hashlib.sha256((RESIDUAL / "configs/env_hard_f5b.yaml").read_bytes()).hexdigest()
    dev = "study4/conds/f5b_dev_n120.json" if hard else "study3/m5/dev_conds.json"
    path = RESIDUAL / "results" / dev
    condition_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    items = conditions(path, condition_sha)
    out.mkdir(parents=True, exist_ok=True)
    rows, curve_rows, curves = [], [], {}
    for group, spec in groups.items():
        group_curves = []
        for seed in range(1, 6):
            run, cfg = complete_training_run(run_root, spec["key"], group, seed)
            metadata = cfg.get("eval_conditions")
            if hard and cfg["training_environment"]["sha256"] != env_sha:
                raise ValueError(f"Hard-union environment hash mismatch: {run}")
            if (hard or metadata is not None) and (metadata or {}).get("sha256") != condition_sha:
                raise ValueError(f"development condition mismatch: {run}")
            records = eval_records(run)
            values = np.asarray([record["success_strict"] for record in records], dtype=float)
            group_curves.append(values)
            best = int(np.argmax(values))
            final_on = 1.0
            if spec["key"] != "progressive":
                trace = run / "eval" / f"critic_gate_{STEP:08d}.npz"
                with np.load(trace, allow_pickle=False) as z:
                    final_on = float(z["on"].mean())
            outcomes = records[-1].get("per_condition_outcome")
            rates = {}
            if hard and not outcomes:
                raise ValueError(f"missing per-condition outcomes: {run}")
            if outcomes:
                rates = breakdown(dict(zip(items, [int(x == "strict") for x in outcomes], strict=True)), items)
            rows.append({**rates, "group": group, "training_policy": spec["label"], "seed": seed,
                         "run_dir": str(run), "final_success": float(values[-1]),
                         "auc_0_1m": float(np.sum((values[:-1] + values[1:]) * np.diff(POINTS) / 2) / 1_000_000),
                         "best_success": float(values[best]), "best_step": int(POINTS[best]),
                         "native_final_eval_on": final_on})
            curve_rows.extend({"group": group, "training_policy": spec["label"], "seed": seed,
                               "eval_point": int(point), "success_strict": float(value),
                               "run_dir": str(run)}
                              for point, value in zip(POINTS, values))
        curves[group] = np.stack(group_curves)
    metrics = ("final_success", "auc_0_1m", "best_success", "native_final_eval_on")
    metrics += tuple(key for key in rows[0] if key.startswith(("cell_", "zone_")))
    metrics += tuple(sorted((key for key in rows[0] if key.startswith("wall_height_")),
                            key=lambda k: float(k.removeprefix("wall_height_").split("-")[0])))
    aggregate = {group: {key: mean_sd([row[key] for row in rows if row["group"] == group])
                         for key in metrics} for group in groups}
    paired = {}
    baseline = next((g for g, spec in groups.items() if spec["key"] == "progressive"), None)
    if baseline:
        for group in groups:
            if group == baseline:
                continue
            paired[group] = {}
            for metric in metrics:
                values = aggregate[group][metric]["values"]
                reference = aggregate[baseline][metric]["values"]
                effect = mean_sd([x - y for x, y in zip(values, reference, strict=True)])
                half = 2.776 * effect["sample_sd"] / np.sqrt(5)  # 95% t interval, 4 df
                effect["ci95"] = [effect["mean"] - half, effect["mean"] + half]
                paired[group][metric] = effect
    payload = {"paired_vs_progressive": paired, "created_at": time.time(), "protocol": "paired_1M_x_5_seeds", "step": STEP,
               "conditions_sha256": condition_sha, "groups": aggregate, "runs": rows}
    (out / "training_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_csv(out / "training_per_seed.csv", rows)
    write_csv(out / "training_curves.csv", curve_rows)

    fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)
    for group, spec in groups.items():
        values = curves[group]; mean, sd = values.mean(0), values.std(0, ddof=1)
        ax.fill_between(POINTS / 1000, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=spec["color"], alpha=0.14)
        ax.plot(POINTS / 1000, mean, color=spec["color"], linewidth=2.5, marker="o", markersize=3.3,
                label=f"{spec['label']} (n=5)")
    ax.set(xlim=(0, 1000), ylim=(0, 1), xlabel="Environment steps (k)", ylabel="Strict success",
           title="When-to-add residual: paired 1M-step training comparison")
    ax.set_xticks(np.arange(0, 1001, 100)); ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "training_comparison_1m_5seeds.png", dpi=200)
    fig.savefig(out / "training_comparison_1m_5seeds.pdf"); plt.close(fig)

    lines = ["| Training policy | Seeds | 1M final | 0–1M AUC | Best dev | Native 1M eval on |",
             "|---|---:|---:|---:|---:|---:|"]
    for group, spec in groups.items():
        a = aggregate[group]
        lines.append(f"| {spec['label']} | 5 | {pct(a['final_success']['mean'])} ± "
                     f"{pct(a['final_success']['sample_sd'])} | {pct(a['auc_0_1m']['mean'])} ± "
                     f"{pct(a['auc_0_1m']['sample_sd'])} | {pct(a['best_success']['mean'])} ± "
                     f"{pct(a['best_success']['sample_sd'])} | {pct(a['native_final_eval_on']['mean'])} ± "
                     f"{pct(a['native_final_eval_on']['sample_sd'])} |")
    for prefix, title in (("zone_", "Cup zone"), ("wall_height_", "Wall height")):
        keys = [key for key in metrics if key.startswith(prefix)]
        if keys:
            lines.extend(["", f"## {title}", "", "| Training | " +
                          " | ".join(key.removeprefix(prefix) for key in keys) + " |",
                          "|---|" + "---:|" * len(keys)])
            for group, spec in groups.items():
                rates = [pct(aggregate[group][k]["mean"]) for k in keys]
                lines.append(f"| {spec['label']} | " + " | ".join(rates) + " |")
    lines += ["", "![Training curves](training_comparison_1m_5seeds.png)"]
    (out / "TRAINING_SUMMARY.md").write_text("# Training comparison\n\n" + "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training-distribution", choices=("original", "hard-f5b-union"), default="original")
    parser.add_argument("--gates", nargs="+", choices=COLORS, default=["progressive", "mean", "lcb"])
    args = parser.parse_args()
    training_summary(args.run_root, args.out, args.training_distribution == "hard-f5b-union", args.gates)


if __name__ == "__main__":
    main()
