#!/usr/bin/env python3
"""Summarize the paired 1M x 5 primary training and evaluation-gate comparison."""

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
OUT = ROOT / "docs/figures/primary_gate_comparison"
EVAL_ROOT = ROOT / "residual/runs/study3/primary_gate_eval_1m"
STEP = 1_000_192
POINTS = np.arange(0, 1_000_001, 50_000)
GATES = ("always", "target_qadv_000", "target_lcb_b050")
GROUPS = {
    "RONLY-R0": {
        "key": "progressive", "label": "Progressive baseline", "color": "#0072B2",
        "base": "residual/runs/study3/ronly", "prefix": "RONLY-R0",
    },
    "RONLY-QADV-FLOOR020-R0": {
        "key": "qadv_floor", "label": "Target-QADV + floor", "color": "#E69F00",
        "base": "residual/runs/study3/when_gate_floor", "prefix": "RONLY-QADV-FLOOR020-R0",
    },
    "RONLY-DCP-LCB050-FLOOR020-R0": {
        "key": "dcp_lcb", "label": "DCP-LCB beta=0.5 + floor", "color": "#009E73",
        "base": "residual/runs/study3/when_gate_dcp_lcb", "prefix": "RONLY-DCP-LCB050-FLOOR020-R0",
    },
}
GATE_LABELS = {"always": "Always", "target_qadv_000": "Target-QADV > 0",
               "target_lcb_b050": "Target-LCB beta=0.5 > 0"}


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "values": values}


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def complete_training_run(group: str, seed: int) -> Path:
    spec = GROUPS[group]
    valid = []
    for run in (ROOT / spec["base"]).glob(f"{spec['prefix']}_s{seed}_*"):
        sf, cf = run / "status.json", run / "config.yaml"
        if not sf.is_file() or not cf.is_file():
            continue
        status, cfg = json.loads(sf.read_text()), yaml.safe_load(cf.read_text())
        if (status.get("stopped") == "complete" and status.get("counters", {}).get("env_steps") == STEP
                and status.get("nonfinite") == 0 and status.get("termination_mismatch") == 0
                and 1_000_000 in status.get("eval_points", [])
                and cfg.get("group") == group and cfg.get("seed") == seed):
            valid.append(run)
    if not valid:
        raise FileNotFoundError(f"no complete {group} 1M run for seed {seed}")
    return max(valid, key=lambda path: path.stat().st_mtime)


def eval_records(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
    by_point = {row["eval_point"]: row for row in rows if row["eval_point"] <= 1_000_000}
    if sorted(by_point) != POINTS.tolist():
        raise ValueError(f"{run}: invalid evaluation grid")
    rows = [by_point[int(point)] for point in POINTS]
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in rows):
        raise ValueError(f"{run}: invalid evaluation record")
    return rows


def training_summary(update_results: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curve_rows, curves = [], [], {}
    for group, spec in GROUPS.items():
        group_curves = []
        for seed in range(1, 6):
            run = complete_training_run(group, seed)
            records = eval_records(run)
            values = np.asarray([record["success_strict"] for record in records], dtype=float)
            group_curves.append(values)
            best = int(np.argmax(values))
            final_on = 1.0
            if group != "RONLY-R0":
                trace = run / "eval" / f"critic_gate_{STEP:08d}.npz"
                with np.load(trace, allow_pickle=False) as z:
                    final_on = float(z["on"].mean())
            rows.append({"group": group, "training_policy": spec["label"], "seed": seed,
                         "run_dir": str(run.relative_to(ROOT)), "final_success": float(values[-1]),
                         "auc_0_1m": float(np.trapz(values, POINTS) / 1_000_000),
                         "best_success": float(values[best]), "best_step": int(POINTS[best]),
                         "native_final_eval_on": final_on})
            curve_rows.extend({"group": group, "training_policy": spec["label"], "seed": seed,
                               "eval_point": int(point), "success_strict": float(value),
                               "run_dir": str(run.relative_to(ROOT))}
                              for point, value in zip(POINTS, values))
        curves[group] = np.stack(group_curves)
    metrics = ("final_success", "auc_0_1m", "best_success", "native_final_eval_on")
    aggregate = {group: {key: mean_sd([row[key] for row in rows if row["group"] == group])
                         for key in metrics} for group in GROUPS}
    payload = {"created_at": time.time(), "protocol": "paired_1M_x_5_seeds", "step": STEP,
               "groups": aggregate, "runs": rows}
    (OUT / "training_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (OUT / "training_per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (OUT / "training_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0])); writer.writeheader(); writer.writerows(curve_rows)

    fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)
    for group, spec in GROUPS.items():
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
    fig.savefig(OUT / "training_comparison_1m_5seeds.png", dpi=200)
    fig.savefig(OUT / "training_comparison_1m_5seeds.pdf"); plt.close(fig)

    lines = ["| Training policy | Seeds | 1M final | 0–1M AUC | Best dev | Native 1M eval on |",
             "|---|---:|---:|---:|---:|---:|"]
    for group, spec in GROUPS.items():
        a = aggregate[group]
        lines.append(f"| {spec['label']} | 5 | {pct(a['final_success']['mean'])} ± "
                     f"{pct(a['final_success']['sample_sd'])} | {pct(a['auc_0_1m']['mean'])} ± "
                     f"{pct(a['auc_0_1m']['sample_sd'])} | {pct(a['best_success']['mean'])} ± "
                     f"{pct(a['best_success']['sample_sd'])} | {pct(a['native_final_eval_on']['mean'])} ± "
                     f"{pct(a['native_final_eval_on']['sample_sd'])} |")
    lines += ["", "三組現在使用完全相同的 seeds 1–5、1M budget 與 evaluation grid。Primary 仍是 fixed 1M final；best-dev 只作診斷。",
              "", "![Paired primary training curves](docs/figures/primary_gate_comparison/training_comparison_1m_5seeds.png)"]
    (OUT / "TRAINING_SUMMARY.md").write_text("# Primary training comparison\n\n" + "\n".join(lines) + "\n")
    if not update_results:
        return
    results = ROOT / "RESULTS.md"; content = results.read_text()
    progressive = aggregate["RONLY-R0"]
    old_row = "| Progressive baseline | 3 | 77.5 ± 3.6% | 66.1 ± 3.4% | 100.0% |"
    new_row = (f"| Progressive baseline | 5 | {pct(progressive['final_success']['mean'])} ± "
               f"{pct(progressive['final_success']['sample_sd'])} | {pct(progressive['auc_0_1m']['mean'])} ± "
               f"{pct(progressive['auc_0_1m']['sample_sd'])} | 100.0% |")
    if old_row in content:
        content = content.replace(old_row, new_row, 1)
    elif new_row not in content:
        raise ValueError("cannot locate current or legacy Progressive summary row in RESULTS.md")
    content = content.replace(
        "前 3 組只有 3 seeds、後 2 組有 5 seeds，因此跨組 mean 是候選排序，不是完整 paired significance test。",
        "Progressive、QADV-floor、DCP-LCB 都使用 paired seeds 1–5；scratch-QADV 與 UNC-high 仍只有 3 seeds。",
        1,
    )
    content = content.replace(
        "相對 3-seed progressive 也仍需 held-out confirmation。",
        "三組雖已完成 paired 5-seed comparison，仍需 held-out confirmation。",
        1,
    )
    content = content.replace(
        "原始 scratch-QADV 的明顯 failure mode；因 progressive 仍只有 3 seeds，不能據此宣稱顯著優於 baseline。",
        "原始 scratch-QADV 的明顯 failure mode；是否優於 baseline 仍需在 held-out conditions 確認。",
        1,
    )
    content = content.replace(
        "1. QADV-floor 與 DCP-LCB 已有 5 paired seeds，但 progressive 與原始 QADV/UNC 仍只有 3 seeds；跨組比較不完全平衡。",
        "1. Progressive、QADV-floor、DCP-LCB 已有 5 paired seeds；原始 scratch-QADV/UNC 仍只有 3 seeds，且所有 training curves 都來自同一 development set。",
        1,
    )
    content = content.replace(
        "| Progressive / scratch-QADV / UNC-high | 完成，1M×3 | 原始 training timing | critic 是否應從第一次 update 接管？ |",
        "| Progressive / scratch-QADV / UNC-high | Progressive 1M×5；其餘 1M×3 | 原始 training timing | critic 是否應從第一次 update 接管？ |",
        1,
    )
    marker = "<!-- PRIMARY_TRAINING_1M5_PENDING -->"
    if marker in content:
        content = content.replace(marker, "\n".join(lines), 1)
    elif "![Paired primary training curves]" not in content:
        raise ValueError(f"missing RESULTS marker and generated training block: {marker}")
    results.write_text(content)


def evaluation_summary(eval_root: Path = EVAL_ROOT, out: Path = OUT, update_results: bool = True,
                       fallback_eval_root: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows, conditions = [], []
    # A focused re-evaluation can replace one training group while reusing the
    # already verified cells for the other groups.  Primary entries always win.
    policy_dirs: dict[str, Path] = {}
    roots = ([fallback_eval_root] if fallback_eval_root is not None else []) + [eval_root]
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"evaluation root does not exist: {root}")
        for path in root.iterdir():
            if path.is_dir():
                policy_dirs[path.name] = path
    for policy_dir in sorted(policy_dirs.values(), key=lambda path: path.name):
        status = json.loads((policy_dir / "status.json").read_text())
        if (status.get("stopped") != "complete" or status.get("step") != STEP
                or status.get("gate_set") != "primary_1m" or status.get("termination_mismatch") != 0):
            raise ValueError(f"incomplete primary evaluation: {policy_dir}")
        group, seed, policy = status["source_group"], int(status["seed"]), status["policy_name"]
        if group not in GROUPS:
            raise ValueError(f"unexpected source group: {group}")
        for gate in GATES:
            gate_dir = policy_dir / gate
            ev = json.loads((gate_dir / "eval" / f"eval_{STEP:08d}.json").read_text())
            with np.load(gate_dir / "eval" / f"critic_gate_{STEP:08d}.npz", allow_pickle=False) as z:
                summary = ev["summary"]
                rows.append({"source_group": group, "training_policy": GROUPS[group]["label"],
                             "policy": policy, "seed": seed, "evaluation_gate": gate,
                             "success_strict": summary["success_strict"],
                             "successes": int(round(summary["success_strict"] * summary["n"])),
                             "n": summary["n"], "gate_on": float(z["on"].mean()),
                             "q_adv": float(z["q_adv"].mean()), "q_unc": float(z["q_unc"].mean()),
                             "termination_mismatch": summary["termination_mismatch"],
                             "run_dir": str(policy_dir.relative_to(ROOT))})
            conditions.extend({"source_group": group, "policy": policy, "seed": seed,
                               "evaluation_gate": gate, "cond": episode["cond"],
                               "success": int(episode["outcome"] == "strict"),
                               "outcome": episode["outcome"], "length": episode["length"]}
                              for episode in ev["episodes"])
    expected = {(group, seed, gate) for group in GROUPS for seed in range(1, 6) for gate in GATES}
    got = {(row["source_group"], row["seed"], row["evaluation_gate"]) for row in rows}
    if got != expected or any(row["n"] != 120 or row["termination_mismatch"] for row in rows):
        raise ValueError(f"evaluation matrix mismatch missing={sorted(expected-got)} extra={sorted(got-expected)}")
    aggregate = {}
    for group in GROUPS:
        aggregate[group] = {}
        for gate in GATES:
            selected = sorted((row for row in rows if row["source_group"] == group
                               and row["evaluation_gate"] == gate), key=lambda row: row["seed"])
            always = {row["seed"]: row for row in rows if row["source_group"] == group
                      and row["evaluation_gate"] == "always"}
            aggregate[group][gate] = {
                "success": mean_sd([row["success_strict"] for row in selected]),
                "gate_on": mean_sd([row["gate_on"] for row in selected]),
                "paired_success_delta_vs_always": [row["success_strict"] - always[row["seed"]]["success_strict"]
                                                     for row in selected],
            }
    payload = {"created_at": time.time(), "protocol": "evaluation_only_1M_final_5_seeds",
               "step": STEP, "gates": list(GATES), "groups": aggregate, "runs": rows,
               "eval_root": str(eval_root),
               "fallback_eval_root": str(fallback_eval_root) if fallback_eval_root is not None else None}
    (out / "evaluation_gate_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (out / "evaluation_gate_per_policy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (out / "evaluation_gate_per_condition.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(conditions[0])); writer.writeheader(); writer.writerows(conditions)

    fig, ax = plt.subplots(figsize=(8.3, 5.5), constrained_layout=True)
    markers = {"always": "o", "target_qadv_000": "s", "target_lcb_b050": "^"}
    for group, spec in GROUPS.items():
        xs, ys = [], []
        for gate in GATES:
            cell = aggregate[group][gate]; x, y = cell["gate_on"]["mean"], cell["success"]["mean"]
            xs.append(x); ys.append(y)
            ax.errorbar(x, y, xerr=cell["gate_on"]["sample_sd"], yerr=cell["success"]["sample_sd"],
                        color=spec["color"], marker=markers[gate], markersize=7, capsize=3,
                        linestyle="none", label=f"{spec['label']} / {GATE_LABELS[gate]}")
        ax.plot(xs, ys, color=spec["color"], alpha=0.35, linewidth=1.2)
    ax.set(xlim=(0, 1.03), ylim=(0, 1), xlabel="Residual intervention rate", ylabel="Strict success",
           title="Evaluation-only gates on fixed 1M final policies (mean ± SD, n=5)")
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=7.2, ncol=2)
    fig.savefig(out / "evaluation_gate_comparison_1m_5seeds.png", dpi=200)
    fig.savefig(out / "evaluation_gate_comparison_1m_5seeds.pdf"); plt.close(fig)

    lines = ["每個 cell 都固定 1M final actor/critic，只切換 deployment gate；數值是 strict success / actual on-rate（5 seeds mean ± SD）。", "",
             "| Trained policy | Always | Target-QADV > 0 | Target-LCB beta=0.5 > 0 |",
             "|---|---:|---:|---:|"]
    for group, spec in GROUPS.items():
        cells = []
        for gate in GATES:
            cell = aggregate[group][gate]
            cells.append(f"{pct(cell['success']['mean'])} ± {pct(cell['success']['sample_sd'])} / "
                         f"on {pct(cell['gate_on']['mean'])} ± {pct(cell['gate_on']['sample_sd'])}")
        lines.append(f"| {spec['label']} | " + " | ".join(cells) + " |")
    lines += ["", "Seed-paired success difference versus Always：", "",
              "| Trained policy | Target-QADV > 0 | Target-LCB beta=0.5 > 0 |", "|---|---:|---:|"]
    for group, spec in GROUPS.items():
        cells = []
        for gate in GATES[1:]:
            values = aggregate[group][gate]["paired_success_delta_vs_always"]
            cells.append(f"{100*statistics.mean(values):+.1f} pp ({', '.join(f'{100*x:+.1f}' for x in values)})")
        lines.append(f"| {spec['label']} | " + " | ".join(cells) + " |")
    try:
        plot_rel = (out / "evaluation_gate_comparison_1m_5seeds.png").relative_to(ROOT)
    except ValueError:
        plot_rel = out / "evaluation_gate_comparison_1m_5seeds.png"
    lines += ["", "這是 evaluation-only comparison，不會更新 actor/critic，也不代表使用該 gate 訓練會得到同一 policy。",
              "", f"![Primary evaluation gate comparison]({plot_rel})"]
    if update_results:
        results = ROOT / "RESULTS.md"; content = results.read_text()
        marker = "<!-- PRIMARY_EVAL_GATE_1M5_PENDING -->"
        if marker in content:
            content = content.replace(marker, "\n".join(lines), 1)
        elif "![Primary evaluation gate comparison]" not in content:
            raise ValueError(f"missing RESULTS marker and generated evaluation block: {marker}")
        start, end = "<!-- PRIMARY_PIPELINE_STATUS_START -->", "<!-- PRIMARY_PIPELINE_STATUS_END -->"
        if start in content and end in content:
            before, rest = content.split(start, 1); _, after = rest.split(end, 1)
            complete = ("狀態：Progressive baseline、QADV-floor、DCP-LCB 均已完成 1M×5；三組 training comparison "
                        "與 15-policy × 3 deployment-gate evaluation matrix 均已完成，目前沒有執行中的本研究 service。")
            content = before + start + complete + end + after
        results.write_text(content)
    (out / "EVALUATION_GATE_SUMMARY.md").write_text("# Primary evaluation-gate comparison\n\n" + "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("training", "evaluation"), required=True)
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    parser.add_argument("--fallback-eval-root", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--no-update-results", action="store_true")
    args = parser.parse_args()
    if args.mode == "training":
        training_summary(not args.no_update_results)
        destination = OUT
    else:
        fallback = args.fallback_eval_root.resolve() if args.fallback_eval_root is not None else None
        evaluation_summary(args.eval_root.resolve(), args.out.resolve(), not args.no_update_results, fallback)
        destination = args.out.resolve()
    print(f"wrote primary {args.mode} comparison under {destination}")


if __name__ == "__main__":
    main()
