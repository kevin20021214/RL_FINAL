#!/usr/bin/env python3
"""Combined LCB 0.5 vs 1.0 training and four-gate deployment summary."""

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
OUT = ROOT / "docs/figures/lcb100_ablation"
STEP = 1_000_192
POINTS = list(range(0, 1_000_001, 50_000))
GATES = ("always", "target_qadv_000", "target_lcb_b050", "target_lcb_b100")
GATE_LABELS = {"always": "Always", "target_qadv_000": "QADV",
               "target_lcb_b050": "LCB0.5", "target_lcb_b100": "LCB1.0"}
COHORTS = {
    "original": {
        "label": "Original training distribution",
        "eval_root": "residual/runs/study4/lcb100_cross_gate/original",
        "groups": {
            "RONLY-R0": ("Progressive", "residual/runs/study3/ronly", "#0072B2"),
            "RONLY-QADV-FLOOR020-R0": ("QADV-floor", "residual/runs/study3/when_gate_floor", "#E69F00"),
            "RONLY-DCP-LCB050-FLOOR020-R0": ("LCB0.5", "residual/runs/study3/when_gate_dcp_lcb", "#009E73"),
            "RONLY-DCP-LCB100-FLOOR020-R0": ("LCB1.0", "residual/runs/study4/dcp_lcb100/original", "#CC79A7"),
        },
    },
    "hard_f5b": {
        "label": "Hard-F5B union training distribution",
        "eval_root": "residual/runs/study4/lcb100_cross_gate/hard_f5b",
        "groups": {
            "RONLY-HARD-F5B-R0": ("Progressive", "residual/runs/study4/hard_f5b_training", "#0072B2"),
            "RONLY-QADV-FLOOR020-HARD-F5B-R0": ("QADV-floor", "residual/runs/study4/hard_f5b_training", "#E69F00"),
            "RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0": ("LCB0.5", "residual/runs/study4/hard_f5b_training", "#009E73"),
            "RONLY-DCP-LCB100-FLOOR020-HARD-F5B-R0": ("LCB1.0", "residual/runs/study4/dcp_lcb100/hard_f5b", "#CC79A7"),
        },
    },
}
BASE_EVALS = {
    "original": "residual/runs/study4/base_policy_eval/original_s1",
    "hard_f5b": "residual/runs/study4/base_policy_eval/hard_f5b_s1",
}


def stats(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "values": values}


def pct(value):
    return f"{100 * value:.1f}%"


def complete_training(group, base, seed):
    valid = []
    for run in (ROOT / base).glob(f"{group}_s{seed}_*"):
        if not (run / "status.json").is_file():
            continue
        status = json.loads((run / "status.json").read_text())
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        if (status.get("stopped") == "complete" and status.get("counters", {}).get("env_steps") == STEP
                and status.get("nonfinite") == 0 and status.get("termination_mismatch") == 0
                and cfg.get("group") == group and cfg.get("seed") == seed):
            valid.append(run)
    if not valid:
        raise ValueError(f"expected a complete training run: {group} seed={seed}")
    # Match schedule_primary_gate_eval_1m_5seeds.sh: retrained policies may
    # coexist with superseded complete runs, and evaluation uses the newest
    # valid directory rather than averaging duplicate attempts as extra seeds.
    return max(valid, key=lambda run: run.stat().st_mtime)


def collect_training():
    rows, curve_rows, aggregate, curves = [], [], {}, {}
    for cohort, cohort_spec in COHORTS.items():
        aggregate[cohort], curves[cohort] = {}, {}
        for group, (label, base, _) in cohort_spec["groups"].items():
            group_curves = []
            for seed in range(1, 6):
                run = complete_training(group, base, seed)
                records = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
                by_point = {record["eval_point"]: record for record in records}
                if sorted(by_point) != POINTS:
                    raise ValueError(f"invalid grid: {run}")
                values = np.asarray([by_point[p]["success_strict"] for p in POINTS])
                group_curves.append(values)
                trace = run / "eval/critic_gate_01000192.npz"
                if trace.is_file():
                    with np.load(trace, allow_pickle=False) as data:
                        on = float(data["on"].mean())
                else:
                    on = 1.0
                row = {"cohort": cohort, "source_group": group, "training_policy": label, "seed": seed,
                       "final_success": float(values[-1]), "auc_0_1m": float(np.trapz(values, POINTS) / 1e6),
                       "native_gate_on": on, "run_dir": str(run.relative_to(ROOT))}
                rows.append(row)
                curve_rows.extend({"cohort": cohort, "source_group": group, "training_policy": label,
                                   "seed": seed, "eval_point": point, "success_strict": float(value)}
                                  for point, value in zip(POINTS, values))
            curves[cohort][group] = np.stack(group_curves)
            selected = [row for row in rows if row["cohort"] == cohort and row["source_group"] == group]
            aggregate[cohort][group] = {key: stats([row[key] for row in selected])
                                        for key in ("final_success", "auc_0_1m", "native_gate_on")}
    return rows, curve_rows, aggregate, curves


def collect_cross_gate():
    rows, aggregate = [], {}
    for cohort, cohort_spec in COHORTS.items():
        root = ROOT / cohort_spec["eval_root"]
        aggregate[cohort] = {}
        for group, (label, _, _) in cohort_spec["groups"].items():
            aggregate[cohort][group] = {}
            for seed in range(1, 6):
                policy = root / f"{group}_s{seed}"
                status = json.loads((policy / "status.json").read_text())
                if (status.get("stopped") != "complete" or status.get("source_group") != group
                        or status.get("gate_set") != "lcb_beta_ablation_1m"):
                    raise ValueError(f"invalid cross-gate status: {policy}")
                for gate in GATES:
                    gate_dir = policy / gate / "eval"
                    ev = json.loads((gate_dir / f"eval_{STEP:08d}.json").read_text())
                    with np.load(gate_dir / f"critic_gate_{STEP:08d}.npz", allow_pickle=False) as data:
                        rows.append({"cohort": cohort, "source_group": group, "training_policy": label,
                                     "seed": seed, "evaluation_gate": gate,
                                     "success_strict": ev["summary"]["success_strict"],
                                     "gate_on": float(data["on"].mean()),
                                     "run_dir": str(policy.relative_to(ROOT))})
            for gate in GATES:
                selected = [row for row in rows if row["cohort"] == cohort and row["source_group"] == group
                            and row["evaluation_gate"] == gate]
                aggregate[cohort][group][gate] = {
                    "success": stats([row["success_strict"] for row in selected]),
                    "gate_on": stats([row["gate_on"] for row in selected]),
                }
    return rows, aggregate


def collect_base():
    result = {}
    for cohort, rel in BASE_EVALS.items():
        root = ROOT / rel
        status = json.loads((root / "status.json").read_text())
        if (status.get("stopped") != "complete" or status.get("gate_set") != "base_only"
                or status.get("termination_mismatch") != 0):
            raise ValueError(f"invalid base-policy status: {root}")
        ev = json.loads((root / "residual_off/eval" / f"eval_{STEP:08d}.json").read_text())
        with np.load(root / "residual_off/eval" / f"critic_gate_{STEP:08d}.npz", allow_pickle=False) as data:
            on = float(data["on"].mean())
        if on != 0.0 or ev["summary"]["n"] != 120:
            raise ValueError(f"invalid residual-off evaluation: {root}")
        result[cohort] = {
            "success_strict": float(ev["summary"]["success_strict"]), "residual_on": on,
            "n": int(ev["summary"]["n"]), "run_dir": rel,
            "conditions": status["conditions"],
        }
    return result


def markdown(training, cross, base):
    lines = ["### 3.6 DCP-LCB uncertainty coefficient ablation：0.5 vs 1.0", "",
             "兩個training distributions分開報告。Residual policies的training數值是1M final、5 paired seeds；"
             "Base policy沒有RL training curve，因此不報Final/AUC，而是在完全相同的120個evaluation conditions上"
             "另跑一次deterministic residual-OFF reference。", ""]
    for cohort, cohort_spec in COHORTS.items():
        b = base[cohort]
        lines += [f"#### {cohort_spec['label']}", "",
                  "Base-policy evaluation reference：", "",
                  "| Evaluation policy | Strict success | Residual-on | N |", "|---|---:|---:|---:|",
                  f"| Base VLA（residual OFF） | {pct(b['success_strict'])} | {pct(b['residual_on'])} | {b['n']} |", "",
                  "Residual-RL training summary：", "",
                  "| Training policy | Final | AUC | Native on |", "|---|---:|---:|---:|"]
        for group, (label, _, _) in cohort_spec["groups"].items():
            item = training[cohort][group]
            lines.append(f"| {label} | {pct(item['final_success']['mean'])} ± {pct(item['final_success']['sample_sd'])} | "
                         f"{pct(item['auc_0_1m']['mean'])} ± {pct(item['auc_0_1m']['sample_sd'])} | "
                         f"{pct(item['native_gate_on']['mean'])} ± {pct(item['native_gate_on']['sample_sd'])} |")
        lines += ["", "Cross-gate success / intervention：", "",
                  "| Trained policy | Always | QADV | LCB0.5 | LCB1.0 |", "|---|---:|---:|---:|---:|"]
        for group, (label, _, _) in cohort_spec["groups"].items():
            cells = []
            for gate in GATES:
                item = cross[cohort][group][gate]
                cells.append(f"{pct(item['success']['mean'])} / on {pct(item['gate_on']['mean'])}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["LCB1.0比LCB0.5更保守；是否值得由success–intervention Pareto決定，不只看單一success。", "",
              "![LCB beta training comparison](docs/figures/lcb100_ablation/training_curves.png)", "",
              "![LCB beta cross-gate comparison](docs/figures/lcb100_ablation/cross_gate.png)"]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows, curve_rows, training, curves = collect_training()
    cross_rows, cross = collect_cross_gate()
    base = collect_base()
    payload = {"created_at": time.time(), "protocol": "LCB_beta_0.5_vs_1.0_two_environments_1M_x5",
               "training": training, "cross_gate": cross, "base_policy": base, "training_runs": train_rows,
               "cross_gate_runs": cross_rows}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    for name, rows in (("training_per_seed.csv", train_rows), ("training_curves.csv", curve_rows),
                       ("cross_gate_per_seed.csv", cross_rows)):
        with (OUT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True, sharey=False)
    for ax, (cohort, cohort_spec) in zip(axes, COHORTS.items()):
        for group, (label, _, color) in cohort_spec["groups"].items():
            values = curves[cohort][group]; mean, sd = values.mean(0), values.std(0, ddof=1)
            x = np.asarray(POINTS) / 1000
            ax.fill_between(x, np.clip(mean-sd, 0, 1), np.clip(mean+sd, 0, 1), color=color, alpha=.12)
            ax.plot(x, mean, color=color, linewidth=2, label=label)
        ax.set(title=cohort_spec["label"], xlabel="Environment steps (k)", ylabel="Strict success",
               xlim=(0, 1000), ylim=(0, 1))
        ax.grid(True, color="#dddddd"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.savefig(OUT / "training_curves.png", dpi=200); fig.savefig(OUT / "training_curves.pdf"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
    markers = dict(zip(GATES, ("o", "s", "^", "D")))
    for ax, (cohort, cohort_spec) in zip(axes, COHORTS.items()):
        for group, (label, _, color) in cohort_spec["groups"].items():
            xs, ys = [], []
            for gate in GATES:
                item = cross[cohort][group][gate]; xs.append(item["gate_on"]["mean"]); ys.append(item["success"]["mean"])
                ax.scatter(xs[-1], ys[-1], color=color, marker=markers[gate], s=45,
                           label=f"{label}/{GATE_LABELS[gate]}")
            ax.plot(xs, ys, color=color, alpha=.35)
        ax.set(title=cohort_spec["label"], xlabel="Residual intervention rate", ylabel="Strict success",
               xlim=(0, 1.03), ylim=(0, 1))
        ax.grid(True, color="#dddddd"); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.savefig(OUT / "cross_gate.png", dpi=200); fig.savefig(OUT / "cross_gate.pdf"); plt.close(fig)

    block = markdown(training, cross, base)
    (OUT / "SUMMARY.md").write_text("# LCB coefficient ablation\n\n" + block + "\n")
    results = ROOT / "RESULTS.md"; content = results.read_text()
    start, end = "<!-- DCP_LCB100_ABLATION_START -->", "<!-- DCP_LCB100_ABLATION_END -->"
    before, rest = content.split(start, 1); _, after = rest.split(end, 1)
    results.write_text(before + start + "\n" + block + "\n" + end + after)
    print(f"wrote LCB100 ablation under {OUT}")


if __name__ == "__main__":
    main()
