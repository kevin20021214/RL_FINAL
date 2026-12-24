#!/usr/bin/env python3
"""Summarize current 1M RONLY checkpoints on the frozen Study6 18 cm test set."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "residual/runs/study6/h180_test_native_1m"
CONDS = ROOT / "residual/results/study6/conds/fixwall_test_h180_n240.json"
OUT = ROOT / "docs/figures/study6_h180_current"
STEP = 1_000_192
CONDS_SHA = "bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a"
GROUPS = {
    "RONLY-R0": ("original", "Progressive", "always", "#0072B2"),
    "RONLY-QADV-FLOOR020-R0": ("original", "QADV-floor", "target_qadv_000", "#E69F00"),
    "RONLY-DCP-LCB050-FLOOR020-R0": ("original", "LCB0.5", "target_lcb_b050", "#009E73"),
    "RONLY-DCP-LCB100-FLOOR020-R0": ("original", "LCB1.0", "target_lcb_b100", "#CC79A7"),
    "RONLY-HARD-F5B-R0": ("hard_f5b", "Progressive", "always", "#0072B2"),
    "RONLY-QADV-FLOOR020-HARD-F5B-R0": ("hard_f5b", "QADV-floor", "target_qadv_000", "#E69F00"),
    "RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0": ("hard_f5b", "LCB0.5", "target_lcb_b050", "#009E73"),
    "RONLY-DCP-LCB100-FLOOR020-HARD-F5B-R0": ("hard_f5b", "LCB1.0", "target_lcb_b100", "#CC79A7"),
}
COHORT_LABELS = {
    "original": "Original training distribution",
    "hard_f5b": "Hard-F5B union training distribution",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "values": values}


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def load() -> tuple[dict, list[dict], list[dict], dict]:
    if sha256(CONDS) != CONDS_SHA:
        raise ValueError("Study6 fixed-wall test hash mismatch")
    conds = json.loads(CONDS.read_text())
    items = conds["conditions"]
    if (conds.get("n") != 240 or len(items) != 240 or [item["id"] for item in items] != list(range(240))
            or len(conds.get("cells", [])) != 10 or any(item["wall_height"] != 0.18 for item in items)):
        raise ValueError("invalid Study6 fixed-wall test metadata")
    by_id = {item["id"]: item for item in items}
    policy_rows, condition_rows, aggregate = [], [], {}
    for group, (cohort, label, gate, _) in GROUPS.items():
        aggregate[group] = {"cohort": cohort, "training_policy": label, "native_gate": gate}
        for seed in range(1, 6):
            policy = EVAL_ROOT / f"{group}_s{seed}"
            status = json.loads((policy / "status.json").read_text())
            if (status.get("stopped") != "complete" or status.get("step") != STEP
                    or status.get("gate_set") != "native_1m" or status.get("source_group") != group
                    or status.get("conditions", {}).get("sha256") != CONDS_SHA
                    or status.get("conditions", {}).get("n") != 240
                    or set(status.get("gates", {})) != {gate}
                    or status.get("termination_mismatch") != 0):
                raise ValueError(f"invalid Study6 policy status: {policy}")
            gate_dir = policy / gate / "eval"
            ev = json.loads((gate_dir / f"eval_{STEP:08d}.json").read_text())
            episodes = ev["episodes"]
            if (ev["summary"]["n"] != 240 or ev["summary"]["termination_mismatch"] != 0
                    or sorted(row["cond"] for row in episodes) != list(range(240))):
                raise ValueError(f"invalid Study6 evaluation artifact: {gate_dir}")
            successes = {row["cond"]: row["outcome"] == "strict" for row in episodes}
            with np.load(gate_dir / f"critic_gate_{STEP:08d}.npz", allow_pickle=False) as data:
                gate_on = float(data["on"].mean())
            inner = [idx for idx, item in by_id.items() if item["zone"] == "inner"]
            outer = [idx for idx, item in by_id.items() if item["zone"] == "outer"]
            row = {
                "cohort": cohort, "source_group": group, "training_policy": label, "seed": seed,
                "native_gate": gate, "success": sum(successes.values()) / 240,
                "success_count": sum(successes.values()),
                "inner_success": sum(successes[idx] for idx in inner) / len(inner),
                "outer_success": sum(successes[idx] for idx in outer) / len(outer),
                "gate_on": gate_on, "run_dir": str(policy.relative_to(ROOT)),
                "training_run": status["training_run"],
            }
            policy_rows.append(row)
            condition_rows.extend({
                "cohort": cohort, "source_group": group, "training_policy": label, "seed": seed,
                "native_gate": gate, "condition_id": idx, "cell": by_id[idx]["cell"],
                "zone": by_id[idx]["zone"], "cup_x": by_id[idx]["cup_x"],
                "wall_height": by_id[idx]["wall_height"], "success": int(successes[idx]),
            } for idx in range(240))
        selected = [row for row in policy_rows if row["source_group"] == group]
        aggregate[group].update({metric: stats([row[metric] for row in selected])
                                 for metric in ("success", "inner_success", "outer_success", "gate_on")})
        aggregate[group]["pooled_success_count"] = sum(row["success_count"] for row in selected)
        aggregate[group]["pooled_n"] = 1200
        aggregate[group]["cells"] = {}
        for cell in range(10):
            seed_rates = []
            for seed in range(1, 6):
                rows = [row for row in condition_rows if row["source_group"] == group
                        and row["seed"] == seed and row["cell"] == cell]
                seed_rates.append(sum(row["success"] for row in rows) / len(rows))
            aggregate[group]["cells"][str(cell)] = stats(seed_rates)
    if len(policy_rows) != 40 or len(condition_rows) != 9600:
        raise ValueError("Study6 matrix is not 40 policies x 240 conditions")
    return conds, policy_rows, condition_rows, aggregate


def markdown(aggregate: dict) -> str:
    lines = [
        "### 3.7 Fixed-wall 18 cm test：current 1M checkpoints",
        "",
        ("固定使用 `results/study6/conds/fixwall_test_h180_n240.json`（SHA `bd5467f6...ca057a`）的240個"
         "新placements：每個distance cell 24題，Inner 72題、Outer 168題，所有wall height均為18 cm。"
         "每組是5個預先選定的1M checkpoints；deployment gate也在看test結果前固定為該training policy的"
         "native gate，沒有在test set上做threshold或cross-gate選擇。"),
        "",
        ("18 cm超出original training的13 cm上限，也超出hard-F5B training的14 cm上限。對hard-trained"
         "policies主要是wall-height shift；對original-trained policies，部分Outer cup distances也同時超出"
         "原本0.95 m的training上限。"),
        "",
    ]
    for cohort in ("original", "hard_f5b"):
        lines += [f"#### {COHORT_LABELS[cohort]}", "",
                  "| Training policy / native gate | All 240 | Inner 72 | Outer 168 | Residual-on | Pooled successes |",
                  "|---|---:|---:|---:|---:|---:|"]
        for group, (group_cohort, label, gate, _) in GROUPS.items():
            if group_cohort != cohort:
                continue
            item = aggregate[group]
            lines.append(
                f"| {label} / `{gate}` | {pct(item['success']['mean'])} ± {pct(item['success']['sample_sd'])} | "
                f"{pct(item['inner_success']['mean'])} ± {pct(item['inner_success']['sample_sd'])} | "
                f"{pct(item['outer_success']['mean'])} ± {pct(item['outer_success']['sample_sd'])} | "
                f"{pct(item['gate_on']['mean'])} ± {pct(item['gate_on']['sample_sd'])} | "
                f"{item['pooled_success_count']}/{item['pooled_n']} |"
            )
        lines.append("")
    lines += [
        ("這是固定test protocol的描述性比較。18 cm是先前用另一組joint-model development results選出的"
         "stress height；本研究的current checkpoints沒有用這240題選checkpoint或gate，但這也不是最終盲測。"
         "後續不應根據本表再調gate並回到同一test set宣稱改善。"),
        "",
        "![Study6 current checkpoints by distance cell](docs/figures/study6_h180_current/native_success_by_distance_cell.png)",
    ]
    return "\n".join(lines)


def main() -> None:
    conds, policy_rows, condition_rows, aggregate = load()
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": time.time(), "protocol": "study6_h180_test_native_1M_x5",
               "conditions": {"path": str(CONDS.relative_to(ROOT)), "sha256": CONDS_SHA, "n": 240},
               "step": STEP, "groups": aggregate, "runs": policy_rows}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    for name, rows in (("per_policy.csv", policy_rows), ("per_condition.csv", condition_rows)):
        with (OUT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    centers = np.asarray([(cell[0] + cell[1]) / 2 for cell in conds["cells"]])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True, sharey=True)
    for ax, cohort in zip(axes, ("original", "hard_f5b")):
        for group, (group_cohort, label, _, color) in GROUPS.items():
            if group_cohort != cohort:
                continue
            means = [aggregate[group]["cells"][str(cell)]["mean"] for cell in range(10)]
            sds = [aggregate[group]["cells"][str(cell)]["sample_sd"] for cell in range(10)]
            ax.errorbar(centers, means, yerr=sds, color=color, marker="o", capsize=2.5,
                        linewidth=2, label=label)
        ax.axvspan(0.89, 0.91, color="#eeeeee", zorder=-2)
        ax.set(title=COHORT_LABELS[cohort], xlabel="Cup x distance (m)", ylabel="Strict success",
               xlim=(0.825, 1.055), ylim=(0, 1.03), xticks=centers)
        ax.grid(True, color="#d9d9d9", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Study6 fixed 18 cm wall test (native gates, mean ± SD, n=5)")
    fig.savefig(OUT / "native_success_by_distance_cell.png", dpi=200)
    fig.savefig(OUT / "native_success_by_distance_cell.pdf")
    plt.close(fig)

    block = markdown(aggregate)
    (OUT / "SUMMARY.md").write_text("# Study6 fixed-wall test\n\n" + block + "\n")
    results = ROOT / "RESULTS.md"
    content = results.read_text()
    start, end = "<!-- STUDY6_H180_CURRENT_START -->", "<!-- STUDY6_H180_CURRENT_END -->"
    if start not in content or end not in content:
        raise ValueError("missing Study6 RESULTS markers")
    before, rest = content.split(start, 1); _, after = rest.split(end, 1)
    results.write_text(before + start + "\n" + block + "\n" + end + after)
    print(f"wrote Study6 h180 summary under {OUT}")


if __name__ == "__main__":
    main()
