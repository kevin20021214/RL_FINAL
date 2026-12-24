#!/usr/bin/env python3
"""Summarize the Study4 hard-F5B 1M x 5 training comparison."""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "residual/runs/study4/hard_f5b_training"
CONDS = ROOT / "residual/results/study4/conds/f5b_dev_n120.json"
OUT = ROOT / "docs/figures/study4_hard_training"
STEP = 1_000_192
POINTS = list(range(0, 1_000_001, 50_000))
ENV_SHA = "3d43f3b568cb59c4f92c3b0c2a41ba2f9e3ea1908704fe41ca64c54d04d11e62"
CONDS_SHA = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
GROUPS = {
    "RONLY-HARD-F5B-R0": {
        "key": "progressive", "label": "Progressive", "color": "#0072B2", "native": "Always"
    },
    "RONLY-QADV-FLOOR020-HARD-F5B-R0": {
        "key": "qadv_floor", "label": "QADV-floor", "color": "#E69F00", "native": "Target-QADV"
    },
    "RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0": {
        "key": "dcp_lcb", "label": "DCP-LCB", "color": "#009E73", "native": "Target-LCB"
    },
}
WALL_HEIGHT_BINS = [
    (0.04, 0.06, "4–6 cm"),
    (0.06, 0.08, "6–8 cm"),
    (0.08, 0.10, "8–10 cm"),
    (0.10, 0.12, "10–12 cm"),
    (0.12, 0.14, "12–14 cm"),
]


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "values": values}


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def paired(values: list[float]) -> dict:
    mean, sd = statistics.mean(values), statistics.stdev(values)
    half = 2.776 * sd / math.sqrt(len(values))
    return {"mean": mean, "sample_sd": sd, "ci95": [mean - half, mean + half], "values": values}


def complete_run(group: str, seed: int) -> Path:
    valid = []
    for run in RUN_ROOT.glob(f"{group}_s{seed}_*"):
        status_path, config_path = run / "status.json", run / "config.yaml"
        if not status_path.is_file() or not config_path.is_file():
            continue
        status = json.loads(status_path.read_text())
        import yaml

        cfg = yaml.safe_load(config_path.read_text())
        if (status.get("stopped") == "complete" and status.get("counters", {}).get("env_steps") == STEP
                and status.get("nonfinite") == 0 and status.get("termination_mismatch") == 0
                and status.get("eval_points") == POINTS and status.get("group") == group
                and status.get("training_distribution") == "hard-f5b-union"
                and cfg.get("seed") == seed and cfg.get("training_environment", {}).get("sha256") == ENV_SHA
                and cfg.get("eval_conditions", {}).get("sha256") == CONDS_SHA):
            valid.append(run)
    if len(valid) != 1:
        raise ValueError(f"expected exactly one complete run for {group} seed {seed}, found {valid}")
    return valid[0]


def collect() -> tuple[dict, list[dict], list[dict], list[dict], dict]:
    if sha256(CONDS) != CONDS_SHA:
        raise ValueError("F5-BRIDGE condition file hash mismatch")
    conditions = json.loads(CONDS.read_text())
    runs, curve_rows, condition_rows, curves = [], [], [], {}
    final_outcomes: dict[str, list[list[bool]]] = {}
    for group, spec in GROUPS.items():
        group_curves, group_outcomes = [], []
        for seed in range(1, 6):
            run = complete_run(group, seed)
            records = [json.loads(line) for line in (run / "logs/eval.jsonl").read_text().splitlines()]
            by_point = {record["eval_point"]: record for record in records}
            if sorted(by_point) != POINTS or any(by_point[p]["n"] != 120 for p in POINTS):
                raise ValueError(f"invalid evaluation grid: {run}")
            values = np.asarray([by_point[p]["success_strict"] for p in POINTS])
            group_curves.append(values)
            final = by_point[1_000_000]
            outcomes = [value == "strict" for value in final["per_condition_outcome"]]
            if len(outcomes) != 120:
                raise ValueError(f"invalid final outcomes: {run}")
            group_outcomes.append(outcomes)
            trace = run / "eval/critic_gate_01000192.npz"
            if trace.is_file():
                with np.load(trace, allow_pickle=False) as data:
                    gate_on = float(data["on"].mean())
            else:
                if group != "RONLY-HARD-F5B-R0":
                    raise FileNotFoundError(trace)
                gate_on = 1.0
            best = int(np.argmax(values))
            row = {
                "source_group": group, "training_policy": spec["label"], "seed": seed,
                "run_dir": str(run.relative_to(ROOT)), "final_success": float(values[-1]),
                "auc_0_1m": float(np.trapz(values, POINTS) / 1_000_000),
                "best_success": float(values[best]), "best_step": POINTS[best], "native_final_gate_on": gate_on,
            }
            runs.append(row)
            curve_rows.extend({"source_group": group, "training_policy": spec["label"], "seed": seed,
                               "eval_point": point, "success_strict": float(value),
                               "run_dir": str(run.relative_to(ROOT))}
                              for point, value in zip(POINTS, values))
            condition_rows.extend({
                "source_group": group, "training_policy": spec["label"], "seed": seed,
                "cond": item["id"], "cell": item["cell"], "zone": item["zone"],
                "cup_x": item["cup_x"], "wall_height": item["wall_height"],
                "success": int(outcomes[item["id"]]),
            } for item in conditions["conditions"])
        curves[group] = np.stack(group_curves)
        final_outcomes[group] = group_outcomes

    aggregate = {}
    for group in GROUPS:
        selected = [row for row in runs if row["source_group"] == group]
        aggregate[group] = {metric: summary([row[metric] for row in selected])
                            for metric in ("final_success", "auc_0_1m", "best_success", "native_final_gate_on")}
        aggregate[group]["zones"] = {}
        for zone in ("inner", "outer"):
            ids = [item["id"] for item in conditions["conditions"] if item["zone"] == zone]
            aggregate[group]["zones"][zone] = summary(
                [sum(outcomes[i] for i in ids) / len(ids) for outcomes in final_outcomes[group]]
            )
        aggregate[group]["wall_height_bins"] = {}
        for bin_index, (lo, hi, label) in enumerate(WALL_HEIGHT_BINS):
            ids = [item["id"] for item in conditions["conditions"]
                   if lo <= item["wall_height"] < hi or
                   (bin_index == len(WALL_HEIGHT_BINS) - 1 and item["wall_height"] == hi)]
            aggregate[group]["wall_height_bins"][label] = {
                **summary([sum(outcomes[i] for i in ids) / len(ids)
                           for outcomes in final_outcomes[group]]),
                "n_conditions": len(ids), "range_m": [lo, hi],
            }
        aggregate[group]["cells"] = {}
        for cell in range(10):
            ids = [item["id"] for item in conditions["conditions"] if item["cell"] == cell]
            aggregate[group]["cells"][str(cell)] = summary(
                [sum(outcomes[i] for i in ids) / len(ids) for outcomes in final_outcomes[group]]
            )
    base = {row["seed"]: row for row in runs if row["source_group"] == "RONLY-HARD-F5B-R0"}
    effects = {}
    for group in list(GROUPS)[1:]:
        selected = {row["seed"]: row for row in runs if row["source_group"] == group}
        effects[group] = {
            metric: paired([selected[seed][metric] - base[seed][metric] for seed in range(1, 6)])
            for metric in ("final_success", "auc_0_1m")
        }
    return conditions, runs, curve_rows, condition_rows, {"aggregate": aggregate, "effects": effects, "curves": curves}


def make_markdown(data: dict) -> str:
    aggregate, effects = data["aggregate"], data["effects"]
    lines = [
        "### 3.5 Hard-union training：1M × 5 paired seeds",
        "",
        ("三組都在 `configs/env_hard_f5b.yaml` 的連續 hard-union reset distribution上從頭訓練；它包含原本"
         "training support與F5-BRIDGE support。Checkpoint evaluation使用同一F5-BRIDGE 120 conditions，因此"
         "這是 **in-distribution development performance**，不是held-out generalization。"),
        "",
        ("`Inner`／`Outer`只描述cup的初始x距離，不是牆高：Inner是 `0.83–0.89 m` 的3個distance cells"
         "（36 conditions），Outer是 `0.91–1.05 m` 的7個cells（84 conditions）；`0.89–0.91 m`沒有"
         "condition。Outer代表cup起點離robot更遠，但兩者都來自同一組F5-BRIDGE development set，"
         "不是train/test切分，也不保證只有距離這一項難度不同。"),
        "",
        "| Training gate | 1M final | 0–1M AUC | Native residual-on | Inner | Outer |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, spec in GROUPS.items():
        item = aggregate[group]
        lines.append(f"| {spec['label']} | {pct(item['final_success']['mean'])} ± "
                     f"{pct(item['final_success']['sample_sd'])} | {pct(item['auc_0_1m']['mean'])} ± "
                     f"{pct(item['auc_0_1m']['sample_sd'])} | {pct(item['native_final_gate_on']['mean'])} ± "
                     f"{pct(item['native_final_gate_on']['sample_sd'])} | {pct(item['zones']['inner']['mean'])} ± "
                     f"{pct(item['zones']['inner']['sample_sd'])} | {pct(item['zones']['outer']['mean'])} ± "
                     f"{pct(item['zones']['outer']['sample_sd'])} |")
    height_counts = [aggregate[next(iter(GROUPS))]["wall_height_bins"][label]["n_conditions"]
                     for _, _, label in WALL_HEIGHT_BINS]
    lines += [
        "",
        ("同一批final native evaluations依wall height事後分箱如下。五個2 cm bins的condition數依序為 "
         f"`{height_counts}`；表中為5 seeds strict success mean ± sample SD。"),
        "",
        "| Training gate | 4–6 cm | 6–8 cm | 8–10 cm | 10–12 cm | 12–14 cm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, spec in GROUPS.items():
        items = aggregate[group]["wall_height_bins"]
        cells = [f"{pct(items[label]['mean'])} ± {pct(items[label]['sample_sd'])}"
                 for _, _, label in WALL_HEIGHT_BINS]
        lines.append(f"| {spec['label']} | " + " | ".join(cells) + " |")
    lines += ["", "相對hard Progressive的seed-paired效果：", "",
              "| Gate | Final difference | Paired t 95% interval | AUC difference |",
              "|---|---:|---:|---:|"]
    for group in list(GROUPS)[1:]:
        effect = effects[group]
        lines.append(f"| {GROUPS[group]['label']} | {100*effect['final_success']['mean']:+.1f} pp | "
                     f"{100*effect['final_success']['ci95'][0]:+.1f} ～ "
                     f"{100*effect['final_success']['ci95'][1]:+.1f} pp | "
                     f"{100*effect['auc_0_1m']['mean']:+.1f} pp |")
    lines += [
        "",
        ("在這個更寬的training distribution，DCP-LCB同時得到最高final與AUC，並把residual-on降到約40%；"
         "方向上優於hard Progressive，但5-seed final CI仍跨0，應稱為目前最強candidate而非顯著勝者。"),
        ("QADV-floor主要改善inner zone，outer反而沒有超過Progressive；DCP-LCB在inner與outer都較穩。"
         "三組在最遠兩格 `1.01–1.05 m` 仍全部為0，顯示主要限制可能是task feasibility／horizon，"
         "不能靠gate training消除。"),
        ("Wall-height表是post-hoc diagnostic：各bin樣本數不相等，也沒有在每個height bin內控制cup distance、"
         "clearance與其他初始條件。因此可用來找出可能的failure regime，但不能把bin差異單獨歸因於牆高，"
         "也不應從這張表宣稱跨牆高generalization。"),
        ("與『原distribution訓練、再到F5-BRIDGE評估』的47–49%相比，hard-union從頭訓練的32–41%較低；"
         "因此擴大support在固定1M budget下沒有自動提升absolute performance，可能有coverage dilution或"
         "optimization budget不足。這是跨training-distribution比較，不應歸因給gate本身。"),
        "",
        "![Study4 hard training curves](docs/figures/study4_hard_training/training_comparison_1m_5seeds.png)",
        "",
        "![Study4 hard final cells](docs/figures/study4_hard_training/final_native_by_distance_cell.png)",
    ]
    return "\n".join(lines)


def main() -> None:
    conditions, runs, curve_rows, condition_rows, data = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": time.time(), "protocol": "study4_hard_f5b_training_1M_x5",
               "environment_sha256": ENV_SHA, "conditions_sha256": CONDS_SHA,
               "step": STEP, "groups": data["aggregate"], "paired_effects": data["effects"], "runs": runs}
    (OUT / "training_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    for name, rows in (("training_per_seed.csv", runs), ("training_curves.csv", curve_rows),
                       ("final_per_condition.csv", condition_rows)):
        with (OUT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8.7, 5.5), constrained_layout=True)
    for group, spec in GROUPS.items():
        values = data["curves"][group]; mean, sd = values.mean(0), values.std(0, ddof=1)
        x = np.asarray(POINTS) / 1000
        ax.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=spec["color"], alpha=0.14)
        ax.plot(x, mean, color=spec["color"], linewidth=2.4, marker="o", markersize=3.2,
                label=f"{spec['label']} (n=5)")
    ax.set(xlim=(0, 1000), ylim=(0, 0.65), xlabel="Environment steps (k)", ylabel="Strict success",
           title="Study4 hard-union training on F5-BRIDGE development conditions")
    ax.grid(True, color="#d9d9d9", linewidth=0.7); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / "training_comparison_1m_5seeds.png", dpi=200)
    fig.savefig(OUT / "training_comparison_1m_5seeds.pdf"); plt.close(fig)

    centers = np.asarray([(cell[0] + cell[1]) / 2 for cell in conditions["cells"]])
    fig, ax = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
    for group, spec in GROUPS.items():
        means = [data["aggregate"][group]["cells"][str(i)]["mean"] for i in range(10)]
        sds = [data["aggregate"][group]["cells"][str(i)]["sample_sd"] for i in range(10)]
        ax.errorbar(centers, means, yerr=sds, color=spec["color"], marker="o", capsize=3,
                    linewidth=2, label=f"{spec['label']} / {spec['native']}")
    ax.axvspan(0.89, 0.91, color="#eeeeee", zorder=-2)
    ax.set(xlim=(0.825, 1.055), ylim=(0, 1.03), xticks=centers, xlabel="Cup x distance (m)",
           ylabel="Strict success", title="Study4 hard-union final native performance by distance cell")
    ax.grid(True, color="#d9d9d9", linewidth=0.7); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "final_native_by_distance_cell.png", dpi=200)
    fig.savefig(OUT / "final_native_by_distance_cell.pdf"); plt.close(fig)

    block = make_markdown(data)
    (OUT / "SUMMARY.md").write_text("# Study4 hard-union training\n\n" + block + "\n")
    results = ROOT / "RESULTS.md"; content = results.read_text()
    start, end = "<!-- STUDY4_HARD_TRAINING_START -->", "<!-- STUDY4_HARD_TRAINING_END -->"
    if start not in content or end not in content:
        raise ValueError("missing Study4 hard-training RESULTS markers")
    before, rest = content.split(start, 1); _, after = rest.split(end, 1)
    content = before + start + "\n" + block + "\n" + end + after
    content = content.replace("更新日期：2026-12-10", "更新日期：2026-12-13", 1)
    results.write_text(content)
    print(f"wrote Study4 hard-training summary under {OUT}")


if __name__ == "__main__":
    main()
