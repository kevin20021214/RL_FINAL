#!/usr/bin/env python3
"""Summarize §3.5 hard-union policies on rlood_cup_n240, native gates only."""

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


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "residual/runs/study4/hard_union_rlood_cup_native"
CONDS = ROOT / "residual/results/study6/rlood_cup/conds/rlood_cup_n240.json"
OUT = ROOT / "docs/figures/study4_hard_union_rlood_cup_native"
STEP = 1_000_192
GROUPS = {
    "RONLY-HARD-F5B-R0": ("Progressive", "always", "Always", "#0072B2"),
    "RONLY-QADV-FLOOR020-HARD-F5B-R0": ("QADV-floor", "target_qadv_000", "Target-QADV > 0", "#E69F00"),
    "RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0": ("DCP-LCB", "target_lcb_b050", "Target-LCB beta=0.5 > 0", "#009E73"),
}
ZONES = ("inner", "outer", "all")


def stats(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "values": values}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def read_eval(root: Path, gate: str, zone_of: dict[int, str], cell_of: dict[int, int]) -> dict:
    status = json.loads((root / "status.json").read_text())
    if status.get("stopped") != "complete" or status.get("termination_mismatch") != 0:
        raise ValueError(f"incomplete evaluation: {root}")
    ev = json.loads((root / gate / "eval" / f"eval_{STEP:08d}.json").read_text())
    episodes = ev["episodes"]
    if len(episodes) != 240 or ev["summary"]["termination_mismatch"] != 0:
        raise ValueError(f"invalid episodes: {root}/{gate}")
    rates = {}
    for zone in ZONES:
        selected = [e for e in episodes if zone == "all" or zone_of[int(e["cond"])] == zone]
        rates[zone] = sum(e["outcome"] == "strict" for e in selected) / len(selected)
    per_cell = []
    for cell in range(10):
        selected = [e for e in episodes if cell_of[int(e["cond"])] == cell]
        per_cell.append(sum(e["outcome"] == "strict" for e in selected) / len(selected))
    with np.load(root / gate / "eval" / f"critic_gate_{STEP:08d}.npz", allow_pickle=False) as data:
        on = float(data["on"].mean())
    return {"rates": rates, "per_cell": per_cell, "residual_on": on,
            "conditions": status["conditions"], "run_dir": str(root.relative_to(ROOT))}


def collect() -> tuple[dict, list[dict], dict]:
    payload = json.loads(CONDS.read_text())
    conds = payload["conditions"]
    zone_of = {int(c["id"]): c["zone"] for c in conds}
    cell_of = {int(c["id"]): int(c["cell"]) for c in conds}

    base = read_eval(RUN_ROOT / "base_s1", "residual_off", zone_of, cell_of)
    if base["residual_on"] != 0.0:
        raise ValueError("base policy executed residual actions")

    rows = []
    aggregate = {}
    for group, (label, gate, gate_label, _) in GROUPS.items():
        for seed in range(1, 6):
            item = read_eval(RUN_ROOT / f"{group}_s{seed}", gate, zone_of, cell_of)
            rows.append({"source_group": group, "training_policy": label, "native_gate": gate_label, "seed": seed,
                         "inner": item["rates"]["inner"], "outer": item["rates"]["outer"],
                         "all": item["rates"]["all"], "residual_on": item["residual_on"],
                         "per_cell": item["per_cell"], "run_dir": item["run_dir"]})
        selected = [r for r in rows if r["source_group"] == group]
        aggregate[group] = {key: stats([r[key] for r in selected])
                            for key in ("inner", "outer", "all", "residual_on")}
        aggregate[group]["per_cell"] = [stats([r["per_cell"][i] for r in selected]) for i in range(10)]
    return base, rows, aggregate


def markdown(base: dict, rows: list[dict], aggregate: dict) -> str:
    lines = [
        "#### Frozen `rlood_cup_n240` native-only evaluation", "",
        "使用固定 `results/study6/rlood_cup/conds/rlood_cup_n240.json` 的240 conditions：Inner 120、Outer 120，"
        "wall height 4–14 cm、cup x 0.83–1.05 m。三組均使用同一批Hard-F5B-union 1M checkpoints與seeds 1–5；"
        "每個actor只使用其native deployment gate，不做cross-gate或threshold selection。Base VLA是一次deterministic "
        "residual-OFF reference，沒有RL seed或AUC。", "",
        "| Evaluation policy / native gate | Inner 120 | Outer 120 | All 240 | Residual-on |", "|---|---:|---:|---:|---:|",
        f"| Base VLA / residual OFF | {pct(base['rates']['inner'])} | {pct(base['rates']['outer'])} | "
        f"{pct(base['rates']['all'])} | {pct(base['residual_on'])} |",
    ]
    for group, (label, _, gate_label, _) in GROUPS.items():
        item = aggregate[group]
        lines.append(f"| {label} / {gate_label} | {pct(item['inner']['mean'])} ± {pct(item['inner']['sample_sd'])} | "
                     f"{pct(item['outer']['mean'])} ± {pct(item['outer']['sample_sd'])} | "
                     f"{pct(item['all']['mean'])} ± {pct(item['all']['sample_sd'])} | "
                     f"{pct(item['residual_on']['mean'])} ± {pct(item['residual_on']['sample_sd'])} |")
    lines += ["", "Per-seed native success：", "",
              "| Training policy | Seed | Inner | Outer | All | Residual-on |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['training_policy']} | {row['seed']} | {pct(row['inner'])} | {pct(row['outer'])} | "
                     f"{pct(row['all'])} | {pct(row['residual_on'])} |")
    lines += ["", "這個set只用於native-policy robustness描述；沒有在outcomes上挑gate。Base只有一次deterministic rollout，"
              "不能把它的單次值當作5-seed variance estimate。", "",
              "![Hard-union native success by zone](docs/figures/study4_hard_union_rlood_cup_native/native_success_by_zone.png)", "",
              "![Hard-union native success by cell](docs/figures/study4_hard_union_rlood_cup_native/native_success_by_cell.png)"]
    return "\n".join(lines)


def plot(base: dict, aggregate: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = ["Base VLA", "Progressive", "QADV-floor", "DCP-LCB"]
    colors = ["#777777"] + [x[3] for x in GROUPS.values()]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    x = np.arange(len(labels)); width = 0.24
    for j, zone in enumerate(ZONES):
        means = [base["rates"][zone]] + [aggregate[g][zone]["mean"] for g in GROUPS]
        errors = [0.0] + [aggregate[g][zone]["sample_sd"] for g in GROUPS]
        bars = ax.bar(x + (j - 1) * width, means, width, yerr=errors, capsize=3, label=zone.capitalize(),
                      color=colors, alpha=0.58 + 0.18 * j)
        for bar, value in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, value + .015, f"{100*value:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("Strict success"); ax.grid(axis="y", color="#dddddd")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.savefig(OUT / "native_success_by_zone.png", dpi=200); fig.savefig(OUT / "native_success_by_zone.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    cells = np.arange(10)
    ax.plot(cells, base["per_cell"], marker="o", color=colors[0], label="Base VLA")
    for group, (label, _, _, color) in GROUPS.items():
        mean = np.array([x["mean"] for x in aggregate[group]["per_cell"]])
        sd = np.array([x["sample_sd"] for x in aggregate[group]["per_cell"]])
        ax.plot(cells, mean, marker="o", color=color, label=label)
        ax.fill_between(cells, np.clip(mean-sd, 0, 1), np.clip(mean+sd, 0, 1), color=color, alpha=.12)
    ax.axvspan(-.5, 2.5, color="#56B4E9", alpha=.08, label="Inner cells")
    ax.set(xlabel="Cup-distance cell", ylabel="Strict success", xticks=cells, ylim=(0, 1))
    ax.grid(True, color="#dddddd"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, ncol=2)
    fig.savefig(OUT / "native_success_by_cell.png", dpi=200); fig.savefig(OUT / "native_success_by_cell.pdf"); plt.close(fig)


def main() -> None:
    base, rows, aggregate = collect()
    plot(base, aggregate)
    serial_rows = [{**r, "per_cell": json.dumps(r["per_cell"])} for r in rows]
    with (OUT / "per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(serial_rows[0])); writer.writeheader(); writer.writerows(serial_rows)
    summary = {"created_at": time.time(), "conditions": str(CONDS.relative_to(ROOT)), "base": base,
               "per_seed": rows, "aggregate": aggregate}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    block = markdown(base, rows, aggregate)
    (OUT / "SUMMARY.md").write_text("# Hard-union native evaluation on rlood_cup_n240\n\n" + block + "\n")

    results = ROOT / "RESULTS.md"
    content = results.read_text()
    start, end = "<!-- HARD_RLOOD_NATIVE_START -->", "<!-- HARD_RLOOD_NATIVE_END -->"
    before, rest = content.split(start, 1)
    _, after = rest.split(end, 1)
    results.write_text(before + start + "\n" + block + "\n" + end + after)
    print(f"wrote hard-union native rlood summary under {OUT}")


if __name__ == "__main__":
    main()
