#!/usr/bin/env python3
"""Summarize Study4 F5-BRIDGE cross-gate evaluation by distance cell."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "residual/results/study4"))
from cells_summary import count  # noqa: E402

STEP = 1_000_192
EXPECTED_SHA256 = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
GATES = ("always", "target_qadv_000", "target_lcb_b050")
GATE_LABELS = {
    "always": "Always",
    "target_qadv_000": "Target-QADV > 0",
    "target_lcb_b050": "Target-LCB beta=0.5 > 0",
}
GROUPS = {
    "RONLY-R0": {
        "label": "Progressive baseline", "color": "#0072B2", "native": "always"
    },
    "RONLY-QADV-FLOOR020-R0": {
        "label": "QADV-floor", "color": "#E69F00", "native": "target_qadv_000"
    },
    "RONLY-DCP-LCB050-FLOOR020-R0": {
        "label": "DCP-LCB", "color": "#009E73", "native": "target_lcb_b050"
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stats(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values),
        "values": values,
    }


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def load_matrix(eval_root: Path, cond_path: Path) -> tuple[dict, list[dict], list[dict]]:
    cond_sha = sha256(cond_path)
    if cond_sha != EXPECTED_SHA256:
        raise ValueError(f"Study4 condition hash mismatch: {cond_sha}")
    conds = json.loads(cond_path.read_text())
    if (conds.get("n") != 120 or conds.get("per_cell") != 12 or len(conds.get("cells", [])) != 10
            or [item["id"] for item in conds["conditions"]] != list(range(120))):
        raise ValueError("invalid Study4 F5-BRIDGE condition metadata")

    policy_rows, episode_rows = [], []
    for group, spec in GROUPS.items():
        for seed in range(1, 6):
            policy = f"{group}_s{seed}"
            policy_dir = eval_root / policy
            status_path = policy_dir / "status.json"
            if not status_path.is_file():
                raise FileNotFoundError(status_path)
            status = json.loads(status_path.read_text())
            if (status.get("stopped") != "complete" or status.get("source_group") != group
                    or int(status.get("seed", -1)) != seed or status.get("step") != STEP
                    or status.get("gate_set") != "primary_1m" or status.get("termination_mismatch") != 0
                    or status.get("conditions", {}).get("sha256") != cond_sha):
                raise ValueError(f"invalid Study4 evaluation status: {policy_dir}")
            for gate in GATES:
                gate_dir = policy_dir / gate / "eval"
                ev = json.loads((gate_dir / f"eval_{STEP:08d}.json").read_text())
                if (ev["summary"]["n"] != 120 or ev["summary"]["termination_mismatch"] != 0
                        or sorted(ep["cond"] for ep in ev["episodes"]) != list(range(120))):
                    raise ValueError(f"invalid evaluation episodes: {policy_dir}/{gate}")
                with np.load(gate_dir / f"critic_gate_{STEP:08d}.npz", allow_pickle=False) as trace:
                    policy_rows.append({
                        "source_group": group,
                        "training_policy": spec["label"],
                        "policy": policy,
                        "seed": seed,
                        "evaluation_gate": gate,
                        "native": int(gate == spec["native"]),
                        "success_strict": ev["summary"]["success_strict"],
                        "successes": sum(ep["outcome"] == "strict" for ep in ev["episodes"]),
                        "n": 120,
                        "gate_on": float(trace["on"].mean()),
                        "q_adv": float(trace["q_adv"].mean()),
                        "q_unc": float(trace["q_unc"].mean()),
                        "physical_gpu": status.get("physical_gpu"),
                        "run_dir": str(policy_dir.relative_to(ROOT)),
                    })
                by_id = {item["id"]: item for item in conds["conditions"]}
                for ep in ev["episodes"]:
                    item = by_id[ep["cond"]]
                    episode_rows.append({
                        "source_group": group,
                        "training_policy": spec["label"],
                        "policy": policy,
                        "seed": seed,
                        "evaluation_gate": gate,
                        "native": int(gate == spec["native"]),
                        "cond": ep["cond"],
                        "cell": item["cell"],
                        "zone": item["zone"],
                        "cup_x": item["cup_x"],
                        "wall_height": item["wall_height"],
                        "success": int(ep["outcome"] == "strict"),
                        "outcome": ep["outcome"],
                        "length": ep["length"],
                    })
    if len(policy_rows) != 45 or len(episode_rows) != 5_400:
        raise ValueError("Study4 evaluation matrix is not 15 policies x 3 gates x 120 conditions")
    return conds, policy_rows, episode_rows


def summarize(conds: dict, policy_rows: list[dict], episode_rows: list[dict]) -> tuple[dict, list[dict]]:
    aggregate, cell_rows = {}, []
    for group, spec in GROUPS.items():
        aggregate[group] = {}
        for gate in GATES:
            policies = sorted(
                (row for row in policy_rows if row["source_group"] == group
                 and row["evaluation_gate"] == gate), key=lambda row: row["seed"]
            )
            gate_summary = {
                "success": stats([row["success_strict"] for row in policies]),
                "gate_on": stats([row["gate_on"] for row in policies]),
                "cells": {},
                "zones": {},
            }
            for cell, definition in enumerate(conds["cells"]):
                lo, hi, inclusive_hi, zone = definition
                seed_rates = []
                evals = []
                for seed in range(1, 6):
                    selected = [row for row in episode_rows if row["source_group"] == group
                                and row["evaluation_gate"] == gate and row["seed"] == seed]
                    reconstructed = {"episodes": [{"cond": row["cond"],
                                                    "outcome": "strict" if row["success"] else row["outcome"]}
                                                   for row in selected]}
                    evals.append(reconstructed)
                    n, k = count(conds, [reconstructed])
                    seed_rates.append(k[cell] / n[cell])
                n_all, k_all = count(conds, evals)
                summary = stats(seed_rates)
                summary.update({"successes": k_all[cell], "n": n_all[cell], "pooled": k_all[cell] / n_all[cell]})
                gate_summary["cells"][str(cell)] = summary
                cell_rows.append({
                    "source_group": group,
                    "training_policy": spec["label"],
                    "evaluation_gate": gate,
                    "native": int(gate == spec["native"]),
                    "cell": cell,
                    "cup_x_lo": lo,
                    "cup_x_hi": hi,
                    "inclusive_hi": int(inclusive_hi),
                    "zone": zone,
                    "success_mean": summary["mean"],
                    "success_sample_sd": summary["sample_sd"],
                    "successes": k_all[cell],
                    "n": n_all[cell],
                    **{f"seed_{seed}": seed_rates[seed - 1] for seed in range(1, 6)},
                })
            for zone in ("inner", "outer"):
                seed_rates = []
                for seed in range(1, 6):
                    selected = [row for row in episode_rows if row["source_group"] == group
                                and row["evaluation_gate"] == gate and row["seed"] == seed
                                and row["zone"] == zone]
                    seed_rates.append(sum(row["success"] for row in selected) / len(selected))
                gate_summary["zones"][zone] = stats(seed_rates)
            aggregate[group][gate] = gate_summary
    return aggregate, cell_rows


def markdown(conds: dict, aggregate: dict, out: Path) -> str:
    lines = [
        "### 3.4 Harder frozen development set：Study4 F5-BRIDGE",
        "",
        ("這是新提供的 **harder development set**，不是未見過的 held-out test。固定120 conditions、"
         "10個 cup-distance cells（每格12），condition SHA `23fcb2f...a9718`；三組均使用同一批"
         "1M final checkpoints、seeds 1–5，並在 GPU 6 跑 Always／QADV／LCB 三種 deployment gates。"),
        "",
        ("`Inner`／`Outer`是cup初始x距離分區，與牆高無關：Inner為 `0.83–0.89 m`（3 cells、"
         "36 conditions），Outer為 `0.91–1.05 m`（7 cells、84 conditions）；`0.89–0.91 m`沒有"
         "condition。兩區都是同一development set，不是train/test切分。"),
        "",
        "Native gate 的 strict success（5 seeds mean ± SD）：",
        "",
        "| Training policy / native deployment | Inner (0.83–0.89 m) | Outer (0.91–1.05 m) | All 120 | Residual-on |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, spec in GROUPS.items():
        gate = spec["native"]
        item = aggregate[group][gate]
        lines.append(
            f"| {spec['label']} / {GATE_LABELS[gate]} | "
            f"{pct(item['zones']['inner']['mean'])} ± {pct(item['zones']['inner']['sample_sd'])} | "
            f"{pct(item['zones']['outer']['mean'])} ± {pct(item['zones']['outer']['sample_sd'])} | "
            f"{pct(item['success']['mean'])} ± {pct(item['success']['sample_sd'])} | "
            f"{pct(item['gate_on']['mean'])} ± {pct(item['gate_on']['sample_sd'])} |"
        )
    lines += ["", "完整 cross-gate（success / residual-on）：", "",
              "| Trained policy | Always | Target-QADV > 0 | Target-LCB beta=0.5 > 0 |",
              "|---|---:|---:|---:|"]
    for group, spec in GROUPS.items():
        values = []
        for gate in GATES:
            item = aggregate[group][gate]
            values.append(f"{pct(item['success']['mean'])} ± {pct(item['success']['sample_sd'])} / "
                          f"on {pct(item['gate_on']['mean'])} ± {pct(item['gate_on']['sample_sd'])}")
        lines.append(f"| {spec['label']} | " + " | ".join(values) + " |")
    lines += [
        "",
        "最遠兩格是刻意的 failure-floor probe；若三組都接近0，不能用該區域的平手推論方法等價。",
        "這批 set 已被稱為 development set，因此可用來做較難條件的 robustness 比較，但不把措辭升級為 held-out generalization。",
        "",
        "![Study4 F5-BRIDGE native distance cells](docs/figures/study4_f5b_primary_cross_gate/native_success_by_distance_cell.png)",
    ]
    return "\n".join(lines)


def write_outputs(eval_root: Path, cond_path: Path, out: Path, update_results: bool) -> None:
    conds, policy_rows, episode_rows = load_matrix(eval_root, cond_path)
    aggregate, cell_rows = summarize(conds, policy_rows, episode_rows)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": time.time(),
        "protocol": "study4_f5b_1M_x5_cross_gate",
        "step": STEP,
        "conditions": {"path": str(cond_path), "sha256": sha256(cond_path), "n": 120,
                       "per_cell": 12, "cells": conds["cells"]},
        "eval_root": str(eval_root),
        "groups": aggregate,
    }
    (out / "study4_f5b_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    for name, rows in (("per_policy.csv", policy_rows), ("per_condition.csv", episode_rows),
                       ("per_cell.csv", cell_rows)):
        with (out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    centers = np.asarray([(cell[0] + cell[1]) / 2 for cell in conds["cells"]])
    fig, ax = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
    for group, spec in GROUPS.items():
        gate = spec["native"]
        means = np.asarray([aggregate[group][gate]["cells"][str(i)]["mean"] for i in range(10)])
        sds = np.asarray([aggregate[group][gate]["cells"][str(i)]["sample_sd"] for i in range(10)])
        ax.errorbar(centers, means, yerr=sds, color=spec["color"], marker="o", capsize=3,
                    linewidth=2, label=f"{spec['label']} / {GATE_LABELS[gate]}")
    ax.axvspan(0.89, 0.91, color="#eeeeee", zorder=-2)
    ax.axvline(0.90, color="#999999", linestyle="--", linewidth=1)
    ax.set(xlim=(0.825, 1.055), ylim=(0, 1.03), xlabel="Cup x distance (m)",
           ylabel="Strict success", title="Study4 F5-BRIDGE: native gate by distance cell (mean ± SD, n=5)")
    ax.set_xticks(centers)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "native_success_by_distance_cell.png", dpi=200)
    fig.savefig(out / "native_success_by_distance_cell.pdf")
    plt.close(fig)

    block = markdown(conds, aggregate, out)
    (out / "STUDY4_F5B_SUMMARY.md").write_text("# Study4 F5-BRIDGE evaluation\n\n" + block + "\n")
    if update_results:
        results = ROOT / "RESULTS.md"
        content = results.read_text()
        start, end = "<!-- STUDY4_F5B_START -->", "<!-- STUDY4_F5B_END -->"
        if start not in content or end not in content:
            raise ValueError("missing Study4 RESULTS markers")
        before, rest = content.split(start, 1)
        _, after = rest.split(end, 1)
        content = before + start + "\n" + block + "\n" + end + after
        content = content.replace("更新日期：2026-12-09", "更新日期：2026-12-10", 1)
        results.write_text(content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--update-results", action="store_true")
    args = parser.parse_args()
    write_outputs(args.eval_root.resolve(), args.conditions.resolve(), args.out.resolve(), args.update_results)
    print(f"wrote Study4 F5-BRIDGE summary under {args.out.resolve()}")


if __name__ == "__main__":
    main()
