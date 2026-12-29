"""Compare native, cross-gate and base-only Cup evaluations on one condition set."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from experiments._summary import (
    NATIVE, RESIDUAL, STEP, breakdown, conditions, mean_sd, pct, policy_name, write_csv,
)
from experiments.run_when_gate import GATES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PRIMARY = ("always", "target_qadv_000", "target_lcb_b050")
SETS = {
    "primary_1m": PRIMARY,
    "lcb_beta_ablation_1m": (*PRIMARY, "target_lcb_b100"),
    "base_only": ("residual_off",),
    "standard": ("always", "qadv_m010", "qadv_000", "qadv_p005", "unc050"),
    "frozen_ablation": ("always", "frozen_qadv_000"),
}
GATE_NAMES = {value: key for key, value in NATIVE.items()}
GATE_NAMES.update(always="always", residual_off="off", qadv_m010="mean > -0.01",
                  qadv_000="mean > 0", qadv_p005="mean > 0.005", frozen_qadv_000="frozen mean")


def expected_gates(group, gate_set):
    if gate_set != "native_1m":
        return SETS[gate_set]
    prefix = group.replace("-HARD-F5B-R0", "-R0")
    for name, (_, key) in GATES.items():
        if prefix == key and name in NATIVE:
            return (NATIVE[name],)
    raise ValueError(f"unknown native gate for {group}")


def load_gate(folder, gate, step, items):
    path = folder / gate / "eval"
    data = json.loads((path / f"eval_{step:08d}.json").read_text())
    summary, episodes = data["summary"], data["episodes"]
    successes = {ep["cond"]: int(ep["outcome"] == "strict") for ep in episodes}
    if (summary["termination_mismatch"] or summary["n"] != len(items)
            or len(episodes) != len(items) or successes.keys() != items.keys()
            or not math.isclose(sum(successes.values()) / len(items), summary["success_strict"], abs_tol=1e-7)):
        raise ValueError(f"invalid episodes or success count: {path}")
    with np.load(path / f"critic_gate_{step:08d}.npz", allow_pickle=False) as trace:
        metrics = {"gate_on": float(trace["on"].mean())}
        for key in ("q_adv", "q_unc"):
            metrics[key] = float(trace[key].mean()) if key in trace else None
    metrics.update(successes=sum(successes.values()), n=len(items), success_strict=summary["success_strict"])
    metrics.update(breakdown(successes, items))
    return metrics, episodes


def collect(root, fallback, condition_path, step, seeds):
    folders = {}
    for directory in ([fallback, root] if fallback else [root]):
        runs = list(directory.glob("*/status.json"))
        if not runs:
            raise ValueError(f"no evaluation runs in {directory}")
        folders.update({p.parent.name: p.parent for p in runs})
    rows, episodes = [], []
    items = None
    seen = set()
    for folder in sorted(folders.values()):
        status = json.loads((folder / "status.json").read_text())
        meta = status["conditions"]
        if items is None:
            digest = meta["sha256"]
            items = conditions(condition_path or RESIDUAL / meta["path"], digest)
        group = status["source_group"]
        gate_set = status.get("gate_set", "standard")
        gates = expected_gates(group, gate_set)
        if (status["stopped"] != "complete" or status["termination_mismatch"]
                or status.get("step", 600064) != step or set(status["gates"]) != set(gates)
                or meta["sha256"] != digest or meta["n"] != len(items)):
            raise ValueError(f"incomplete or incompatible evaluation: {folder}")
        if gate_set == "base_only":
            group = "base"
        seed = int(status["seed"])
        for gate in gates:
            key = (group, gate, seed)
            if key in seen:
                raise ValueError(f"duplicate evaluation: {key}")
            seen.add(key)
            metrics, records = load_gate(folder, gate, step, items)
            info = dict(source_group=group, training_policy=policy_name(group), seed=seed,
                        policy=status["policy_name"], evaluation_gate=gate)
            rows.append({**info, **metrics, "run_dir": str(folder)})
            for ep in records:
                item = items[ep["cond"]]
                episodes.append({**info, "cond": ep["cond"], "zone": item.get("zone"),
                                 "cell": item.get("cell"), "wall_height": item.get("wall_height"),
                                 "success": int(ep["outcome"] == "strict"),
                                 "outcome": ep["outcome"], "length": ep["length"]})
    for group, gate in {(g, k) for g, k, _ in seen if g != "base"}:
        actual = {s for g, k, s in seen if (g, k) == (group, gate)}
        if actual != set(seeds):
            raise ValueError(f"{group}/{gate}: expected seeds {seeds}, found {sorted(actual)}")
    return rows, episodes, digest


def aggregate(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["source_group"], row["evaluation_gate"]][row["seed"]] = row
    result = {}
    for (group, gate), runs in groups.items():
        ordered = [runs[s] for s in sorted(runs)]
        metrics = {"success": mean_sd([r["success_strict"] for r in ordered]),
                   "gate_on": mean_sd([r["gate_on"] for r in ordered]), "seeds": sorted(runs)}
        for key in ordered[0]:
            if key.startswith(("zone_", "cell_", "wall_height_")):
                metrics[key] = mean_sd([r[key] for r in ordered])
        always = groups.get((group, "always"))
        if always:
            metrics["paired_success_delta_vs_always"] = [
                r["success_strict"] - always[r["seed"]]["success_strict"] for r in ordered]
        result.setdefault(group, {})[gate] = metrics
    return result


def report(out, rows, episodes, digest, step):
    out.mkdir(parents=True, exist_ok=True)
    groups = aggregate(rows)
    payload = dict(step=step, conditions_sha256=digest, groups=groups, runs=rows)
    (out / "evaluation_gate_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_csv(out / "evaluation_gate_per_policy.csv", rows)
    write_csv(out / "evaluation_gate_per_condition.csv", episodes)
    lines = [f"# Evaluation at {step:,} steps", "",
             "| Training | Gate | Seeds | Strict success | Gate on | Δ vs always (pp) | Inner | Outer |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    labels, means, errors = [], [], []
    for group, gates in groups.items():
        for gate, metrics in gates.items():
            name = GATE_NAMES.get(gate, gate)
            avg = metrics["success"]["mean"]
            sd = metrics["success"]["sample_sd"]
            success = pct(avg) + (f" ± {pct(sd)}" if sd is not None else "")
            delta = metrics.get("paired_success_delta_vs_always")
            change = f"{100 * np.mean(delta):+.1f}" if delta and gate != "always" else "—"
            zones = [pct(metrics[k]["mean"]) if k in metrics else "—" for k in ("zone_inner", "zone_outer")]
            lines.append(f"| {policy_name(group)} | {name} | {len(metrics['seeds'])} | {success} | "
                         f"{pct(metrics['gate_on']['mean'])} | {change} | {zones[0]} | {zones[1]} |")
            labels.append(f"{policy_name(group)} / {name}")
            means.append(avg)
            errors.append(sd or 0)
    fig, ax = plt.subplots(figsize=(9, 1.5 + len(labels) * 0.38), constrained_layout=True)
    ax.barh(labels, means, xerr=errors, capsize=3, color="#297a99")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Strict success (mean ± sample SD across seeds)")
    fig.savefig(out / "evaluation_comparison.png", dpi=180)
    plt.close(fig)
    lines.extend(["", "![Evaluation comparison](evaluation_comparison.png)", ""])
    (out / "EVALUATION_SUMMARY.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--fallback-eval-root", type=Path)
    parser.add_argument("--conditions", type=Path)
    parser.add_argument("--step", type=int, default=STEP)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, episodes, digest = collect(args.eval_root, args.fallback_eval_root, args.conditions,
                                     args.step, args.seeds)
    report(args.out, rows, episodes, digest, args.step)


if __name__ == "__main__":
    main()
