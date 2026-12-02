"""Pure-Python summaries for the fixed Cartesian-offset P0 experiment."""
from __future__ import annotations

from collections import defaultdict

from t1rl.analysis.stats import wilson
from t1rl.data.conditions import NARROW

DISTANCE_BIN_EDGES_CM = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)


def cup_support(cup_x: float) -> tuple[float, str]:
    """Return distance to the narrow cup-x support and its side."""
    lo, hi = NARROW["cup_x"]
    if cup_x < lo:
        return lo - cup_x, "low"
    if cup_x > hi:
        return cup_x - hi, "high"
    return 0.0, "id"


def distance_bin(distance_m: float) -> str:
    """Stable centimeter bins for success-vs-distance reporting."""
    distance_cm = round(100.0 * distance_m, 9)
    if distance_cm == 0:
        return "0"
    for lo, hi in zip(DISTANCE_BIN_EDGES_CM, DISTANCE_BIN_EDGES_CM[1:]):
        if lo < distance_cm <= hi:
            return f"({lo:g},{hi:g}]"
    return f"({DISTANCE_BIN_EDGES_CM[-1]:g},inf)"


def _success_summary(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["outcome"] == "strict" for r in rows)
    return {"n": n, "successes": k, "success_rate": k / n if n else 0.0, "wilson_ci": list(wilson(k, n))}


def summarize_arm(rows: list[dict]) -> dict:
    """Summarize records for one checkpoint/repeat/signed-magnitude arm."""
    out = _success_summary(rows)
    out.update(
        fall_rate=sum(r["outcome"] == "fall" for r in rows) / len(rows),
        mean_length=sum(r["length"] for r in rows) / len(rows),
        stage_reach_rate=[sum(r["first_entry_steps"][s] >= 0 for r in rows) / len(rows) for s in range(5)],
        by_cup_side={side: _success_summary([r for r in rows if r["cup_side"] == side]) for side in ("low", "id", "high")},
        by_cup_distance_bin={
            key: _success_summary([r for r in rows if r["cup_distance_bin_cm"] == key])
            for key in ("0", "(0,1]", "(1,2]", "(2,3]", "(3,4]", "(4,5]", "(5,inf)")
        },
    )
    applied = sum(r["correction"]["applied_steps"] for r in rows)
    out["correction"] = {
        "applied_steps": applied,
        "mean_achieved_offset_cm": (
            sum(r["correction"]["achieved_offset_cm_sum"] for r in rows) / applied if applied else 0.0
        ),
        "mean_delta_q_norm_rad": (
            sum(r["correction"]["delta_q_norm_rad_sum"] for r in rows) / applied if applied else 0.0
        ),
        "clipped_joint_values": sum(r["correction"]["clipped_joint_values"] for r in rows),
        "clipped_joint_fraction": (
            sum(r["correction"]["clipped_joint_values"] for r in rows)
            / sum(r["correction"]["applied_steps"] * r["correction"]["joint_dim"] for r in rows)
            if applied else 0.0
        ),
        "solve_failures": sum(r["correction"]["solve_failures"] for r in rows),
    }
    return out


def build_report(records: list[dict]) -> dict:
    """Build arm summaries and condition-paired changes against the 0 cm arm.

    Pairing is strictly within checkpoint, repeat, and condition ID. This keeps
    simulator repeats separate and avoids treating conditions as training seeds.
    """
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        grouped[(row["checkpoint"], row["repeat"], float(row["signed_magnitude_cm"]))].append(row)

    arms = []
    for (checkpoint, repeat, magnitude), rows in sorted(grouped.items()):
        arms.append({
            "checkpoint": checkpoint,
            "repeat": repeat,
            "signed_magnitude_cm": magnitude,
            **summarize_arm(rows),
        })

    lookup = {
        (r["checkpoint"], r["repeat"], r["condition_id"], float(r["signed_magnitude_cm"])): r
        for r in records
    }
    paired = []
    arm_keys = sorted({(r["checkpoint"], r["repeat"], float(r["signed_magnitude_cm"])) for r in records})
    for checkpoint, repeat, magnitude in arm_keys:
        if magnitude == 0:
            continue
        pairs = []
        for row in grouped[(checkpoint, repeat, magnitude)]:
            base = lookup.get((checkpoint, repeat, row["condition_id"], 0.0))
            if base is not None:
                pairs.append((base["outcome"] == "strict", row["outcome"] == "strict", row["cup_side"]))
        gains = sum(not b and a for b, a, _ in pairs)
        losses = sum(b and not a for b, a, _ in pairs)
        paired.append({
            "checkpoint": checkpoint,
            "repeat": repeat,
            "signed_magnitude_cm": magnitude,
            "n_pairs": len(pairs),
            "gains": gains,
            "losses": losses,
            "net_successes": gains - losses,
            "paired_success_difference": (gains - losses) / len(pairs) if pairs else 0.0,
            "by_cup_side": {
                side: {
                    "n_pairs": len(side_pairs := [(b, a) for b, a, s in pairs if s == side]),
                    "gains": sum(not b and a for b, a in side_pairs),
                    "losses": sum(b and not a for b, a in side_pairs),
                }
                for side in ("low", "id", "high")
            },
        })
    return {"arms": arms, "paired_vs_zero_cm": paired}
