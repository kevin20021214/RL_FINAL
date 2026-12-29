"""Shared conventions for Cup training and evaluation reports."""

from bisect import bisect_right
import csv
import hashlib
import json
import statistics
from pathlib import Path

from experiments.run_when_gate import GATES

RESIDUAL = Path(__file__).resolve().parents[1] / "residual"
STEP = 1_000_192
LABELS = {"progressive": "Progressive", "mean": "Mean", "lcb": "LCB",
          "lcb_b100": "LCB (β=1)", "base": "Base VLA"}
NATIVE = {"progressive": "always", "mean": "target_qadv_000", "lcb": "target_lcb_b050",
          "lcb_b100": "target_lcb_b100", "base": "residual_off"}


def policy_name(group):
    key = group.replace("-HARD-F5B-R0", "-R0")
    name = next((name for name, (_, prefix) in GATES.items() if prefix == key), group)
    return ("Hard-union " if key != group else "") + LABELS.get(name, name)


def mean_sd(values):
    return {"mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "values": values}


def pct(value):
    return f"{100 * value:.1f}%"


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def conditions(path, expected_sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"condition hash mismatch: {path}")
    payload = json.loads(data)
    items = payload["conditions"]
    by_id = {item["id"]: item for item in items}
    if not items or len(by_id) != len(items) or len(items) != payload.get("n", len(items)):
        raise ValueError(f"invalid conditions: {path}")
    return by_id


def breakdown(outcomes, items):
    rates = {}
    for field in ("zone", "cell", "wall_height"):
        if all(field in item for item in items.values()):
            buckets = {}
            for index, item in items.items():
                buckets.setdefault(item[field], []).append(outcomes[index])
            if field == "wall_height" and len(buckets) > 1 and min(buckets) >= 0.04 and max(buckets) <= 0.14:
                # Hard-union bins are left-closed, with 14 cm included in the last bin.
                bins = {}
                for height, values in buckets.items():
                    low = 4 + 2 * bisect_right((0.06, 0.08, 0.10, 0.12), height)
                    bins.setdefault(f"{low}-{low + 2}cm", []).extend(values)
                buckets = bins
            rates.update({f"{field}_{key}": statistics.mean(values)
                          for key, values in buckets.items()})
    return rates
