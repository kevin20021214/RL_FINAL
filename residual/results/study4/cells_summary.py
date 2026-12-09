"""Success per distance cell for evaluation files of a set that has cells (results/study4/conds/f5b_dev_n120.json).
Success = outcome "strict". Several evaluation files are pooled. Python standard library only.
usage: python results/study4/cells_summary.py <conds json> <eval_*.json> [<eval_*.json> ...]
"""
import json
import sys


def count(conds, evals):
    """-> (n, k): episodes and strict successes per cell."""
    cell = {c["id"]: c["cell"] for c in conds["conditions"]}
    n, k = [0] * len(conds["cells"]), [0] * len(conds["cells"])
    for ev in evals:
        ids = [e["cond"] for e in ev["episodes"]]
        assert sorted(ids) == sorted(cell), "the evaluation file is not from this set"
        for e in ev["episodes"]:
            n[cell[e["cond"]]] += 1
            k[cell[e["cond"]]] += e["outcome"] == "strict"
    return n, k


if __name__ == "__main__":
    assert len(sys.argv) >= 3, __doc__
    conds = json.load(open(sys.argv[1]))
    n, k = count(conds, [json.load(open(p)) for p in sys.argv[2:]])
    rows = [(f"{lo:.2f}-{hi:.2f}", zone, n[i], k[i]) for i, (lo, hi, _, zone) in enumerate(conds["cells"])]
    for z in ("inner", "outer"):
        rows.append((z, "", sum(r[2] for r in rows[:len(n)] if r[1] == z), sum(r[3] for r in rows[:len(n)] if r[1] == z)))
    rows.append(("all", "", sum(n), sum(k)))
    print(f"{'cup_x (m)':10s} {'zone':6s} {'success':>9s} {'%':>6s}")
    for name, zone, nn, kk in rows:
        print(f"{name:10s} {zone:6s} {kk:4d}/{nn:<4d} {100 * kk / nn:6.1f}")
