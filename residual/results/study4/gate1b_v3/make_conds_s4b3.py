"""Study 4 gate 1 stage 1B-v3: the F5-BRIDGE stratified candidate files (CPU, numpy). The user, session 4acc6f3a transcript
line 15819 (reviews/S4_gate1b_v3_request_20261203.md 二.1 / 三); design reports/S4_gate1b_v3_design_20261203.md sections 3, 5, 6.
1A's results/study4/gate1a/make_cands_s4a.py generate() alternates 2 zones, so it is not used; this generator follows its
style with 10 cells (freeze_s4b3.CELLS; ranges freeze_s4b3.RANGES): numpy default_rng(seed); condition k = 0 .. 10 n - 1:
cell = k mod 10 (inner if cell < 3 else outer); draws wall_y U, wall_height U, cup_x U(cell lo, cell hi), cup_clearance U,
then 6 joint_offset draws U(t1rl.data.conditions NARROW["joint_offset"]) = 1A's order (a larger n keeps the prefix).
  calib seed 45001, 20 per cell -> results/study4/gate1b_v3/conds/f5b_calib_candidates.json      (frozen 10 per cell)
  smoke seed 45999,  2 per cell -> results/study4/gate1b_v3/conds_smoke/f5b_smoke_candidates.json (ids 0-19; never frozen)
  dev   seed 45002, 24 per cell -> results/study4/conds/candidates/f5b_dev_candidates.json       (after the verdict; 12 per cell)
  test  seed 45003, 48 per cell -> results/study4/conds/candidates/f5b_test_candidates.json      (after the verdict; 24 per cell)
(dev / test 24 / 48 per cell: reviewer safeguard 5, reviews/S4_gate1b_v3_design_decision_20261203.md.)
All 15 study-4 condition seeds asserted distinct (reviewer safeguard 4): 1A 41001..41004, 1B-v1 43001 / 43002 / 43999, 1B-v2
44001 / 44002 / 44003 / 44999 and these 45001 / 45002 / 45003 / 45999 (smoke included). Every value is asserted inside F5-BRIDGE and its cell. Never overwritten.
usage (repo root): CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <lerobot_so101 python> results/study4/gate1b_v3/make_conds_s4b3.py \
    <calib|smoke|dev|test> [...] [--out_dir D]   (default: the set's folder above)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import freeze_s4b3 as F  # noqa: E402  (RANGES, CELLS)
from t1rl.data import conditions as C  # noqa: E402  (numpy only; NARROW joint_offset)

SETS = {"calib": (45001, 20, "results/study4/gate1b_v3/conds"), "smoke": (45999, 2, "results/study4/gate1b_v3/conds_smoke"),
        "dev": (45002, 24, "results/study4/conds/candidates"), "test": (45003, 48, "results/study4/conds/candidates")}
SEEDS = [v[0] for v in SETS.values()]
OLD_SEEDS = {41001, 41002, 41003, 41004, 43001, 43002, 43999, 44001, 44002, 44003, 44999}
ALL_SEEDS = [41001, 41002, 41003, 41004, 43001, 43002, 43999, 44001, 44002, 44003, 44999, *SEEDS]
assert len(ALL_SEEDS) == len(set(ALL_SEEDS)) == 15 and set(ALL_SEEDS) - set(SEEDS) == OLD_SEEDS
assert all(F.SETS[s][0] == SETS[s][0] for s in F.SETS)


def generate(seed, n_cell):
    r, rng, out = F.RANGES, np.random.default_rng(seed), []
    for k in range(len(F.CELLS) * n_cell):
        i = k % len(F.CELLS)
        lo, hi, _, z = F.CELLS[i]
        d = {"id": k, "cell": i, "zone": z}
        for m in F.DIMS:
            d[m] = float(rng.uniform(lo, hi) if m == "cup_x" else rng.uniform(*r[m]))
        d["joint_offset"] = [float(v) for v in rng.uniform(*C.NARROW["joint_offset"], size=6)]
        assert all(r[m][0] <= d[m] <= r[m][1] for m in F.DIMS) and F.cell_of(d["cup_x"]) == i, d
        assert all(abs(v) <= 0.1 for v in d["joint_offset"]), d
        out.append(d)
    return out


def doc(s):
    seed, n = SETS[s][:2]
    return {"name": f"S4B3 F5-BRIDGE {s} candidates", "candidate": "F5-BRIDGE", "set": s, "seed": seed,
            "n": len(F.CELLS) * n, "per_cell": n, "ranges": F.RANGES, "cells": [list(c) for c in F.CELLS],
            "conditions": generate(seed, n)}


def write(s, out_dir=None):
    body = json.dumps(doc(s), indent=1)
    p = (Path(out_dir) if out_dir else ROOT / SETS[s][2]) / f"f5b_{s}_candidates.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as f:  # never overwritten
        f.write(body)
    return p, hashlib.sha256(body.encode()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", choices=list(SETS))
    ap.add_argument("--out_dir")
    a = ap.parse_args()
    for s in a.sets:
        print(*write(s, a.out_dir))
