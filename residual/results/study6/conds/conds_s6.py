"""Shared functions of the cup placement programs (fixed_wall/make_test_s6f.py, rlood_cup/make_items_s6rc.py): candidates from the
Study 4 generator (make_conds_s4b3), the freeze (freeze_s4b3), and the overlap check of a new set against the older sets
(strict: identical rows / parts, near_full and near_geometry within 1e-3)."""
import contextlib
import functools
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OLD = {
    "f5b_calib_n100": "results/study4/gate1b_v3/conds/f5b_calib_n100.json",
    "f5b_dev_n120": "results/study4/conds/f5b_dev_n120.json",
    "f5b_dev2_inner_n120": "results/study5/conds/f5b_dev2_inner_n120.json",
    "f5b_probe_n240": "results/study5/critic_probe_v2/f5b_probe_n240.json",
}
OLD_SHA = {
    "f5b_calib_n100": "1f42968aabcd23c2623f3f69136de7d9b7e03bd0cde5a00be64b733fe19d312e",
    "f5b_dev_n120": "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718",
    "f5b_dev2_inner_n120": "bf5688a94cdf0fac225feab3cd8938a1ef09c5fe8d6845159d3969a05e248af0",
    "f5b_probe_n240": "bba209fbf81a543c26a2bb8b3df4848545257e14044df3c3ad2fd3b5e99dfafd",
}
STUDY5_SEEDS = (46001, 46002, 46004)
TOL = 1e-3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@functools.lru_cache(None)
def imports():
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate1b_v3"))
    import freeze_s4b3 as F
    import make_conds_s4b3 as M
    import reach_s4b3 as R
    return F, M, R


@contextlib.contextmanager
def patched(F, s, st):
    old = F.CELLS, F.SETS
    F.CELLS, F.SETS = old[0][: st[s][1]], {s: (st[s][0], st[s][3])}
    try:
        yield
    finally:
        F.CELLS, F.SETS = old


def doc(s, st):
    F, M, _ = imports()
    seed, _, n_cand, _ = st[s]
    with patched(F, s, st):
        conds = M.generate(seed, n_cand)
        cells = [list(c) for c in F.CELLS]
    return {
        "name": f"S6 F5-BRIDGE {s} candidates",
        "candidate": "F5-BRIDGE",
        "set": s,
        "seed": seed,
        "n": len(conds),
        "per_cell": n_cand,
        "ranges": F.RANGES,
        "cells": cells,
        "conditions": conds,
    }


def write(p, body):
    with open(p, "x", encoding="utf-8") as f:
        f.write(body)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def vec(c):
    return [c["wall_y"], c["wall_height"], c["cup_x"], c["cup_clearance"], *c["joint_offset"]]


def _near(d, mask=None):
    import numpy as np

    full, geo = d.max(-1), d[..., :4].max(-1)
    if mask is not None:
        full, geo = full[mask], geo[mask]
    return {
        "min_linf_full": float(full.min(initial=np.inf)),
        "min_linf_geometry": float(geo.min(initial=np.inf)),
        "near_full": int((full < TOL).sum()),
        "near_geometry": int((geo < TOL).sum()),
    }


def compare(a, b):
    import numpy as np

    F = imports()[0]
    va, vb = np.array([vec(c) for c in a]), np.array([vec(c) for c in b])
    return {**F.overlap(a, b), **_near(np.abs(va[:, None] - vb[None]))}


def within(a):
    import numpy as np

    F = imports()[0]
    v = np.array([vec(c) for c in a])
    return {**F.within(a), **_near(np.abs(v[:, None] - v[None]), np.triu(np.ones((len(a), len(a)), bool), 1))}


def overlap_target(target_name, target_conds, old_dict):
    """Compare target_name against every set in old_dict and within itself; require 0 exact & 0 near."""
    F = imports()[0]
    pairs = {f"{target_name}~{k}": compare(target_conds, v) for k, v in old_dict.items()}
    wi = {target_name: within(target_conds)}
    all_checks = (*pairs.values(), *wi.values())
    zero_exact = all(o[p] == 0 for o in all_checks for p in F.PARTS)
    zero_near_full = all(o["near_full"] == 0 for o in all_checks)
    zero_near_geo = all(o["near_geometry"] == 0 for o in all_checks)
    return {
        "pairs": pairs,
        "within": wi,
        "zero_overlap": bool(zero_exact and zero_near_full and zero_near_geo),
        "zero_exact": bool(zero_exact),
        "zero_near_full": bool(zero_near_full),
        "zero_near_geometry": bool(zero_near_geo),
        "tol": TOL,
    }


def old_paths(old_dir=None):
    return {k: (Path(old_dir) / f"{k}.json" if old_dir else ROOT / v) for k, v in OLD.items()}


def load_old(old_dir=None):
    out, shas = {}, {}
    for k, p in old_paths(old_dir).items():
        shas[k] = sha(p)
        assert old_dir or shas[k] == OLD_SHA[k], f"{k}: sha256 differs from pinned value ({shas[k]} != {OLD_SHA[k]})"
        out[k] = json.loads(Path(p).read_text(encoding="utf-8"))["conditions"]
    return out, shas
