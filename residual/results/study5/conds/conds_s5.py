"""Study 5 step 0, CPU stage (before any GPU): the candidates and the IK reach pre-check of the two new condition sets, and
the candidate-level zero-overlap check. The user, 2026-12-05 transcript line 22103 (reviews/S5_request_20261205.md 二.1):
  dev2   seed 46001, cells 0-2 (inner, cup_x [0.83, 0.89]), 80 candidates per cell -> 40 frozen per cell = f5b_dev2_inner_n120
  test2  seed 46002, cells 0-9, 48 candidates per cell -> 24 frozen per cell = f5b_test2_n240 (single-use holdout)
Reused by import, unchanged: results/study4/gate1b_v3/make_conds_s4b3.py generate() (draw order, ranges), freeze_s4b3.py
(RANGES, CELLS, overlap, within, freeze, load_set) and reach_s4b3.py run() (study 4 1A reach). dev2 runs them with
freeze_s4b3.CELLS temporarily set to its first 3 cells (patched(); restored after), so cell = id mod 3 for dev2.
Seeds: asserted distinct from all 15 study 4 condition seeds (make_conds_s4b3.ALL_SEEDS).
Zero overlap (compare(), within()): between every pair of {dev2, test2, f5b_calib_n100, f5b_dev_n120, f5b_test_n240} and
within each set, 0 identical full reset tuples (wall_y, wall_height, cup_x, cup_clearance, joint_offset x 6, exact float
equality), 0 identical joint_offset vectors, 0 identical (wall_y, wall_height) pairs (freeze_s4b3.PARTS). Also recorded:
min L-inf distance over the 4 geometry values and over the full 10-d tuple (m / rad), and near duplicates = pairs with
L-inf < TOL (1e-3) over the full tuple and over the geometry.
test2 files are written with open(x), chmod 0o444 right after the write; their sha256 comes from the bytes in memory. This
script prints only paths, sha256, modes, counts, booleans and overlap distances, never a test2 row.
Outputs (never overwritten): candidates/f5b_{dev2,test2}_{candidates,reach}.json, candidates/cands_s5_summary.json.
usage (repo root): CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <lerobot_so101 python> results/study5/conds/conds_s5.py
    [--out_dir D --old_dir D --test_seeds A B]   (the three options are for test_conds_s5.py only)
"""
import argparse
import contextlib
import functools
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study5/common"))
import s5_guard  # noqa: E402

CANDS = HERE / "candidates"
SUMMARY = "cands_s5_summary.json"
OLD = {"f5b_calib_n100": "results/study4/gate1b_v3/conds/f5b_calib_n100.json",
       "f5b_dev_n120": "results/study4/conds/f5b_dev_n120.json",
       "f5b_test_n240": "results/study4/conds/f5b_test_n240.json"}
OLD_SHA = {"f5b_calib_n100": "1f42968aabcd23c2623f3f69136de7d9b7e03bd0cde5a00be64b733fe19d312e",
           "f5b_dev_n120": "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718",
           "f5b_test_n240": "d5b6fc2318db31016b94ce58affd57f618aaafc7d912dfe74132c0ee7ab035bc"}  # study 4 sha files
SETS = {"dev2": (46001, 3, 80, 40), "test2": (46002, 10, 48, 24)}  # seed, cells (first k), candidates / cell, frozen / cell
SECRET = "test2"  # the set whose rows are never printed and whose files are 0o444
TOL = 1e-3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@functools.lru_cache(None)
def imports():
    """study 4 modules (numpy); imported after s5_guard.install() in every entry point."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate1b_v3"))
    import freeze_s4b3 as F
    import make_conds_s4b3 as M
    import reach_s4b3 as R
    return F, M, R


def sets(test_seeds=None):
    if not test_seeds:
        return SETS
    return {s: (int(x), *v[1:]) for (s, v), x in zip(SETS.items(), test_seeds)}


@contextlib.contextmanager
def patched(F, s, st):
    """freeze_s4b3 module globals CELLS / SETS for set s (make_conds_s4b3.generate and freeze_s4b3.freeze read them)."""
    old = F.CELLS, F.SETS
    F.CELLS, F.SETS = old[0][:st[s][1]], {s: (st[s][0], st[s][3])}
    try:
        yield
    finally:
        F.CELLS, F.SETS = old


def doc(s, st=SETS):
    F, M, _ = imports()
    seed, _, n_cand, _ = st[s]
    with patched(F, s, st):
        conds = M.generate(seed, n_cand)
        cells = [list(c) for c in F.CELLS]
    return {"name": f"S5 F5-BRIDGE {s} candidates", "candidate": "F5-BRIDGE", "set": s, "seed": seed,
            "n": len(conds), "per_cell": n_cand, "ranges": F.RANGES, "cells": cells, "conditions": conds}


def write(p, body, secret):
    with open(p, "x") as f:  # never overwritten
        f.write(body)
    if secret:
        os.chmod(p, 0o444)
    return hashlib.sha256(body.encode()).hexdigest()


def vec(c):
    return [c["wall_y"], c["wall_height"], c["cup_x"], c["cup_clearance"], *c["joint_offset"]]


def _near(d, mask=None):
    import numpy as np
    full, geo = d.max(-1), d[..., :4].max(-1)
    if mask is not None:
        full, geo = full[mask], geo[mask]
    return {"min_linf_full": float(full.min(initial=np.inf)), "min_linf_geometry": float(geo.min(initial=np.inf)),
            "near_full": int((full < TOL).sum()), "near_geometry": int((geo < TOL).sum())}


def compare(a, b):
    """overlap of two condition lists: freeze_s4b3.overlap (exact counts, min L-inf geometry) + full-tuple distances."""
    import numpy as np
    F = imports()[0]
    va, vb = np.array([vec(c) for c in a]), np.array([vec(c) for c in b])
    return {**F.overlap(a, b), **_near(np.abs(va[:, None] - vb[None]))}


def within(a):
    import numpy as np
    F = imports()[0]
    v = np.array([vec(c) for c in a])
    return {**F.within(a), **_near(np.abs(v[:, None] - v[None]), np.triu(np.ones((len(a), len(a)), bool), 1))}


def overlap_all(allc):
    """every pair and every set; zero_overlap iff all exact-identity counts (freeze_s4b3.PARTS) are 0."""
    F = imports()[0]
    names = list(allc)
    pairs = {f"{a}~{b}": compare(allc[a], allc[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    wi = {a: within(allc[a]) for a in names}
    zero = all(o[p] == 0 for o in (*pairs.values(), *wi.values()) for p in F.PARTS)
    return {"pairs": pairs, "within": wi, "zero_overlap": zero, "tol": TOL}


def old_paths(old_dir=None):
    return {k: (Path(old_dir) / f"{k}.json" if old_dir else ROOT / v) for k, v in OLD.items()}


def load_old(old_dir=None):
    """the three study 4 frozen sets (rows stay in memory); real files must match the pinned sha256."""
    out, shas = {}, {}
    for k, p in old_paths(old_dir).items():
        shas[k] = sha(p)
        assert old_dir or shas[k] == OLD_SHA[k], f"{k}: sha256 differs from the pinned study 4 value"
        out[k] = json.loads(Path(p).read_text())["conditions"]
    return out, shas


def show(ov):
    for k, o in {**ov["pairs"], **ov["within"]}.items():
        print("overlap", k, " ".join(f"{m}={round(v, 6) if isinstance(v, float) else v}" for m, v in o.items()))
    print("zero_overlap", ov["zero_overlap"])


def run(out_dir=CANDS, old_dir=None, test_seeds=None):
    F, M, R = imports()
    st = sets(test_seeds)
    seeds = [v[0] for v in st.values()]
    assert test_seeds or (len(set(seeds)) == 2 and not set(seeds) & set(M.ALL_SEEDS)), "seeds collide with study 4"
    out_dir = Path(out_dir)
    paths = {s: (out_dir / f"f5b_{s}_candidates.json", out_dir / f"f5b_{s}_reach.json") for s in st}
    assert not any(p.exists() for v in paths.values() for p in v) and not (out_dir / SUMMARY).exists(), \
        "an output exists: nothing is overwritten"
    old, old_sha = load_old(old_dir)
    docs = {s: doc(s, st) for s in st}
    ov = overlap_all({**{s: d["conditions"] for s, d in docs.items()}, **old})  # before any write
    out_dir.mkdir(parents=True, exist_ok=True)
    files, cells = {}, {}
    tcp, K = R.RS.ik3.TCP(), R.RS.reach2.load()
    for s, (pc, pr) in paths.items():
        files[pc.name] = write(pc, json.dumps(docs[s], indent=1), s == SECRET)
        _, r = R.run(pc, tcp, K)
        if s == SECRET:
            os.chmod(pr, 0o444)
        files[pr.name] = sha(pr)
        cells[s] = r["summary_cells"]
    summary = {"what": "study 5 step 0 CPU stage: candidates + reach + candidate-level overlap (no rows)",
               "sets": {s: dict(zip(("seed", "cells", "candidates_per_cell", "frozen_per_cell"), v)) for s, v in st.items()},
               "study4_seeds": M.ALL_SEEDS, "files_sha256": files, "reach_cells": cells, "old_sha256": old_sha,
               "overlap": ov, "code_sha256": {str(Path(f).resolve().relative_to(ROOT)): sha(f) for f in
                                              (__file__, F.__file__, M.__file__, R.__file__, R.RS.__file__)}}
    write(out_dir / SUMMARY, json.dumps(summary, indent=1) + "\n", False)
    for name, h in files.items():
        print("wrote", name, "sha256", h, "mode", oct(os.stat(out_dir / name).st_mode & 0o777))
    for s, c in cells.items():
        print("reach", s, json.dumps(c))
    show(ov)
    print("summary", SUMMARY, "sha256", sha(out_dir / SUMMARY))
    return summary


def refuse(e):
    """print a refusal without a traceback; a message holding a decimal number (maybe from a row) is withheld."""
    msg = str(e)
    if re.search(r"\d\.\d{3}", msg):
        msg = "(withheld: the message holds a number that may come from a condition row)"
    print(f"refused: {type(e).__name__}: {msg}")
    sys.exit(1)


def guard(out_dir, old_dir):
    """allow exactly: study 4's test file (overlap check only) and the two test2 outputs."""
    out_dir = Path(out_dir)
    s5_guard.install(allow=[old_paths(old_dir)["f5b_test_n240"], out_dir / f"f5b_{SECRET}_candidates.json",
                            out_dir / f"f5b_{SECRET}_reach.json"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(CANDS))
    ap.add_argument("--old_dir")
    ap.add_argument("--test_seeds", nargs=2, type=int)
    a = ap.parse_args()
    assert not a.test_seeds or (a.old_dir and Path(a.out_dir).resolve() != CANDS), "--test_seeds: tmp dirs only"
    guard(a.out_dir, a.old_dir)
    try:
        run(a.out_dir, a.old_dir, a.test_seeds)
    except Exception as e:  # noqa: BLE001
        refuse(e)
