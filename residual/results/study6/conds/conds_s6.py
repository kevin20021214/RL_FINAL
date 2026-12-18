"""Study 6 Step 0, CPU stage (before any GPU): build candidates + IK reach pre-check for the single new blind test set
f5b_test3_n240 (seed = 47001, 10 cells x 48 candidates = 480 -> freeze 24/cell = 240: 72 inner + 168 outer),
and verify strict zero overlap (zero_overlap == True, near_full == 0, near_geometry == 0) against ALL 6 existing
Study 4 / Study 5 frozen condition sets:
  1. results/study4/gate1b_v3/conds/f5b_calib_n100.json
  2. results/study4/conds/f5b_dev_n120.json
  3. results/study4/conds/f5b_test_n240.json
  4. results/study5/conds/f5b_dev2_inner_n120.json
  5. results/study5/critic_probe_v2/f5b_probe_n240.json
  6. results/study5/conds/f5b_test2_n240.json

Reuses frozen Study 4 modules unchanged (make_conds_s4b3, freeze_s4b3, reach_s4b3) and binds verified SO-101 URDF
via results/study6/common/urdf_s6.py without touching frozen ik3.py.
test3 files are written with open("x") and immediately chmod 0o444; NEVER prints any test3 row.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/conds/conds_s6.py [--out_dir D --old_dir D --test_seed S]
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
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402
import urdf_s6  # noqa: E402

CANDS = HERE / "candidates"
SUMMARY = "cands_s6_summary.json"
OLD = {
    "f5b_calib_n100": "results/study4/gate1b_v3/conds/f5b_calib_n100.json",
    "f5b_dev_n120": "results/study4/conds/f5b_dev_n120.json",
    "f5b_test_n240": "results/study4/conds/f5b_test_n240.json",
    "f5b_dev2_inner_n120": "results/study5/conds/f5b_dev2_inner_n120.json",
    "f5b_probe_n240": "results/study5/critic_probe_v2/f5b_probe_n240.json",
    "f5b_test2_n240": "results/study5/conds/f5b_test2_n240.json",
}
OLD_SHA = {
    "f5b_calib_n100": "1f42968aabcd23c2623f3f69136de7d9b7e03bd0cde5a00be64b733fe19d312e",
    "f5b_dev_n120": "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718",
    "f5b_test_n240": "d5b6fc2318db31016b94ce58affd57f618aaafc7d912dfe74132c0ee7ab035bc",
    "f5b_dev2_inner_n120": "bf5688a94cdf0fac225feab3cd8938a1ef09c5fe8d6845159d3969a05e248af0",
    "f5b_probe_n240": "bba209fbf81a543c26a2bb8b3df4848545257e14044df3c3ad2fd3b5e99dfafd",
    "f5b_test2_n240": "9dbfd8874d6156e70dc122c510b68238526b4ccefd97d78d5f06811bb2f490e2",
}
STUDY5_SEEDS = (46001, 46002, 46004)
SETS = {"test3": (47001, 10, 48, 24)}  # seed, cells, candidates/cell, frozen/cell
SECRET = "test3"
TOL = 1e-3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@functools.lru_cache(None)
def imports():
    """Import frozen Study 4 condition modules after s6_guard.install()."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate1b_v3"))
    import freeze_s4b3 as F
    import make_conds_s4b3 as M
    import reach_s4b3 as R
    return F, M, R


def sets(test_seed=None):
    if test_seed is None:
        return SETS
    v = SETS[SECRET]
    return {SECRET: (int(test_seed), *v[1:])}


@contextlib.contextmanager
def patched(F, s, st):
    old = F.CELLS, F.SETS
    F.CELLS, F.SETS = old[0][: st[s][1]], {s: (st[s][0], st[s][3])}
    try:
        yield
    finally:
        F.CELLS, F.SETS = old


def doc(s=SECRET, st=SETS):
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


def write(p, body, secret):
    with open(p, "x", encoding="utf-8") as f:
        f.write(body)
    if secret:
        os.chmod(p, 0o444)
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
    """Load all 6 existing frozen condition sets in memory; real files must match pinned sha256."""
    out, shas = {}, {}
    for k, p in old_paths(old_dir).items():
        shas[k] = sha(p)
        assert old_dir or shas[k] == OLD_SHA[k], f"{k}: sha256 differs from pinned value ({shas[k]} != {OLD_SHA[k]})"
        out[k] = json.loads(Path(p).read_text(encoding="utf-8"))["conditions"]
    return out, shas


def show(ov):
    for k, o in {**ov["pairs"], **ov["within"]}.items():
        print("overlap", k, " ".join(f"{m}={round(v, 6) if isinstance(v, float) else v}" for m, v in o.items()))
    print("zero_overlap", ov["zero_overlap"], "near_full_0", ov["zero_near_full"], "near_geo_0", ov["zero_near_geometry"])


def run(out_dir=CANDS, old_dir=None, test_seed=None):
    F, M, R = imports()
    st = sets(test_seed)
    seed = st[SECRET][0]
    used_seeds = set(M.ALL_SEEDS) | set(STUDY5_SEEDS)
    assert test_seed is not None or seed not in used_seeds, f"seed {seed} collides with Study 4/5 seeds"
    out_dir = Path(out_dir)
    pc = out_dir / f"f5b_{SECRET}_candidates.json"
    pr = out_dir / f"f5b_{SECRET}_reach.json"
    assert not pc.exists() and not pr.exists() and not (out_dir / SUMMARY).exists(), \
        "an output exists: nothing is overwritten"

    old, old_sha = load_old(old_dir)
    d = doc(SECRET, st)
    ov = overlap_target(SECRET, d["conditions"], old)
    if not ov["zero_overlap"]:
        raise ValueError("test3 candidates failed 6-set zero_overlap / near_full==0 / near_geometry==0 check")

    urdf_path, urdf_sha = urdf_s6.bind_verified_urdf()
    R.RS.ik3.URDF = urdf_path

    out_dir.mkdir(parents=True, exist_ok=True)
    tcp, K = R.RS.ik3.TCP(), R.RS.reach2.load()
    files = {pc.name: write(pc, json.dumps(d, indent=1), True)}
    _, r = R.run(pc, tcp, K)
    os.chmod(pr, 0o444)
    files[pr.name] = sha(pr)
    cells = {SECRET: r["summary_cells"]}

    summary = {
        "what": "study 6 step 0 CPU stage: test3 candidates + reach + 6-set overlap (no rows)",
        "sets": {SECRET: dict(zip(("seed", "cells", "candidates_per_cell", "frozen_per_cell"), st[SECRET]))},
        "study4_seeds": M.ALL_SEEDS,
        "study5_seeds": list(STUDY5_SEEDS),
        "urdf_resolved_path": urdf_path,
        "urdf_sha256": urdf_sha,
        "files_sha256": files,
        "reach_cells": cells,
        "old_sha256": old_sha,
        "overlap": ov,
        "code_sha256": {
            str(Path(f).resolve().relative_to(ROOT)): sha(f)
            for f in (__file__, urdf_s6.__file__, F.__file__, M.__file__, R.__file__, R.RS.__file__)
        },
    }
    write(out_dir / SUMMARY, json.dumps(summary, indent=1) + "\n", False)
    for name, h in files.items():
        print("wrote", name, "sha256", h, "mode", oct(os.stat(out_dir / name).st_mode & 0o777))
    print("reach", SECRET, json.dumps(cells[SECRET]))
    show(ov)
    print("summary", SUMMARY, "sha256", sha(out_dir / SUMMARY))
    return summary


def refuse(e):
    msg = str(e)
    if re.search(r"\d\.\d{3}", msg):
        msg = "(withheld: the message holds a number that may come from a condition row)"
    print(f"refused: {type(e).__name__}: {msg}")
    sys.exit(1)


def guard(out_dir, old_dir):
    """Allow ONLY Study 4/5 test files (6-set overlap check) and the two test3 candidate outputs."""
    out_dir = Path(out_dir)
    op = old_paths(old_dir)
    s6_guard.install(allow=[
        op["f5b_test_n240"],
        op["f5b_test2_n240"],
        out_dir / f"f5b_{SECRET}_candidates.json",
        out_dir / f"f5b_{SECRET}_reach.json",
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(CANDS))
    ap.add_argument("--old_dir")
    ap.add_argument("--test_seed", type=int)
    a = ap.parse_args()
    assert a.test_seed is None or (a.old_dir and Path(a.out_dir).resolve() != CANDS), "--test_seed: tmp dirs only"
    guard(a.out_dir, a.old_dir)
    try:
        run(a.out_dir, a.old_dir, a.test_seed)
    except Exception as e:  # noqa: BLE001
        refuse(e)
