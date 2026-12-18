"""Study 4 gate 1 stage 1B-v3: freeze the F5-BRIDGE stratified condition sets (CPU, standard library; pattern
results/study4/gate1b_v2/freeze_s4b2.py). The user, session 4acc6f3a transcript line 15819
(reviews/S4_gate1b_v3_request_20261203.md 二.1 / 三); design reports/S4_gate1b_v3_design_20261203.md sections 3 and 5. Only
physics and kinematics are looked at, never a policy result.
10 equal-density cup_x cells (CELLS below, an explicit table; inner 0-2, outer 3-9; cell_of raises ValueError in the bridge
(0.89, 0.91) or outside [0.83, 1.05]). Two modes:
  calib    set calib (seed 45001), 10 per cell -> <out_dir>/f5b_calib_n100.json, f5b_calib_sha256.json
           ({"results/study4/gate1b_v3/conds/f5b_calib_n100.json": sha256}, the format the training side reads),
           f5b_calib_summary.json. Overlap sets: calib, every 1A frozen file (C1..C4_frozen_n100.json) and the 1B-v2 calib
           set (f7c_calib_n100.json).
  devtest  refused unless <verdict> has pass true and branch "dev_test". dev (45002) 12 per cell and test (45003) 24 per cell
           -> <out_dir>/f5b_freeze_summary.json (written first), f5b_dev_n120.json, f5b_test_n240.json, f5b_frozen_sha256.json.
           Overlap sets: dev, test, f5b_calib_n100.json, f7c_calib_n100.json and the 1A frozen files. The test file is never
           opened after it is written (its sha256 comes from the bytes in memory).
Per set reads <cands_dir>/f5b_<set>_candidates.json, f5b_<set>_reach.json, <settle_dir>/f5b_<set>.json + f5b_<set>_check.json
(reach / settle recorded candidates sha256 = the file now; settle not a smoke; check pass); per cell takes, in id order, the
first n with settle feasible AND workspace_ok (1A keys; ids kept; same_pose recorded, not excluded), refuses a shortfall in
any cell (both sets and every overlap check are computed in memory before the first write, so nothing is written).
Every frozen value is asserted inside F5-BRIDGE (RANGES) and its cell (stored cell = cell of the full-precision cup_x =
id mod 10). Overlap (reviewer safeguard 4, reviews/S4_gate1b_v3_design_decision_20261203.md), between every pair of the
overlap sets AND within each set, all required 0: identical whole conditions (wall_y, wall_height, cup_x, cup_clearance and
joint_offset all equal), identical 6-d joint_offset vectors, identical (wall_y, wall_height) pairs; the counts and the
minimum L-inf distance over the 4 geometry values per pair are recorded in the summary ("overlap", "within_set").
Nothing is ever overwritten.
RANGES and CELLS here are the single source on the conditions side (make_conds_s4b3.py imports them; tests compare them
with f5b_env.F5B / f5b_env.CELLS).
usage (repo root): CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python3 results/study4/gate1b_v3/freeze_s4b3.py calib
               CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python3 results/study4/gate1b_v3/freeze_s4b3.py devtest
    [--cands_dir D] [--settle_dir D] [--out_dir D] (defaults per mode below)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = "results/study4/gate1b_v3"
SETS = {"calib": (45001, 10), "dev": (45002, 12), "test": (45003, 24)}  # seed, frozen per cell (candidates 20 / 24 / 48)
FROZEN_1A = [f"results/study4/gate1a/conds/C{k}_frozen_n100.json" for k in range(1, 5)]
CALIB_V2 = "results/study4/gate1b_v2/conds/f7c_calib_n100.json"
CALIB = f"{D}/conds/f5b_calib_n100.json"
VERDICT = f"{D}/analysis/verdict.json"
DEFAULTS = {"calib": {"cands_dir": f"{D}/conds", "settle_dir": "runs/study4/gate1b_v3/settle", "out_dir": f"{D}/conds"},
            "devtest": {"cands_dir": "results/study4/conds/candidates", "settle_dir": "runs/study4/gate1b_v3/settle",
                        "out_dir": "results/study4/conds"}}
DIMS = ("wall_y", "wall_height", "cup_x", "cup_clearance")
KEYS = ("id", "cell", "zone", *DIMS, "joint_offset")
# F5-BRIDGE (request 一.2): every dim continuous; cup_x [0.83, 1.05]
RANGES = {"wall_y": [-0.215, -0.165], "wall_height": [0.04, 0.14], "cup_x": [0.83, 1.05], "cup_clearance": [0.05, 0.14]}
# the 10 cells of request 二.1: (lo, hi, right_closed, zone); [lo, hi) except 2 and 9 ([lo, hi])
CELLS = [(0.83, 0.85, False, "inner"), (0.85, 0.87, False, "inner"), (0.87, 0.89, True, "inner"),
         (0.91, 0.93, False, "outer"), (0.93, 0.95, False, "outer"), (0.95, 0.97, False, "outer"),
         (0.97, 0.99, False, "outer"), (0.99, 1.01, False, "outer"), (1.01, 1.03, False, "outer"),
         (1.03, 1.05, True, "outer")]


def cell_of(x):
    """cup_x -> cell index from the explicit table; ValueError in the bridge (0.89, 0.91) or outside [0.83, 1.05]."""
    for i, (lo, hi, rc, _) in enumerate(CELLS):
        if lo <= x < hi or (rc and x == hi):
            return i
    raise ValueError(f"cup_x {x!r} is in no cell (bridge 0.89-0.91 or outside [0.83, 1.05])")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def freeze(s, cand, reach, settle, sources):
    seed, n_cell = SETS[s]
    assert cand["set"] == s and cand["seed"] == seed and cand["ranges"] == RANGES, s
    assert cand["cells"] == [list(c) for c in CELLS], f"{s}: candidates cells differ from CELLS"
    rr, res = {r["id"]: r for r in reach["conditions"]}, settle["results"]
    assert set(rr) == {c["id"] for c in cand["conditions"]} == set(map(int, res)), f"{s}: ids differ between the three files"
    keep, replaced = {str(i): [] for i in range(len(CELLS))}, []
    counts = {i: dict.fromkeys(("generated", "settle_infeasible", "workspace_unreachable", "same_pose_unreachable"), 0)
              for i in keep}
    for c in sorted(cand["conditions"], key=lambda c: c["id"]):
        i, r, ok = str(c["cell"]), rr[c["id"]], res[str(c["id"])]["feasible"]
        k = counts[i]
        k["generated"] += 1
        k["settle_infeasible"] += not ok
        k["workspace_unreachable"] += not r["workspace_ok"]
        k["same_pose_unreachable"] += not r["same_pose_ok"]
        if len(keep[i]) == n_cell:
            continue
        why = [w for w, bad in (("settle_infeasible", not ok), ("workspace_unreachable", not r["workspace_ok"])) if bad]
        if why:
            replaced.append({"id": c["id"], "cell": c["cell"], "zone": c["zone"], "reasons": why})
        else:
            keep[i].append({**{k: c[k] for k in KEYS}, "same_pose_ok": r["same_pose_ok"]})
    short = {i: len(v) for i, v in keep.items() if len(v) < n_cell}
    if short:
        raise ValueError(f"{s}: fewer than {n_cell} usable conditions per cell {short}; not frozen")
    conds = sorted((c for v in keep.values() for c in v), key=lambda c: c["id"])
    for c in conds:
        assert c["cell"] == cell_of(c["cup_x"]) == c["id"] % len(CELLS) and c["zone"] == CELLS[c["cell"]][3], c
        assert all(RANGES[m][0] <= c[m] <= RANGES[m][1] for m in DIMS), c
        assert len(c["joint_offset"]) == 6 and all(abs(v) <= 0.1 for v in c["joint_offset"]), c
    n = len(CELLS) * n_cell
    return {"name": f"S4B3 F5-BRIDGE {s} frozen n{n}", "candidate": "F5-BRIDGE", "set": s, "seed": seed, "n": n,
            "per_cell": n_cell, "ranges": RANGES, "cells": [list(c) for c in CELLS], "sources": sources,
            "replaced": replaced, "counts": counts, "conditions": conds}


def ident(c):
    return tuple(c[m] for m in DIMS) + tuple(c["joint_offset"])


# reviewer safeguard 4 (reviews/S4_gate1b_v3_design_decision_20261203.md): also 0 equal joint_offset vectors and 0 equal
# (wall_y, wall_height) pairs, between sets and within each set
PARTS = {"identical": ident, "identical_joint_offset": lambda c: tuple(c["joint_offset"]),
         "identical_wall_y_height": lambda c: (c["wall_y"], c["wall_height"])}


def overlap(a, b):
    r = {k: len({f(c) for c in a} & {f(c) for c in b}) for k, f in PARTS.items()}
    r["min_linf_geometry"] = min(max(abs(x[m] - y[m]) for m in DIMS) for x in a for y in b)
    return r


def within(a):
    return {k: len(a) - len({f(c) for c in a}) for k, f in PARTS.items()}


def load_set(s, cd, sd):
    paths = [cd / f"f5b_{s}_candidates.json", cd / f"f5b_{s}_reach.json", sd / f"f5b_{s}.json", sd / f"f5b_{s}_check.json"]
    cand, reach, settle, check = (json.loads(p.read_text()) for p in paths)
    h = sha(paths[0])
    assert reach["candidates_sha256"] == h, f"{s}: reach file was made from another candidates file"
    assert settle["s4a"]["smoke"] is False and settle["s4a"]["source_candidates"]["sha256"] == h, \
        f"{s}: settle file is a smoke run or was made from another candidates file"
    assert check.get("pass") is True, f"{s}: settle check did not pass"
    src = {rel(p): sha(p) for p in paths}
    return freeze(s, cand, reach, settle, src), src


def summarize(what, docs, ov, sources, out_sha):
    cells = [str(i) for i in range(len(CELLS))]
    return {"what": what, "counts": {s: d["counts"] for s, d in docs.items()},
            "frozen_per_cell": {s: {i: sum(str(c["cell"]) == i for c in d["conditions"]) for i in cells} for s, d in docs.items()},
            "frozen_per_zone": {s: {z: sum(c["zone"] == z for c in d["conditions"]) for z in ("inner", "outer")}
                                for s, d in docs.items()},
            "replaced": {s: len(d["replaced"]) for s, d in docs.items()},
            "replaced_per_cell": {s: {i: sum(str(r["cell"]) == i for r in d["replaced"]) for i in cells} for s, d in docs.items()},
            "minmax": {s: {z: {m: [min(c[m] for c in d["conditions"] if c["zone"] == z),
                                   max(c[m] for c in d["conditions"] if c["zone"] == z)] for m in DIMS}
                           for z in ("inner", "outer")} for s, d in docs.items()},
            "overlap": ov, "sources": sources, "outputs_sha256": out_sha}


def run(mode, cands_dir=None, settle_dir=None, out_dir=None, frozen_1a=FROZEN_1A, calib=CALIB, calib_v2=CALIB_V2,
        verdict=VERDICT):
    dd = DEFAULTS[mode]
    cd, sd, od = (ROOT / (x or dd[k]) for x, k in ((cands_dir, "cands_dir"), (settle_dir, "settle_dir"), (out_dir, "out_dir")))
    sources, others = {}, {}
    if mode == "devtest":
        v = json.loads((ROOT / verdict).read_text())
        assert v.get("pass") is True and v.get("branch") == "dev_test", f"{verdict}: the 1B-v3 verdict did not pass; nothing frozen"
        sources[rel(ROOT / verdict)] = sha(ROOT / verdict)
        names = {"summary": "f5b_freeze_summary.json", "dev": "f5b_dev_n120.json", "test": "f5b_test_n240.json",
                 "sha": "f5b_frozen_sha256.json"}
        sets, extra = ("dev", "test"), [calib, calib_v2]
    else:
        names = {"summary": "f5b_calib_summary.json", "calib": "f5b_calib_n100.json", "sha": "f5b_calib_sha256.json"}
        sets, extra = ("calib",), [calib_v2]
    outs = {k: od / f for k, f in names.items()}
    assert not any(p.exists() for p in outs.values()), "an output exists: nothing is overwritten"
    for f in (*extra, *frozen_1a):
        sources[rel(ROOT / f)] = sha(ROOT / f)
        others[Path(f).stem] = json.loads((ROOT / f).read_text())["conditions"]
    docs = {}
    for s in sets:
        docs[s], src = load_set(s, cd, sd)
        sources.update(src)
    allc = {**{s: d["conditions"] for s, d in docs.items()}, **others}
    names_all = list(allc)  # every pair of all sets read (request 三: zero repeats with calib and each other), and each set
    ov = {f"{a}~{b}": overlap(allc[a], allc[b]) for i, a in enumerate(names_all) for b in names_all[i + 1:]}
    wi = {a: within(allc[a]) for a in names_all}
    dup = {f"{k} {p}": o[p] for k, o in {**ov, **wi}.items() for p in PARTS if o[p]}
    if dup:
        raise ValueError(f"identical conditions / joint_offset / (wall_y, wall_height) {dup}; not frozen")
    bodies = {s: json.dumps(d, indent=1) for s, d in docs.items()}
    out_sha = {rel(outs[s]): hashlib.sha256(b.encode()).hexdigest() for s, b in bodies.items()}
    summary = summarize(f"study 4 gate 1 stage 1B-v3, F5-BRIDGE {'/'.join(sets)} freeze summary", docs, ov, sources, out_sha)
    summary["within_set"] = wi
    if mode == "devtest":
        summary["note"] = "the test file is not opened after it is written; its sha256 is of the bytes written"
    od.mkdir(parents=True, exist_ok=True)
    with open(outs["summary"], "x") as f:
        f.write(json.dumps(summary, indent=1) + "\n")
    for s in sets:
        with open(outs[s], "x") as f:
            f.write(bodies[s])
    with open(outs["sha"], "x") as f:
        f.write(json.dumps(out_sha, indent=1) + "\n")
    for p, h in out_sha.items():
        print(p, h)
    print("overlap", json.dumps(ov))
    return out_sha, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(DEFAULTS))
    for k in ("cands_dir", "settle_dir", "out_dir"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args()
    try:
        run(a.mode, a.cands_dir, a.settle_dir, a.out_dir)
    except (AssertionError, OSError, KeyError, ValueError) as e:
        print(f"refused: {e!r}")
        sys.exit(1)
