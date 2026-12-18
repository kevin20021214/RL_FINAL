"""Study 6 fixed-wall add-on, stage 2: the fixed-wall test set (CPU; DESIGN_fixed_wall_20261210.md section 7 and
DESIGN_fixed_wall_stage2_20261210.md section 2).

Same generator as the study 6 step 0 blind set (results/study6/conds/conds_s6.doc -> frozen make_conds_s4b3.generate,
10 cells x 48 candidates, freeze 24 per cell via frozen freeze_s4b3.load_set/freeze), with one change made in memory only:
freeze_s4b3.RANGES["wall_height"] = [H, H] while generating and freezing (numpy uniform(H, H) returns H and still draws
one number, so every other field is what the unpatched generator gives for the seed). Nothing on disk is edited.
  seed 47002 (unused: study 4 = make_conds_s4b3.ALL_SEEDS, study 5 = 46001..46004, study 6 blind set = 47001)
  cands  : candidates (0o444) + frozen reach_s4b3.run (grasp-point IK, 5 mm; 0o444) + overlap check + summary
           results/study6/fixed_wall/conds/candidates/f5b_fixwall_h{mm}_{candidates,reach}.json, fixwall_h{mm}_cands_summary.json
  (GPU settle in between: eval_s6f_test.py --settle -> runs/study6/fixed_wall/test/settle/f5b_fixwall_h{mm}{,_check}.json)
  freeze : frozen freeze_s4b3.load_set (first 24 per cell, in id order, with settle feasible AND workspace_ok; a cell
           short of 24 -> refused, nothing written) + overlap check again, then
           results/study6/fixed_wall/conds/fixwall_test_h{mm}_n240.json (0o444) + fixwall_test_sha256.json + _freeze_summary.json
Overlap (frozen conds_s6.overlap_target / compare): against the six sets conds_s6.load_old reads (sha256-pinned; includes
the dev set, the probe set and the two already-opened blind sets) and every calibration file. Stop rule: any identical
condition / joint_offset vector / (wall_y, wall_height) pair, or any near_full pair (all 10 numbers within 1 mm/1 mrad),
between sets or within the new set. near_geometry is recorded, not a stop (the wall height is equal by design).
For the two already-opened blind sets only counts and booleans are kept (the min distances are dropped); no row is printed.
H comes from H_STAR.json (decision.status == "selected"); the functions take mm so tests can use other heights.

Usage (repo root; the stage-2 driver runs these):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/fixed_wall/make_test_s6f.py cands|freeze
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import stat  # noqa: E402

import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/conds"))
import conds_s6 as C  # noqa: E402

sys.path.insert(0, str(HERE))
import make_calib_s6f as MC  # noqa: E402

SEED, N_CELLS, N_CAND, N_FROZEN = 47002, 10, 48, 24
STUDY5_SEEDS = (46001, 46002, 46003, 46004)
STUDY6_SEEDS = (47001,)
H_STAR = HERE / "H_STAR.json"
COND_DIR = HERE / "conds"
CAND_DIR = COND_DIR / "candidates"
SETTLE_DIR = ROOT / "runs/study6/fixed_wall/test/settle"
INDEX = "fixwall_test_sha256.json"
OPEN_SETS = ("f5b_calib_n100", "f5b_dev_n120", "f5b_dev2_inner_n120", "f5b_probe_n240")
SEALED_KEYS = tuple(k for k in C.OLD if k not in OPEN_SETS)  # the two already-opened blind sets of study 4 and 5
assert len(SEALED_KEYS) == 2


def set_name(mm: int) -> str:
    return f"fixwall_h{mm:03d}"


def test_name(mm: int) -> str:
    return f"fixwall_test_h{mm:03d}_n240.json"


def sets(mm: int, seed: int = SEED) -> dict:
    return {set_name(mm): (seed, N_CELLS, N_CAND, N_FROZEN)}


def h_star(path: Path | None = None) -> int:
    """H* in mm from H_STAR.json; refuses a missing file or a decision that is not "selected"."""
    path = path or H_STAR
    d = json.loads(Path(path).read_text())
    dec = d["decision"]
    assert dec.get("status") == "selected", f"{path}: decision status {dec.get('status')!r} is not 'selected'"
    mm = int(dec["H_star_mm"])
    assert MC.height_mm(mm / 1000) == mm and mm in d["heights_evaluated_mm"], f"{path}: bad H_star_mm {mm}"
    return mm


@contextlib.contextmanager
def fixed(mm: int):
    """freeze_s4b3.RANGES with wall_height = [H, H], in memory only, restored afterwards."""
    F = C.imports()[0]
    old = F.RANGES
    F.RANGES = {**old, "wall_height": [mm / 1000, mm / 1000]}
    try:
        yield F
    finally:
        F.RANGES = old


def other_sets(old_dir=None, calib_dir: Path = MC.OUT_DIR) -> tuple[dict, dict]:
    """The six sets of conds_s6.load_old (sha256-pinned) + every calibration file (sha256 == calib index)."""
    old, shas = C.load_old(old_dir)
    idx = json.loads((calib_dir / MC.INDEX).read_text())
    for p in sorted(calib_dir.glob("calib_dev_h[0-9][0-9][0-9].json")):
        shas[p.stem] = C.sha(p)
        assert idx[p.name] == shas[p.stem], f"{p}: sha256 differs from {MC.INDEX}"
        old[p.stem] = json.loads(p.read_text())["conditions"]
    return old, shas


def overlap(s: str, conds: list, old: dict) -> dict:
    """Frozen conds_s6.overlap_target; sealed-set pairs keep counts only; raises on the pre-registered stop rule."""
    ov = C.overlap_target(s, conds, old)
    for k in SEALED_KEYS:
        ov["pairs"][f"{s}~{k}"] = {m: v for m, v in ov["pairs"][f"{s}~{k}"].items() if not isinstance(v, float)}
    ov["stop_rule"] = "zero_exact and zero_near_full (near_geometry recorded, not a stop)"
    if not (ov["zero_exact"] and ov["zero_near_full"]):
        bad = sorted(k for k, o in {**ov["pairs"], **ov["within"]}.items()
                     if o["near_full"] or any(o[p] for p in C.imports()[0].PARTS))
        raise ValueError(f"overlap stop rule hit in {bad}; nothing written")
    return ov


def candidates(mm: int, cd: Path = CAND_DIR, old_dir=None, seed: int = SEED) -> dict:
    _, M, R = C.imports()
    assert seed not in set(M.ALL_SEEDS) | set(STUDY5_SEEDS) | set(STUDY6_SEEDS), f"seed {seed} is used by study 4/5/6"
    s, cd = set_name(mm), Path(cd)
    pc, pr, ps = cd / f"f5b_{s}_candidates.json", cd / f"f5b_{s}_reach.json", cd / f"{s}_cands_summary.json"
    assert not (pc.exists() or pr.exists() or ps.exists()), "an output exists: nothing is overwritten"
    with fixed(mm):
        d = C.doc(s, sets(mm, seed))
    assert d["n"] == N_CELLS * N_CAND and all(c["wall_height"] == mm / 1000 for c in d["conditions"])
    d["name"] = f"S6 fixed-wall test candidates, wall_height = {mm / 1000:.3f} m"
    d["wall_height_m"] = mm / 1000
    old, old_sha = other_sets(old_dir)
    ov = overlap(s, d["conditions"], old)

    urdf_path, urdf_sha = urdf_s6.bind_verified_urdf()
    R.RS.ik3.URDF = urdf_path
    cd.mkdir(parents=True, exist_ok=True)
    files = {pc.name: C.write(pc, json.dumps(d, indent=1), True)}
    _, r = R.run(pc, R.RS.ik3.TCP(), R.RS.reach2.load())
    os.chmod(pr, 0o444)
    files[pr.name] = C.sha(pr)
    summary = {
        "what": "S6 fixed-wall test: candidates + grasp-point reach + overlap (no rows)",
        "sets": {s: dict(zip(("seed", "cells", "candidates_per_cell", "frozen_per_cell"), sets(mm, seed)[s]))},
        "wall_height_m": mm / 1000, "urdf_resolved_path": urdf_path, "urdf_sha256": urdf_sha,
        "files_sha256": files, "reach_cells": r["summary_cells"], "old_sha256": old_sha, "overlap": ov,
        "code_sha256": {str(Path(f).resolve().relative_to(ROOT)): C.sha(f) for f in (__file__, C.__file__)},
    }
    C.write(ps, json.dumps(summary, indent=1) + "\n", False)
    print("candidates", pc.name, files[pc.name], "reach", pr.name, files[pr.name])
    print("reach_cells", json.dumps(r["summary_cells"]))
    print("overlap zero_exact", ov["zero_exact"], "zero_near_full", ov["zero_near_full"],
          "zero_near_geometry", ov["zero_near_geometry"])
    return summary


def freeze(mm: int, cd: Path = CAND_DIR, sd: Path = SETTLE_DIR, od: Path = COND_DIR, old_dir=None, seed: int = SEED) -> dict:
    F = C.imports()[0]
    s, cd, sd, od = set_name(mm), Path(cd), Path(sd), Path(od)
    out, ps = od / test_name(mm), od / f"fixwall_test_h{mm:03d}_freeze_summary.json"
    assert not (out.exists() or ps.exists()), "an output exists: nothing is overwritten"
    pre = json.loads((cd / f"{s}_cands_summary.json").read_text())
    for f in (f"f5b_{s}_candidates.json", f"f5b_{s}_reach.json"):
        assert C.sha(cd / f) == pre["files_sha256"][f], f"{f}: changed since the candidates stage"
    with fixed(mm), C.patched(F, s, sets(mm, seed)):
        d, src = F.load_set(s, cd, sd)  # refuses a cell with fewer than 24 usable candidates
    conds = d["conditions"]
    assert d["n"] == len(conds) == 240 and all(c["wall_height"] == mm / 1000 for c in conds)
    assert all(sum(c["cell"] == i for c in conds) == N_FROZEN for i in range(N_CELLS))
    d["name"] = f"S6 fixed-wall test, wall_height = {mm / 1000:.3f} m, n240"
    d["wall_height_m"] = mm / 1000
    old, old_sha = other_sets(old_dir)
    ov = overlap(s, conds, old)

    body = json.dumps(d, indent=1)
    sha = hashlib.sha256(body.encode()).hexdigest()
    summary = {"what": "S6 fixed-wall test freeze summary (no rows)", "wall_height_m": mm / 1000, "set": s,
               "counts": d["counts"], "replaced": len(d["replaced"]), "overlap": ov, "old_sha256": old_sha,
               "sources": src, "output": {out.name: sha},
               "zones": {z: sum(c["zone"] == z for c in conds) for z in ("inner", "outer")}}
    od.mkdir(parents=True, exist_ok=True)
    C.write(ps, json.dumps(summary, indent=1) + "\n", False)
    C.write(out, body, True)
    ip = od / INDEX
    idx = json.loads(ip.read_text()) if ip.exists() else {}
    assert idx.get(out.name, sha) == sha
    idx[out.name] = sha
    ip.write_text(json.dumps(dict(sorted(idx.items())), indent=1) + "\n")
    print("frozen", out.name, "sha256", sha, "mode", oct(os.stat(out).st_mode & 0o777), "replaced", len(d["replaced"]),
          "zones", json.dumps(summary["zones"]))
    return summary


def load_test(mm: int, od: Path = COND_DIR) -> tuple[list, str, str]:
    """The frozen test conditions, verified: 0o444, not a symlink, sha256 == index, 240 = 10 x 24, wall_height == H."""
    p = Path(od) / test_name(mm)
    assert p.is_file() and not p.is_symlink(), f"missing or symlinked {p}"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o444, f"{p} is not 0o444"
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert json.loads((Path(od) / INDEX).read_text())[p.name] == sha, f"{p}: sha256 differs from {INDEX}"
    conds = json.loads(raw)["conditions"]
    ids = [int(c["id"]) for c in conds]
    assert len(conds) == 240 and ids == sorted(set(ids)) and all(c["wall_height"] == mm / 1000 for c in conds)
    assert all(int(c["cell"]) == int(c["id"]) % N_CELLS and c["zone"] == ("inner" if c["cell"] < 3 else "outer") for c in conds)
    assert all(sum(c["cell"] == i for c in conds) == N_FROZEN for i in range(N_CELLS))
    rel = str(p.resolve().relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)
    return conds, rel, sha


if __name__ == "__main__":
    assert sys.argv[1:] in (["cands"], ["freeze"]), "usage: make_test_s6f.py cands|freeze"
    op = C.old_paths()
    s6_guard.install(allow=[op[k] for k in SEALED_KEYS])  # frozen conds_s6.load_old reads them for the overlap counts
    mm = h_star()
    try:
        (candidates if sys.argv[1] == "cands" else freeze)(mm)
    except Exception as e:  # noqa: BLE001
        C.refuse(e)
