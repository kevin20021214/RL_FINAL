"""Study 6 RL-unseen cup positions: the new evaluation item set (DESIGN_rlood_cup_20261217.md section 3).
240 items = 120 near cups (cells 0-2, 40 each) + 120 far cups (cells 3-9: 18 in cell 3, 17 in each of cells 4-9), wall height
uniform 0.04-0.14 m, every other field as f5b_dev_n120 (frozen ranges freeze_s4b3.RANGES, frozen cells freeze_s4b3.CELLS).

Same generator and procedure as the study 6 condition files (results/study6/conds/conds_s6.py, fixed_wall/make_test_s6f.py),
nothing frozen edited:
  cands  : frozen make_conds_s4b3.generate (through conds_s6.doc) with seed 47003, 60 candidates per cell (600; candidate k is in
           cell k mod 10), frozen reach_s4b3.run (grasp-point IK, 5 mm), overlap check; files 0o444 under conds/candidates/.
  settle : GPU, through run_gpu_s6_shared.py only: frozen settle_s4a.main on the 600 candidates
           -> runs/study6/rlood_cup/items/settle/f5b_rlood_cup.json (the driver then runs the frozen check_settle_s4a.py).
  freeze : frozen freeze_s4b3.load_set with 40 per cell (first 40 in id order with settle feasible AND workspace_ok; a cell
           short of 40 is refused, nothing written), then per cell the first TARGET[cell] of those (the result is what the
           frozen freeze gives with TARGET[cell] per cell: "replaced" keeps only the rows met before the cell was full);
           overlap check again; conds/rlood_cup_n240.json (0o444) + rlood_cup_sha256.json + rlood_cup_freeze_summary.json.
Overlap (frozen conds_s6.overlap_target): against the open f5b sets f5b_calib_n100, f5b_dev_n120, f5b_dev2_inner_n120,
f5b_probe_n240 (sha256 pinned in conds_s6.OLD_SHA) and the fixed-wall calibration files calib_dev_h*.json (sha256 == their
index). Stop: any identical condition / joint_offset vector / (wall_y, wall_height) pair or any near_full pair (all 10 numbers
within 1 mm / 1 mrad), between sets or within the new set; near_geometry is recorded, not a stop. The blind sets are not read
(s6_guard); the 18 cm fixed-wall item set is not read (its walls are 0.18 m, ours <= 0.14 m: no pair can be within 1 mm).
usage (repo root; the items driver runs these):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup/make_items_s6rc.py cands|freeze
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py s6rc_settle -- scripts/env_sim.sh python \
      results/study6/rlood_cup/make_items_s6rc.py settle --kit cache/kit_s6rc_settle
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import stat  # noqa: E402

import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/conds"))
sys.path.insert(0, str(ROOT / "results/study6/fixed_wall"))
import conds_s6 as C  # noqa: E402
import make_calib_s6f as MC  # noqa: E402
import make_test_s6f as MT  # noqa: E402

SET, SEED, N_CELLS, N_CAND, N_FREEZE = "rlood_cup", 47003, 10, 60, 40
TARGET = (40, 40, 40, 18, 17, 17, 17, 17, 17, 17)  # cells 0-2 near (inner), 3-9 far (outer)
N_ITEMS, NEAR_CELLS = sum(TARGET), (0, 1, 2)
WALL = (0.04, 0.14)
OPEN_SETS = ("f5b_calib_n100", "f5b_dev_n120", "f5b_dev2_inner_n120", "f5b_probe_n240")
COND_DIR = HERE / "conds"
CAND_DIR = COND_DIR / "candidates"
SETTLE_DIR = ROOT / "runs/study6/rlood_cup/items/settle"
OUT, INDEX, SUMMARY = f"{SET}_n{N_ITEMS}.json", f"{SET}_sha256.json", f"{SET}_freeze_summary.json"
assert N_ITEMS == 240 and sum(TARGET[i] for i in NEAR_CELLS) == 120


def used_seeds() -> set:
    _, M, _ = C.imports()
    return set(M.ALL_SEEDS) | set(MT.STUDY5_SEEDS) | set(C.STUDY5_SEEDS) | set(MT.STUDY6_SEEDS) | {MT.SEED}


def sets(seed: int = SEED) -> dict:
    return {SET: (seed, N_CELLS, N_CAND, N_FREEZE)}


def other_sets(old_paths: dict | None = None, calib_dir: Path = MC.OUT_DIR) -> tuple[dict, dict]:
    """The open f5b sets (sha256 pinned unless old_paths is given, for tests) + every fixed-wall calibration file."""
    old, shas = {}, {}
    for k in OPEN_SETS:
        p = Path(old_paths[k]) if old_paths else ROOT / C.OLD[k]
        shas[k] = C.sha(p)
        assert old_paths or shas[k] == C.OLD_SHA[k], f"{k}: sha256 differs from conds_s6.OLD_SHA"
        old[k] = json.loads(p.read_text())["conditions"]
    idx = json.loads((calib_dir / MC.INDEX).read_text())
    for p in sorted(calib_dir.glob("calib_dev_h[0-9][0-9][0-9].json")):
        shas[p.stem] = C.sha(p)
        assert idx[p.name] == shas[p.stem], f"{p}: sha256 differs from {MC.INDEX}"
        old[p.stem] = json.loads(p.read_text())["conditions"]
    return old, shas


def overlap(conds: list, old: dict) -> dict:
    ov = C.overlap_target(SET, conds, old)
    ov["stop_rule"] = "zero_exact and zero_near_full (near_geometry recorded, not a stop)"
    if not (ov["zero_exact"] and ov["zero_near_full"]):
        bad = sorted(k for k, o in {**ov["pairs"], **ov["within"]}.items()
                     if o["near_full"] or any(o[p] for p in C.imports()[0].PARTS))
        raise ValueError(f"overlap stop rule hit in {bad}; nothing written")
    return ov


def candidates(cd: Path = CAND_DIR, seed: int = SEED, old_paths: dict | None = None) -> dict:
    F, _, R = C.imports()
    assert seed not in used_seeds(), f"seed {seed} is used by study 4/5/6"
    cd = Path(cd)
    pc, pr, ps = cd / f"f5b_{SET}_candidates.json", cd / f"f5b_{SET}_reach.json", cd / f"{SET}_cands_summary.json"
    assert not (pc.exists() or pr.exists() or ps.exists()), "an output exists: nothing is overwritten"
    d = C.doc(SET, sets(seed))
    assert d["n"] == N_CELLS * N_CAND and d["ranges"]["wall_height"] == list(WALL) and d["ranges"] == F.RANGES
    d["name"] = f"S6 RL-unseen cup positions: evaluation item candidates ({N_CAND} per cell)"
    old, old_sha = other_sets(old_paths)
    ov = overlap(d["conditions"], old)
    urdf_path, urdf_sha = urdf_s6.bind_verified_urdf()
    R.RS.ik3.URDF = urdf_path
    cd.mkdir(parents=True, exist_ok=True)
    files = {pc.name: C.write(pc, json.dumps(d, indent=1), True)}
    _, r = R.run(pc, R.RS.ik3.TCP(), R.RS.reach2.load())
    os.chmod(pr, 0o444)
    files[pr.name] = C.sha(pr)
    summary = {"what": "S6 RL-unseen cup positions: item candidates + grasp-point reach + overlap (no rows)",
               "sets": {SET: dict(zip(("seed", "cells", "candidates_per_cell", "frozen_per_cell_by_freeze"), sets(seed)[SET]))},
               "target_per_cell": list(TARGET), "urdf_resolved_path": urdf_path, "urdf_sha256": urdf_sha,
               "files_sha256": files, "reach_cells": r["summary_cells"], "old_sha256": old_sha, "overlap": ov,
               "code_sha256": {str(Path(f).resolve().relative_to(ROOT)): C.sha(f) for f in (__file__, C.__file__)}}
    C.write(ps, json.dumps(summary, indent=1) + "\n", False)
    print("candidates", pc.name, files[pc.name], "reach", pr.name, files[pr.name])
    print("reach_cells", json.dumps(r["summary_cells"]))
    print("overlap zero_exact", ov["zero_exact"], "zero_near_full", ov["zero_near_full"],
          "zero_near_geometry", ov["zero_near_geometry"])
    return summary


def cut(d: dict) -> dict:
    """The 40-per-cell frozen doc -> TARGET per cell (first TARGET[i] of cell i in id order); replaced rows after the cell's
    last kept id dropped (the frozen freeze stops looking at a cell once it is full)."""
    keep, last = [], {}
    for i in range(N_CELLS):
        rows = sorted((c for c in d["conditions"] if c["cell"] == i), key=lambda c: c["id"])[:TARGET[i]]
        assert len(rows) == TARGET[i], f"cell {i}: {len(rows)} < {TARGET[i]}"
        keep += rows
        last[i] = rows[-1]["id"]
    rep = [r for r in d["replaced"] if r["id"] < last[r["cell"]]]
    return {**d, "name": f"S6 RL-unseen cup positions: evaluation items n{N_ITEMS}", "n": N_ITEMS, "per_cell": list(TARGET),
            "replaced": rep, "conditions": sorted(keep, key=lambda c: c["id"])}


def freeze(cd: Path = CAND_DIR, sd: Path = SETTLE_DIR, od: Path = COND_DIR, seed: int = SEED,
           old_paths: dict | None = None) -> dict:
    F = C.imports()[0]
    cd, sd, od = Path(cd), Path(sd), Path(od)
    out, ps = od / OUT, od / SUMMARY
    assert not (out.exists() or ps.exists()), "an output exists: nothing is overwritten"
    pre = json.loads((cd / f"{SET}_cands_summary.json").read_text())
    for f in (f"f5b_{SET}_candidates.json", f"f5b_{SET}_reach.json"):
        assert C.sha(cd / f) == pre["files_sha256"][f], f"{f}: changed since the candidates stage"
    with C.patched(F, SET, sets(seed)):
        d40, src = F.load_set(SET, cd, sd)  # refuses a cell with fewer than 40 usable candidates
    d = cut(d40)
    conds = d["conditions"]
    check_items(conds, seed=d["seed"])
    old, old_sha = other_sets(old_paths)
    ov = overlap(conds, old)
    body = json.dumps(d, indent=1)
    sha = hashlib.sha256(body.encode()).hexdigest()
    summary = {"what": "S6 RL-unseen cup positions: item freeze summary (no rows)", "seed": d["seed"], "counts": d["counts"],
               "per_cell": {str(i): sum(c["cell"] == i for c in conds) for i in range(N_CELLS)},
               "zones": {z: sum(c["zone"] == z for c in conds) for z in ("inner", "outer")},
               "wall_height_minmax": [min(c["wall_height"] for c in conds), max(c["wall_height"] for c in conds)],
               "replaced": len(d["replaced"]), "overlap": ov, "old_sha256": old_sha, "sources": src, "output": {out.name: sha}}
    od.mkdir(parents=True, exist_ok=True)
    C.write(ps, json.dumps(summary, indent=1) + "\n", False)
    C.write(out, body, True)
    (od / INDEX).write_text(json.dumps({out.name: sha}, indent=1) + "\n")
    print("frozen", out.name, "sha256", sha, "mode", oct(os.stat(out).st_mode & 0o777), "replaced", len(d["replaced"]),
          "zones", json.dumps(summary["zones"]), "per_cell", json.dumps(summary["per_cell"]))
    return summary


def check_items(conds: list, seed: int = SEED) -> None:
    """Counts per cell == TARGET, zones 120 / 120, cell == id mod 10 == cell of cup_x, every value inside the frozen ranges
    (wall 0.04-0.14 m), ids unique and sorted, seed unused elsewhere."""
    F = C.imports()[0]
    ids = [int(c["id"]) for c in conds]
    assert seed == SEED and seed not in used_seeds(), seed
    assert len(conds) == N_ITEMS and ids == sorted(set(ids)), "ids"
    assert [sum(c["cell"] == i for c in conds) for i in range(N_CELLS)] == list(TARGET), "per cell"
    for c in conds:
        assert c["cell"] == c["id"] % N_CELLS == F.cell_of(c["cup_x"]) and c["zone"] == F.CELLS[c["cell"]][3], c["id"]
        assert c["zone"] == ("inner" if c["cell"] in NEAR_CELLS else "outer"), c["id"]
        assert all(F.RANGES[m][0] <= c[m] <= F.RANGES[m][1] for m in F.DIMS) and WALL[0] <= c["wall_height"] <= WALL[1], c["id"]
        assert len(c["joint_offset"]) == 6 and all(abs(v) <= 0.1 for v in c["joint_offset"]), c["id"]


def load_items(od: Path = COND_DIR) -> tuple[list, str, str]:
    """The frozen items, verified: 0o444, not a symlink, sha256 == index, check_items."""
    p = Path(od) / OUT
    assert p.is_file() and not p.is_symlink(), f"missing or symlinked {p}"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o444, f"{p} is not 0o444"
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert json.loads((Path(od) / INDEX).read_text())[p.name] == sha, f"{p}: sha256 differs from {INDEX}"
    d = json.loads(raw)
    check_items(d["conditions"], d["seed"])
    rel = str(p.resolve().relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)
    return d["conditions"], rel, sha


def settle(kit: str) -> None:
    """GPU: the frozen settle check on the candidates (as eval_s6f_test.py --settle)."""
    urdf_s6.resolve_verified_urdf()
    sys.path.insert(0, str(ROOT / "results/study4/gate1a"))
    import settle_s4a

    cands = (CAND_DIR / f"f5b_{SET}_candidates.json").relative_to(ROOT)
    out = (SETTLE_DIR / f"f5b_{SET}.json").relative_to(ROOT)
    sys.argv = [settle_s4a.__file__, "--cands", str(cands), "--out", str(out), "--kit", kit]
    settle_s4a.main()


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a in (["cands"], ["freeze"]) or (len(a) == 3 and a[:2] == ["settle", "--kit"]), \
        "usage: make_items_s6rc.py cands|freeze|settle --kit K"
    if a[0] == "settle":
        settle(a[2])
    else:
        try:
            (candidates if a[0] == "cands" else freeze)()
        except Exception as e:  # noqa: BLE001
            C.refuse(e)
