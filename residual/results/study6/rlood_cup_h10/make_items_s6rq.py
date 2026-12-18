"""Study 6 far-cup training on 10 cm walls: the new 10 cm evaluation items (DESIGN_rlood_cup_h10_20261218.md section 3).
240 items = 120 near cups (cells 0-2, 40 each) + 120 far cups (cells 3-9: 18 in cell 3, 17 in each of cells 4-9), wall height
fixed 0.10 m, every other field from the frozen ranges (freeze_s4b3.RANGES: wall_y, cup_clearance, cup_x by cell, joint offsets).
= results/study6/rlood_cup/make_items_s6rc.py (cands / settle / freeze / load_items, imported) with, in memory only:
  - make_items_s6rc's module constants SET = "rlood_h10", SEED = 47004, WALL = (0.10, 0.10) and the paths of this folder
    (conds/, conds/candidates/, runs/study6/rlood_cup_h10/items/settle/); every call passes the paths explicitly (the frozen
    defaults name the s6rc folders);
  - make_items_s6rc.used_seeds() also returns 47003 (the s6rc items seed);
  - freeze_s4b3.RANGES["wall_height"] = [0.10, 0.10] while generating, freezing and checking, by the frozen context manager
    make_test_s6f.fixed(100) (numpy uniform(H, H) returns H and still draws one number, as for the 18 cm fixed-wall test file);
  - make_items_s6rc.other_sets() also returns the 18 cm fixed-wall test items (fixwall_test_h180_n240.json) and the s6rc items
    (rlood_cup_n240.json), sha256 == their index files, for the overlap check (same stop rule).
Feasibility filter: as make_test_s6f / make_items_s6rc: the frozen settle check with the 0.10 m wall (GPU, settle_s4a, 30
steps, cup moved > 5 mm or early termination -> not usable) AND grasp-point reach (reach_s4b3 workspace_ok); make_test_s6f
applies no other filter.
Seed 47004 = the first number after 47003 that no condition file in results/ uses (blind files not opened) and no code list names.
Nothing frozen is edited. Calling bind() in a process changes make_items_s6rc for the rest of that process.
usage (repo root; the items driver runs these):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup_h10/make_items_s6rq.py cands|freeze
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py s6rq_settle -- scripts/env_sim.sh python \
      results/study6/rlood_cup_h10/make_items_s6rq.py settle --kit cache/kit_s6rq_settle
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/rlood_cup"))
import make_items_s6rc as MI  # noqa: E402  (imports conds_s6 as MI.C, make_test_s6f as MI.MT)

C, MT = MI.C, MI.MT
SET, SEED, WALL_MM = "rlood_h10", 47004, 100
WALL = (WALL_MM / 1000, WALL_MM / 1000)
COND_DIR = HERE / "conds"
CAND_DIR = COND_DIR / "candidates"
SETTLE_DIR = ROOT / "runs/study6/rlood_cup_h10/items/settle"
OUT, INDEX, SUMMARY = f"{SET}_n{MI.N_ITEMS}.json", f"{SET}_sha256.json", f"{SET}_freeze_summary.json"
EXTRA = {"fixwall_test_h180_n240": (ROOT / "results/study6/fixed_wall/conds", MT.INDEX),
         "rlood_cup_n240": (ROOT / "results/study6/rlood_cup/conds", "rlood_cup_sha256.json")}
FROZEN = {"used_seeds": MI.used_seeds, "other_sets": MI.other_sets}


def _other_sets(old_paths=None, calib_dir=None, extra=EXTRA):
    """make_items_s6rc.other_sets + the EXTRA item sets (sha256 == their index)."""
    old, shas = FROZEN["other_sets"](old_paths, *(() if calib_dir is None else (calib_dir,)))
    for k, (d, index) in extra.items():
        p = Path(d) / f"{k}.json"
        shas[k] = C.sha(p)
        assert json.loads((Path(d) / index).read_text())[p.name] == shas[k], f"{p}: sha256 differs from {index}"
        old[k] = json.loads(p.read_text())["conditions"]
    return old, shas


def bind() -> None:
    """Point make_items_s6rc at this item set (module docstring); idempotent."""
    if MI.SET == SET:
        return
    assert MI.SET == "rlood_cup" and MI.SEED == 47003, (MI.SET, MI.SEED)
    MI.SET, MI.SEED, MI.WALL = SET, SEED, WALL
    MI.COND_DIR, MI.CAND_DIR, MI.SETTLE_DIR = COND_DIR, CAND_DIR, SETTLE_DIR
    MI.OUT, MI.INDEX, MI.SUMMARY = OUT, INDEX, SUMMARY
    MI.used_seeds = lambda: FROZEN["used_seeds"]() | {47003}
    MI.other_sets = _other_sets


def candidates(cd: Path = CAND_DIR, old_paths: dict | None = None) -> dict:
    bind()
    with MT.fixed(WALL_MM):
        return MI.candidates(cd, SEED, old_paths)


def freeze(cd: Path = CAND_DIR, sd: Path = SETTLE_DIR, od: Path = COND_DIR, old_paths: dict | None = None) -> dict:
    bind()
    with MT.fixed(WALL_MM):
        return MI.freeze(cd, sd, od, SEED, old_paths)


def load_items(od: Path = COND_DIR) -> tuple[list, str, str]:
    """The frozen items, verified as make_items_s6rc.load_items does (0o444, sha256 == index, counts, ranges, wall 0.10 m)."""
    bind()
    with MT.fixed(WALL_MM):
        return MI.load_items(od)


def settle(kit: str) -> None:
    bind()
    MI.settle(kit)


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a in (["cands"], ["freeze"]) or (len(a) == 3 and a[:2] == ["settle", "--kit"]), \
        "usage: make_items_s6rq.py cands|freeze|settle --kit K"
    if a[0] == "settle":
        settle(a[2])
    else:
        try:
            (candidates if a[0] == "cands" else freeze)()
        except Exception as e:  # noqa: BLE001
            C.refuse(e)
