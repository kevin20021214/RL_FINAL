"""Study 6 Phase 2 (`blind_test`): deferred 6-set overlap check (opening step 1, BEFORE any blind GPU evaluation).

Compares f5b_test3_n240.json against ALL 6 historical Study 4 / Study 5 frozen sets:
  1. results/study4/gate1b_v3/conds/f5b_calib_n100.json
  2. results/study4/conds/f5b_dev_n120.json
  3. results/study4/conds/f5b_test_n240.json
  4. results/study5/conds/f5b_dev2_inner_n120.json
  5. results/study5/critic_probe_v2/f5b_probe_n240.json
  6. results/study5/conds/f5b_test2_n240.json
plus within-set duplicate check on f5b_test3_n240.json.

s6_guard discipline:
  - Installs s6_guard.install() unconditionally at load (ZERO whitelist).
  - ONLY under --open_test3, after verifying:
      1. Pin constants TEST3_SHA_PINNED and DESIGN_SHA_PINNED are locked (not None),
      2. reviews/S6_blind_open_review_20261208.md exists and is non-empty,
      3. DESIGN_s6.md matches DESIGN_SHA_PINNED,
      4. f5b_test3_n240.json is non-symlink realpath and mode 0o444,
    calls s6_guard.install(allow=[test3_real, s4_test_real, s5_test2_real]) for the 6-set overlap check ONLY.
  - NEVER prints any condition parameter row.
  - --synthetic_check runs with ZERO whitelist for pure-CPU unit testing.

Usage (repo root):
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $PY \
      results/study6/blind_test/overlap_s6t.py --open_test3
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $PY \
      results/study6/blind_test/overlap_s6t.py --synthetic_check <cand.json> <ref1.json> [...] [--out <out.json>]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import stat  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/conds"))
import conds_s6 as CS6  # noqa: E402

TEST3_REL = "results/study6/conds/f5b_test3_n240.json"
DESIGN_REL = "results/study6/DESIGN_s6.md"
REVIEW_REL = "reviews/S6_blind_open_review_20261208.md"
DEFAULT_OUT_REL = "runs/study6/blind_test/overlap_check_s6.json"

# PENDING_LOCK_AFTER_STAGE1: populated and committed before single-open test3 gate
TEST3_SHA_PINNED: str | None = None
DESIGN_SHA_PINNED: str | None = None

MAX_EXCLUDED = 24
MIN_KEPT_INNER = 60
INNER_MAX = 0.89


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _is_inner(cond: dict) -> bool:
    if "zone" in cond:
        return cond["zone"] == "inner"
    return float(cond["cup_x"]) <= INNER_MAX


def check_overlap(target_conds: list, ref_map: dict) -> dict:
    """Compare target_conds against every reference list in ref_map plus within-target duplicates.
    Never returns or prints raw condition parameter values.
    """
    F = CS6.imports()[0]
    parts = F.PARTS

    pairs = {}
    collision_reasons = {}
    for ref_name, ref_conds in ref_map.items():
        pairs[f"target~{ref_name}"] = CS6.compare(target_conds, ref_conds)
        ref_sets = {pname: {fn(c) for c in ref_conds} for pname, fn in parts.items()}
        for c in target_conds:
            cid = int(c["id"])
            for pname, fn in parts.items():
                if fn(c) in ref_sets[pname]:
                    collision_reasons.setdefault(cid, []).append(f"{ref_name}:{pname}")

    within = CS6.within(target_conds)
    within_exact = sum(int(within[p]) for p in parts)

    all_ids = [int(c["id"]) for c in target_conds]
    assert len(all_ids) == len(set(all_ids)), "Duplicate condition IDs inside target set"
    all_inner_ids = [int(c["id"]) for c in target_conds if _is_inner(c)]
    all_outer_ids = [int(c["id"]) for c in target_conds if not _is_inner(c)]
    excluded_ids = sorted(collision_reasons.keys())
    excluded_set = set(excluded_ids)
    kept_conds = [c for c in target_conds if int(c["id"]) not in excluded_set]
    kept_ids = [int(c["id"]) for c in kept_conds]
    kept_inner_ids = [int(c["id"]) for c in kept_conds if _is_inner(c)]
    kept_outer_ids = [int(c["id"]) for c in kept_conds if not _is_inner(c)]

    n_total = len(target_conds)
    n_excluded = len(excluded_ids)
    n_kept = len(kept_ids)
    n_kept_inner = len(kept_inner_ids)
    n_kept_outer = len(kept_outer_ids)

    stop_reasons = []
    if within_exact > 0:
        stop_reasons.append(f"within_target_exact_duplicates={within_exact}")
    if n_excluded > MAX_EXCLUDED:
        stop_reasons.append(f"excluded_count={n_excluded} > MAX_EXCLUDED={MAX_EXCLUDED}")
    if n_kept_inner < MIN_KEPT_INNER:
        stop_reasons.append(f"n_kept_inner={n_kept_inner} < MIN_KEPT_INNER={MIN_KEPT_INNER}")

    passed = len(stop_reasons) == 0
    zero_overlap = (n_excluded == 0) and (within_exact == 0)

    return {
        "n_total": n_total,
        "n_excluded": n_excluded,
        "n_kept": n_kept,
        "n_kept_inner": n_kept_inner,
        "n_kept_outer": n_kept_outer,
        "excluded_ids": excluded_ids,
        "kept_ids": kept_ids,
        "kept_inner_ids": kept_inner_ids,
        "kept_outer_ids": kept_outer_ids,
        "all_inner_ids": all_inner_ids,
        "all_outer_ids": all_outer_ids,
        "collision_reasons_by_id": {str(k): v for k, v in sorted(collision_reasons.items())},
        "pairs": pairs,
        "within_target": within,
        "within_exact_duplicates": within_exact,
        "zero_overlap": zero_overlap,
        "thresholds": {"max_excluded": MAX_EXCLUDED, "min_kept_inner": MIN_KEPT_INNER},
        "stop_reasons": stop_reasons,
        "pass": passed,
    }


def open_test3(out_path: Path, root: Path = ROOT) -> int:
    if TEST3_SHA_PINNED is None or DESIGN_SHA_PINNED is None:
        raise RuntimeError("REFUSED: pin constants not locked yet (PENDING_LOCK_AFTER_STAGE1)")

    rev_p = root / REVIEW_REL
    if not rev_p.is_file() or rev_p.stat().st_size == 0:
        raise RuntimeError(f"REFUSED: missing or empty review gate {rev_p}")
    rev_sha = sha256_file(rev_p)

    des_p = root / DESIGN_REL
    des_sha = sha256_file(des_p)
    if des_sha != DESIGN_SHA_PINNED:
        raise RuntimeError(f"REFUSED: DESIGN_s6.md sha mismatch ({des_sha} != {DESIGN_SHA_PINNED})")

    t3_p = root / TEST3_REL
    if t3_p.is_symlink():
        raise RuntimeError(f"REFUSED: {t3_p} must not be a symlink")
    t3_real = os.path.realpath(t3_p)
    if t3_real != os.path.realpath(str(root / TEST3_REL)) or not os.path.isfile(t3_real):
        raise RuntimeError(f"REFUSED: test3 realpath mismatch ({t3_real})")
    mode = stat.S_IMODE(os.stat(t3_real).st_mode)
    if mode != 0o444:
        raise RuntimeError(f"REFUSED: {t3_real} mode is {oct(mode)}, expected 0o444")

    # Allow test3 + historical Study 4/5 test files ONLY for 6-set overlap verification
    op = CS6.old_paths()
    s6_guard.install(allow=[t3_real, str(op["f5b_test_n240"]), str(op["f5b_test2_n240"])])

    t3_raw = Path(t3_real).read_bytes()
    t3_sha = sha256_bytes(t3_raw)
    if t3_sha != TEST3_SHA_PINNED:
        raise RuntimeError(f"REFUSED: f5b_test3_n240.json sha256 mismatch ({t3_sha} != {TEST3_SHA_PINNED})")

    ref_map, ref_shas = CS6.load_old()
    t3_conds = json.loads(t3_raw)["conditions"]
    res = check_overlap(t3_conds, ref_map)
    doc = {
        "what": "Study 6 Phase 2 deferred 6-set overlap check (f5b_test3_n240 vs 6 historical sets; zero rows printed)",
        "gate": {
            "review_rel": REVIEW_REL,
            "review_sha256": rev_sha,
            "design_rel": DESIGN_REL,
            "design_sha256": des_sha,
            "test3_mode": oct(mode),
        },
        "files_sha256": {TEST3_REL: t3_sha, **{CS6.OLD[k]: v for k, v in ref_shas.items()}},
        **res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"overlap_s6t: pass={doc['pass']} zero_overlap={doc['zero_overlap']} n_kept={doc['n_kept']} "
          f"(inner={doc['n_kept_inner']}, outer={doc['n_kept_outer']}) n_excluded={doc['n_excluded']} out={out_path}")
    return 0 if doc["pass"] else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 Phase 2 deferred 6-set overlap checker.")
    ap.add_argument("--open_test3", action="store_true", help="Run formal opening overlap check on f5b_test3_n240.json.")
    ap.add_argument("--synthetic_check", nargs="+", help="<cand.json> <ref1.json> [<ref2.json> ...] (CPU test only).")
    ap.add_argument("--out", default=DEFAULT_OUT_REL)
    a = ap.parse_args(argv)
    out_p = Path(a.out) if Path(a.out).is_absolute() else (ROOT / a.out)

    if a.open_test3:
        sys.exit(open_test3(out_p, root=ROOT))
    if a.synthetic_check:
        if len(a.synthetic_check) < 2:
            ap.error("--synthetic_check requires <cand.json> <ref1.json> [...]")
        cand_p = Path(a.synthetic_check[0])
        cand_conds = json.loads(cand_p.read_text(encoding="utf-8"))["conditions"]
        ref_map = {Path(p).stem: json.loads(Path(p).read_text(encoding="utf-8"))["conditions"] for p in a.synthetic_check[1:]}
        res = check_overlap(cand_conds, ref_map)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"synthetic overlap_s6t: pass={res['pass']} zero_overlap={res['zero_overlap']} n_kept={res['n_kept']} excluded={res['n_excluded']}")
        sys.exit(0 if res["pass"] else 2)
    ap.error("Specify --open_test3 or --synthetic_check")


if __name__ == "__main__":
    main()
