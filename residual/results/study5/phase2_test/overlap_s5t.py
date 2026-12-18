"""Study 5 Phase 2B: deferred overlap check (opening step 1, BEFORE any blind GPU evaluation or analysis).

Compares f5b_test2_n240.json against BOTH:
  - results/study5/critic_probe_v2/f5b_probe_n240.json (Phase 1 2a_v2 confirmation set)
  - results/study4/conds/f5b_dev_n120.json (development set)
  - plus within-set duplicate check on f5b_test2_n240.json.

Exact identity follows conds_s5.compare / freeze_s4b3.PARTS:
  1. 10-dim full reset tuple: (wall_y, wall_height, cup_x, cup_clearance, joint_offset[0..5])
  2. 6-dim joint_offset
  3. 2-dim (wall_y, wall_height)
Near duplicates (L_inf < 1e-3) and min L_inf distances are logged for audit only (no test2 rows ever printed).

Hard-stop rules (DESIGN_s5t.md v2 §4.1):
  - Any colliding test2 item is recorded in excluded_ids;
  - If len(excluded_ids) > 24 (>10%) OR n_kept_inner < 60 OR within-set duplicate > 0 -> write report and EXIT 2 (HARD STOP).

s5_guard discipline:
  - Installs s5_guard.install() unconditionally on load (zero whitelist).
  - ONLY under --open_test2 (after verifying reviews/S5_phase2b_review_20261207.md exists, DESIGN_s5t.md sha256 matches
    pinned value, and f5b_test2_n240.json is realpath + 0o444) calls s5_guard.install(allow=[test2_real]) and verifies
    content sha256 == 9dbfd887...
  - NEVER allows Study 4 f5b_test_n240.json.
  - --synthetic_check runs with zero whitelist for CPU unit testing.

Usage (repo root):
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python3 results/study5/phase2_test/overlap_s5t.py --open_test2
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python3 results/study5/phase2_test/overlap_s5t.py \
      --synthetic_check <cand.json> <ref1.json> [<ref2.json> ...] [--out <out.json>]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study5/common"))
import s5_guard  # noqa: E402

s5_guard.install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import stat  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study5/conds"))
import conds_s5 as CS5  # noqa: E402

TEST2_REL = "results/study5/conds/f5b_test2_n240.json"
TEST2_SHA = "9dbfd8874d6156e70dc122c510b68238526b4ccefd97d78d5f06811bb2f490e2"
PROBE_REL = "results/study5/critic_probe_v2/f5b_probe_n240.json"
PROBE_SHA = "bba209fbf81a543c26a2bb8b3df4848545257e14044df3c3ad2fd3b5e99dfafd"
DEV_REL = "results/study4/conds/f5b_dev_n120.json"
DEV_SHA = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
DESIGN_REL = "results/study5/phase2_test/DESIGN_s5t.md"
DESIGN_SHA_PINNED = "356d3e8983566513df35c9056cfee694bf5c19b4dfd6b6f927134b1cab3147a7"
REVIEW_REL = "reviews/S5_phase2b_review_20261207.md"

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
    """Compare target_conds against each reference list in ref_map plus within-target duplicates.
    Never returns or prints raw condition parameter values.
    """
    F = CS5.imports()[0]
    parts = F.PARTS  # {"identical": 10d, "identical_joint_offset": 6d, "identical_wall_y_height": 2d}

    pairs = {}
    collision_reasons = {}  # cond_id -> list of "ref:part"
    for ref_name, ref_conds in ref_map.items():
        pairs[f"target~{ref_name}"] = CS5.compare(target_conds, ref_conds)
        ref_sets = {pname: {fn(c) for c in ref_conds} for pname, fn in parts.items()}
        for c in target_conds:
            cid = int(c["id"])
            for pname, fn in parts.items():
                if fn(c) in ref_sets[pname]:
                    collision_reasons.setdefault(cid, []).append(f"{ref_name}:{pname}")

    within = CS5.within(target_conds)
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


def verify_open_gate(root: Path = ROOT) -> dict:
    """Verify signed review gate, pinned DESIGN_s5t.md sha256, and realpath + 0o444 on f5b_test2_n240.json."""
    review_p = root / REVIEW_REL
    if not review_p.is_file() or review_p.stat().st_size == 0:
        raise RuntimeError(f"REFUSED: missing or empty approval gate file {review_p}")
    design_p = root / DESIGN_REL
    if not design_p.is_file():
        raise RuntimeError(f"REFUSED: missing {design_p}")
    design_sha = sha256_file(design_p)
    if design_sha != DESIGN_SHA_PINNED:
        raise RuntimeError(
            f"REFUSED: DESIGN_s5t.md sha256 mismatch ({design_sha} != pinned {DESIGN_SHA_PINNED})"
        )

    test2_p = root / TEST2_REL
    if test2_p.is_symlink():
        raise RuntimeError(f"REFUSED: {test2_p} must not be a symlink")
    test2_real = os.path.realpath(test2_p)
    expected_real = os.path.realpath(os.path.join(str(root), TEST2_REL))
    if test2_real != expected_real or not os.path.isfile(test2_real):
        raise RuntimeError(f"REFUSED: test2 realpath mismatch ({test2_real} != {expected_real})")
    mode = stat.S_IMODE(os.stat(test2_real).st_mode)
    if mode != 0o444:
        raise RuntimeError(f"REFUSED: {test2_real} mode is {oct(mode)}, expected 0o444")

    return {
        "review_rel": REVIEW_REL,
        "review_sha256": sha256_file(review_p),
        "design_rel": DESIGN_REL,
        "design_sha256": design_sha,
        "test2_real": test2_real,
        "test2_mode": oct(mode),
    }


def run_open_test2(out_path: Path, root: Path = ROOT) -> int:
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing {out_path}")

    gate = verify_open_gate(root)
    test2_real = gate["test2_real"]

    # Explicit single-path whitelist ONLY after review gate + DESIGN pin + realpath + 0o444 pass.
    # NEVER allows Study 4 f5b_test_n240.json.
    s5_guard.install(allow=[test2_real])

    raw_test2 = Path(test2_real).read_bytes()
    test2_sha = sha256_bytes(raw_test2)
    if test2_sha != TEST2_SHA:
        raise RuntimeError(f"REFUSED: f5b_test2_n240.json sha256 mismatch ({test2_sha} != {TEST2_SHA})")

    probe_p = root / PROBE_REL
    dev_p = root / DEV_REL
    assert stat.S_IMODE(os.stat(probe_p).st_mode) == 0o444, f"{probe_p} not 0o444"
    probe_raw = probe_p.read_bytes()
    dev_raw = dev_p.read_bytes()
    probe_sha = sha256_bytes(probe_raw)
    dev_sha = sha256_bytes(dev_raw)
    assert probe_sha == PROBE_SHA, f"{probe_p} sha mismatch: {probe_sha} != {PROBE_SHA}"
    assert dev_sha == DEV_SHA, f"{dev_p} sha mismatch: {dev_sha} != {DEV_SHA}"

    test2_conds = json.loads(raw_test2)["conditions"]
    probe_conds = json.loads(probe_raw)["conditions"]
    dev_conds = json.loads(dev_raw)["conditions"]
    assert len(test2_conds) == 240, f"expected 240 test2 conditions, got {len(test2_conds)}"

    res = check_overlap(test2_conds, {"f5b_probe_n240": probe_conds, "f5b_dev_n120": dev_conds})
    doc = {
        "what": "Study 5 Phase 2B deferred overlap check (f5b_test2_n240 vs f5b_probe_n240 & f5b_dev_n120; zero rows printed)",
        "gate": {k: v for k, v in gate.items() if k != "test2_real"},
        "files_sha256": {
            TEST2_REL: test2_sha,
            PROBE_REL: probe_sha,
            DEV_REL: dev_sha,
        },
        **res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=2) + "\n")

    print(
        f"[overlap_s5t] wrote {out_path} | n_total={res['n_total']} n_excluded={res['n_excluded']} "
        f"n_kept={res['n_kept']} (inner={res['n_kept_inner']}, outer={res['n_kept_outer']}) "
        f"zero_overlap={res['zero_overlap']} pass={res['pass']}"
    )
    if not res["pass"]:
        print(f"[overlap_s5t] HARD STOP: {res['stop_reasons']}", file=sys.stderr)
        return 2
    return 0


def run_synthetic(paths: list, out_path: Path | None) -> int:
    if len(paths) < 2:
        raise ValueError("--synthetic_check requires at least 2 paths: <target.json> <ref1.json> [<ref2.json> ...]")
    target_p = Path(paths[0])
    target_conds = json.loads(target_p.read_text())["conditions"]
    ref_map = {}
    for rp in paths[1:]:
        p = Path(rp)
        ref_map[p.stem] = json.loads(p.read_text())["conditions"]

    res = check_overlap(target_conds, ref_map)
    doc = {"what": "synthetic overlap check (CPU test only)", **res}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"[overlap_s5t synthetic] n_total={res['n_total']} n_excluded={res['n_excluded']} "
        f"n_kept={res['n_kept']} (inner={res['n_kept_inner']}, outer={res['n_kept_outer']}) pass={res['pass']}"
    )
    return 0 if res["pass"] else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 5 Phase 2B deferred overlap check.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--open_test2", action="store_true", help="Formal opening check on f5b_test2_n240.json (requires signed gate).")
    grp.add_argument("--synthetic_check", nargs="+", metavar="JSON", help="CPU unit-test mode on synthetic condition sets.")
    ap.add_argument("--out", default=None, help="Output JSON path (default runs/study5/phase2_test/overlap_check.json for --open_test2).")
    args = ap.parse_args(argv)

    if args.open_test2:
        out_p = Path(args.out) if args.out else (ROOT / "runs/study5/phase2_test/overlap_check.json")
        sys.exit(run_open_test2(out_p, root=ROOT))
    else:
        out_p = Path(args.out) if args.out else None
        sys.exit(run_synthetic(args.synthetic_check, out_p))


if __name__ == "__main__":
    main()
