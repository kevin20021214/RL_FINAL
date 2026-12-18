"""Study 6 fixed-wall add-on, stage 2 GPU entry point (one Isaac process per call; run via run_s6f_test.sh).
DESIGN_fixed_wall_20261210.md sections 7-8 and DESIGN_fixed_wall_stage2_20261210.md sections 2-4.

  --settle : the frozen settle check (results/study4/gate1a/settle_s4a.py main(), unchanged, as eval_s6f.py --settle) on
             the 480 fixed-wall candidates -> runs/study6/fixed_wall/test/settle/f5b_fixwall_h{mm}.json
  --eval   : one shard = one group x one seed, each through a frozen function imported unchanged:
     A900 : eval_s6t.run_part6a, A900_s<k> @ step_00900096                          (deterministic actor)
     A    : eval_s6t.run_part6a, A_s<k> tags sft0 (base model, exact zero head) + p600k (deterministic actor)
     B600 : eval_s6t.run_part6a, B600_s<k> @600k on its frozen S1_s<k>@300k         (deterministic actor)
     E    : eval_s5t.run_part1 (study 5 blind-test Part I; eval_s6t has no class for E), E_s<k> @600k (deterministic)
     D    : eval_s6t._run_stoch_models_shared_base part "6c", D_s<k>@300k, modes always_on + lcb05 (stochastic actor)
     CD   : same function, part "6d", C_s<k>@300k always_on + lcb05, then Dlcb05_s<k>@300k always_on + lcb05
     env_seed: k for A900 / A / B600 / E, 1000 + k for D / CD (as the study 6 blind-test inventory and study 5).
     Checkpoints: A900 = eval_s6f.CKPT pins; all others from results/study5/phase2_test/ckpt_inventory_s5t.json
     (sha256 pinned below; every file is re-hashed by the frozen functions before loading).
  Conditions: the frozen fixed-wall test file at H* (make_test_s6f.load_test, --h must equal H_STAR.json), or with --smoke the
  first 16 items of a CALIBRATION file (eval_s6f.load_calib; never the test file).
  Output: runs/study6/fixed_wall/test/h{mm}/<job_id>/ (smoke: runs/study6/fixed_wall/test_smoke/h{mm}/<job_id>/).
Nothing on disk outside the output dir is written; the frozen modules' CODE_TO_HASH tuples get this add-on's files appended
in memory (as eval_s6f.py does). The status.json field "inventory_sha256" holds the job's sha256.

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py <name> -- scripts/env_sim.sh python \
      results/study6/fixed_wall/eval_s6f_test.py --eval --h 0.16 --group CD --seed 1 --kit cache/kit_s6ft_h160_CD_s1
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

sys.path.insert(0, str(HERE))
import eval_s6f as EF  # noqa: E402
import make_calib_s6f as MC  # noqa: E402
import make_test_s6f as MT  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/blind_test"))
import eval_s6t as T  # noqa: E402

OUT_REL = "runs/study6/fixed_wall/test"
SMOKE_REL = "runs/study6/fixed_wall/test_smoke"
S5_INV_REL = "results/study5/phase2_test/ckpt_inventory_s5t.json"
S5_INV_SHA = "1ff57b884f2f9941af505c0c5e589d5f390a9f1a2a6740237437a945ed19da8c"
GROUPS = ("A900", "A", "D", "CD", "E", "B600")  # driver order (DESIGN_fixed_wall_stage2 section 5)
SMOKE_GROUPS = ("A", "B600", "E", "D", "CD")  # one shard per distinct path; A900 = calibration's own path
SEEDS = (1, 2, 3, 4, 5)
SFT0 = {"tag": "sft0", "window": "baseline", "nominal_step": 0, "env_steps": 0, "ckpt_rel": None, "ckpt_sha256": None}
OWN_CODE = ("results/study6/fixed_wall/eval_s6f_test.py", "results/study6/fixed_wall/make_test_s6f.py",
            "results/study6/fixed_wall/eval_s6f.py", "results/study6/fixed_wall/make_calib_s6f.py",
            "results/study6/fixed_wall/DESIGN_fixed_wall_20261210.md",
            "results/study6/fixed_wall/DESIGN_fixed_wall_stage2_20261210.md")


def s5_jobs(root: Path = ROOT) -> dict:
    raw = (root / S5_INV_REL).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == S5_INV_SHA, f"{S5_INV_REL}: sha256 mismatch"
    return {j["job_id"]: j for j in json.loads(raw)["part1_jobs"]}


def _ck(j5: dict, tag: str) -> dict:
    (c,) = [c for c in j5["checkpoints"] if c["tag"] == tag]
    return {k: c[k] for k in ("tag", "nominal_step", "env_steps", "ckpt_rel", "ckpt_sha256")}


def job(group: str, k: int, s5: dict | None = None) -> dict:
    """The shard job in the format the frozen function takes (stoch groups: stage1 + model specs with modes)."""
    s5 = s5 or s5_jobs()
    if group in ("A900", "A"):
        j = EF.job(group, k)
        j["checkpoints"][0]["window"] = "fixwall"
        if group == "A":
            j["checkpoints"].insert(0, dict(SFT0))
        return j
    if group in ("B600", "E"):
        j5 = s5[f"{group}_s{k}"]
        assert j5["env_seed"] == k and (j5["stage1"] is None) == (group == "E")
        return {"job_id": f"{group}_s{k}", "arm": group, "seed": k, "env_seed": k, "stage1": j5["stage1"],
                "checkpoints": [{**_ck(j5, "p600k"), "window": "fixwall"}]}
    if group == "D":
        j5 = s5[f"D_s{k}"]
        models = [{"arm": "D", "checkpoint": _ck(j5, "p300k"), "modes": T.PART6C_MODES[:2]}]
        part, stage1 = "6c", j5["stage1"]
    elif group == "CD":
        jc, jd = s5[f"C_s{k}"], s5[f"Dlcb05_s{k}"]
        assert jc["stage1"] == jd["stage1"] and jd["env_seed"] == 1000 + k
        models = [{"arm": "C", "checkpoint": _ck(jc, "p300k"), "modes": T.PART6D_C_MODES[:2]},
                  {"arm": "Dlcb05", "checkpoint": _ck(jd, "p300k"), "modes": T.PART6D_DLCB_MODES}]
        part, stage1, j5 = "6d", jc["stage1"], jc
    else:
        raise ValueError(f"unknown group {group!r}")
    assert j5["env_seed"] == 1000 + k
    assert [g for m in models for g, _ in m["modes"]] in (["always_on", "lcb05"], ["always_on", "lcb05"] * 2)
    return {"job_id": f"{group}_s{k}", "part": part, "seed": k, "env_seed": 1000 + k, "stage1": stage1,
            "models": [{**m, "modes": [list(x) for x in m["modes"]]} for m in models]}


def all_jobs() -> list:
    s5 = s5_jobs()
    return [job(g, k, s5) for g in GROUPS for k in SEEDS]


def run(group: str, k: int, conds: list, cpath: str, csha: str, out: Path, kit: str, smoke: bool):
    j = job(group, k)
    jsha = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()
    print(f"[eval_s6f_test] group={group} job={json.dumps(j)} job_sha256={jsha} conds={cpath} sha256={csha} "
          f"n={len(conds)} out={out}", flush=True)
    T.CODE_TO_HASH = T.CODE_TO_HASH + OWN_CODE
    if group in ("A900", "A", "B600"):
        T.run_part6a(j, conds, cpath, csha, out, kit, jsha, smoke)
    elif group == "E":
        sys.path.insert(0, str(ROOT / "results/study5/phase2_test"))
        import eval_s5t as S5  # installs s5_guard as well (no allow list)

        S5.CODE_TO_HASH = S5.CODE_TO_HASH + OWN_CODE
        S5.run_part1(j, conds, cpath, csha, out, kit, jsha, smoke)
    else:
        T._run_stoch_models_shared_base(j["part"], j["job_id"], k, j["env_seed"], j["stage1"], j["models"], conds, cpath,
                                        csha, out, kit, jsha, smoke)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 fixed-wall stage 2: settle check or one group x seed shard.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--settle", action="store_true")
    g.add_argument("--eval", action="store_true")
    ap.add_argument("--h", required=True, help="wall height in metres (whole mm)")
    ap.add_argument("--group", choices=GROUPS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--smoke", action="store_true", help="first 16 items of the calibration file at --h (never the test file)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    mm = MC.height_mm(a.h)
    if not a.smoke:
        assert mm == MT.h_star(), f"--h {a.h} is not H* of {MT.H_STAR}"

    if a.settle:
        assert not a.smoke, "--settle has no smoke mode here"
        import urdf_s6

        urdf_s6.resolve_verified_urdf()
        sys.path.insert(0, str(ROOT / "results/study4/gate1a"))
        import settle_s4a

        s = MT.set_name(mm)
        cands = (MT.CAND_DIR / f"f5b_{s}_candidates.json").relative_to(ROOT)
        out = (MT.SETTLE_DIR / f"f5b_{s}.json").relative_to(ROOT)
        sys.argv = [settle_s4a.__file__, "--cands", str(cands), "--out", str(out), "--kit", a.kit]
        settle_s4a.main()
        return

    if a.group is None or a.seed is None:
        ap.error("--eval needs --group and --seed")
    if a.smoke:
        conds, cpath, csha = EF.load_calib(mm)
        conds, base = conds[:T.SMOKE_N], SMOKE_REL
    else:
        conds, cpath, csha = MT.load_test(mm)
        base = OUT_REL
    run(a.group, a.seed, conds, cpath, csha, ROOT / base / f"h{mm:03d}" / f"{a.group}_s{a.seed}", a.kit, a.smoke)


if __name__ == "__main__":
    main()
