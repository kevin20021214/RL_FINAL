"""Study 6 fixed-wall add-on, calibration GPU entry point (one Isaac process per call; run via run_s6f_calib.sh).

Two modes, both on one calibration file results/study6/fixed_wall/conds/calib_dev_h{mm}.json (rebuilt from the pinned dev
set by make_calib_s6f.build and byte-compared, sha256 = calib_sha256.json index, mode 0o444):
  --settle : the existing settle check (cup rests: <= 5 mm in 30 steps, no termination), i.e. what
             results/study6/conds/settle_s6.py does (s6_guard + verified URDF, then the frozen
             results/study4/gate1a/settle_s4a.py main() unchanged). settle_s6.py itself is hard-wired to the blind-set candidates, so it is
             not called; its 5 working lines are repeated here.
             Output runs/study6/fixed_wall/calib/h{mm}/settle/settle.json.
  --eval   : one model x one seed through the frozen blind-test Part 6A path, eval_s6t.run_part6a (deterministic actor
             via runner.evaluate, EvalRngGuard + twin-load check, make_env_f5b(16, env_seed) with
             enable_enhanced_determinism asserted False, env_seed = seed as in the blind-test inventory), with a
             one-checkpoint job instead of the inventory's multi-checkpoint job:
               A900_s<k> @ step_00900096 (900k, calibration target), A_s<k> @ step_00600064 (600k, side column).
             Output runs/study6/fixed_wall/calib/h{mm}/<model>_s<k>/ (status.json, <tag>/eval/eval_<step>.json).
Checkpoint sha256 values are pinned below (A_s<k> = results/study5/phase2_test/ckpt_inventory_s5t.json, A900 = measured
2026-12-10 and written into DESIGN_fixed_wall_20261210.md). s6_guard is installed with an empty allow list.

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py <name> -- scripts/env_sim.sh python \
      results/study6/fixed_wall/eval_s6f.py --settle --h 0.16 --kit cache/kit_s6f_settle_h160
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py <name> -- scripts/env_sim.sh python \
      results/study6/fixed_wall/eval_s6f.py --eval --h 0.16 --model A900 --seed 1 --kit cache/kit_s6f_h160_A900_s1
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

sys.path.insert(0, str(HERE))
import make_calib_s6f as MC  # noqa: E402

OUT_ROOT_REL = "runs/study6/fixed_wall/calib"
CKPT = {  # (model, seed) -> (tag, nominal_step, env_steps, ckpt_rel, sha256)
    **{("A900", s): ("p900k", 900000, 900096, f"runs/study6/train_a900/A900_s{s}/ckpt/step_00900096.pt", h) for s, h in (
        (1, "215c0a8848a19c0feb51e489956e91be7393dbec51eef3e02d437e8e61e4296a"),
        (2, "0808376133d84b0e14fbc0fc85b36df48e633c2474f04c80b8ad1ce105862bce"),
        (3, "442d84758131edf1c4899e5f90a72b495fd89ec2008d7d575e13219e4ca9ef5f"),
        (4, "6ee2e152a08e68df30931f63b8dc0e25de63d1b368567cf90c23d700be29a82c"),
        (5, "bbd4a3d238793dc715d09f372ebd418e2c5647a6052910e51968d4eb357d3b61"))},
    **{("A", s): ("p600k", 600000, 600064, f"{d}/A_s{s}/ckpt/step_00600064.pt", h) for s, d, h in (
        (1, "runs/study4/gate2", "2d6f4dddb84a38e2491f281ab245c1fcedcf5960f761fe2484cf156b63ca850f"),
        (2, "runs/study4/gate2", "7653691904a30b2cfb83a59637c0eb6bf5ad2395adc3fb00ea890f0d32bffbdb"),
        (3, "runs/study4/gate2", "460fbafb9899764dd655410302447b2d9774870c020fd1c83d7e8ea296f7a230"),
        (4, "runs/study5/phase2_train", "ada29149e95181cde787292fd078339f0b44d00c357e1ca83ef4c78b8a101de1"),
        (5, "runs/study5/phase2_train", "e4146d7b1ad636df00f88e1dbeea9caf2cfa17b39cfb164088fc0b42f207eb83"))},
}


def height_dir(mm: int) -> str:
    return f"{OUT_ROOT_REL}/h{mm:03d}"


def job(model: str, seed: int) -> dict:
    """A one-checkpoint Part 6A job in the blind-test inventory format (env_seed = seed, no stage 1)."""
    tag, nom, steps, rel, sha = CKPT[(model, seed)]
    ck = {"tag": tag, "window": "calib", "nominal_step": nom, "env_steps": steps, "ckpt_rel": rel, "ckpt_sha256": sha}
    return {"job_id": f"{model}_s{seed}", "arm": model, "seed": seed, "env_seed": seed, "stage1": None, "checkpoints": [ck]}


def load_calib(mm: int, root: Path = ROOT, out_dir: Path = MC.OUT_DIR) -> tuple[list, str, str]:
    """The calibration conditions for mm, verified: index sha, 0o444, not a symlink, bytes == rebuild from the dev set."""
    p = out_dir / MC.calib_name(mm)
    assert p.is_file() and not p.is_symlink(), f"missing or symlinked {p}"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o444, f"{p} is not 0o444"
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert json.loads((out_dir / MC.INDEX).read_text())[p.name] == sha, f"{p}: sha256 differs from {MC.INDEX}"
    dev, _ = MC.load_dev(root)
    assert raw == MC.build(dev, mm), f"{p}: bytes differ from a rebuild of {MC.DEV_REL}"
    conds = json.loads(raw)["conditions"]
    assert len(conds) == 120 and all(c["wall_height"] == mm / 1000 for c in conds)
    return conds, str(p.relative_to(root)), sha


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 fixed-wall calibration: settle check or one model x seed eval.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--settle", action="store_true")
    g.add_argument("--eval", action="store_true")
    ap.add_argument("--h", required=True, help="wall height in metres (whole mm, <= 0.20)")
    ap.add_argument("--model", choices=("A900", "A"))
    ap.add_argument("--seed", type=int, choices=(1, 2, 3, 4, 5))
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    mm = MC.height_mm(a.h)
    conds, cpath, csha = load_calib(mm)

    if a.settle:
        import urdf_s6

        urdf_s6.resolve_verified_urdf()
        sys.path.insert(0, str(ROOT / "results/study4/gate1a"))
        import settle_s4a

        sys.argv = [settle_s4a.__file__, "--cands", cpath, "--out", f"{height_dir(mm)}/settle/settle.json", "--kit", a.kit]
        settle_s4a.main()
        return

    if a.model is None or a.seed is None:
        ap.error("--eval needs --model and --seed")
    sys.path.insert(0, str(ROOT / "results/study6/blind_test"))
    import eval_s6t as T

    # in-memory only: also hash this add-on's code into status.json (eval_s6t.py on disk is untouched)
    T.CODE_TO_HASH = T.CODE_TO_HASH + ("results/study6/fixed_wall/eval_s6f.py", "results/study6/fixed_wall/make_calib_s6f.py",
                                       "results/study6/fixed_wall/DESIGN_fixed_wall_20261210.md")
    j = job(a.model, a.seed)
    job_sha = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()
    print(f"[eval_s6f] h={mm}mm job={json.dumps(j)} job_sha256={job_sha} conds={cpath} sha256={csha}", flush=True)
    # status.json field "inventory_sha256" holds job_sha256 (there is no inventory file for the calibration)
    T.run_part6a(j, conds, cpath, csha, ROOT / height_dir(mm) / j["job_id"], a.kit, job_sha, False)


if __name__ == "__main__":
    main()
