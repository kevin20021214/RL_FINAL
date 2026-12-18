"""Study 6 joint training with a training-time gate, GPU evaluation entry point (one Isaac process = one shard; run only via
run_s6tg_eval_shared.sh). DESIGN_joint_traingate_20261212.md section 3.
= the JG path of results/study6/highwall_eval/eval_s6h_test.py for --block det: eval_s6j.run (modes always_on, then lcb05;
deterministic actor; env_seed det r1 = k, r2 = 100 + k), with eval_s6j's checkpoint table entry ("A900", k) replaced in memory
by the AG1000h_s<k> p1000k pin of CKPT_PINS_s6tg.json (re-hashed by eval_s6j.run before loading actor and critic). The
folder and status "model" stay "A900_s<k>" (eval_s6j writes them, analyze_s6j.read_mode expects them); status "checkpoint"
names the AG1000h file and analyze_s6tg asserts it equals the pin. eval_s6t.CODE_TO_HASH gets this folder's files appended
in memory (status.json code_sha256). Conditions: the 18 cm fixed-wall test file (eval_s6j.load_conds, sha256 pinned), or with
--smoke the first 16 items of calib_dev_h160.json. Output runs/study6/joint_traingate/eval/det/A900_s<k>_r<r>/ (smoke:
runs/study6/joint_traingate/eval_smoke/det/A900_s<k>_r<r>/).

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- scripts/env_sim.sh python \
      results/study6/joint_traingate/eval_s6tg.py --seed 1 --block det --rep 1 --kit cache/kit_s6tg_eval_s1_r1
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
import eval_s6j as SJ  # noqa: E402  (imports eval_s6f as SJ.EF and eval_s6t as SJ.T)

EF, T = SJ.EF, SJ.T
D_REL = "results/study6/joint_traingate"
PINS_REL = f"{D_REL}/CKPT_PINS_s6tg.json"
OUT_REL = {False: "runs/study6/joint_traingate/eval", True: "runs/study6/joint_traingate/eval_smoke"}
SEEDS = (1, 2, 3, 4, 5)
REPS = (1, 2)
OWN_CODE = (f"{D_REL}/DESIGN_joint_traingate_20261212.md", f"{D_REL}/eval_s6tg.py", PINS_REL,
            "results/study6/joint_gate/eval_s6j.py")
CK_KEYS = ("tag", "nominal_step", "env_steps", "ckpt_rel", "ckpt_sha256")


def load_pins(path: Path = ROOT / PINS_REL) -> dict:
    """CKPT_PINS_s6tg.json "ckpts", shape-checked: one p1000k pin per AG1000h_s1..5."""
    ck = json.loads(Path(path).read_text())["ckpts"]
    for k in SEEDS:
        (c,) = ck[f"AG1000h_s{k}"]
        assert set(c) == set(CK_KEYS) and c["tag"] == "p1000k" and len(c["ckpt_sha256"]) == 64, f"AG1000h_s{k} pin"
        assert c["ckpt_rel"].startswith(f"runs/study6/joint_traingate/train/AG1000h_s{k}/ckpt/"), c["ckpt_rel"]
    return ck


def redirect(k: int, pins: dict) -> dict:
    """In memory: eval_s6j's checkpoint table entry ("A900", k) -> the AG1000h_s<k> p1000k pin."""
    (c,) = pins[f"AG1000h_s{k}"]
    EF.CKPT[("A900", k)] = tuple(c[x] for x in CK_KEYS)
    assert SJ.ckpt(k) == {x: c[x] for x in CK_KEYS}
    return c


def out_dir(k: int, rep: int, smoke: bool) -> Path:
    return ROOT / OUT_REL[smoke] / "det" / f"A900_s{k}_r{rep}"


def run(k: int, rep: int, smoke: bool, kit: str, pins: dict | None = None):
    pins = pins or load_pins()
    conds, cpath, csha = SJ.load_conds(smoke)
    out = out_dir(k, rep, smoke)
    if OWN_CODE[0] not in T.CODE_TO_HASH:  # eval_s6j hashes T.CODE_TO_HASH + its OWN_CODE
        T.CODE_TO_HASH = T.CODE_TO_HASH + OWN_CODE
    c = redirect(k, pins)
    print(f"[eval_s6tg] AG1000h_s{k} p1000k {c['ckpt_rel']} sha256={c['ckpt_sha256']} block=det rep={rep} "
          f"env_seed={SJ.env_seed('det', k, rep)} conds={cpath} sha256={csha} n={len(conds)} out={out}", flush=True)
    return SJ.run(k, "det", rep, conds, cpath, csha, out, kit, smoke)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 training-gate joint models: one evaluation shard.")
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--block", choices=("det",), required=True)
    ap.add_argument("--rep", type=int, choices=REPS, required=True)
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the test file)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    run(a.seed, a.rep, a.smoke, a.kit)


if __name__ == "__main__":
    main()
