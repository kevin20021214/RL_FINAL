"""Study 6 RL-unseen cup positions, GPU evaluation entry point (one Isaac process = one shard; run only via
run_s6rc_eval_shared.sh). DESIGN_rlood_cup_20261217.md section 4.
Groups (checkpoint p1000k of each model, deterministic actor, env seed det r1 = k, r2 = 100 + k as eval_s6j.env_seed):
  Ao   Ao1000h_s<k>  (new, pins CKPT_PINS_s6rc.json)                    modes always_on, res_off, lcb05
  ALo  ALo1000h_s<k> (new, pins CKPT_PINS_s6rc.json)                    modes always_on, res_off, lcb05, native
  A    A1000h_s<k>   (control, pin p1000k of highwall_eval/CKPT_PINS.json) modes as Ao  (--on-only: always_on)
  AL   AL1000h_s<k>  (control, joint_whengate/CKPT_PINS_s6wg_L.json)       modes as ALo (--on-only: always_on)
  base the frozen VLA, zero noise, zero residual: eval_s6t.run_part6a with the "sft0" tag only (exact zero actor head,
       checked by run_part6a on actions_00000000.npz), job arm "A", seed 1, env seed det r1 = 1, r2 = 101.
Model shards = eval_s6j.run, compiled by eval_s6wg.sj_run (its per-mode check lets native close the residual), with in memory:
  - eval_s6j's checkpoint table entry ("A900", k) -> the model's pin (re-hashed by eval_s6j.run before loading);
  - eval_s6j.MODES -> the group's modes; eval_s6j.gate_cls -> eval_s6ro.gate_cls (mode res_off: residual outputs zeroed, w
    and noise kept) on top of eval_s6wg.gate_cls_for("L") (mode native: mu - 0.5 sigma > 0 on the SAC target critic loaded
    from the pinned checkpoint, ddof 0, no coverage) for ALo / AL, or on top of the frozen JointGateM6 for Ao / A;
    always_on and lcb05 are the frozen JointGateM6 paths. dec_log as these evaluators write it (lcb05 / native rows: a_mean,
    a_std, on; res_off rows: mode res_off, on = the apply_res flag).
Conditions: the 240 new items (make_items_s6rc.load_items, sha256 == its index), or with --smoke the first 16 items of
calib_dev_h160.json (eval_s6j.load_conds(True)). Output runs/study6/rlood_cup/eval/<model>_r<r>/ or base_r<r>/ (smoke:
runs/study6/rlood_cup/eval_smoke/...). eval_s6j writes status "model": "A900_s<k>"; status "checkpoint" names the pin.
Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- scripts/env_sim.sh python \
      results/study6/rlood_cup/eval_s6rc.py --group ALo --seed 1 --rep 1 --kit cache/kit_s6rc_eval_ALo_s1_r1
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

sys.path.insert(0, str(ROOT / "results/study6/joint_resoff"))
sys.path.insert(0, str(ROOT / "results/study6/joint_whengate"))
sys.path.insert(0, str(HERE))
import eval_s6ro as RO  # noqa: E402  (imports eval_s6h_test as RO.H, eval_s6j as RO.SJ)
import eval_s6wg as WG  # noqa: E402
import make_items_s6rc as MI  # noqa: E402

SJ, HT = RO.SJ, RO.H
EF, T = SJ.EF, SJ.T
FROZEN_GATE_CLS = SJ.gate_cls
assert RO.FROZEN_GATE_CLS is WG.FROZEN_GATE_CLS is FROZEN_GATE_CLS
D_REL = "results/study6/rlood_cup"
PINS_REL = f"{D_REL}/CKPT_PINS_s6rc.json"
OUT_REL = {False: "runs/study6/rlood_cup/eval", True: "runs/study6/rlood_cup/eval_smoke"}
SEEDS, REPS = (1, 2, 3, 4, 5), (1, 2)
MODES3 = ("always_on", "res_off", "lcb05")
GROUPS = {"Ao": {"prefix": "Ao1000h", "gated": False, "modes": MODES3, "control": False},
          "ALo": {"prefix": "ALo1000h", "gated": True, "modes": (*MODES3, "native"), "control": False},
          "A": {"prefix": "A1000h", "gated": False, "modes": MODES3, "control": True},
          "AL": {"prefix": "AL1000h", "gated": True, "modes": (*MODES3, "native"), "control": True},
          "base": {"prefix": "base", "gated": False, "modes": ("sft0",), "control": False}}
ON_ONLY = ("always_on",)
CK_KEYS = WG.CK_KEYS
SFT0 = {"tag": "sft0", "window": "rlood_base", "nominal_step": 0, "env_steps": 0, "ckpt_rel": None, "ckpt_sha256": None}
BASE_K = 1
OWN_CODE = (f"{D_REL}/DESIGN_rlood_cup_20261217.md", f"{D_REL}/eval_s6rc.py", f"{D_REL}/make_items_s6rc.py",
            "results/study6/joint_resoff/eval_s6ro.py", "results/study6/joint_whengate/eval_s6wg.py",
            "results/study6/joint_whengate/run_s6wg_train.py", WG.pins_rel("L"), HT.PINS_REL,
            "results/study6/highwall_eval/eval_s6h_test.py", "results/study6/joint_gate/eval_s6j.py")


def modes(group: str, on_only: bool = False) -> tuple:
    assert not on_only or GROUPS[group]["control"], "--on-only is for the control groups A and AL only"
    return ON_ONLY if on_only else GROUPS[group]["modes"]


def name(group: str, k: int) -> str:
    return "base" if group == "base" else f"{GROUPS[group]['prefix']}_s{k}"


def load_new_pins(path: Path | None = None) -> dict:
    """CKPT_PINS_s6rc.json "ckpts", shape-checked: one p1000k pin per Ao1000h / ALo1000h_s1..5."""
    ck = json.loads(Path(path or ROOT / PINS_REL).read_text())["ckpts"]
    want = {name(g, k) for g in ("Ao", "ALo") for k in SEEDS}
    assert set(ck) == want, sorted(ck)
    for n in want:
        (c,) = ck[n]
        assert set(c) == set(CK_KEYS) and c["tag"] == "p1000k" and len(c["ckpt_sha256"]) == 64, f"{n} pin"
        assert c["ckpt_rel"].startswith(f"runs/study6/rlood_cup/train/{n}/ckpt/"), c["ckpt_rel"]
    return ck


def pin(group: str, k: int, new_pins: Path | None = None) -> dict:
    if group == "A":
        (c,) = [c for c in HT.load_pins()[name(group, k)] if c["tag"] == "p1000k"]
    elif group == "AL":
        (c,) = WG.load_pins("L")[name(group, k)]
    else:
        (c,) = load_new_pins(new_pins)[name(group, k)]
    return {x: c[x] for x in CK_KEYS}


def env_seed(group: str, k: int, rep: int) -> int:
    return SJ.env_seed("det", BASE_K if group == "base" else k, rep)


def out_dir(group: str, k: int, rep: int, smoke: bool) -> Path:
    return ROOT / OUT_REL[smoke] / f"{name(group, k)}_r{rep}"


def plan(groups=("base", "Ao", "ALo", "A", "AL")) -> list:
    """(group, k, rep) in driver order: base r1, r2; then per group models 1..5 x repeats 1..2."""
    return [(g, BASE_K if g == "base" else k, r) for g in groups for k in ((BASE_K,) if g == "base" else SEEDS) for r in REPS]


def base_job(rep: int) -> dict:
    return {"job_id": f"base_r{rep}", "arm": "A", "seed": BASE_K, "env_seed": env_seed("base", BASE_K, rep), "stage1": None,
            "checkpoints": [dict(SFT0)]}


def load_conds(smoke: bool) -> tuple[list, str, str]:
    return SJ.load_conds(True) if smoke else MI.load_items()


def gate_cls_for(gated: bool):
    """eval_s6ro.gate_cls (res_off) over the native class of arm L (gated) or over the frozen JointGateM6."""
    def gate_cls(M6, C):
        RO.FROZEN_GATE_CLS = WG.gate_cls_for("L") if gated else FROZEN_GATE_CLS
        try:
            return RO.gate_cls(M6, C)
        finally:
            RO.FROZEN_GATE_CLS = FROZEN_GATE_CLS
    return gate_cls


def run(group: str, k: int, rep: int, smoke: bool, kit: str, on_only: bool = False, new_pins: Path | None = None):
    assert group in GROUPS and rep in REPS and (k == BASE_K if group == "base" else k in SEEDS), (group, k, rep)
    assert not smoke or (k, rep) == (1, 1), "smoke: seed 1, repeat 1"
    conds, cpath, csha = load_conds(smoke)
    out = out_dir(group, k, rep, smoke)
    if OWN_CODE[0] not in T.CODE_TO_HASH:  # eval_s6j / run_part6a hash T.CODE_TO_HASH
        T.CODE_TO_HASH = T.CODE_TO_HASH + OWN_CODE
    if group == "base":
        j = base_job(rep)
        jsha = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()
        print(f"[eval_s6rc] base job={json.dumps(j)} job_sha256={jsha} conds={cpath} sha256={csha} n={len(conds)} out={out}",
              flush=True)
        return T.run_part6a(j, conds, cpath, csha, out, kit, jsha, smoke)
    c = pin(group, k, new_pins)
    EF.CKPT[("A900", k)] = tuple(c[x] for x in CK_KEYS)
    assert SJ.ckpt(k) == c
    SJ.MODES, SJ.gate_cls = modes(group, on_only), gate_cls_for(GROUPS[group]["gated"])
    print(f"[eval_s6rc] {name(group, k)} {c['tag']} {c['ckpt_rel']} sha256={c['ckpt_sha256']} rep={rep} "
          f"env_seed={env_seed(group, k, rep)} modes={','.join(SJ.MODES)} conds={cpath} sha256={csha} n={len(conds)} "
          f"out={out}", flush=True)
    return WG.sj_run()(k, "det", rep, conds, cpath, csha, out, kit, smoke)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 RL-unseen cup positions: one evaluation shard.")
    ap.add_argument("--group", choices=tuple(GROUPS), required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True, help="model seed (base: 1)")
    ap.add_argument("--rep", type=int, choices=REPS, required=True)
    ap.add_argument("--on-only", action="store_true", help="control groups A / AL: mode always_on only")
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the new items)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    if a.group == "base" and a.seed != BASE_K:
        ap.error("--group base: --seed 1")
    if a.smoke and (a.seed, a.rep) != (1, 1):
        ap.error("--smoke: seed 1, repeat 1 only")
    if a.on_only and not GROUPS[a.group]["control"]:
        ap.error("--on-only: groups A and AL only")
    run(a.group, a.seed, a.rep, a.smoke, a.kit, a.on_only)


if __name__ == "__main__":
    main()
