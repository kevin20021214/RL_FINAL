"""Study 6 far-cup training on 10 cm walls: GPU evaluation entry point (one Isaac process = one shard; run only via
run_s6rq_eval_shared.sh). DESIGN_rlood_cup_h10_20261218.md section 4.
Groups (checkpoint p1000k of CKPT_PINS_s6rq.json, deterministic actor, env seed det r1 = k, r2 = 100 + k by eval_s6j.env_seed):
  Aq   Aq1000h_s1..5    modes always_on, res_off, lcb05
  ALq  ALq1000h_s1..5   modes always_on, res_off, lcb05, native (arm L: mu - 0.5 sigma > 0, SAC target critic, ddof 0, no coverage)
  AFq  AFq1000h_s1..5   modes always_on, res_off, lcb05, native (arm F: mu > 0, SAC target critic, ddof 0, no coverage)
  base the frozen VLA, zero noise, zero residual: eval_s6t.run_part6a with the "sft0" tag only (eval_s6rc.base_job), env seed
       r1 = 1, r2 = 101.
= the shard body of results/study6/rlood_cup/eval_s6rc.run, repeated here (its groups, items and arm-L class are fixed), with in
memory only (install()):
  - eval_s6rc.GROUPS gets Aq / ALq / AFq (prefix, gated, modes, control false), eval_s6rc.pin -> pin() below for them (the
    frozen pin for every other group), so analyze_s6rc.check_model_shard can read our shards;
  - eval_s6j's checkpoint table entry ("A900", k) -> the pin (re-hashed by eval_s6j.run before loading);
  - the class: eval_s6ro.gate_cls (res_off) over eval_s6wg.gate_cls_for(arm) (native, arm L or F) or over the frozen
    JointGateM6 (Aq); always_on and lcb05 are the frozen paths; eval_s6j.run compiled by eval_s6wg.sj_run.
eval_s6t.CODE_TO_HASH gets this folder's design, this file and make_items_s6rq.py, then eval_s6rc.OWN_CODE, appended once.
Conditions: the 240 items of conds/rlood_h10_n240.json (make_items_s6rq.load_items: 0o444, sha256 == index, counts, wall 0.10 m),
or with --smoke the first 16 items of calib_dev_h160.json. Output runs/study6/rlood_cup_h10/eval/<model>_r<r>/ or base_r<r>/
(smoke: runs/study6/rlood_cup_h10/eval_smoke/...).
Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- scripts/env_sim.sh python \
      results/study6/rlood_cup_h10/eval_s6rq.py --group AFq --seed 1 --rep 1 --kit cache/kit_s6rq_eval_AFq_s1_r1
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

sys.path.insert(0, str(ROOT / "results/study6/rlood_cup"))
sys.path.insert(0, str(HERE))
import eval_s6rc as E  # noqa: E402
import make_items_s6rq as MQ  # noqa: E402

SJ, EF, T, WG, RO = E.SJ, E.EF, E.T, E.WG, E.RO
D_REL = "results/study6/rlood_cup_h10"
PINS_REL = f"{D_REL}/CKPT_PINS_s6rq.json"
OUT_REL = {False: "runs/study6/rlood_cup_h10/eval", True: "runs/study6/rlood_cup_h10/eval_smoke"}
SEEDS, REPS, BASE_K = E.SEEDS, E.REPS, E.BASE_K
MODES4 = (*E.MODES3, "native")
NEW_GROUPS = {"Aq": {"prefix": "Aq1000h", "gated": False, "modes": E.MODES3, "control": False},
              "ALq": {"prefix": "ALq1000h", "gated": True, "modes": MODES4, "control": False},
              "AFq": {"prefix": "AFq1000h", "gated": True, "modes": MODES4, "control": False}}
NATIVE_ARM = {"Aq": None, "ALq": "L", "AFq": "F"}
OWN_CODE = (f"{D_REL}/DESIGN_rlood_cup_h10_20261218.md", f"{D_REL}/eval_s6rq.py", f"{D_REL}/make_items_s6rq.py") + E.OWN_CODE
FROZEN_PIN = E.pin
_Q = {"pins": None}  # CKPT_PINS_s6rq.json path; None = the committed file


def load_pins(path: Path | None = None) -> dict:
    """CKPT_PINS_s6rq.json "ckpts", shape-checked: one p1000k pin per Aq / ALq / AFq model 1..5."""
    ck = json.loads(Path(path or ROOT / PINS_REL).read_text())["ckpts"]
    want = {E.name(g, k) for g in NEW_GROUPS for k in SEEDS}
    assert set(ck) == want, sorted(ck)
    for n in want:
        (c,) = ck[n]
        assert set(c) == set(E.CK_KEYS) and c["tag"] == "p1000k" and len(c["ckpt_sha256"]) == 64, f"{n} pin"
        assert c["ckpt_rel"].startswith(f"runs/study6/rlood_cup_h10/train/{n}/ckpt/"), c["ckpt_rel"]
    return ck


def pin(group: str, k: int, new_pins: Path | None = None) -> dict:
    if group not in NEW_GROUPS:
        return FROZEN_PIN(group, k, new_pins)
    (c,) = load_pins(_Q["pins"])[E.name(group, k)]
    return {x: c[x] for x in E.CK_KEYS}


def install(pins: Path | None = None) -> None:
    """In memory (module docstring); idempotent."""
    for g, v in NEW_GROUPS.items():
        assert E.GROUPS.setdefault(g, v) == v, g
    E.pin = pin
    _Q["pins"] = pins


def gate_cls_for(arm: str | None):
    """eval_s6ro.gate_cls (res_off) over eval_s6wg's native class of the arm, or over the frozen JointGateM6 (arm None)."""
    def gate_cls(M6, C):
        RO.FROZEN_GATE_CLS = WG.gate_cls_for(arm) if arm else E.FROZEN_GATE_CLS
        try:
            return RO.gate_cls(M6, C)
        finally:
            RO.FROZEN_GATE_CLS = E.FROZEN_GATE_CLS
    return gate_cls


def plan(groups=("base", "Aq", "ALq", "AFq")) -> list:
    """(group, k, rep) in driver order: base r1, r2; then per group models 1..5 x repeats 1..2."""
    return [(g, BASE_K if g == "base" else k, r) for g in groups for k in ((BASE_K,) if g == "base" else SEEDS) for r in REPS]


def out_dir(group: str, k: int, rep: int, smoke: bool) -> Path:
    return ROOT / OUT_REL[smoke] / f"{E.name(group, k)}_r{rep}"


def load_conds(smoke: bool) -> tuple[list, str, str]:
    return SJ.load_conds(True) if smoke else MQ.load_items()


def run(group: str, k: int, rep: int, smoke: bool, kit: str, pins: Path | None = None):
    install(pins)
    assert group in ("base", *NEW_GROUPS) and rep in REPS and (k == BASE_K if group == "base" else k in SEEDS), (group, k, rep)
    assert not smoke or (k, rep) == (1, 1), "smoke: seed 1, repeat 1"
    conds, cpath, csha = load_conds(smoke)
    out = out_dir(group, k, rep, smoke)
    if OWN_CODE[0] not in T.CODE_TO_HASH:  # eval_s6j / run_part6a hash T.CODE_TO_HASH
        T.CODE_TO_HASH = T.CODE_TO_HASH + OWN_CODE
    if group == "base":
        j = E.base_job(rep)
        jsha = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()
        print(f"[eval_s6rq] base job={json.dumps(j)} job_sha256={jsha} conds={cpath} sha256={csha} n={len(conds)} out={out}",
              flush=True)
        return T.run_part6a(j, conds, cpath, csha, out, kit, jsha, smoke)
    c = pin(group, k)
    EF.CKPT[("A900", k)] = tuple(c[x] for x in E.CK_KEYS)
    assert SJ.ckpt(k) == c
    SJ.MODES, SJ.gate_cls = E.GROUPS[group]["modes"], gate_cls_for(NATIVE_ARM[group])
    print(f"[eval_s6rq] {E.name(group, k)} {c['tag']} {c['ckpt_rel']} sha256={c['ckpt_sha256']} rep={rep} "
          f"env_seed={E.env_seed(group, k, rep)} modes={','.join(SJ.MODES)} native_arm={NATIVE_ARM[group]} conds={cpath} "
          f"sha256={csha} n={len(conds)} out={out}", flush=True)
    return WG.sj_run()(k, "det", rep, conds, cpath, csha, out, kit, smoke)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 far-cup training on 10 cm walls: one evaluation shard.")
    ap.add_argument("--group", choices=("base", *NEW_GROUPS), required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True, help="model seed (base: 1)")
    ap.add_argument("--rep", type=int, choices=REPS, required=True)
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the new items)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    if a.group == "base" and a.seed != BASE_K:
        ap.error("--group base: --seed 1")
    if a.smoke and (a.seed, a.rep) != (1, 1):
        ap.error("--smoke: seed 1, repeat 1 only")
    run(a.group, a.seed, a.rep, a.smoke, a.kit)


if __name__ == "__main__":
    main()
