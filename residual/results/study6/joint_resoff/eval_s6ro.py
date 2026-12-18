"""Study 6 joint model with the residual switched off, GPU evaluation entry point (one Isaac process = one shard; run only via
run_s6ro_eval_shared.sh). DESIGN_joint_resoff_20261215.md sections 2-3.
= eval_s6j.run (deterministic actor, env seed det r1 = k, r2 = 100 + k) on A1000h_s<k> @ p1000k (the pin in
results/study6/highwall_eval/CKPT_PINS.json, put into eval_s6j's checkpoint table by eval_s6h_test.redirect_jg), with two
in-memory changes:
  - eval_s6j.gate_cls -> a subclass of the frozen JointGateM6 with one more mode "res_off": the frozen "always_on" path,
    but the actor's 5 residual outputs are replaced by 0 before they are used (ZeroRes). w is not changed, so the VLA gets
    the same noise; apply_res (dsrl_x.py) leaves a row bit-identical when its r is all zero, so the executed chunk is the
    VLA chunk, as on a decision where the lcb05 gate is closed. dec_log "on" is the apply_res flag (True; it changes
    nothing because r = 0); its "mode" is set to "res_off".
  - eval_s6j.MODES -> the modes of the part: T ("res_off",), D and S ("always_on", "res_off").
Parts: T = 18 cm test file (eval_s6j.load_conds, sha256 pinned), repeats 1 and 2; D = the 120 dev items
(eval_s6t.load_conditions("dev"), sha256 pinned), repeat 1; S = smoke, first 16 items of calib_dev_h160.json, repeat 1.
Output runs/study6/joint_resoff/eval/<T|D>/A900_s<k>_r<r>/ (smoke: runs/study6/joint_resoff/eval_smoke/S/A900_s1_r1/).
eval_s6j writes "model": "A900_s<k>"; status "checkpoint" names the A1000h file.

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- scripts/env_sim.sh python \
      results/study6/joint_resoff/eval_s6ro.py --part T --seed 1 --rep 1 --kit cache/kit_s6ro_eval_T_s1_r1
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/highwall_eval"))
import eval_s6h_test as H  # noqa: E402  (imports eval_s6j as H.SJ)

SJ = H.SJ
EF, T = SJ.EF, SJ.T
D_REL = "results/study6/joint_resoff"
OUT_REL = {False: "runs/study6/joint_resoff/eval", True: "runs/study6/joint_resoff/eval_smoke"}
SEEDS = (1, 2, 3, 4, 5)
PARTS = {"T": {"reps": (1, 2), "modes": ("res_off",)},
         "D": {"reps": (1,), "modes": ("always_on", "res_off")},
         "S": {"reps": (1,), "modes": ("always_on", "res_off")}}
OWN_CODE = (f"{D_REL}/DESIGN_joint_resoff_20261215.md", f"{D_REL}/eval_s6ro.py", H.PINS_REL,
            "results/study6/highwall_eval/eval_s6h_test.py", "results/study6/joint_gate/eval_s6j.py")
FROZEN_GATE_CLS = SJ.gate_cls


def plan() -> list:
    """The 15 real shards in driver order: T models 1..5 x r 1..2, then D models 1..5."""
    return [(p, k, r) for p in ("T", "D") for k in SEEDS for r in PARTS[p]["reps"]]


class ZeroRes:
    """The actor with its residual outputs (columns W_DIM:) set to 0; w and log pi unchanged."""

    def __init__(self, actor):
        self.actor, self.scale = actor, actor.scale

    def __call__(self, *a, **kw):
        out, logp = self.actor(*a, **kw)
        out = out.clone()
        out[:, SJ.W_DIM:] = 0.0
        return out, logp


def gate_cls(M6, C):
    """The frozen JointGateM6 plus mode "res_off" (module docstring)."""
    base = FROZEN_GATE_CLS(M6, C)

    class ResOffM6(base):
        def _act(self, img, q, low, deterministic, during=None):
            if self.mode != "res_off":
                return super()._act(img, q, low, deterministic, during)
            actor = self.sac.actor
            self.sac.actor, self.mode = ZeroRes(actor), "always_on"
            try:
                out = super()._act(img, q, low, deterministic, during)
            finally:
                self.sac.actor, self.mode = actor, "res_off"
            self.dec_log[-1]["mode"] = "res_off"
            return out

    return ResOffM6


def load_conds(part: str) -> tuple[list, str, str]:
    if part == "S":
        return SJ.load_conds(True)
    if part == "T":
        return SJ.load_conds(False)
    return T.load_conditions("dev", False)


def out_dir(part: str, k: int, rep: int) -> Path:
    return ROOT / OUT_REL[part == "S"] / part / f"A900_s{k}_r{rep}"


def run(part: str, k: int, rep: int, kit: str, pins: dict | None = None):
    assert rep in PARTS[part]["reps"] and (part != "S" or k == 1), (part, k, rep)
    pins = pins or H.load_pins()
    c = H.redirect_jg(k, pins)
    conds, cpath, csha = load_conds(part)
    out = out_dir(part, k, rep)
    SJ.MODES, SJ.gate_cls = PARTS[part]["modes"], gate_cls
    if OWN_CODE[0] not in T.CODE_TO_HASH:  # eval_s6j hashes T.CODE_TO_HASH + its OWN_CODE
        T.CODE_TO_HASH = T.CODE_TO_HASH + OWN_CODE
    print(f"[eval_s6ro] part={part} A1000h_s{k} p1000k {c['ckpt_rel']} sha256={c['ckpt_sha256']} rep={rep} "
          f"env_seed={SJ.env_seed('det', k, rep)} modes={','.join(SJ.MODES)} conds={cpath} sha256={csha} n={len(conds)} "
          f"out={out}", flush=True)
    return SJ.run(k, "det", rep, conds, cpath, csha, out, kit, part == "S")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 joint model, residual off: one evaluation shard.")
    ap.add_argument("--part", choices=tuple(PARTS), required=True, help="T test file, D dev items, S smoke")
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--rep", type=int, choices=(1, 2), required=True)
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    if a.rep not in PARTS[a.part]["reps"] or (a.part == "S" and a.seed != 1):
        ap.error(f"part {a.part}: repeats {PARTS[a.part]['reps']}" + (", seed 1 only" if a.part == "S" else ""))
    run(a.part, a.seed, a.rep, a.kit)


if __name__ == "__main__":
    main()
