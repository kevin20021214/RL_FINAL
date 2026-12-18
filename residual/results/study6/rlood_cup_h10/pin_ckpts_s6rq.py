"""Study 6 far-cup training on 10 cm walls: pin the checkpoints of the 15 new models (CPU, after all training;
DESIGN_rlood_cup_h10_20261218.md section 4). Writes results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json, which the reviewer commits;
run_s6rq_eval_shared.sh refuses the new groups unless it is committed and identical to HEAD.
= pin_ckpts_s6wg.pins for the runs runs/study6/rlood_cup_h10/train/{Aq,ALq,AFq}1000h_s1..5: status complete, smoke false;
check_s6rq_train.json pass true, name == the run, smoke false; the first ckpt/step_*.pt with 1,000,000 <= step < 1,050,000
(fixed step, never chosen by a result) and its sha256; tag p1000k. An existing pins file is kept if identical, else refused.
Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup_h10/pin_ckpts_s6rq.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/highwall_eval"))
import pin_ckpts_s6h as P  # noqa: E402

RUN_REL = "runs/study6/rlood_cup_h10/train"
PINS = HERE / "CKPT_PINS_s6rq.json"
PREFIXES = ("Aq1000h", "ALq1000h", "AFq1000h")
NOMINAL = 1000000


def pins(root: Path = ROOT) -> dict:
    out = {"what": "S6 far-cup training on 10 cm walls, checkpoint pins of the new models (DESIGN_rlood_cup_h10_20261218.md section 4)",
           "runs": {}, "ckpts": {}}
    for pre in PREFIXES:
        for k in P.SEEDS:
            name = f"{pre}_s{k}"
            run = root / RUN_REL / name
            st = json.loads((run / "status.json").read_text())
            ck = json.loads((run / "check_s6rq_train.json").read_text())
            assert st.get("stopped") == "complete" and st.get("smoke") is False, f"{name}: status not complete / smoke"
            assert ck.get("pass") is True and ck.get("name") == name and ck.get("smoke") is False, f"{name}: health check not passed"
            out["runs"][name] = {"check_s6rq_train_sha256": P.sha256_file(run / "check_s6rq_train.json")}
            s = next((s for s in P.steps(run) if NOMINAL <= s < NOMINAL + P.EVERY), None)
            assert s is not None, f"{name}: no checkpoint in [{NOMINAL}, {NOMINAL + P.EVERY})"
            rel = f"{RUN_REL}/{name}/ckpt/step_{s:08d}.pt"
            out["ckpts"][name] = [{"tag": "p1000k", "nominal_step": NOMINAL, "env_steps": s, "ckpt_rel": rel,
                                   "ckpt_sha256": P.sha256_file(root / rel)}]
    return out


if __name__ == "__main__":
    d = pins()
    how = P.write(d, PINS)
    print(f"pin_ckpts_s6rq: {len(d['runs'])} runs checked, {sum(map(len, d['ckpts'].values()))} checkpoints pinned; "
          f"{PINS.relative_to(ROOT)} {how} (sha256 {P.sha256_file(PINS)}); commit it before evaluating the new models")
