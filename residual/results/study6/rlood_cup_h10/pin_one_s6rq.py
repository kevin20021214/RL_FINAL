"""Study 6 far-cup training on 10 cm walls, amendment 1 (AMENDMENT_1_order_20261218.md): pin ONE finished model into
CKPT_PINS_s6rq.json (CPU), right after its training passed check_s6rq_train.py, so it can be evaluated before the next model
is trained.
The pin is the frozen rule itself: pin_ckpts_s6rq.pins() run with its model list narrowed in memory to this one model
(pin_ckpts_s6rq.PREFIXES -> the group's prefix, pin_ckpts_s6h.SEEDS -> (k,), restored after). So the same checks (status
complete, smoke false; check_s6rq_train.json pass true, name == the run, smoke false) and the same pick (first ckpt/step_*.pt
with 1,000,000 <= step < 1,050,000, its sha256, tag p1000k).
Merge: entries of models pinned earlier are kept; an existing entry of this model must be identical (else refused, nothing
written); "what" must match. Text = pin_ckpts_s6h.write's (json indent 1, sort_keys), so after the 15th model the frozen
pin_ckpts_s6rq.py finds the file identical and reports it "unchanged".
Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup_h10/pin_one_s6rq.py --group Aq|ALq|AFq --seed 1..5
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

sys.path.insert(0, str(HERE))
import pin_ckpts_s6rq as PC  # noqa: E402

P = PC.P
PREFIX = dict(zip(("Aq", "ALq", "AFq"), PC.PREFIXES))


def pin_one(group: str, k: int, root: Path = ROOT) -> dict:
    """pin_ckpts_s6rq.pins() for the one model (group, k)."""
    assert group in PREFIX and k in P.SEEDS, (group, k)
    saved = PC.PREFIXES, P.SEEDS
    PC.PREFIXES, P.SEEDS = (PREFIX[group],), (k,)
    try:
        return PC.pins(root)
    finally:
        PC.PREFIXES, P.SEEDS = saved


def merge(old: dict | None, new: dict) -> dict:
    if old is None:
        return new
    assert set(old) == set(new) == {"what", "runs", "ckpts"} and old["what"] == new["what"], "pins file: other layout or 'what'"
    for part in ("runs", "ckpts"):
        for n, v in new[part].items():
            assert old[part].get(n, v) == v, f"{n}: the pinned {part} entry differs from the files now; refused (never changed)"
    return {"what": old["what"], "runs": {**old["runs"], **new["runs"]}, "ckpts": {**old["ckpts"], **new["ckpts"]}}


def write(d: dict, path: Path) -> str:
    txt = json.dumps(d, indent=1, sort_keys=True) + "\n"  # = pin_ckpts_s6h.write's text
    if path.exists() and path.read_text() == txt:
        return "unchanged"
    path.write_text(txt)
    return "written"


def main(argv=None, root: Path = ROOT, path: Path = PC.PINS) -> str:
    ap = argparse.ArgumentParser(description="Pin one finished s6rq model (amendment 1).")
    ap.add_argument("--group", choices=tuple(PREFIX), required=True)
    ap.add_argument("--seed", type=int, choices=P.SEEDS, required=True)
    a = ap.parse_args(argv)
    new = pin_one(a.group, a.seed, root)
    d = merge(json.loads(path.read_text()) if path.exists() else None, new)
    how = write(d, path)
    (name, (c,)), = new["ckpts"].items()
    line = (f"pin_one_s6rq: {name} pinned (step {c['env_steps']}, sha256 {c['ckpt_sha256'][:12]}); {path.name} {how}, "
            f"{len(d['ckpts'])} of 15 models pinned (file sha256 {P.sha256_file(path)}); commit it before evaluating {name}")
    print(line)
    return line


if __name__ == "__main__":
    main()
