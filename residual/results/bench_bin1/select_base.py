"""Pick the frozen SmolVLA by the rule fixed in the plan, from dev results only -> base.json.
  30k checkpoint 15-40 % -> it.  Above 40 % -> the earliest checkpoint inside 15-40 %.  Below 15 % -> stop: 10k more steps on bin episodes, and below 5 %
  after that -> report. usage: python select_base.py runs/bench_bin1/base/dev_005000 ... runs/bench_bin1/base/dev_030000 (one status.json each)
"""
import json
import sys
from pathlib import Path

from bin1_common import HERE

LO, HI = 0.15, 0.40


def choose(rows):
    """rows: [(step, success)] -> (step or None, reason)"""
    rows = sorted(rows)
    last, s = rows[-1]
    if LO <= s <= HI:
        return last, "final checkpoint inside 15-40 %"
    if s > HI:
        inside = [k for k, v in rows if LO <= v <= HI]
        return (inside[0], "final checkpoint above 40 %: earliest one inside 15-40 %") if inside else \
            (None, "final checkpoint above 40 % and none inside 15-40 %: save checkpoints more often")
    return None, "final checkpoint below 15 %: train 10k more steps on bin episodes" if s >= 0.05 else "final checkpoint below 5 %: report"


def main(dirs):
    rows, st = [], {}
    for d in dirs:
        if not (Path(d) / "status.json").exists():  # skipped by the queue because the 30k result already decides
            continue
        s = json.loads((Path(d) / "status.json").read_text())
        assert s["stopped"] == "complete" and s["set"] == "dev" and s["summary"]["termination_mismatch"] == 0, d
        step = int(Path(s["checkpoint"]).parent.name)
        st[step] = s
        rows.append((step, s["summary"]["success_strict"]))
        print(step, f"dev {rows[-1][1]:.3f}", [round(x, 3) for x in s["summary"]["wilson_ci"]])
    assert max(st) == 30000, "the 30k result is needed"
    step, why = choose(rows)
    print("->", step, why)
    if step is None:
        sys.exit(3)
    assert not (HERE / "base.json").exists(), "base.json exists"
    (HERE / "base.json").write_text(json.dumps({"checkpoint": st[step]["checkpoint"], "model_sha256": st[step]["model_sha256"], "step": step, "reason": why,
                                                "dev": sorted(rows)}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
