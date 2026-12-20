"""Check after seed 1 (rules fixed in the plan before any run). Writes go.json only if every rule holds; otherwise exit code 3: stop and report.
  1 progressive at 1M: test success >= base + 10 percentage points
  2 each critic gate: training on-rate after 100k >= 40 % (When-gate RESULTS.md, failure criteria), and its own decisions neither all-on nor all-off
    (2 % < share of confident-on decisions < 98 %)
  3 non-finite numbers = 0 and termination mismatch = 0 in all runs
"""
import json
import sys

import summary as S
from bin1_common import HERE


def verdict(base, prog, gates, health):
    """gates: {arm: {"on", "confident"}}; health: {arm: (nonfinite, mismatch)} -> [(rule, ok, numbers)]"""
    r = [("progressive >= base + 10 pp", prog - base >= 0.10 - 1e-9, f"{prog:.3f} vs {base:.3f}")]
    for a, g in gates.items():
        r.append((f"{a}: on-rate after 100k >= 40 %", g["on"] >= 0.40, f"{g['on']:.3f}"))
        r.append((f"{a}: gate neither all-on nor all-off", 0.02 < g["confident"] < 0.98, f"{g['confident']:.3f}"))
    r += [(f"{a}: non-finite 0, termination mismatch 0", h == (0, 0), str(h)) for a, h in health.items()]
    return r


def main():
    fin, health = {a: S.final(a, 1) for a in S.ARMS}, {}
    for a in S.ARMS:
        st = S.run_status(a, 1)
        health[a] = (st["nonfinite"], st["termination_mismatch"] + sum(g["mismatch"] for g in fin[a].values()))
    r = verdict(S.base()["success"], fin["progressive"]["always"]["success"], {a: S.train_gate(S.R / f"{S.TRAIN}/{a}_s1") for a in S.ARMS[1:]}, health)
    for rule, ok, num in r:
        print("PASS" if ok else "FAIL", rule, num)
    if not all(ok for _, ok, _ in r):
        sys.exit(3)
    (HERE / S.GO).write_text(json.dumps([{"rule": a, "value": c} for a, _, c in r], indent=1) + "\n")


if __name__ == "__main__":
    main()
