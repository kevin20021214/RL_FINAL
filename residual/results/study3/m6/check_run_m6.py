"""Study 3 M6: the health check after each training run (reviews/S3_M6_request_20261123.md section 3). CPU; reads
the run folder only. Items:
  complete             status.json stopped == "complete"
  logs_readable        every line of the logs below parses (a crash can cut a last line short)
  nonfinite_0          no NaN / Inf among the top-level numbers of logs/train, stability, m5_train, eval .jsonl
                       (run_m5.nonfinite's files) and status.json's own count is 0 or absent
  mismatch_0           no termination mismatch in logs/eval.jsonl (and status.json's own count 0 or absent)
  evaluations          logs/eval.jsonl eval points = 0, 50k, ..., 600k (13; WIDE2: to 300k, 7)
  eval_files           each of those has eval/eval_<steps>.json and eval/actions_<steps>.npz, and there are no others
  final_checkpoints    for nominal 500k, 550k, 600k (WIDE2: 300k) the checkpoint the final evaluation reads = the
                       ckpt/step_*.pt with the smallest step >= nominal (pick()); it must exist and lie below
                       nominal + 50k (else it is the next nominal point's and the one asked for is missing)
kind: "nonfinite_or_mismatch" if any non-finite number or mismatch is found (whatever else); else "pass" if every
item holds; else "crashed_or_interrupted". Prints the JSON; exit code 0 pass, 3 crashed_or_interrupted,
4 nonfinite_or_mismatch (any other code: the check itself failed).
usage (repo root): PYTHONDONTWRITEBYTECODE=1 scripts/env_sim.sh python results/study3/m6/check_run_m6.py <run dir>
"""
import json
import math
import sys
from pathlib import Path

EVERY = 50000
EXIT = {"pass": 0, "crashed_or_interrupted": 3, "nonfinite_or_mismatch": 4}


def ckpts(run):
    return sorted(int(p.stem[5:]) for p in (Path(run) / "ckpt").glob("step_*.pt"))


def pick(steps, nominal):
    """The checkpoint step the final evaluation reads for a nominal step: the smallest >= nominal (None if none)."""
    return min((s for s in steps if s >= nominal), default=None)


def jsonl(p):
    rows, bad = [], 0
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            bad += 1
    return rows, bad


def check(run):
    run = Path(run)
    st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
    last = 300000 if st.get("variant") == "WIDE" else 600000
    logs = {n: jsonl(run / "logs" / f"{n}.jsonl") for n in ("train", "stability", "m5_train", "eval")}
    ev = logs["eval"][0]
    nf = (st.get("nonfinite") or 0) + sum(isinstance(v, float) and not math.isfinite(v)
                                          for rows, _ in logs.values() for r in rows for v in r.values())
    mm = (st.get("termination_mismatch") or 0) + sum(e.get("termination_mismatch", 0) for e in ev)
    points = list(range(0, last + 1, EVERY))
    steps = ckpts(run)
    picks = {n: pick(steps, n) for n in ((last,) if last == 300000 else (500000, 550000, 600000))}
    files = {f"{k}_{e['env_steps']:08d}.{x}" for e in ev for k, x in (("eval", "json"), ("actions", "npz"))}
    have = {p.name for p in (run / "eval").glob("*_*.*")} if (run / "eval").exists() else set()
    items = {"complete": st.get("stopped") == "complete", "logs_readable": not any(b for _, b in logs.values()),
             "nonfinite_0": nf == 0, "mismatch_0": mm == 0, "evaluations": [e.get("eval_point") for e in ev] == points,
             "eval_files": len(files) == 2 * len(points) and files == have,
             "final_checkpoints": all(s is not None and s < n + EVERY for n, s in picks.items())}
    kind = "nonfinite_or_mismatch" if nf or mm else "pass" if all(items.values()) else "crashed_or_interrupted"
    return {"run": str(run), "kind": kind, "items": items, "nonfinite": nf, "termination_mismatch": mm,
            "checkpoints": steps, "final_checkpoints": picks}


if __name__ == "__main__":
    r = check(sys.argv[1])
    print(json.dumps(r, indent=1))
    sys.exit(EXIT[r["kind"]])
