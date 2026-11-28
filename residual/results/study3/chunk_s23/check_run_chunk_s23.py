"""Study 3 CHUNK s2 / s3: health checks, CPU, reading the given folder only.
<run dir>          = results/study3/chunk/check_run_chunk.check (imported, unchanged: check_run_ronly's items + the five
                     chunk items) with its mode_of replaced so that CHUNKLIN-R0_s1 / _s2 / _s3 (and _retry) are accepted;
                     exit 0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch.
--smoke <run> <eval out>   check_run_chunk.smoke with the same mode_of; exit 0 / 1.
--ewide <out>      the E_wide post-check of run_chunk_s23.sh (as results/study3/ronly/run_ronly.sh's): status.json
                   complete, termination_mismatch 0, exactly 3 evaluations, each set ewide with n 100, exactly 3
                   <out>/ewide/eval/actions_*.npz, each with a[..., :32] == 0; plus check_run_chunk.chunk_items on those
                   npz (none False); exit 0 / 1. Only status.json and the npz files are read (no per-condition result).
usage (repo root): PYTHONDONTWRITEBYTECODE=1 scripts/env_sim.sh python results/study3/chunk_s23/check_run_chunk_s23.py <run dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chunk"))
sys.path.insert(0, str(HERE))
import check_run_chunk as CC  # noqa: E402
import run_chunk_s23  # noqa: E402


def mode_of(run):
    name = Path(run).name
    run_chunk_s23.parse(name[:-len("_retry")] if name.endswith("_retry") else name)
    return "CHUNKLIN"


CC.mode_of = mode_of  # check() and smoke() look it up at call time


def ewide(out):
    out = Path(out)
    s = json.loads((out / "status.json").read_text())
    ev = s.get("evaluations", [])
    zs = sorted((out / "ewide/eval").glob("actions_*.npz"))
    items = CC.chunk_items(zs, "CHUNKLIN") if zs else {}
    d = {"complete": s.get("stopped") == "complete", "mismatch_0": s.get("termination_mismatch") == 0,
         "three_ewide_n100": len(ev) == 3 and all(e.get("set") == "ewide" and e.get("n") == 100 for e in ev),
         "three_npz": len(zs) == 3, "w_0": bool(zs) and all(not np.load(z)["a"][..., :32].any() for z in zs),
         **{k: v for k, v in items.items() if v is not None}}
    return all(d.values()), {**d, "name": s.get("name"), "runner_class": s.get("runner_class"),
                             "evaluations": [(e.get("ckpt_step"), e.get("set"), e.get("n")) for e in ev],
                             "npz": [str(z) for z in zs]}


if __name__ == "__main__":
    if sys.argv[1] in ("--smoke", "--ewide"):
        ok, d = CC.smoke(sys.argv[2], sys.argv[3]) if sys.argv[1] == "--smoke" else ewide(sys.argv[2])
        print(json.dumps(d, indent=1))
        sys.exit(0 if ok else 1)
    r = CC.check(sys.argv[1])
    print(json.dumps(r, indent=1))
    sys.exit(CC.CR.EXIT[r["kind"]])
