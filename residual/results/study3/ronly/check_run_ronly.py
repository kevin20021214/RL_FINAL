"""Study 3 RONLY: the health check after each training run (reviews/S3_RONLY_request_20261124.md section 3). CPU;
reads the run folder only (and results/study3/m5/dev_conds.json for the groups).
= results/study3/m6/check_run_m6.check (imported: complete, logs readable, non-finite 0, mismatch 0, 13 evaluations,
evaluation files, final checkpoints) plus three items; any of them false -> kind nonfinite_or_mismatch (exit 4):
  step0_no_intervention  (request) eval/eval_00000000.json: A lifts in 12..26 and C + D lifts <= 3 (lift = max stage
                         >= 2; groups from dev_conds.json)
  w_sent_0               (request) every eval/actions_*.npz has a[..., :32] all zero and every logs/m5_train.jsonl
                         row has w_abs_max == 0 (a row without the key fails)
  step0_exec_eq_raw      eval/actions_00000000.npz: exec == raw bit for bit
The two step-0 items are None (not judged) when the step-0 files are missing; the base check then already fails.
Prints the JSON; exit code 0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch.
--smoke <run dir> <eval out>: the smoke checks of run_smoke_ronly.sh instead (status complete, non-finite 0, a checkpoint,
actor dim 5, target entropy -2.5, every logged w_abs_max == 0, buffer action width 5; the evaluation complete without
mismatch, its actions a[..., :32] all zero, joints 0-4 of exec - raw within +-0.20 rad, gripper exec == raw); exit 0 / 1.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 scripts/env_sim.sh python results/study3/ronly/check_run_ronly.py <run dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "m6"))
import check_run_m6 as CR  # noqa: E402

GROUP = {c["id"]: c["group"] for c in json.loads((ROOT / "results/study3/m5/dev_conds.json").read_text())["conditions"]}


def w_rows_ok(run):
    rows, _ = CR.jsonl(Path(run) / "logs/m5_train.jsonl")
    return all(r.get("w_abs_max", 1) == 0 for r in rows), len(rows)


def npz_w_zero(paths):
    return all(not np.load(p)["a"][..., :32].any() for p in paths)


def check(run):
    run = Path(run)
    r = CR.check(run)
    ev0, z0 = run / "eval/eval_00000000.json", run / "eval/actions_00000000.npz"
    lifts = None
    if ev0.exists():
        ms = {e["cond"]: max(s for _, s in e["stages"]) for e in json.loads(ev0.read_text())["episodes"]}
        lifts = {g: sum(m >= 2 for c, m in ms.items() if GROUP[c] == g) for g in ("A", "C", "D")}
    w_ok, n_rows = w_rows_ok(run)
    z = np.load(z0) if z0.exists() else None
    add = {"step0_no_intervention": None if lifts is None else 12 <= lifts["A"] <= 26 and lifts["C"] + lifts["D"] <= 3,
           "w_sent_0": w_ok and npz_w_zero(sorted((run / "eval").glob("actions_*.npz"))),
           "step0_exec_eq_raw": None if z is None else z["exec"].tobytes() == z["raw"].tobytes()}
    r["items"].update(add)
    if any(v is False for v in add.values()):
        r["kind"] = "nonfinite_or_mismatch"
    r.update(step0_lifts=lifts, m5_train_rows=n_rows)
    return r


def smoke(run, out):
    """The smoke checks (module docstring) -> (ok, details)."""
    import torch
    import yaml

    run, out = Path(run), Path(out)
    st, cfg = json.loads((run / "status.json").read_text()), yaml.safe_load((run / "config.yaml").read_text())
    w_ok, n_rows = w_rows_ok(run)
    bufs = sorted((run / "ckpt/generations").glob("*/buffer.pt"))
    width = torch.load(bufs[-1], map_location="cpu", weights_only=True)["w"].shape[1] if bufs else None
    es = json.loads((out / "status.json").read_text())
    zs = sorted(out.glob("*/eval/actions_*.npz"))
    a = [dict(np.load(p)) for p in zs]
    d = {"train_complete": st.get("stopped") == "complete", "nonfinite_0": st.get("nonfinite") == 0,
         "checkpoint": bool(st.get("checkpoints")), "actor_dim_5": st.get("act_dim") == 5 == cfg["actor_dim"] == cfg["dsrl"]["w_dim"],
         "target_entropy": st.get("target_entropy") == -2.5 == cfg["dsrl"]["target_entropy"],
         "w_abs_max_0": w_ok, "buffer_width_5": width in (5, None),
         "eval_complete": es.get("stopped") == "complete" and es.get("termination_mismatch") == 0 and len(zs) >= 1,
         "eval_w_0": all(z["a"].shape[-1] == 37 and not z["a"][..., :32].any() for z in a),
         "eval_r_within_020": all(np.abs(z["exec"][..., :5].astype(np.float64) - z["raw"][..., :5]).max() <= 0.2 + 1e-6 for z in a),
         "eval_gripper_raw": all(z["exec"][..., 5].tobytes() == z["raw"][..., 5].tobytes() for z in a)}
    return all(d.values()), {**d, "m5_train_rows": n_rows, "buffer_width": width, "buffers": len(bufs), "eval_npz": [str(p) for p in zs]}


if __name__ == "__main__":
    if sys.argv[1] == "--smoke":
        ok, d = smoke(sys.argv[2], sys.argv[3])
        print(json.dumps(d, indent=1))
        sys.exit(0 if ok else 1)
    r = check(sys.argv[1])
    print(json.dumps(r, indent=1))
    sys.exit(CR.EXIT[r["kind"]])
