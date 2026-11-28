"""Study 3 CHUNK: the health check after each training run. CPU; reads the run folder only (and
results/study3/m5/dev_conds.json through check_run_ronly for the step-0 groups).
= results/study3/ronly/check_run_ronly.check (imported, unchanged: m6's base items, step0_no_intervention, w_sent_0,
step0_exec_eq_raw) plus the chunk items, judged on every eval/actions_*.npz; any false -> nonfinite_or_mismatch (exit 4):
  chunk_a_width      a has 32 + 80 (CHUNK80) / 32 + 10 (CHUNKLIN) columns
  chunk_within_020   joints 0-4: |exec - raw| <= 0.20 rad + 1e-6
  chunk_gripper_raw  joint 5: exec == raw bit for bit
  chunk_exec_from_a  exec == chunk_map.apply_chunk(raw, corr(a[..., 32:]), 0.20, all on) bit for bit (the step-major
                     mapping / the linear interpolation, recomputed from the recorded actor output)
  chunk_linear       CHUNKLIN only (None for CHUNK80): exec - raw on joints 0-4 is linear in t within 1e-5 rad:
                     |d[t] - ((1 - t / 15) d[0] + (t / 15) d[15])| <= 1e-5
The mode comes from the folder name (run_chunk.parse; _retry dropped).
Prints the JSON; exit code 0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch.
--smoke <run dir> <eval out>: the smoke checks of run_smoke_chunk.sh instead (status complete, non-finite 0, a checkpoint,
actor dim, target entropy, every logged w_abs_max == 0, buffer action width; the evaluation complete without mismatch and
the five chunk items on its actions npz, a[..., :32] all zero); exit 0 / 1.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 scripts/env_sim.sh python results/study3/chunk/check_run_chunk.py <run dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ronly"))
sys.path.insert(0, str(HERE))
import check_run_ronly as CK  # noqa: E402
import chunk_map as CM  # noqa: E402
import run_chunk  # noqa: E402

CR = CK.CR
T = (np.arange(16) / 15.0)[None, None, :, None]


def mode_of(run):
    name = Path(run).name
    return run_chunk.parse(name[:-len("_retry")] if name.endswith("_retry") else name)


def chunk_items(paths, mode):
    dim, z = CM.DIMS[mode], [dict(np.load(p)) for p in paths]
    d = [(x["exec"][..., :5].astype(np.float64) - x["raw"][..., :5]) for x in z]
    width = all(x["a"].shape[-1] == 32 + dim for x in z)

    def from_a(x):
        a = x["a"][..., 32:].reshape(-1, dim)
        raw = x["raw"].reshape(-1, 16, 6)
        want = CM.apply_chunk(raw, CM.corr(a, mode), CM.ALPHA, np.ones(len(a), bool))
        return want.tobytes() == x["exec"].reshape(-1, 16, 6).tobytes()

    lin = None if mode == "CHUNK80" else \
        all(np.abs(e - ((1 - T) * e[..., :1, :] + T * e[..., 15:, :])).max(initial=0) <= 1e-5 for e in d)
    return {"chunk_a_width": width,
            "chunk_within_020": all(np.abs(e).max(initial=0) <= 0.2 + 1e-6 for e in d),
            "chunk_gripper_raw": all(x["exec"][..., 5].tobytes() == x["raw"][..., 5].tobytes() for x in z),
            "chunk_exec_from_a": width and all(from_a(x) for x in z),
            "chunk_linear": lin}


def check(run):
    run = Path(run)
    mode = mode_of(run)
    r = CK.check(run)
    paths = sorted((run / "eval").glob("actions_*.npz"))
    add = chunk_items(paths, mode) if paths else {}
    r["items"].update(add)
    if any(v is False for v in add.values()):
        r["kind"] = "nonfinite_or_mismatch"
    r.update(mode=mode, actions_npz=len(paths))
    return r


def smoke(run, out):
    """The smoke checks (module docstring) -> (ok, details)."""
    import torch
    import yaml

    run, out = Path(run), Path(out)
    mode = mode_of(run)
    dim = CM.DIMS[mode]
    st, cfg = json.loads((run / "status.json").read_text()), yaml.safe_load((run / "config.yaml").read_text())
    w_ok, n_rows = CK.w_rows_ok(run)
    bufs = sorted((run / "ckpt/generations").glob("*/buffer.pt"))
    width = torch.load(bufs[-1], map_location="cpu", weights_only=True)["w"].shape[1] if bufs else None
    es = json.loads((out / "status.json").read_text())
    zs = sorted(out.glob("*/eval/actions_*.npz"))
    d = {"train_complete": st.get("stopped") == "complete", "nonfinite_0": st.get("nonfinite") == 0,
         "checkpoint": bool(st.get("checkpoints")),
         "actor_dim": st.get("act_dim") == dim == cfg["actor_dim"] == cfg["dsrl"]["w_dim"],
         "target_entropy": st.get("target_entropy") == -0.5 * dim == cfg["dsrl"]["target_entropy"],
         "w_abs_max_0": w_ok, "buffer_width": width in (dim, None),
         "eval_complete": es.get("stopped") == "complete" and es.get("termination_mismatch") == 0 and len(zs) >= 1,
         "eval_w_0": CK.npz_w_zero(zs),
         **{k: v for k, v in chunk_items(zs, mode).items() if v is not None}}
    return all(d.values()), {**d, "mode": mode, "m5_train_rows": n_rows, "buffer_width_value": width, "buffers": len(bufs),
                             "eval_npz": [str(p) for p in zs]}


if __name__ == "__main__":
    if sys.argv[1] == "--smoke":
        ok, d = smoke(sys.argv[2], sys.argv[3])
        print(json.dumps(d, indent=1))
        sys.exit(0 if ok else 1)
    r = check(sys.argv[1])
    print(json.dumps(r, indent=1))
    sys.exit(CR.EXIT[r["kind"]])
