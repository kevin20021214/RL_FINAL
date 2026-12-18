"""Study 6 Module 6A: per-run health check after each A900 training run (CPU, read-only on logs/ckpts; writes
<run_dir>/check_s6a_train.json). Installs s6_guard.install() first (ZERO whitelist).

Reuses frozen Study 4 health checks (check_s4g2 / check_s4b3) and enforces ALL 16+ items including:
  - Both 3-checkpoint windows complete and valid:
      mid_window: 500000, 550000, 600000
      end_window: 800000, 850000, 900000
  - nonfinite == 0, termination_mismatch == 0
  - Verified SO-101 URDF sha256 match
  - s6_config & code_sha256_ok

Exit codes match check_s4g2: 0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch.

Usage (repo root):
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $PY \
      results/study6/train_a900/check_s6a_train.py <run_dir>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402
import math  # noqa: E402

import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results/study4/gate2"))
sys.path.insert(0, str(HERE))
import check_s4g2 as CK4  # noqa: E402  (frozen Study 4 check, unchanged)
import run_s6a_train as S  # noqa: E402

C3, CR, EVERY = CK4.C3, CK4.CR, S.EVERY
MID_WINDOW = (500000, 550000, 600000)
END_WINDOW = (800000, 850000, 900000)


def _count_nonfinite(v):
    if isinstance(v, float):
        return 0 if math.isfinite(v) else 1
    if isinstance(v, list):
        return sum(_count_nonfinite(x) for x in v)
    if isinstance(v, dict):
        return sum(_count_nonfinite(x) for x in v.values())
    return 0


def check(run, root: Path = ROOT) -> dict:
    import yaml

    run = Path(run)
    st = json.loads((run / "status.json").read_text(encoding="utf-8")) if (run / "status.json").exists() else {}
    smoke = bool(st.get("smoke"))
    arm, seed, spec = S.parse(st["name"], smoke)
    total = st["total"] if smoke else spec["total"]
    every = S.SMOKE_EVERY if smoke else EVERY

    logs = {
        n: CR.jsonl(run / "logs" / f"{n}.jsonl")
        for n in ("train", "stability", "m5_train", "eval", "episodes", "eval_mu")
    }
    ev = logs["eval"][0]
    nf = (st.get("nonfinite") or 0) + sum(
        _count_nonfinite(r) for n, (rows, _) in logs.items() if n != "episodes" for r in rows
    )
    mm = (st.get("termination_mismatch") or 0) + sum(e.get("termination_mismatch", 0) for e in ev)
    points = list(range(0, total + 1, every))
    steps = CR.ckpts(run)

    if smoke:
        mid_picks = {total: CR.pick(steps, total)}
        end_picks = {total: CR.pick(steps, total)}
    else:
        mid_picks = {n: CR.pick(steps, n) for n in MID_WINDOW}
        end_picks = {n: CR.pick(steps, n) for n in END_WINDOW}

    mid_ok = all(s is not None and s < n + every for n, s in mid_picks.items())
    end_ok = all(s is not None and s < n + every for n, s in end_picks.items())

    exts = (("eval", "json"), ("actions", "npz"))
    files = {f"{k}_{e['env_steps']:08d}.{x}" for e in ev for k, x in exts}
    have = {p.name for p in (run / "eval").glob("*_*.*")} if (run / "eval").exists() else set()

    s4b = st.get("s4b") or {}
    g = s4b.get("guard") or {}
    calls = g.get("evaluate_calls") or []
    guard_bad = g.get("mro_ok") is False or not all(c["gen_state_equal"] for c in calls)
    guard = g.get("mro_ok") is True and [c["tag"] for c in calls] == points and not guard_bad

    saves = s4b.get("save_rng") or []
    save_bad = any(s["differ"] or not s["all_equal"] for s in saves)
    save_ok = len(saves) == len(steps) and not save_bad

    cond_file = S.G2R.refuse_test(S.S3.SMOKE_FILE if smoke else S.G2R.DEV)
    ids = [c["id"] for c in json.loads(Path(root, cond_file).read_text(encoding="utf-8"))["conditions"]]
    want = ids[: S.SMOKE_N] if smoke else ids
    evf = [run / "eval" / f"eval_{e['env_steps']:08d}.json" for e in ev]
    eval_set = bool(ev) and all(
        [r["cond"] for r in json.loads(p.read_text(encoding="utf-8"))["episodes"]] == want
        for p in evf if p.exists()
    )

    ep = logs["episodes"][0]
    rd = C3.resets([r for r in ep if isinstance(r.get("initial_condition"), dict)], smoke)
    po = C3.population(ep, calls)

    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) if (run / "config.yaml").exists() else {}
    target_ent = S.target_entropy_of(arm)
    s6_cfg_ok = (
        cfg.get("study") == "study6"
        and cfg.get("group") == "A900"
        and cfg.get("seed") == seed
        and cfg.get("total") == total
        and (cfg.get("dsrl") or {}).get("target_entropy") == target_ent
        and (cfg.get("eval_conditions") or {}).get("path") == cond_file
    )
    code_sha_ok = cfg.get("code_sha256") == {c: S.sha(Path(root, c)) for c in S.CODE}
    urdf_ok = st.get("urdf_sha256") == urdf_s6.URDF_SHA_PINNED
    step0_ok = (
        st.get("step0_zero_head") is True
        and st.get("step0_head") == {"n_actor": 0, "head_weight_abs_max": 0.0, "head_mu_bias_abs_max": 0.0}
    )

    items = {
        "complete": st.get("stopped") == "complete",
        "logs_readable": not any(b for _, b in logs.values()),
        "nonfinite_0": nf == 0,
        "mismatch_0": mm == 0,
        "evaluations": [e.get("eval_point") for e in ev] == points,
        "eval_files": len(files) == len(exts) * len(points) and files == have,
        "mid_window_checkpoints": mid_ok,
        "end_window_checkpoints": end_ok,
        "guard": guard,
        "save_rng": save_ok,
        "eval_set": eval_set,
        "reset_distribution": rd["ok"],
        "episode_population": po["ok"],
        "step0_head": step0_ok,
        "urdf_sha256_ok": urdf_ok,
        "s6_config": s6_cfg_ok,
        "code_sha256_ok": code_sha_ok,
    }
    extra_bad = [k for k in ("step0_head", "urdf_sha256_ok", "s6_config", "code_sha256_ok",
                             "mid_window_checkpoints", "end_window_checkpoints") if items.get(k) is False]
    hard = nf or mm or guard_bad or save_bad or rd["hard"] or (items["complete"] and (extra_bad or (po["rows"] and not po["ok"])))
    kind = "nonfinite_or_mismatch" if hard else "pass" if all(items.values()) else "crashed_or_interrupted"
    return {
        "run": str(run),
        "name": st["name"],
        "smoke": smoke,
        "kind": kind,
        "pass": kind == "pass",
        "items": items,
        "nonfinite": nf,
        "termination_mismatch": mm,
        "checkpoints": steps,
        "mid_window_checkpoints": mid_picks,
        "end_window_checkpoints": end_picks,
        "evaluate_calls": len(calls),
        "save_calls": len(saves),
        "reset_distribution": rd,
        "episode_population": po,
    }


if __name__ == "__main__":
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s6a_train.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=1))
    sys.exit(CR.EXIT[r["kind"]])
