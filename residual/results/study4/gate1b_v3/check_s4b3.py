"""Study 4 gate 1 stage 1B-v3: the health check after each training run (design sections 2, 4 and 5 item 3; the user's
authorisation reviews/S4_gate1b_v3_request_20261203.md sections 一.2 and 三.3, transcript line 15819). CPU; reads the run
folder and the evaluation condition file's ids only. = results/study4/gate1b_v2/check_s4b2.py (not touched) with the v3
names, F5B, tolerance 5e-5, n >= 200 for a main run, the bridge band and the episode population (reviews/
S4_gate1b_v3_design_decision_20261203.md items 2 and 6); that is results/study4/gate1b/check_s4b.py's items, kinds and exit
codes (not touched; results/study3/m6/check_run_m6.py's ckpts / pick / jsonl / EXIT imported):
  complete, logs_readable, nonfinite_0, mismatch_0, evaluations, eval_files, final_checkpoints, guard, save_rng  as 1B-v1
  eval_set           every eval json's episode cond ids = the calib file's own id list in order (run_s4b3.CALIB; not
                     assumed 0-99); smoke: the first 10 ids of the smoke candidates file
  reset_distribution every logs/episodes.jsonl initial_condition (env-local, 4 decimals): wall_y, wall_height = wall z
                     - 0.74 + 0.10, cup_x, cup_clearance = cup y - wall y each in its F5B range within 5e-5 (the
                     rounding is monotone and the range ends have 4 decimals); zones on those 4-decimal cup_x values:
                     inner <= 0.89, bridge open (0.89, 0.91), outer >= 0.91, inner + bridge + outer = n asserted.
                     Main run: n >= 200 (else the item fails), cup_x KS distance to U[0.83, 1.05] < 1.63 / sqrt(n), and
                     the bridge count within mu +- 4 sigma, mu = n / 11, sigma = sqrt(n (1/11) (10/11)) (design
                     decision item 2). Smoke: n >= 1 and every dim in range; KS and the bridge band reported only (smoke
                     decision item 1, design decision item 3).
  episode_population episodes.jsonl holds training episodes only (design decision item 2): every row has episode_id,
                     env_id, env_steps_at_end, initial_condition, outcome, length, first_entry_steps, stage_sequence; no
                     row has "cond" (the evaluation episodes' key, eval/eval_*.json); episode_id unique; env_id an int in
                     [0, 16); env_steps_at_end non-decreasing in file order and in (0, last evaluate() env_steps]; an
                     "interrupted" row only at an evaluate() point with step > 0 (the guard's evaluate_calls), and at
                     each such point the rows ending there are one per env 0-15 (the env's interrupted episode, or, if
                     its episode ended on that very step, that episode: the frozen evaluate() then logs no interrupted
                     row for it). With no episode ending on an eval step (every real 1B-v1 / 1B-v2 run) this is
                     interrupted = 16 x the eval points with step > 0. Main and smoke; n >= 1. A break is hard in a
                     completed run; in a crashed run (or with no rows) the item just fails (exit 3).
kind: "nonfinite_or_mismatch" if any non-finite number, termination mismatch, recorded guard failure, save_rng all_equal
false, episode_population failure (completed run), or reset_distribution failure (off range; main run with n >= 200: KS
or bridge band fail); else "pass" if every item holds; else "crashed_or_interrupted" (incl. a main run with 1-199 episodes
and nothing off range). Prints the JSON and writes <run dir>/check_s4b3.json (keys kind, pass, nonfinite,
termination_mismatch, items, ...); exit 0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= scripts/env_sim.sh python \
    results/study4/gate1b_v3/check_s4b3.py <run dir>
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import check_run_m6 as CR  # noqa: E402
from f5b_env import F5B, KS_C, ks, zones  # noqa: E402

EVERY, TOL, MIN_N, N_ENV, SMOKE_N, P_BRIDGE = 50000, 5e-5, 200, 16, 10, 1 / 11  # SMOKE_N = run_s4b3's
CALIB = "results/study4/gate1b_v3/conds/f5b_calib_n100.json"  # = run_s4b3.CALIB (asserted in test_s4b3.py)
SMOKE_FILE = "results/study4/gate1b_v3/conds_smoke/f5b_smoke_candidates.json"  # = run_s4b3.SMOKE_FILE
FINAL = {"S4-1B3-DSRL-s0": ("dsrl", 300000, (200000, 250000, 300000)),
         "S4-1B3-RES-s0": ("res", 600000, (500000, 550000, 600000))}  # = run_s4b3.NAMES (asserted in test_s4b3.py)


FIELDS = ("episode_id", "env_id", "env_steps_at_end", "initial_condition", "outcome", "length", "first_entry_steps",
          "stage_sequence")


def band(n):
    """bridge band (lo, hi) = mu -+ 4 sigma for n episodes, p = 1/11."""
    mu, sd = n * P_BRIDGE, math.sqrt(n * P_BRIDGE * (1 - P_BRIDGE))
    return mu - 4 * sd, mu + 4 * sd


def resets(rows, smoke=False):
    """episodes.jsonl rows (those with an initial_condition) -> {n, out_of_range, cup_x_ks, ks_limit, ks_checked, inner,
    bridge, outer, bridge_band, bridge_ok, hard, ok} (module docstring)."""
    bad, x = 0, []
    for r in rows:
        cup, wall = r["initial_condition"]["cup_pos"], r["initial_condition"]["wall_pos"]
        v = {"wall_y": wall[1], "wall_height": wall[2] - 0.74 + 0.10, "cup_x": cup[0], "cup_clearance": cup[1] - wall[1]}
        bad += not all(F5B[k][0] - TOL <= v[k] <= F5B[k][1] + TOL for k in v)
        x.append(cup[0])
    n = len(x)
    z = zones(x)  # inner <= 0.89, bridge (0.89, 0.91) open, outer >= 0.91
    assert z["inner"] + z["bridge"] + z["outer"] == n and z["bridge"] >= 0
    d = ks(x, *F5B["cup_x"]) if n else None
    lim = KS_C / math.sqrt(n) if n else None
    lo, hi = band(n)
    checked = n >= MIN_N
    ks_ok = bool(n) and d < lim
    bridge_ok = bool(n) and lo <= z["bridge"] <= hi
    hard = bad > 0 or (not smoke and checked and not (ks_ok and bridge_ok))
    ok = bad == 0 and (n > 0 if smoke else checked and ks_ok and bridge_ok)
    return {"n": n, "out_of_range": bad, "cup_x_ks": d, "ks_limit": lim, "ks_checked": checked and not smoke, "ks_ok": ks_ok,
            **z, "bridge_band": [lo, hi], "bridge_ok": bridge_ok, "hard": hard, "ok": ok}


def population(rows, calls):
    """episodes.jsonl rows + the guard's evaluate() records (status.json s4b.guard.evaluate_calls: the calls that log the
    interrupted rows) -> {rows, interrupted, eval_points, sixteen_x_points, problems {rule: count}, ok}."""
    pts = [c["env_steps"] for c in calls if c["tag"] > 0]
    last = max((c["env_steps"] for c in calls), default=0)
    full = [r for r in rows if all(k in r for k in FIELDS)]
    s = [r["env_steps_at_end"] for r in full]
    ids = [r["episode_id"] for r in full]
    at = {p: sorted(r["env_id"] for r in full if r["env_steps_at_end"] == p) for p in pts}
    bad = {"missing_fields": len(rows) - len(full), "cond_key": sum("cond" in r for r in rows),
           "episode_id_dup": len(ids) - len(set(ids)),
           "env_id": sum(not (type(r["env_id"]) is int and 0 <= r["env_id"] < N_ENV) for r in full),
           "steps_order": sum(b < a for a, b in zip(s, s[1:])), "steps_range": sum(not 0 < v <= last for v in s),
           "interrupted_off_eval": sum(r["outcome"] == "interrupted" and r["env_steps_at_end"] not in pts for r in full),
           "eval_point_envs": sum(at[p] != list(range(N_ENV)) for p in pts)}
    inter = sum(r["outcome"] == "interrupted" for r in full)
    return {"rows": len(rows), "interrupted": inter, "eval_points": len(pts), "sixteen_x_points": N_ENV * len(pts),
            "problems": bad, "ok": bool(rows) and bool(pts) and not any(bad.values())}


def check(run, root=ROOT):
    run = Path(run)
    st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
    kind, full, nominal = FINAL[st["name"]]
    smoke = bool(st.get("smoke"))
    total = st["total"] if smoke else full
    every = total if smoke else EVERY
    logs = {n: CR.jsonl(run / "logs" / f"{n}.jsonl") for n in ("train", "stability", "m5_train", "eval", "episodes")}
    ev = logs["eval"][0]
    nf = (st.get("nonfinite") or 0) + sum(isinstance(v, float) and not math.isfinite(v)
                                          for n, (rows, _) in logs.items() if n != "episodes" for r in rows for v in r.values())
    mm = (st.get("termination_mismatch") or 0) + sum(e.get("termination_mismatch", 0) for e in ev)
    points = list(range(0, total + 1, every))
    steps = CR.ckpts(run)
    picks = {n: CR.pick(steps, n) for n in ((total,) if smoke else nominal)}
    exts = (("eval", "json"), ("actions", "npz")) if kind == "res" else (("eval", "json"),)
    files = {f"{k}_{e['env_steps']:08d}.{x}" for e in ev for k, x in exts}
    have = {p.name for p in (run / "eval").glob("*_*.*")} if (run / "eval").exists() else set()
    s4b = st.get("s4b") or {}
    g = s4b.get("guard") or {}
    calls = g.get("evaluate_calls") or []
    # a recorded failure is hard (exit 4); missing records after a crash only fail the item (exit 3)
    guard_bad = g.get("mro_ok") is False or not all(c["gen_state_equal"] for c in calls)
    guard = g.get("mro_ok") is True and [c["tag"] for c in calls] == points and not guard_bad
    saves = s4b.get("save_rng") or []
    save_bad = not all(s["all_equal"] for s in saves)
    save_ok = len(saves) == len(steps) and not save_bad
    ids = [c["id"] for c in json.loads(Path(root, SMOKE_FILE if smoke else CALIB).read_text())["conditions"]]
    want = ids[:SMOKE_N] if smoke else ids
    evf = [run / "eval" / f"eval_{e['env_steps']:08d}.json" for e in ev]
    eval_set = bool(ev) and all([r["cond"] for r in json.loads(p.read_text())["episodes"]] == want for p in evf if p.exists())
    ep_rows = logs["episodes"][0]
    rd = resets([r for r in ep_rows if isinstance(r.get("initial_condition"), dict)], smoke)
    po = population(ep_rows, calls)
    items = {"complete": st.get("stopped") == "complete", "logs_readable": not any(b for _, b in logs.values()),
             "nonfinite_0": nf == 0, "mismatch_0": mm == 0, "evaluations": [e.get("eval_point") for e in ev] == points,
             "eval_files": len(files) == len(exts) * len(points) and files == have,
             "final_checkpoints": all(s is not None and s < n + every for n, s in picks.items()),
             "guard": guard, "save_rng": save_ok, "eval_set": eval_set, "reset_distribution": rd["ok"],
             "episode_population": po["ok"]}
    # a population break is hard in a completed run with rows; a crash (rows after the last eval, no file) stays exit 3
    hard = nf or mm or guard_bad or save_bad or rd["hard"] or (items["complete"] and po["rows"] > 0 and not po["ok"])
    k = "nonfinite_or_mismatch" if hard else "pass" if all(items.values()) else "crashed_or_interrupted"
    return {"run": str(run), "name": st["name"], "smoke": smoke, "kind": k, "pass": k == "pass", "items": items,
            "nonfinite": nf, "termination_mismatch": mm, "checkpoints": steps, "final_checkpoints": picks,
            "evaluate_calls": len(calls), "save_calls": len(saves), "reset_distribution": rd, "episode_population": po}


if __name__ == "__main__":
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s4b3.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    sys.exit(CR.EXIT[r["kind"]])
