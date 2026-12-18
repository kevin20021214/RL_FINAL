"""Study 4 gate 2: the health check after each run (design sections 4-7). CPU; reads the run folder and the evaluation
condition file's ids. = results/study4/gate1b_v3/check_s4b3.py (not touched; its resets / population / CR helpers are IMPORTED)
for the gate-2 arms. Items as there, with:
  evaluations, eval_set      C, D: 100k-300k (smoke: 20,480); others every 50k (smoke 10,240) from 0; E cut_tail: to 300k; dev set ids / smoke's 10
  eval_files                 S1: eval json; every other arm: eval json + actions npz
  save_rng                   all streams of dsrl_g2.rng_states equal around every write (W: after the flush)
  reset_distribution, episode_population   as 1B-v3; W uses the smoke rule (in range only; KS / bridge reported): about 120
                             episodes end in 50,176 steps, below the n >= 200 rule
  fork_rows        C, D      every episodes.jsonl row has env_steps_at_end > the fork point
  fork             C, D      status.fork: ckpt_unchanged, actor_changed, 0 boundary crossings, new_rows 0, n_actor 0 at load, env_steps = the fork point
  stage1           B W C D   status.stage1.unchanged
  eval_critic_calls B W C D  one record per evaluation, all 0
  j6               B W       B tag0, W tag0 and its last tag: r = 0, exec = raw, w = Stage 1, decisions > 0
  base_id          B W C D   J8 records (64 hex); W, C, D loaded == end; C, D == W's (status.fork.w_base_id)
  step0_head       S1 A E    n_actor, head weight and mean-bias abs max all 0
  warmup           W         every status.warmup flag true, flush counts, newest checkpoint's manifest env_steps = the fork point,
                             warmup_episodes.jsonl: its rows sum = buf.writes, modes and zones valid, episode ids = episodes.jsonl's
  filter           D         seen = passed + rejected + forced = (env_steps - fork point) / 16 = filter.jsonl's and
                             filter_dec.jsonl's counts; no null a_mean
Also reported (not an item): W "modes" per mode: episodes ended, rows, and strict / ended per zone (k / N; 0 / 0 possible).
Recorded failures of a completed run are hard (exit 4); else exit 3. Writes <run dir>/check_s4g2.json.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= scripts/env_sim.sh python \
    results/study4/gate2/check_s4g2.py <run dir>
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_s4g2 as S  # noqa: E402
import check_s4b3 as C3  # noqa: E402

CR, EVERY, ROOT = C3.CR, S.EVERY, S.ROOT
WARM_FLAGS = ("actor_unchanged", "log_alpha_unchanged", "critic_changed", "actor_optimisers_empty", "n_actor_zero",
              "w_buffer_equal", "flushed")  # = dsrl_g2.read_shared's


def filter_counts(rows):
    out = {k: 0 for k in ("n", "passed", "rejected", "forced")}
    for r in rows:
        for z in r["cells"].values():
            for c in z.values():
                for k in out:
                    out[k] += c[k]
    return out


def check(run, root=ROOT):
    run = Path(run)
    st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
    smoke = bool(st.get("smoke"))
    arm, _, spec = S.parse(st["name"], smoke)
    stage2 = spec["kind"] == "stage2"
    total = st["total"] if smoke or st.get("cut_tail") else spec["total"]
    every = S.SMOKE_EVERY if smoke else EVERY
    start = S.end_steps(S.SMOKE_EVERY if smoke else S.FORK_AT) if arm in "CD" else 0
    logs = {n: CR.jsonl(run / "logs" / f"{n}.jsonl")
            for n in ("train", "stability", "m5_train", "eval", "episodes", "filter", "filter_dec", "warmup_episodes", "eval_mu")}
    ev = logs["eval"][0]
    nf = (st.get("nonfinite") or 0) + sum(isinstance(v, float) and not math.isfinite(v)
                                          for n, (rows, _) in logs.items() if n != "episodes" for r in rows for v in r.values())
    mm = (st.get("termination_mismatch") or 0) + sum(e.get("termination_mismatch", 0) for e in ev)
    points = [p for p in range(0, total + 1, every) if p > start or not start]
    steps = CR.ckpts(run)
    last = (total,) if smoke or arm == "W" else (total - 2 * EVERY, total - EVERY, total)
    picks = {n: CR.pick(steps, n) for n in last}
    exts = (("eval", "json"),) if arm == "S1" else (("eval", "json"), ("actions", "npz"))
    files = {f"{k}_{e['env_steps']:08d}.{x}" for e in ev for k, x in exts}
    have = {p.name for p in (run / "eval").glob("*_*.*")} if (run / "eval").exists() else set()
    s4b, g2 = st.get("s4b") or {}, st.get("s4g2") or {}
    g = s4b.get("guard") or {}
    calls = g.get("evaluate_calls") or []
    guard_bad = g.get("mro_ok") is False or not all(c["gen_state_equal"] for c in calls)
    guard = g.get("mro_ok") is True and [c["tag"] for c in calls] == points and not guard_bad
    saves, recs = s4b.get("save_rng") or [], g2.get("records") or []
    save_bad = any(s["differ"] or not s["all_equal"] for s in saves)
    save_ok = len(saves) == len(steps) and not save_bad
    cond_file = S.refuse_test(S.S3.SMOKE_FILE if smoke else S.DEV)
    ids = [c["id"] for c in json.loads(Path(root, cond_file).read_text())["conditions"]]
    want = ids[:S.SMOKE_N] if smoke else ids
    evf = [run / "eval" / f"eval_{e['env_steps']:08d}.json" for e in ev]
    eval_set = bool(ev) and all([r["cond"] for r in json.loads(p.read_text())["episodes"]] == want for p in evf if p.exists())
    ep = logs["episodes"][0]
    rd = C3.resets([r for r in ep if isinstance(r.get("initial_condition"), dict)], smoke or arm == "W")
    po = C3.population(ep, calls)
    items = {"complete": st.get("stopped") == "complete", "logs_readable": not any(b for _, b in logs.values()),
             "nonfinite_0": nf == 0, "mismatch_0": mm == 0, "evaluations": [e.get("eval_point") for e in ev] == points,
             "eval_files": len(files) == len(exts) * len(points) and files == have,
             "final_checkpoints": all(s is not None and s < n + EVERY for n, s in picks.items()),
             "guard": guard, "save_rng": save_ok, "eval_set": eval_set, "reset_distribution": rd["ok"],
             "episode_population": po["ok"]}
    j6 = st.get("j6") or {}
    out, fk, s1, wu = {}, st.get("fork") or {}, st.get("stage1") or {}, st.get("warmup") or {}
    if stage2:
        ec = [r["eval_critic_calls"] for r in recs if "eval_critic_calls" in r]
        items["eval_critic_calls"] = len(ec) == len(points) and not any(ec)
        items["stage1"] = s1.get("unchanged") is True
    if arm in "CD":
        items["fork_rows"] = bool(ep) and all(r["env_steps_at_end"] > start for r in ep)
        items["fork"] = fk.get("ckpt_unchanged") is True and fk.get("actor_changed") is True and fk.get("new_rows") == 0 \
            and fk.get("boundary_crossings") == 0 \
            and fk.get("n_actor") == 0 and fk.get("env_steps") == start
    if stage2:
        b = (st.get("base_id") or {}).get("stage1") or {}
        keys = ["actor_sha256_loaded", "probe_input_sha256", "probe_w_sha256_loaded"] + \
            (["actor_sha256_end", "probe_w_sha256_end"] if arm in "WCD" else [])
        items["base_id"] = all(re.fullmatch(r"[0-9a-f]{64}", b.get(k) or "") for k in keys) and \
            (arm == "B" or all(b.get(f"{k}_loaded") == b.get(f"{k}_end") for k in ("actor_sha256", "probe_w_sha256"))) and \
            (arm not in "CD" or bool(b) and all((fk.get("w_base_id") or {}).get(k) == b.get(k) for k in keys[:3]))
    else:
        items["step0_head"] = st.get("step0_zero_head") is True and st.get("step0_head") == {
            "n_actor": 0, "head_weight_abs_max": 0.0, "head_mu_bias_abs_max": 0.0}
    if arm in "BW":
        want_j6 = ["tag0"] if arm == "B" else ["tag0", f"tag{total}" if smoke else "tag50k"]
        items["j6"] = list(j6) == want_j6 and all(v["decisions"] > 0 and v["r_zero"] and v["exec_eq_raw"] and v["w_eq_stage1"]
                                                  for v in j6.values())
    if arm == "W":
        commits = [json.loads(p.read_text())["env_steps"] for p in (run / "ckpt/commits").glob("*.json")]
        we = logs["warmup_episodes"][0]
        items["warmup"] = all(wu.get(k) is True for k in WARM_FLAGS) and wu.get("new_rows_after_flush") == 0 \
            and wu.get("flushed_rows", 0) > 0 and wu.get("flush_critic_updates", 0) > 0 and wu.get("n_critic_updates", 0) > 0 \
            and max(commits, default=0) == S.end_steps(total) and sum(r["rows"] for r in we) == wu.get("buf_writes") \
            and all(r["mode"] in ("zero", "actor") and r["zone"] in ("inner", "bridge", "outer") for r in we) \
            and [r["episode_id"] for r in we] == [r["episode_id"] for r in ep]
        done = [r for r in we if r["outcome"] != "interrupted"]
        out["modes"] = {m: {"episodes_ended": sum(r["mode"] == m for r in done), "rows": sum(r["rows"] for r in we if r["mode"] == m),
                            **{z: {"strict": sum(r["outcome"] == "strict" for r in done if (r["mode"], r["zone"]) == (m, z)),
                                   "ended": sum((r["mode"], r["zone"]) == (m, z) for r in done)} for z in ("inner", "bridge", "outer")}}
                        for m in ("zero", "actor")}
    if arm == "D":
        f, c = st.get("filter") or {}, filter_counts(logs["filter"][0])
        n = (st.get("counters", {}).get("env_steps", 0) - start) // 16
        dec = logs["filter_dec"][0]
        d = {"n": sum(len(r["on"]) for r in dec), "passed": sum(a and not b for r in dec for a, b in zip(r["pass_by_adv"], r["forced"])),
             "rejected": sum(not x for r in dec for x in r["on"]), "forced": sum(x for r in dec for x in r["forced"])}
        items["filter"] = c == d and all(x is not None for r in dec for x in r["a_mean"]) and n > 0 and f.get("seen") == n == f["passed"] + f["rejected"] + f["forced"] \
            and c == {"n": n, **{k: f[k] for k in ("passed", "rejected", "forced")}}
        out["filter"] = {"status": f, "log": c, "dec_log": d, "training_decisions": n}
    extra = [k for k in ("eval_critic_calls", "stage1", "fork_rows", "fork", "base_id", "step0_head", "j6", "warmup", "filter") if items.get(k) is False]
    hard = nf or mm or guard_bad or save_bad or rd["hard"] or (items["complete"] and (extra or (po["rows"] and not po["ok"])))
    k = "nonfinite_or_mismatch" if hard else "pass" if all(items.values()) else "crashed_or_interrupted"
    return {"run": str(run), "name": st["name"], "smoke": smoke, "kind": k, "pass": k == "pass", "items": items,
            "nonfinite": nf, "termination_mismatch": mm, "checkpoints": steps, "final_checkpoints": picks,
            "evaluate_calls": len(calls), "save_calls": len(saves), "reset_distribution": rd, "episode_population": po, **out}


if __name__ == "__main__":
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s4g2.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    sys.exit(CR.EXIT[r["kind"]])
