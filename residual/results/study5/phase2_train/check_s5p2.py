"""Study 5 Phase 2A: per-run health check after each GPU training job (CPU, read-only on run logs/ckpts; writes
<run_dir>/check_s5p2.json). Installs s5_guard.install() first (no allow=).
Reuses Study 4 gate-2 checks (check_s4g2 / check_s4b3, unchanged) across all 10 Phase 2A arms (S1, W, B, C, D, A, E,
B600, Dlcb05, Eent185), adding:
  - Dlcb05 filter checks: a_std / lcb05 / shadow_pass_mean / shadow_pass_lcb05 non-null, shadow_pass == shadow_pass_lcb05,
    and (lcb05 > 0) == pass_by_adv on every training decision;
  - s5_config: study == "study5", arm / seed / total / target_entropy, dev eval set, and exploratory governance flags;
  - entropy_stability summary (informative, with explicit known-entropy-exemption note for A and S1 matching Study 4
    ratification line 18960, and target_entropy != realized entropy note for Eent185).
Exit codes match check_s4g2: 0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= scripts/env_sim.sh python \
    results/study5/phase2_train/check_s5p2.py <run_dir>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study5/common"))
import s5_guard  # noqa: E402

s5_guard.install()

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results/study4/gate2"))
sys.path.insert(0, str(HERE))
import check_s4g2 as CK4  # noqa: E402  (frozen Study 4 check, unchanged)
import run_s5p2 as S  # noqa: E402

C3, CR, EVERY = CK4.C3, CK4.CR, S.EVERY
WARM_FLAGS = CK4.WARM_FLAGS


def _count_nonfinite(v):
    if isinstance(v, float):
        return 0 if math.isfinite(v) else 1
    if isinstance(v, list):
        return sum(_count_nonfinite(x) for x in v)
    if isinstance(v, dict):
        return sum(_count_nonfinite(x) for x in v.values())
    return 0


def _entropy_summary(arm, stab_rows, target_ent):
    ents = [r["entropy"] for r in stab_rows if isinstance(r.get("entropy"), (int, float)) and math.isfinite(r["entropy"])]
    alphas = [r["alpha"] for r in stab_rows if isinstance(r.get("alpha"), (int, float)) and math.isfinite(r["alpha"])]
    out = {
        "n_rows": len(stab_rows),
        "target_entropy": target_ent,
        "last_entropy": ents[-1] if ents else None,
        "min_entropy": min(ents) if ents else None,
        "last_alpha": alphas[-1] if alphas else None,
        "known_entropy_exemption": arm in ("A", "S1"),
    }
    if arm in ("A", "S1"):
        out["note"] = "A/S1 known entropy warning exemption ratified by user (transcript line 18960)"
    elif arm == "Eent185":
        out["note"] = "Module 3b dev-exploratory single-factor target_entropy=-18.5; target_entropy != realized entropy"
    return out


def check(run, root=ROOT):
    import yaml

    run = Path(run)
    st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
    smoke = bool(st.get("smoke"))
    arm, seed, spec = S.parse(st["name"], smoke)
    stage2 = spec["kind"] == "stage2"
    forked = arm in S.FORK_ARMS
    total = st["total"] if smoke else spec["total"]
    every = S.SMOKE_EVERY if smoke else EVERY
    start = S.end_steps(S.SMOKE_EVERY if smoke else S.FORK_AT) if forked else 0
    logs = {n: CR.jsonl(run / "logs" / f"{n}.jsonl")
            for n in ("train", "stability", "m5_train", "eval", "episodes", "filter", "filter_dec", "warmup_episodes", "eval_mu")}
    ev = logs["eval"][0]
    nf = (st.get("nonfinite") or 0) + sum(_count_nonfinite(r)
                                          for n, (rows, _) in logs.items() if n != "episodes" for r in rows)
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
    cond_file = S.G2R.refuse_test(S.S3.SMOKE_FILE if smoke else S.G2R.DEV)
    ids = [c["id"] for c in json.loads(Path(root, cond_file).read_text())["conditions"]]
    want = ids[:S.SMOKE_N] if smoke else ids
    evf = [run / "eval" / f"eval_{e['env_steps']:08d}.json" for e in ev]
    eval_set = bool(ev) and all([r["cond"] for r in json.loads(p.read_text())["episodes"]] == want for p in evf if p.exists())
    ep = logs["episodes"][0]
    rd = C3.resets([r for r in ep if isinstance(r.get("initial_condition"), dict)], smoke or arm == "W")
    po = C3.population(ep, calls)
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    target_ent = S.target_entropy_of(arm)
    s5_cfg_ok = (
        cfg.get("study") == "study5"
        and cfg.get("group") == arm
        and cfg.get("seed") == seed
        and cfg.get("total") == total
        and (cfg.get("dsrl") or {}).get("target_entropy") == target_ent
        and (cfg.get("eval_conditions") or {}).get("path") == cond_file
    )
    if arm == "Dlcb05":
        s5_cfg_ok = (s5_cfg_ok and cfg.get("exploratory") is True
                     and cfg.get("phase1_verdict_2c_train_D_v2") is False
                     and cfg.get("excluded_from_phase2b_holm_family") is True
                     and st.get("exploratory") is True
                     and st.get("phase1_verdict_2c_train_D_v2") is False)
    if arm == "Eent185":
        s5_cfg_ok = (s5_cfg_ok and cfg.get("dev_exploratory_only") is True
                     and cfg.get("excluded_from_blind_eval") is True
                     and st.get("dev_exploratory_only") is True
                     and st.get("excluded_from_blind_eval") is True)
    code_sha_ok = (cfg.get("code_sha256") == {c: S.sha(Path(root, c)) for c in S.CODE})
    items = {"complete": st.get("stopped") == "complete", "logs_readable": not any(b for _, b in logs.values()),
             "nonfinite_0": nf == 0, "mismatch_0": mm == 0, "evaluations": [e.get("eval_point") for e in ev] == points,
             "eval_files": len(files) == len(exts) * len(points) and files == have,
             "final_checkpoints": all(s is not None and s < n + EVERY for n, s in picks.items()),
             "guard": guard, "save_rng": save_ok, "eval_set": eval_set, "reset_distribution": rd["ok"],
             "episode_population": po["ok"], "s5_config": s5_cfg_ok, "code_sha256_ok": code_sha_ok}
    j6 = st.get("j6") or {}
    out, fk, s1, wu = {}, st.get("fork") or {}, st.get("stage1") or {}, st.get("warmup") or {}
    if stage2:
        ec = [r["eval_critic_calls"] for r in recs if "eval_critic_calls" in r]
        items["eval_critic_calls"] = len(ec) == len(points) and not any(ec)
        items["stage1"] = s1.get("unchanged") is True
    if forked:
        items["fork_rows"] = bool(ep) and all(r["env_steps_at_end"] > start for r in ep)
        items["fork"] = (fk.get("ckpt_unchanged") is True and fk.get("actor_changed") is True and fk.get("new_rows") == 0
                         and fk.get("boundary_crossings") == 0 and fk.get("n_actor") == 0 and fk.get("env_steps") == start)
    if stage2:
        b = (st.get("base_id") or {}).get("stage1") or {}
        need_end = True
        keys = ["actor_sha256_loaded", "probe_input_sha256", "probe_w_sha256_loaded"] + \
            (["actor_sha256_end", "probe_w_sha256_end"] if need_end else [])
        items["base_id"] = (
            all(re.fullmatch(r"[0-9a-f]{64}", b.get(k) or "") for k in keys)
            and (not need_end or all(b.get(f"{k}_loaded") == b.get(f"{k}_end") for k in ("actor_sha256", "probe_w_sha256")))
            and (not forked or (bool(b) and all((fk.get("w_base_id") or {}).get(k) == b.get(k) for k in keys[:3])))
        )
    else:
        items["step0_head"] = st.get("step0_zero_head") is True and st.get("step0_head") == {
            "n_actor": 0, "head_weight_abs_max": 0.0, "head_mu_bias_abs_max": 0.0}
    if arm in ("B", "B600", "W"):
        want_j6 = ["tag0"] if arm in ("B", "B600") else ["tag0", f"tag{total}" if smoke else "tag50k"]
        items["j6"] = list(j6) == want_j6 and all(v["decisions"] > 0 and v["r_zero"] and v["exec_eq_raw"] and v["w_eq_stage1"]
                                                  for v in j6.values())
    if arm == "W":
        commits = [json.loads(p.read_text())["env_steps"] for p in (run / "ckpt/commits").glob("*.json")]
        we = logs["warmup_episodes"][0]
        items["warmup"] = (all(wu.get(k) is True for k in WARM_FLAGS) and wu.get("new_rows_after_flush") == 0
                           and wu.get("flushed_rows", 0) > 0 and wu.get("flush_critic_updates", 0) > 0
                           and wu.get("n_critic_updates", 0) > 0 and max(commits, default=0) == S.end_steps(total)
                           and sum(r["rows"] for r in we) == wu.get("buf_writes")
                           and all(r["mode"] in ("zero", "actor") and r["zone"] in ("inner", "bridge", "outer") for r in we)
                           and [r["episode_id"] for r in we] == [r["episode_id"] for r in ep])
        done = [r for r in we if r["outcome"] != "interrupted"]
        out["modes"] = {m: {"episodes_ended": sum(r["mode"] == m for r in done),
                            "rows": sum(r["rows"] for r in we if r["mode"] == m),
                            **{z: {"strict": sum(r["outcome"] == "strict" for r in done if (r["mode"], r["zone"]) == (m, z)),
                                   "ended": sum((r["mode"], r["zone"]) == (m, z) for r in done)}
                               for z in ("inner", "bridge", "outer")}}
                        for m in ("zero", "actor")}
    if arm in S.FILTER_ARMS:
        f, c = st.get("filter") or {}, CK4.filter_counts(logs["filter"][0])
        n = (st.get("counters", {}).get("env_steps", 0) - start) // 16
        dec = logs["filter_dec"][0]
        d = {"n": sum(len(r["on"]) for r in dec),
             "passed": sum(a and not b for r in dec for a, b in zip(r["pass_by_adv"], r["forced"])),
             "rejected": sum(not x for r in dec for x in r["on"]),
             "forced": sum(x for r in dec for x in r["forced"])}
        filt_ok = (c == d and all(x is not None for r in dec for x in r["a_mean"]) and n > 0
                   and f.get("seen") == n == f.get("passed", -1) + f.get("rejected", -1) + f.get("forced", -1)
                   and c == {"n": n, **{k: f[k] for k in ("passed", "rejected", "forced")}})
        if arm == "Dlcb05":
            fl_rows = logs["filter"][0]
            lcb_ok = (
                bool(dec)
                and bool(fl_rows)
                and all(r.get("gate_rule") == "lcb_0.5" for r in dec)
                and all(r.get("gate_rule") == "lcb_0.5" for r in fl_rows)
                and all("a_std" in r and "lcb05" in r and "shadow_pass_mean" in r and "shadow_pass_lcb05" in r for r in dec)
                and all(x is not None for r in dec for x in r["a_std"])
                and all(x is not None for r in dec for x in r["lcb05"])
                and all(r["shadow_pass"] == r["shadow_pass_lcb05"] for r in dec)
                and all([v > 0 for v in r["lcb05"]] == r["pass_by_adv"] for r in dec)
            )
            filt_ok = filt_ok and lcb_ok
        items["filter"] = filt_ok
        out["filter"] = {"status": f, "log": c, "dec_log": d, "training_decisions": n}
    out["entropy_stability"] = _entropy_summary(arm, logs["stability"][0], target_ent)
    extra = [k for k in ("eval_critic_calls", "stage1", "fork_rows", "fork", "base_id", "step0_head", "j6", "warmup",
                         "filter", "s5_config", "code_sha256_ok") if items.get(k) is False]
    hard = nf or mm or guard_bad or save_bad or rd["hard"] or (items["complete"] and (extra or (po["rows"] and not po["ok"])))
    k = "nonfinite_or_mismatch" if hard else "pass" if all(items.values()) else "crashed_or_interrupted"
    return {"run": str(run), "name": st["name"], "smoke": smoke, "kind": k, "pass": k == "pass", "items": items,
            "code_sha256_ok": code_sha_ok, "nonfinite": nf, "termination_mismatch": mm, "checkpoints": steps,
            "final_checkpoints": picks, "evaluate_calls": len(calls), "save_calls": len(saves),
            "reset_distribution": rd, "episode_population": po, **out}


if __name__ == "__main__":
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s5p2.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    sys.exit(CR.EXIT[r["kind"]])
