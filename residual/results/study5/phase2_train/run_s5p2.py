"""Study 5 Phase 2A: one training run (Isaac process, one GPU job; ZERO access to held-out blind evaluation sets).
Authorisation: reviews/S5_request_20261205.md (line 22103) + reviews/S5_phase2_user_auth_20261206.md (Option B).
Wraps frozen results/study4/gate2/run_s4g2.py and dsrl_g2.py unchanged; adds dsrl_s5p2.py for Dlcb05 and Eent185.

Formal 27 runs (all written under runs/study5/phase2_train/<NAME>; --smoke uses seed 0 under runs/study5/phase2_train_smoke/):
  S1_s4..s5       frozen t1rl.rl.dsrl.DSRL, 300,000 steps (expands Study 4 S1_s1..3 to 5 seeds)
  W_s4..s5        dsrl_g2.Stage2Warmup, 50,000 (ends at 50,176), on S1_s4..5
  B_s4..s5        dsrl_g2.Stage2Prog, 300,000, on S1_s4..5
  C_s4..s5        dsrl_g2.Stage2NoFilter, 300,000 (env_seed 1000+k), forked from W_s4..5
  D_s4..s5        dsrl_g2.Stage2Filter, 300,000 (env_seed 1000+k), forked from W_s4..5
  A_s4..s5        dsrl_m6.DSRLM6 (RES_a020), 600,000
  E_s4..s5        dsrl_ronly.DSRLRonly (w = 0), 600,000
  B600_s1..s5     Module 3a: dsrl_g2.Stage2Prog, 600,000 fresh from scratch on frozen S1_s1..5 (100k progressive)
  Dlcb05_s1..s5   Option B exploratory: dsrl_s5p2.Stage2FilterLCB05 (A_mean - 0.5*A_std > 0, ddof=1, 10% forced),
                  300,000 (env_seed 1000+k), forked from W_s1..5 (did not pass Phase 1 verdict_2c; excluded from Holm family)
  Eent185_s1..s3  Module 3b dev-exploratory: dsrl_s5p2.DSRLRonlyEnt185 (w = 0, target_entropy = -18.5), 600,000 (dev-only)

Sources: s1..s3 read frozen Study 4 S1/W from runs/study4/gate2/; s4..s5 read from runs/study5/phase2_train/ (read-only,
re-hashed at end). Evaluation set: results/study4/conds/f5b_dev_n120.json (via run_s4g2.eval_conds).
--config_only <path>: writes the exact config.yaml the run would emit without launching Isaac or creating run_dir.
usage (repo root, via run_s5p2.sh): <lerobot_so101 python> results/study5/common/run_gpu_s5.py s5p2_<NAME> -- \
    scripts/env_sim.sh python results/study5/phase2_train/run_s5p2.py --name <NAME> \
    --run_dir runs/study5/phase2_train/<NAME> --kit cache/kit_s5_p2_<NAME> [--stage1_run <dir>] [--fork_run <dir>]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study5/common"))
import s5_guard  # noqa: E402

s5_guard.install()

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results/study4/gate2"))
sys.path.insert(0, str(HERE))
import run_s4g2 as G2R  # noqa: E402  (frozen Study 4 gate-2 runner, unchanged)

S3, R5, V1, M, sha = G2R.S3, G2R.R5, G2R.V1, G2R.M, G2R.sha
F5B = G2R.F5B
D_REL = "results/study5/phase2_train"
RUN_ROOT = {False: "runs/study5/phase2_train", True: "runs/study5/phase2_train_smoke"}
S4_RUN_ROOT = "runs/study4/gate2"
REQUEST = "reviews/S5_request_20261205.md"
USER_AUTH = "reviews/S5_phase2_user_auth_20261206.md"
LINE = 22103
EVERY, N_ENV, N_DEV, FORK_AT = G2R.EVERY, G2R.N_ENV, G2R.N_DEV, G2R.FORK_AT
SMOKE_N, SMOKE_EVERY = G2R.SMOKE_N, G2R.SMOKE_EVERY
ENT185 = -18.5
RES, RES5 = G2R.RES, G2R.RES5
RES_ENT185 = {**RES5, "target_entropy": ENT185}
FORK_ARMS = ("C", "D", "Dlcb05")
FILTER_ARMS = ("D", "Dlcb05")
FILTER_LCB05 = {"p_force": 0.10, "filter_rng": "default_rng([seed, 90])", "lcb_k": 0.5, "ddof": 1,
                "rule": "forced or A_mean - 0.5 * A_std > 0 (ddof=1), training decisions only"}

ARMS = {
    "S1":      {"kind": "dsrl",   "base": "t1rl.rl.dsrl.DSRL",          "total": 300000, "act_dim": 32, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/S1_s1/config.yaml"},
    "W":       {"kind": "stage2", "base": "dsrl_g2.Stage2Warmup",       "total":  50000, "act_dim":  5, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/W_s1/config.yaml"},
    "B":       {"kind": "stage2", "base": "dsrl_g2.Stage2Prog",         "total": 300000, "act_dim":  5, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/B_s1/config.yaml"},
    "C":       {"kind": "stage2", "base": "dsrl_g2.Stage2NoFilter",     "total": 300000, "act_dim":  5, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/C_s1/config.yaml"},
    "D":       {"kind": "stage2", "base": "dsrl_g2.Stage2Filter",       "total": 300000, "act_dim":  5, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/D_s1/config.yaml"},
    "A":       {"kind": "res",    "base": "dsrl_m6.DSRLM6",             "total": 600000, "act_dim": 37, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/A_s1/config.yaml"},
    "E":       {"kind": "ronly",  "base": "dsrl_ronly.DSRLRonly",       "total": 600000, "act_dim":  5, "seeds": (4, 5),          "reference_run": "runs/study4/gate2/E_s1/config.yaml"},
    "B600":    {"kind": "stage2", "base": "dsrl_g2.Stage2Prog",         "total": 600000, "act_dim":  5, "seeds": (1, 2, 3, 4, 5), "reference_run": "runs/study4/gate2/B_s1/config.yaml"},
    "Dlcb05":  {"kind": "stage2", "base": "dsrl_s5p2.Stage2FilterLCB05","total": 300000, "act_dim":  5, "seeds": (1, 2, 3, 4, 5), "reference_run": "runs/study4/gate2/D_s1/config.yaml"},
    "Eent185": {"kind": "ronly",  "base": "dsrl_s5p2.DSRLRonlyEnt185",  "total": 600000, "act_dim":  5, "seeds": (1, 2, 3),       "reference_run": "runs/study4/gate2/E_s1/config.yaml"},
}

WAVES = (
    ("S1_s4", "S1_s5", "W_s4", "W_s5"),
    ("B_s4", "C_s4", "D_s4", "A_s4", "E_s4", "B_s5", "C_s5", "D_s5", "A_s5", "E_s5"),
    ("B600_s1", "B600_s2", "B600_s3", "B600_s4", "B600_s5"),
    ("Dlcb05_s1", "Dlcb05_s2", "Dlcb05_s3", "Dlcb05_s4", "Dlcb05_s5"),
    ("Eent185_s1", "Eent185_s2", "Eent185_s3"),
)

CODE = G2R.CODE + ["results/study5/common/s5_guard.py", "results/study5/common/run_gpu_s5.py",
                   f"{D_REL}/dsrl_s5p2.py", f"{D_REL}/run_s5p2.py"]


def parse(name, smoke=False):
    """NAME -> (arm, seed, ARMS entry); refuses unknown arms or disallowed seeds."""
    m = re.fullmatch(r"(S1|W|B600|B|C|Dlcb05|D|A|Eent185|E)_s(\d)", name)
    if not m:
        raise ValueError(f"not a phase-2A {'smoke ' if smoke else ''}run name: {name!r}")
    arm, seed = m[1], int(m[2])
    allowed = (0,) if smoke else ARMS[arm]["seeds"]
    if seed not in allowed:
        raise ValueError(f"seed {seed} not allowed for arm {arm} ({'smoke' if smoke else f'want {allowed}'}): {name!r}")
    return arm, seed, ARMS[arm]


def smoke_total(arm):
    return 2 * SMOKE_EVERY if arm in FORK_ARMS else SMOKE_EVERY


def total_of(arm, smoke, arg):
    """Total env steps; refuses non-standard --total on formal runs."""
    if smoke:
        want = smoke_total(arm)
        assert arg == want, f"the {arm} smoke needs --total {want}"
        return arg
    assert arg is None, "--total is only allowed with --smoke in Phase 2A"
    return ARMS[arm]["total"]


def end_steps(total):
    return G2R.end_steps(total)


def target_entropy_of(arm):
    return ENT185 if arm == "Eent185" else -0.5 * ARMS[arm]["act_dim"]


def expected_source_rel(kind_name, seed, smoke):
    """Relative path of frozen S1_s<k> or W_s<k>: Study 4 gate2 for s1..3, Study 5 phase2_train for s4..5 / smoke."""
    assert kind_name in ("S1", "W"), kind_name
    if smoke:
        return Path(RUN_ROOT[True]) / f"{kind_name}_s0"
    base = S4_RUN_ROOT if seed in (1, 2, 3) else RUN_ROOT[False]
    return Path(base) / f"{kind_name}_s{seed}"


def source_run(arg, kind_name, seed, smoke, root=ROOT):
    exp = expected_source_rel(kind_name, seed, smoke)
    assert arg is not None and Path(arg) == exp, f"refused: {arg!r} is not {exp}"
    return Path(root) / exp


def check_sources(args, arm, seed, root=ROOT):
    """-> (stage1 run dir or None, fork run dir or None), strictly validated."""
    s1 = source_run(args.stage1_run, "S1", seed, args.smoke, root) if ARMS[arm]["kind"] == "stage2" else None
    w = source_run(args.fork_run, "W", seed, args.smoke, root) if arm in FORK_ARMS else None
    assert (args.stage1_run is None) == (s1 is None) and (args.fork_run is None) == (w is None), \
        f"arm {arm}: --stage1_run / --fork_run not for this arm"
    return s1, w


def check_run_dir(run_dir, name, smoke):
    exp = Path(RUN_ROOT[smoke]) / name
    assert Path(run_dir) == exp, f"refused: --run_dir {run_dir!r} is not {exp}"
    return exp


def eval_conds(smoke, root=ROOT):
    return G2R.eval_conds(smoke, root)


def config(args, run_id, arm, seed, total, cond_path, cond_sha, root=ROOT, stage1=None, fork=None):
    import yaml

    spec = ARMS[arm]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    sac = yaml.safe_load(Path(root, "configs/sac.yaml").read_text())
    files = S3.sft_expected(root)
    if spec["kind"] == "dsrl":
        params = None
    elif spec["kind"] == "res":
        params = RES
    elif arm == "Eent185":
        params = RES_ENT185
    else:
        params = RES5
    over = {} if params is None else {"w_dim": spec["act_dim"], "w_scale": params["w_scale"],
                                      "target_entropy": params["target_entropy"]}
    over.update({"warmup_decisions": 64} if args.smoke and arm != "W" else {})
    every = SMOKE_EVERY if args.smoke else EVERY
    ec = {"path": cond_path, "sha256": cond_sha, "n": SMOKE_N if args.smoke else N_DEV}
    if not args.smoke:
        ec["sha256_file"] = G2R.DEV_SHA
    pend = lambda src, d: src or {"run_dir": d, "source": "pending"}  # noqa: E731
    extra = {}
    if arm == "Dlcb05":
        extra.update(exploratory=True, phase1_verdict_2c_train_D_v2=False, excluded_from_phase2b_holm_family=True)
    if arm == "Eent185":
        extra.update(
            dev_exploratory_only=True,
            excluded_from_blind_eval=True,
            target_entropy_provenance="from A's 37-dim -0.5/dim budget (-18.5) applied as single-factor perturbation "
                                      "on 5-dim E (w=0); note target_entropy != realized entropy, and pre-tanh 5-dim "
                                      "Gaussian entropy lower bound at log_std=-5 is ~-17.9 (5*(0.5*ln(2*pi*e)-5)), "
                                      "so -18.5 acts mainly as near-zero alpha / low-entropy annealing unless tanh saturates",
        )
    return {"run_id": run_id, "study": "study5",
            "milestone": "S5 phase 2A GPU smoke" if args.smoke else "S5 phase 2A training run",
            "name": args.name, "group": arm,
            "variant": None if params is None else "RES_a020", "variant_params": params, "arm": "R0", "seed": seed,
            "env_seed": seed + 1000 if arm in FORK_ARMS else seed, "total": total, "eval_every": every, "ckpt_every": every,
            "n_env": N_ENV, "args": vars(args), "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over,
            "network": sac["network"], "log_std_init": sac["dsrl"]["log_std_init"], "phi": "zero (R0)",
            **({} if params is None else {"m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": S3.EPS_STEPS}),
            "sft_ckpt": {"path": S3.SFT, "model_sha256": files["model.safetensors"], "frozen_sha256_file": S3.FROZEN,
                         "files": files},
            "eval_conditions": ec,
            "training_conditions": {"reset": "f5b_env.make_env_f5b (frozen reset_divided_workspace, new params)",
                                    "f5b": {k: list(v) if isinstance(v, tuple) else v for k, v in F5B.items()}},
            "reference_run": spec["reference_run"],
            "guard": {"class": "run_s4b.S4BGuarded", "bases": ["s3_guards.EvalRngGuard", spec["base"]],
                      "records": "evaluate: sac.gen equal; save: sac.gen / torch / cuda / gate_rng / warm_rng / filter_rng equal "
                      "(dsrl_g2.record_saves; W: around the write, after the flush)"},
            "authorisation": {"phase1_request": REQUEST, "phase2_user_auth": USER_AUTH,
                              "phase2_user_auth_sha256": sha(Path(root, USER_AUTH)), "transcript_line": LINE},
            "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: sha(Path(root, c)) for c in CODE},
            "git_status_short_lines": len(git("status", "--short").splitlines()),
            "python": platform.python_version(), "sys_executable": sys.executable,
            **({"actor_dim": 5, "w_sent": "exact zeros [N, 50, 32] at every decision, training and evaluation"
                if arm in ("E", "Eent185") else "frozen Stage 1 deterministic w*(s)"} if spec["act_dim"] == 5 else {}),
            **({"ronly": True} if arm in ("E", "Eent185") else {}),
            **({"stage1": pend(stage1, args.stage1_run)} if spec["kind"] == "stage2" else {}),
            **({"warmup": G2R.WARMUP} if arm == "W" else {}),
            **({"fork": pend(fork, args.fork_run)} if arm in FORK_ARMS else {}),
            **({"gate": "always on"} if arm == "C" else {}),
            **({"filter": G2R.FILTER} if arm == "D" else {}),
            **({"filter": FILTER_LCB05} if arm == "Dlcb05" else {}),
            **extra}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    p.add_argument("--stage1_run")
    p.add_argument("--fork_run")
    p.add_argument("--config_only")
    args = p.parse_args(argv)
    import yaml

    arm, seed, spec = parse(args.name, args.smoke)
    total = total_of(arm, args.smoke, args.total)
    check_run_dir(args.run_dir, args.name, args.smoke)
    run = ROOT / args.run_dir
    s1_dir, w_dir = check_sources(args, arm, seed)
    conds, cpath, csha = eval_conds(args.smoke)
    if args.config_only:
        out = Path(args.config_only)
        assert not out.exists(), f"{out} exists"
        c = vars(args).copy()
        del c["config_only"]
        out.write_text(yaml.safe_dump(config(argparse.Namespace(**c), run.name, arm, seed, total, cpath, csha),
                                      sort_keys=False, allow_unicode=True))
        return
    del args.config_only
    S3.verify_sft()
    run.mkdir(parents=True, exist_ok=False)
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {"name": args.name, "arm_name": arm, "seed": seed, "variant": None if arm == "S1" else "RES_a020",
              "total": total, "smoke": args.smoke, "start": time.time(), "stopped": None}
    if arm == "Dlcb05":
        status.update(exploratory=True, phase1_verdict_2c_train_D_v2=False, excluded_from_phase2b_holm_family=True)
    if arm == "Eent185":
        status.update(dev_exploratory_only=True, excluded_from_blind_eval=True)
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = runner = None
    code = 1
    try:
        sim = M.launch()
        import s3_guards as G
        from f5b_env import make_env_f5b
        import dsrl_g2 as G2
        import dsrl_s5p2 as S5P2
        from t1rl.rl.vla_client import VLAClient

        X = G2.X
        assert X.VARIANTS["RES_a020"] == RES and G2.V == RES5 and S5P2.V_ENT185 == RES_ENT185
        assert X.EPS_STEPS == S3.EPS_STEPS and X.W_DIM == 32
        base = {
            "S1": G2.D.DSRL, "A": G2.dsrl_m6.DSRLM6, "E": G2.RO.DSRLRonly,
            "B": G2.Stage2Prog, "B600": G2.Stage2Prog, "W": G2.Stage2Warmup,
            "C": G2.Stage2NoFilter, "D": G2.Stage2Filter,
            "Dlcb05": S5P2.Stage2FilterLCB05, "Eent185": S5P2.DSRLRonlyEnt185,
        }[arm]
        env_seed = seed + 1000 if arm in FORK_ARMS else seed
        s1_end = end_steps(SMOKE_EVERY if args.smoke else ARMS["S1"]["total"])
        w_end = end_steps(SMOKE_EVERY if args.smoke else FORK_AT)
        env = make_env_f5b(N_ENV, env_seed)
        stage1 = G2.FrozenStage1(s1_dir, s1_end, env.device) if s1_dir else None
        stage1_id = stage1 and stage1.base_id("loaded")
        shared = G2.read_shared(w_dir, w_end, stage1) if w_dir else None
        cfg = config(args, run.name, arm, seed, total, cpath, csha, stage1=stage1 and stage1.source,
                     fork=shared and shared["source"])
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        kw = {"A": {"variant": "RES_a020"}, "W": {"stage1": stage1, "flush_at": total}}.get(
            arm, {"stage1": stage1} if stage1 else {})
        cls = V1.guarded(base, G, rec)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / S3.SFT), str(run / "logs/vla_server.log"))
        runner = cls(env, client, "R0", seed, str(run), device=env.device, **kw)
        rec["save_rng"].clear()
        G2.record_saves(runner, rec)
        if args.smoke and arm != "W":
            runner.warmup = 64
        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == cfg["log_std_init"]).all()
        assert runner.sac.actor.scale == 1.5 and n == spec["act_dim"] == head.out_features // 2
        assert runner.sac.target_entropy == cfg["dsrl"]["target_entropy"] == target_entropy_of(arm)
        assert runner.arm["name"] == "R0"
        if stage1:
            status["stage1"] = dict(stage1.source)
            status["base_id"] = {"stage1": stage1_id}
        if arm in ("S1", "A", "E", "Eent185"):
            status["step0_head"], status["step0_zero_head"] = G2.step0_head(runner)
            assert status["step0_zero_head"], status["step0_head"]
        if shared:
            status["fork"] = G2.load_shared(runner, shared, total)
            actor0 = {k: v.clone() for k, v in runner.sac.actor.state_dict().items()}
        status.update(ready_s=round(time.time() - status["start"], 1), act_dim=n, warmup_decisions=int(runner.warmup),
                      target_entropy=runner.sac.target_entropy, start_env_steps=runner.c["env_steps"])
        put()
        if not (run / "logs/episodes.jsonl").exists():
            (run / "logs/episodes.jsonl").touch()
        every, steps0 = cfg["eval_every"], runner.c["env_steps"]
        t0 = time.time()
        c = runner.run(conds, total, float("inf"), every, every, 0)
        wall = time.time() - t0
        if arm == "W":
            status["warmup"] = runner.verify_warmup()
            G2.read_pair(run, w_end)
        if stage1:
            end = stage1.base_id("end")
            assert all(end[f"{k}_end"] == stage1_id[f"{k}_loaded"] for k in ("actor_sha256", "probe_w_sha256")), \
                "Stage 1 changed"
            status["base_id"]["stage1"].update(end)
            status["stage1"]["unchanged"] = stage1.verify()
        if shared:
            assert G2.ckpt_sha(w_dir) == shared["ckpt_sha"], f"{w_dir}: ckpt files changed during the fork"
            changed = not G2.same_state(actor0, runner.sac.actor.state_dict())
            assert changed and runner.c["n_actor"] > 0, "the fork's actor was not trained"
            crossed = G2.cross_boundary(runner.buf, shared["buffer"]["writes"])
            assert crossed == 0, f"{crossed} transitions cross the fork boundary"
            status["fork"].update(boundary_crossings=crossed, buf_writes_end=runner.buf.writes, ckpt_unchanged=True,
                                  ckpt_files=len(shared["ckpt_sha"]), actor_changed=changed)
        ev = [json.loads(x) for x in (run / "logs/eval.jsonl").read_text().splitlines()]
        status.update(stopped="complete", counters=c, train_wall_s=round(wall, 1),
                      env_steps_per_s_overall=round((c["env_steps"] - steps0) / wall, 1), nonfinite=R5.nonfinite(run),
                      eval_points=[e["eval_point"] for e in ev],
                      eval_wall_s=[round(e["wall_s"], 1) for e in ev],
                      termination_mismatch=sum(e["termination_mismatch"] for e in ev),
                      gpu_memory=subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                                 "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        status["stopped"] = "error"
        traceback.print_exc()
    finally:
        status["s4b"] = {"guard": {k: rec[k] for k in ("class", "base", "mro", "mro_ok", "evaluate_calls")},
                         "save_rng": rec["save_rng"], "smoke": args.smoke}
        status["s4g2"] = {"records": getattr(runner, "s4g2_rec", []), "critic_calls": getattr(runner, "critic_calls", None)}
        status["j6"] = getattr(runner, "j6", {})
        if arm in FILTER_ARMS:
            status["filter"] = dict(getattr(runner, "_filter_decisions", {}))
        status["checkpoints"] = sorted(int(q.stem[5:]) for q in (run / "ckpt").glob("step_*.pt"))
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
