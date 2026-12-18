"""Study 4 gate 2: one run (Isaac process, one GPU job). reports/S4_gate2_design_20261203.md sections 1-6; the user's
authorisation reviews/S4_gate2_request_20261203.md (transcript line 17420: code, tests and short smokes only; the formal
3-seed runs need a later authorisation, which run_s4g2.sh's receipt check enforces).

= results/study4/gate1b_v3/run_s4b3.py (not touched; its verify_sft / sft_expected / cells_ok / eval_conds and run_s4b.guarded
are IMPORTED) with the gate-2 arms. NAME = <arm>_s<k>, k = 1-3 (--smoke: k = 0 only):
  S1  frozen t1rl.rl.dsrl.DSRL, 300,000 steps               A  dsrl_m6.DSRLM6 (RES_a020), 600,000
  E   dsrl_ronly.DSRLRonly (w = 0), 600,000                 B  dsrl_g2.Stage2Prog, 300,000
  W   dsrl_g2.Stage2Warmup, 50,000 (ends at 50,176)         C / D  dsrl_g2.Stage2NoFilter / Stage2Filter, from W's 50,176 to
                                                            300,000 (local steps)
  all: arm R0, seed k, env = f5b_env.make_env_f5b(16, env seed), env seed k (C, D: 1000 + k); evaluation and checkpoint every
  50,000 steps and step 0 (C, D: 100,000, 150,000, ...). SFT base checkpoints/sft_locked (9 files verified).
  B, W, C, D: --stage1_run <dir of S1_s<k>>; C, D: also --fork_run <dir of W_s<k>> (directly under runs/study4/gate2, smoke:
  runs/study4/gate2_smoke; the W / S1 of the same k). Both are read only; re-hashed at the end (refused if changed).
Evaluation set: results/study4/conds/f5b_dev_n120.json, sha256 = results/study4/conds/f5b_frozen_sha256.json's entry; 120
conditions in id order, 12 per cell, 36 inner + 84 outer, cell / zone = cup_x's. Any path whose basename contains
"f5b_test" is refused. --smoke: run_s4b3's smoke set (the first 10 of f5b_smoke_candidates.json); --total 10,240
(C, D: 20,480, from W's 10,240); warm-up 64 (not W: it has its own rule); eval_every = ckpt_every = 10,240. Never a result.
C / D continue W's counters as saved (next_eval = next_ckpt = 100,000; smoke 20,480); total >= next_eval is asserted.
--total 300000 without --smoke: E only, the pre-registered cut of the E tail (reviews/S4_gate2_design_decision_20261203.md
addition 6; cut_register.json must hold the seed; config.yaml cut_tail: true).
logs/episodes.jsonl is created empty if missing before runner.run (the frozen phi_window opens it unchecked).
status.json / config.yaml = run_s4b3's plus the blocks stage1 / fork / warmup / filter / s4g2 / j6, base_id and step0_head (reviews/S4_gate2_J8_decision_20261203.md).
--config_only <path>: the config.yaml the run would write (no app, no run dir; the stage1 / fork dirs need not exist: the
blocks say "pending").
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py s4g2_s<k>_<arm> -- scripts/env_sim.sh python \
    results/study4/gate2/run_s4g2.py --name <NAME> --run_dir runs/study4/gate2/<NAME> --kit cache/kit_s4g2_<NAME> [--stage1_run
    <dir>] [--fork_run <dir>]
"""
import argparse
import json
import platform
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "results/study3/ronly", ROOT / "results/study4/gate1b_v3", HERE):
    sys.path.insert(0, str(_p))
import run_s4b3 as S3  # noqa: E402  (1B-v3, unchanged; puts gate1b, common, m6 and m5 on sys.path)
from f5b_env import F5B  # noqa: E402

R5, V1, M, sha = S3.R5, S3.V1, S3.M, S3.sha
D = "results/study4/gate2"
DEV = "results/study4/conds/f5b_dev_n120.json"
DEV_SHA = "results/study4/conds/f5b_frozen_sha256.json"
REQUEST = "reviews/S4_gate2_request_20261203.md"
REQUEST_QUOTED_SHA256 = "349ecb9931fb62d0c838752f70ebabd5eb40de0e0b15e2943bafe94a5be9e705"
LINE = 17420
EVERY, N_ENV, N_DEV, FORK_AT = 50000, 16, 120, 50000
SMOKE_N, SMOKE_EVERY, CUT_TOTAL = S3.SMOKE_N, 10240, 300000
CUT_REGISTER = f"{D}/cut_register.json"
RES, RES5 = S3.RES_PARAMS, {**S3.RES_PARAMS, "target_entropy": -2.5}  # RES5 = dsrl_ronly.V (asserted in main)
R_M6, R_RONLY = "runs/study3/m6/RES-R0_s1/config.yaml", "runs/study3/ronly/RONLY-R0_s1/config.yaml"
R_S2, R_B = "results/study2/jobs/s2_dsrl_R0_s1/run/config.yaml", f"{D}/prerun_config_B_s1.yaml"
ARMS = {
    "S1": {"kind": "dsrl", "base": "t1rl.rl.dsrl.DSRL", "total": 300000, "act_dim": 32, "reference_run": R_S2},
    "W": {"kind": "stage2", "base": "dsrl_g2.Stage2Warmup", "total": 50000, "act_dim": 5, "reference_run": R_B},
    "C": {"kind": "stage2", "base": "dsrl_g2.Stage2NoFilter", "total": 300000, "act_dim": 5, "reference_run": R_B},
    "D": {"kind": "stage2", "base": "dsrl_g2.Stage2Filter", "total": 300000, "act_dim": 5, "reference_run": R_B},
    "B": {"kind": "stage2", "base": "dsrl_g2.Stage2Prog", "total": 300000, "act_dim": 5, "reference_run": R_RONLY},
    "A": {"kind": "res", "base": "dsrl_m6.DSRLM6", "total": 600000, "act_dim": 37, "reference_run": R_M6},
    "E": {"kind": "ronly", "base": "dsrl_ronly.DSRLRonly", "total": 600000, "act_dim": 5, "reference_run": R_RONLY}}
ORDER = tuple(ARMS)  # the registered seed-block order
CODE_REF = R5.CODE + ["results/study3/m6/run_m6.py", "results/study3/m6/dsrl_m6.py", "configs/arms/R2.yaml",
                      "results/study3/ronly/run_ronly.py", "results/study3/ronly/dsrl_ronly.py"]  # = run_ronly.CODE
CODE = CODE_REF + [f"{D}/run_s4g2.py", f"{D}/dsrl_g2.py", S3.THIS, f"{S3.D}/f5b_env.py", S3.GUARDS,
                   "results/study4/gate1b/run_s4b.py", "src/t1rl/envs/mdp/events.py", "src/t1rl/envs/t1_env_cfg.py",
                   "src/t1rl/rl/recovery.py"]
WARMUP = {"episode_coin_p": 0.5, "warm_rng": "default_rng([seed, 50])", "updates": "critic only, valid() >= 256",
          "flush": "the last chunk's new rows, critic only, before the save at the fork point"}
FILTER = {"p_force": 0.10, "filter_rng": "default_rng([seed, 90])", "rule": "forced or A_mean > 0, training decisions only"}


def parse(name, smoke=False):
    """NAME -> (arm, seed, ARMS entry); any other name raises. Smoke: seed 0 only; else 1-3."""
    m = re.fullmatch(r"(S1|W|C|D|B|A|E)_s(\d)", name)
    if not m or int(m[2]) not in ((0,) if smoke else (1, 2, 3)):
        raise ValueError(f"not a gate-2 {'smoke ' if smoke else ''}run name: {name!r}")
    return m[1], int(m[2]), ARMS[m[1]]


def smoke_total(arm):
    return 2 * SMOKE_EVERY if arm in "CD" else SMOKE_EVERY


def cut_registered(seed, root=ROOT):
    p = Path(root, CUT_REGISTER)
    return p.exists() and any(r["seed"] == seed for r in json.loads(p.read_text()))


def total_of(arm, seed, smoke, arg, root=ROOT):
    """the run's total env steps; refuses any other --total."""
    if smoke:
        assert arg == smoke_total(arm), f"the {arm} smoke needs --total {smoke_total(arm)}"
        return arg
    if arg is not None:
        assert arm == "E" and arg == CUT_TOTAL, "--total without --smoke: only E, only 300000"
        assert cut_registered(seed, root), f"seed {seed} is not in {CUT_REGISTER}"
        return arg
    return ARMS[arm]["total"]


def end_steps(total):
    """env_steps at the first 256-step boundary >= total (300,000 -> 300,032; 50,000 -> 50,176)."""
    return -(-total // 256) * 256


def refuse_test(path):
    assert "f5b_test" not in Path(path).name, f"refused: {path} (a held-out condition file)"
    return path


def eval_conds(smoke, root=ROOT, path=DEV):
    """-> (conditions, path, sha256), all checks of the module docstring."""
    refuse_test(path)
    if smoke:
        refuse_test(S3.SMOKE_FILE)
        return S3.eval_conds(True, root)
    h = sha(Path(root, path))
    assert h == json.loads(Path(root, DEV_SHA).read_text()).get(path), f"{path}: sha256 differs from {DEV_SHA}"
    conds = json.loads(Path(root, path).read_text())["conditions"]
    ids = [c["id"] for c in conds]
    assert len(conds) == N_DEV and all(a < b for a, b in zip(ids, ids[1:])), f"{path}: not {N_DEV} conditions in id order"
    S3.cells_ok(conds, path)
    cell, z = [c["cell"] for c in conds], [c["zone"] for c in conds]
    assert all(cell.count(i) == 12 for i in range(10)), f"{path}: not 12 conditions per cell"
    assert z.count("inner") == 36 and z.count("outer") == 84, f"{path}: not 36 inner + 84 outer"
    return conds, path, h


def source_run(arg, want, smoke):
    """a --stage1_run / --fork_run path: exactly runs/study4/gate2[_smoke]/<want>."""
    exp = Path(f"runs/study4/gate2{'_smoke' if smoke else ''}") / want
    assert arg is not None and Path(arg) == exp, f"refused: {arg!r} is not {exp}"
    return ROOT / exp


def check_sources(args, arm, seed):
    """-> (stage1 run dir or None, fork run dir or None) of the arm, asserted."""
    s1 = source_run(args.stage1_run, f"S1_s{seed}", args.smoke) if ARMS[arm]["kind"] == "stage2" else None
    w = source_run(args.fork_run, f"W_s{seed}", args.smoke) if arm in "CD" else None
    assert (args.stage1_run is None) == (s1 is None) and (args.fork_run is None) == (w is None), \
        f"arm {arm}: --stage1_run / --fork_run not for this arm"
    return s1, w


def config(args, run_id, arm, seed, total, cond_path, cond_sha, root=ROOT, stage1=None, fork=None):
    import yaml

    spec = ARMS[arm]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    sac = yaml.safe_load(Path(root, "configs/sac.yaml").read_text())
    files = S3.sft_expected(root)
    params = {"dsrl": None, "res": RES}.get(spec["kind"], RES5)
    over = {} if params is None else {"w_dim": spec["act_dim"], "w_scale": params["w_scale"],
                                      "target_entropy": params["target_entropy"]}
    over.update({"warmup_decisions": 64} if args.smoke and arm != "W" else {})
    every = SMOKE_EVERY if args.smoke else EVERY
    ec = {"path": cond_path, "sha256": cond_sha, "n": SMOKE_N if args.smoke else N_DEV}
    if not args.smoke:
        ec["sha256_file"] = DEV_SHA
    pend = lambda src, d: src or {"run_dir": d, "source": "pending"}  # noqa: E731
    return {"run_id": run_id, "study": "study4",
            "milestone": "S4 gate 2 GPU smoke" if args.smoke else "S4 gate 2 training run", "name": args.name, "group": arm,
            "variant": None if params is None else "RES_a020", "variant_params": params, "arm": "R0", "seed": seed,
            "env_seed": seed + 1000 if arm in "CD" else seed, "total": total, "eval_every": every, "ckpt_every": every,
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
            "authorisation": {"request": REQUEST, "quoted_part_sha256": REQUEST_QUOTED_SHA256, "transcript_line": LINE},
            "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: sha(Path(root, c)) for c in CODE},
            "git_status_short_lines": len(git("status", "--short").splitlines()),
            "python": platform.python_version(), "sys_executable": sys.executable,
            **({"actor_dim": 5, "w_sent": "exact zeros [N, 50, 32] at every decision, training and evaluation"
                if arm == "E" else "frozen Stage 1 deterministic w*(s)"} if spec["act_dim"] == 5 else {}),
            **({"ronly": True} if arm == "E" else {}),
            **({"stage1": pend(stage1, args.stage1_run)} if spec["kind"] == "stage2" else {}),
            **({"warmup": WARMUP} if arm == "W" else {}), **({"fork": pend(fork, args.fork_run)} if arm in "CD" else {}),
            **({"gate": "always on"} if arm == "C" else {}), **({"cut_tail": True} if total == CUT_TOTAL and arm == "E" else {}), **({"filter": FILTER} if arm == "D" else {})}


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
    total = total_of(arm, seed, args.smoke, args.total)
    run = ROOT / args.run_dir
    s1_dir, w_dir = check_sources(args, arm, seed)
    conds, cpath, csha = eval_conds(args.smoke)
    if args.config_only:
        out = Path(args.config_only)
        assert not out.exists(), f"{out} exists"
        c = vars(args).copy()
        del c["config_only"]  # the launched run's args have no config_only key
        out.write_text(yaml.safe_dump(config(argparse.Namespace(**c), run.name, arm, seed, total, cpath, csha),
                                      sort_keys=False, allow_unicode=True))
        return
    del args.config_only
    S3.verify_sft()
    run.mkdir(parents=True, exist_ok=False)
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {"name": args.name, "arm_name": arm, "seed": seed, "variant": None if arm == "S1" else "RES_a020", "total": total,
              "smoke": args.smoke, "start": time.time(), "stopped": None, "cut_tail": arm == "E" and not args.smoke and total == CUT_TOTAL}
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
        from t1rl.rl.vla_client import VLAClient

        X = G2.X
        assert X.VARIANTS["RES_a020"] == RES and G2.V == RES5 and X.EPS_STEPS == S3.EPS_STEPS and X.W_DIM == 32
        base = {"S1": G2.D.DSRL, "A": G2.dsrl_m6.DSRLM6, "E": G2.RO.DSRLRonly, "B": G2.Stage2Prog, "W": G2.Stage2Warmup,
                "C": G2.Stage2NoFilter, "D": G2.Stage2Filter}[arm]
        env_seed = seed + 1000 if arm in "CD" else seed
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
        assert runner.sac.target_entropy == cfg["dsrl"]["target_entropy"] == -0.5 * n and runner.arm["name"] == "R0"
        if stage1:
            status["stage1"] = dict(stage1.source)
            status["base_id"] = {"stage1": stage1_id}
        if arm in ("S1", "A", "E"):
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
        if arm in "WCD":
            end = stage1.base_id("end")
            assert all(end[f"{k}_end"] == stage1_id[f"{k}_loaded"] for k in ("actor_sha256", "probe_w_sha256")), "Stage 1 changed"
            status["base_id"]["stage1"].update(end)
        if stage1:
            status["stage1"]["unchanged"] = stage1.verify()
        if shared:
            assert G2.ckpt_sha(w_dir) == shared["ckpt_sha"], f"{w_dir}: ckpt files changed during the fork"
            changed = not G2.same_state(actor0, runner.sac.actor.state_dict())
            assert changed and runner.c["n_actor"] > 0, "the fork's actor was not trained"
            crossed = G2.cross_boundary(runner.buf, shared["buffer"]["writes"])
            assert crossed == 0, f"{crossed} transitions cross the fork boundary"
            status["fork"].update(boundary_crossings=crossed, buf_writes_end=runner.buf.writes, ckpt_unchanged=True, ckpt_files=len(shared["ckpt_sha"]), actor_changed=changed)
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
        if arm == "D":
            status["filter"] = dict(getattr(runner, "_filter_decisions", {}))
        status["checkpoints"] = sorted(int(q.stem[5:]) for q in (run / "ckpt").glob("step_*.pt"))
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
