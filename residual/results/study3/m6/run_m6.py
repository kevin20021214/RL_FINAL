"""Study 3 M6: one training run (Isaac process, env_isaaclab). reviews/S3_M6_rules_20261123.md section 1,
reviews/S3_M6_request_20261123.md sections 1-3.

= results/study3/m5/run_m5.py (its sequence, SFT checkpoint, development placements and status / config layout) with
dsrl_m6.DSRLM6 and everything else fixed by the run NAME:
  OURS-R0_s<k>, OURS-R2_s<k>  variant OURS      arm R0 / R2  seed k in 1..5  600,000 env steps
  RES-R0_s<k>,  RES-R2_s<k>   variant RES_a020  arm R0 / R2  seed k in 1..5  600,000 env steps
  WIDE2_s0                    variant WIDE      arm R0       seed 0             300,000 env steps (log-std init dsrl_m6)
env seed = run seed; evaluation on the 120 development placements and a checkpoint every 50,000 env steps; 16 envs.
status.json as M5 plus `checkpoints` (the ckpt/step_*.pt steps found at the end).
Smoke mode (--smoke, needs --total <= 5,000): as M5's, warm-up 64 decisions and no evaluation; in addition no
checkpoint before the end (the loop's final save is the only one). Never used for a result.
usage (repo root): <lerobot_so101 python> results/study3/m1_screen/run_gpu.py s3m6_<NAME> -- scripts/env_sim.sh python \
    results/study3/m6/run_m6.py --name <NAME> --run_dir runs/study3/m6/<NAME> --kit cache/kit_s3m6_<name>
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results/study3/m5"))
import run_m5 as R5  # noqa: E402  (sha, nonfinite, CKPT / ARTIFACT / CONDS / CODE; brings screen_m1 as R5.M)

M = R5.M
VARIANT = {"OURS": "OURS", "RES": "RES_a020", "WIDE2": "WIDE"}
EVERY, N_ENV = 50000, 16
CODE = R5.CODE + ["results/study3/m6/run_m6.py", "results/study3/m6/dsrl_m6.py", "configs/arms/R2.yaml"]


F5B_FILE = "results/study4/gate1b_v3/f5b_env.py"


def train_reset_info(kind):
    """config.yaml record of the training reset (--train_reset)."""
    if kind == "study3":
        return "the env's own reset distribution (configs/env.yaml init_distribution f = 4), as study 2"
    sys.path.insert(0, str(ROOT / "results/study4/gate1b_v3"))
    import f5b_env

    return {"reset": "f5b_env.make_env_f5b", "path": F5B_FILE, "sha256": R5.sha(F5B_FILE), "ranges": dict(f5b_env.F5B)}


def make_train_env(D, kind, n_env, seed):
    """D.make_env (study3) or f5b_env.make_env_f5b (f5b); the evaluation sets place every object themselves."""
    if kind == "study3":
        return D.make_env(n_env, seed)
    sys.path.insert(0, str(ROOT / "results/study4/gate1b_v3"))
    from f5b_env import make_env_f5b

    return make_env_f5b(n_env, seed)


RESUME_KEYS = ("name", "group", "variant", "seed", "env_seed", "total", "n_env", "eval_every", "ckpt_every",
               "training_conditions", "dsrl", "log_std_init")


def resume_status(run, args):
    """--resume: the run folder must exist with config.yaml / status.json; -> the existing status, marked resumed."""
    assert run.is_dir() and (run / "config.yaml").is_file() and (run / "status.json").is_file(), f"cannot resume {run}"
    assert not args.smoke, "--resume is for formal runs only"
    status = json.loads((run / "status.json").read_text())
    assert status.get("stopped") != "complete", f"{run} is already complete"
    status.pop("error", None)
    status.update(stopped=None, resume_count=int(status.get("resume_count", 0)) + 1, resume_start=time.time(),
                  resume_kit_root=args.kit)
    return status


def resume_check(run, cfg):
    """The saved config.yaml must equal the requested one on RESUME_KEYS (code hashes may differ: --resume itself)."""
    import yaml

    saved = yaml.safe_load((run / "config.yaml").read_text())
    want = yaml.safe_load(yaml.safe_dump({k: cfg.get(k) for k in RESUME_KEYS}))  # as saved: tuples become lists
    bad = [f"{k}: saved={saved.get(k)!r} requested={want.get(k)!r}" for k in RESUME_KEYS if saved.get(k) != want.get(k)]
    if saved.get("sft_ckpt", {}).get("model_sha256") != cfg["sft_ckpt"]["model_sha256"]:
        bad.append("SFT checkpoint sha differs")
    if bad:
        raise ValueError("resume configuration differs: " + "; ".join(bad))


def resume_load(runner, run, cfg, status):
    """The frozen DSRL.load_latest (newest verified model/replay pair; later log lines are archived), as When-gate's resume."""
    from t1rl.rl.recovery import new_attempt

    attempt = new_attempt(str(run), cfg, resume=True)
    runner.attempt_id, runner.attempt_segment = attempt["attempt_id"], attempt["segment"]
    status.setdefault("resumes", []).append({"start": status["resume_start"], "attempt_id": attempt["attempt_id"],
                                             "checkpoint": runner.load_latest(),
                                             "from_env_steps": int(runner.c["env_steps"])})


def parse(name):
    """NAME -> (group, variant, arm, seed, total); any other name raises."""
    m = re.fullmatch(r"(OURS|RES)-(R0|R2)_s([1-5])|WIDE2_s0", name)
    if not m:
        raise ValueError(f"not an M6 run name: {name!r}")
    if not m[1]:
        return "WIDE2", "WIDE", "R0", 0, 300000
    return f"{m[1]}-{m[2]}", VARIANT[m[1]], m[2], int(m[3]), 600000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    p.add_argument("--resume", action="store_true", help="continue a killed run from its newest checkpoint pair")
    p.add_argument("--train_reset", choices=("study3", "f5b"), default="study3",
                   help="training reset: study3 = env default (f = 4); f5b = results/study4/gate1b_v3/f5b_env.py "
                        "(cup_x 0.83-1.05, wall 0.04-0.14 m; fixed-wall baselines)")
    args = p.parse_args()
    import yaml

    group, variant, arm, seed, total = parse(args.name)
    assert (args.total is None) if not args.smoke else (args.total is not None and args.total <= 5000), \
        "--total only with --smoke, and <= 5,000 steps"
    total = args.total or total
    run = ROOT / args.run_dir
    art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
    assert art["checkpoint_root"] == R5.CKPT and R5.sha(f"{R5.CKPT}/model.safetensors") == art["files"]["model.safetensors"]
    conds = json.loads(Path(ROOT, R5.CONDS).read_text())["conditions"]
    assert len(conds) == 120 and [c["id"] for c in conds] == list(range(120))
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    status = resume_status(run, args) if args.resume else \
        {"variant": variant, "smoke": args.smoke, "start": time.time(), "stopped": None}
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        import dsrl_m6  # imports t1rl.rl.dsrl, which needs the running app (its env config imports Isaac)
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        X = dsrl_m6.X
        v = X.VARIANTS[variant]
        sac = yaml.safe_load(Path(ROOT, "configs/sac.yaml").read_text())
        arm_cfg = yaml.safe_load(Path(ROOT, f"configs/arms/{arm}.yaml").read_text())
        log_std = sac["dsrl"]["log_std_init"] + (dsrl_m6.LOG_STD_SHIFT if variant == "WIDE" else 0.0)
        over = {"w_dim": X.W_DIM + v["extra"], "w_scale": v["w_scale"], "target_entropy": v["target_entropy"],
                **({"warmup_decisions": 64} if args.smoke else {})}
        cfg = {"run_id": run.name, "study": "study3", "milestone": "M6 GPU smoke" if args.smoke else "M6 training run",
               "name": args.name, "group": group, "variant": variant, "variant_params": v, "arm": arm, "seed": seed,
               "env_seed": seed, "total": total, "eval_every": EVERY, "ckpt_every": EVERY, "n_env": N_ENV,
               "args": vars(args), "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over, "network": sac["network"],
               "log_std_init": log_std,
               "phi": {"path": arm_cfg["phi_file"], "sha256": R5.sha(arm_cfg["phi_file"]),
                       "arm_phi_sha256": arm_cfg["phi_sha256"]} if arm == "R2" else "zero (R0)",
               "m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": X.EPS_STEPS,
               "sft_ckpt": {"path": R5.CKPT, "model_sha256": art["files"]["model.safetensors"], "artifact": R5.ARTIFACT},
               "eval_conditions": {"path": R5.CONDS, "sha256": R5.sha(R5.CONDS), "n": 120, "used": not args.smoke},
               "training_conditions": train_reset_info(args.train_reset),
               "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: R5.sha(c) for c in CODE},
               "git_status_short_lines": len(git("status", "--short").splitlines()),
               "python": platform.python_version(), "sys_executable": sys.executable}
        if args.resume:
            resume_check(run, cfg)  # config.yaml stays the original; the new one goes to attempts/<id>/
        else:
            (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = make_train_env(D, args.train_reset, N_ENV, seed)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / R5.CKPT), str(run / "logs/vla_server.log"))
        runner = dsrl_m6.DSRLM6(env, client, arm, seed, str(run), device=env.device, variant=variant)
        if args.smoke:
            runner.warmup = 64
            runner.c["next_eval"] = runner.c["next_ckpt"] = 10 ** 12  # no evaluation; the end's save only
        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == log_std).all()
        assert runner.sac.actor.scale == v["w_scale"] and n == X.W_DIM + v["extra"]
        assert runner.sac.target_entropy == v["target_entropy"] == -0.5 * n and runner.arm["name"] == arm
        if args.resume:
            resume_load(runner, run, cfg, status)
        status.update(ready_s=round(time.time() - status["start"], 1), act_dim=n, warmup_decisions=int(runner.warmup))
        put()
        t0 = time.time()
        c = runner.run(conds, total, float("inf"), EVERY, EVERY, 0)
        wall = time.time() - t0
        ev = [json.loads(x) for x in (run / "logs/eval.jsonl").read_text().splitlines()] \
            if (run / "logs/eval.jsonl").exists() else []
        status.update(stopped="complete", counters=c, train_wall_s=round(wall, 1),
                      env_steps_per_s_overall=round(c["env_steps"] / wall, 1), nonfinite=R5.nonfinite(run),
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
        status["checkpoints"] = sorted(int(q.stem[5:]) for q in (run / "ckpt").glob("step_*.pt"))
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
