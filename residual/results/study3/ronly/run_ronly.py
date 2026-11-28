"""Study 3 RONLY: one training run (Isaac process, env_isaaclab). reviews/S3_RONLY_request_20261124.md sections 1-3.

= results/study3/m6/run_m6.py's sequence (SFT checkpoint, 120 development placements, evaluation and checkpoint every
50,000 env steps, 16 envs, status.json / config.yaml layout) with dsrl_ronly.DSRLRonly; run_m6.main itself cannot be
reused because it builds the actor size and target entropy from dsrl_x.VARIANTS. Names:
  RONLY-R0_s<k>   k in 1, 2, 3; arm R0, seed k, env seed k, 600,000 env steps.
config.yaml = RES-R0's keys (variant RES_a020, so the P0 / M5 / M6 analysis code reads it unchanged) with
variant_params.target_entropy, dsrl.target_entropy, dsrl.w_dim, dsrl_overrides -2.5 / 5, plus the markers ronly,
actor_dim, w_sent, request (config_diff.py lists every difference against a RES-R0 config.yaml).
Smoke mode (--smoke, needs --total <= 5,000): as run_m6.py's (warm-up 64 decisions, no evaluation, one save at the end).
usage (repo root): <lerobot_so101 python> results/study3/m6/run_gpu_rd.py s3m6_<NAME> -- scripts/env_sim.sh python \
    results/study3/ronly/run_ronly.py --name <NAME> --run_dir runs/study3/ronly/<NAME> --kit cache/kit_s3ronly_<name>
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
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import run_m6 as R6  # noqa: E402  (EVERY, N_ENV, CODE; R6.R5: sha, nonfinite, CKPT / ARTIFACT / CONDS; R6.M: screen_m1)

R5, M = R6.R5, R6.M
GROUP, VARIANT, R_DIM, TOTAL = "RONLY-R0", "RES_a020", 5, 600000
REQUEST = "reviews/S3_RONLY_request_20261124.md"
CODE = R6.CODE + ["results/study3/ronly/run_ronly.py", "results/study3/ronly/dsrl_ronly.py"]


def parse(name):
    """NAME -> seed; any other name raises."""
    m = re.fullmatch(r"RONLY-R0_s([123])", name)
    if not m:
        raise ValueError(f"not a RONLY run name: {name!r}")
    return int(m[1])


def config(args, run_id, seed, total):
    """config.yaml of a RONLY run: run_m6.py's keys and order; values from dsrl_ronly.V / OVERRIDES' numbers."""
    import yaml

    sac = yaml.safe_load(Path(ROOT, "configs/sac.yaml").read_text())
    art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    v = {"extra": R_DIM, "w_scale": 1.5, "alpha": 0.2, "target_entropy": -0.5 * R_DIM}  # = dsrl_ronly.V (asserted in main)
    over = {"w_dim": R_DIM, "w_scale": v["w_scale"], "target_entropy": v["target_entropy"],
            **({"warmup_decisions": 64} if args.smoke else {})}
    return {"run_id": run_id, "study": "study3", "milestone": "RONLY GPU smoke" if args.smoke else "RONLY training run",
            "name": args.name, "group": GROUP, "variant": VARIANT, "variant_params": v, "arm": "R0", "seed": seed,
            "env_seed": seed, "total": total, "eval_every": R6.EVERY, "ckpt_every": R6.EVERY, "n_env": R6.N_ENV,
            "args": vars(args), "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over, "network": sac["network"],
            "log_std_init": sac["dsrl"]["log_std_init"], "phi": "zero (R0)",
            "m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": 100000,
            "sft_ckpt": {"path": R5.CKPT, "model_sha256": art["files"]["model.safetensors"], "artifact": R5.ARTIFACT},
            "eval_conditions": {"path": R5.CONDS, "sha256": R5.sha(R5.CONDS), "n": 120, "used": not args.smoke},
            "training_conditions": "the env's own reset distribution (configs/env.yaml init_distribution f = 4), as study 2",
            "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: R5.sha(c) for c in CODE},
            "git_status_short_lines": len(git("status", "--short").splitlines()),
            "python": platform.python_version(), "sys_executable": sys.executable,
            "ronly": True, "actor_dim": R_DIM,
            "w_sent": "exact zeros [N, 50, 32] at every decision, training and evaluation",
            "request": {"path": REQUEST, "sha256": R5.sha(REQUEST)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    args = p.parse_args()
    import yaml

    seed = parse(args.name)
    assert (args.total is None) if not args.smoke else (args.total is not None and args.total <= 5000), \
        "--total only with --smoke, and <= 5,000 steps"
    total = args.total or TOTAL
    run = ROOT / args.run_dir
    art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
    assert art["checkpoint_root"] == R5.CKPT and R5.sha(f"{R5.CKPT}/model.safetensors") == art["files"]["model.safetensors"]
    conds = json.loads(Path(ROOT, R5.CONDS).read_text())["conditions"]
    assert len(conds) == 120 and [c["id"] for c in conds] == list(range(120))
    run.mkdir(parents=True, exist_ok=False)
    status = {"variant": VARIANT, "group": GROUP, "smoke": args.smoke, "start": time.time(), "stopped": None}
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        sys.path.insert(0, str(HERE))
        import dsrl_ronly  # imports t1rl.rl.dsrl, which needs the running app
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        cfg = config(args, run.name, seed, total)
        assert cfg["variant_params"] == dsrl_ronly.V and {k: cfg["dsrl_overrides"][k] for k in dsrl_ronly.OVERRIDES} \
            == dsrl_ronly.OVERRIDES and cfg["eps_steps"] == dsrl_ronly.X.EPS_STEPS
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = D.make_env(R6.N_ENV, seed)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / R5.CKPT), str(run / "logs/vla_server.log"))
        runner = dsrl_ronly.DSRLRonly(env, client, "R0", seed, str(run), device=env.device)
        if args.smoke:
            runner.warmup = 64
            runner.c["next_eval"] = runner.c["next_ckpt"] = 10 ** 12  # no evaluation; the end's save only
        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == cfg["log_std_init"]).all()
        assert runner.sac.actor.scale == 1.5 and n == R_DIM == head.out_features // 2
        assert runner.sac.target_entropy == -2.5 == -0.5 * n and runner.arm["name"] == "R0"
        status.update(ready_s=round(time.time() - status["start"], 1), act_dim=n, warmup_decisions=int(runner.warmup),
                      target_entropy=runner.sac.target_entropy)
        put()
        t0 = time.time()
        c = runner.run(conds, total, float("inf"), R6.EVERY, R6.EVERY, 0)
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
