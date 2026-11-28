"""Study 3 M4/M5: one short run (Isaac process, env_isaaclab). TRAINING job: only after the reviewer's deployment
decision is in reviews/ (the smoke mode below is the one exception the request allows).

= scripts/run_dsrl.py's sequence without the study-1/2 guards that do not apply (frozen-commit gate, E_wide, the locked
strong SFT): launch (the screens' isolation, results/study3/m1_screen/screen_m1.launch, a fresh Kit copy) -> the frozen
make_env (16 envs, the study-2 training condition distribution f = 4) -> VLA server on the weak SFT 010000 ->
dsrl_x.DSRLX (variant) -> the frozen DSRL.run(conds = the 120 development placements, total, eval_every, ckpt_every).
Writes config.yaml before the environment is built and status.json at the end (counters, wall time, steps/s, NaN / Inf
scan of logs/train.jsonl, evaluation points, termination mismatches).
Smoke mode (--smoke): no evaluation at all (the request: training conditions only) and warm-up 64 decisions instead
of 2,000, so that the few thousand steps include SAC updates (2,000 warm-up decisions = 32,000 steps would leave a
5,000-step smoke without a single update). Never used for a result.
usage (repo root): <lerobot_so101 python> results/study3/m1_screen/run_gpu.py <name> -- scripts/env_sim.sh python \
    results/study3/m5/run_m5.py --variant OURS --run_dir runs/study3/m5/OURS_s0 --kit cache/kit_s3m5_ours
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))
import screen_m1 as M  # noqa: E402  (launch with the fresh Kit copy, read-only GPU lock, shutdown)

CKPT = "results/study2/jobs/s1_sft_n10/training/checkpoints/010000/pretrained_model"
ARTIFACT = "results/study2/artifacts/selected_weak_sft.json"
CONDS = "results/study3/m5/dev_conds.json"
CODE = ["results/study3/m5/run_m5.py", "results/study3/m5/dsrl_x.py", "results/study3/m5/dev_conds.json",
        "results/study3/m1_screen/screen_m1.py", "results/study3/m1_screen/ik3.py", "src/t1rl/rl/dsrl.py",
        "src/t1rl/rl/sac.py", "src/t1rl/rl/buffer.py", "configs/sac.yaml", "configs/arms/R0.yaml", "configs/env.yaml"]


def sha(p):
    return hashlib.sha256(Path(ROOT, p).read_bytes()).hexdigest()


def nonfinite(run):
    """Count non-finite numbers in the training / stability logs (the health check's NaN / Inf line)."""
    bad = 0
    for name in ("train", "stability", "m5_train", "eval"):
        p = run / "logs" / f"{name}.jsonl"
        for line in p.read_text().splitlines() if p.exists() else []:
            bad += sum(isinstance(v, float) and not math.isfinite(v) for v in json.loads(line).values())
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--total", type=int, default=300000)
    p.add_argument("--eval_every", type=int, default=50000)
    p.add_argument("--ckpt_every", type=int, default=100000)
    p.add_argument("--n_env", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    import yaml

    assert args.smoke or (args.total, args.eval_every, args.n_env, args.seed) == (300000, 50000, 16, 0)
    assert not args.smoke or args.total <= 5000
    run = ROOT / args.run_dir
    art = json.loads(Path(ROOT, ARTIFACT).read_text())
    assert art["checkpoint_root"] == CKPT and sha(f"{CKPT}/model.safetensors") == art["files"]["model.safetensors"]
    conds = json.loads(Path(ROOT, CONDS).read_text())["conditions"]
    assert len(conds) == 120 and [c["id"] for c in conds] == list(range(120))
    run.mkdir(parents=True, exist_ok=False)
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    status = {"variant": args.variant, "smoke": args.smoke, "start": time.time(), "stopped": None}
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        import dsrl_x  # imports t1rl.rl.dsrl, which needs the running app (its env config imports Isaac)
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        v = dsrl_x.VARIANTS[args.variant]
        sac = yaml.safe_load(Path(ROOT, "configs/sac.yaml").read_text())
        over = {"w_dim": dsrl_x.W_DIM + v["extra"], "w_scale": v["w_scale"], "target_entropy": v["target_entropy"],
                **({"warmup_decisions": 64} if args.smoke else {})}
        cfg = {"run_id": run.name, "study": "study3", "milestone": "M5 GPU smoke" if args.smoke else "M5 short run",
               "variant": args.variant, "variant_params": v, "arm": "R0", "seed": args.seed, "args": vars(args),
               "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over, "network": sac["network"],
               "m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": dsrl_x.EPS_STEPS,
               "sft_ckpt": {"path": CKPT, "model_sha256": art["files"]["model.safetensors"], "artifact": ARTIFACT},
               "eval_conditions": {"path": CONDS, "sha256": sha(CONDS), "n": 120, "used": not args.smoke},
               "training_conditions": "the env's own reset distribution (configs/env.yaml init_distribution f = 4), "
                                      "as study 2",
               "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: sha(c) for c in CODE},
               "git_status_short_lines": len(git("status", "--short").splitlines()),
               "python": platform.python_version(), "sys_executable": sys.executable}
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = D.make_env(args.n_env, args.seed)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / CKPT), str(run / "logs/vla_server.log"))
        runner = dsrl_x.DSRLX(env, client, "R0", args.seed, str(run), device=env.device, variant=args.variant)
        if args.smoke:
            runner.warmup = 64
            runner.c["next_eval"] = 10 ** 12  # no evaluation in the smoke
        head = runner.sac.actor.head
        assert not head.weight.any() and not head.bias[:runner.sac.actor.head.out_features // 2].any()
        assert runner.sac.actor.scale == v["w_scale"] and runner.buf.w.shape[1] == dsrl_x.W_DIM + v["extra"]
        assert runner.sac.target_entropy == v["target_entropy"] == -0.5 * runner.buf.w.shape[1]
        status.update(ready_s=round(time.time() - status["start"], 1), act_dim=int(runner.buf.w.shape[1]),
                      warmup_decisions=int(runner.warmup))
        put()
        t0 = time.time()
        c = runner.run(conds, args.total, float("inf"), args.eval_every, args.ckpt_every, 0)
        wall = time.time() - t0
        ev = [json.loads(x) for x in (run / "logs/eval.jsonl").read_text().splitlines()] \
            if (run / "logs/eval.jsonl").exists() else []
        status.update(stopped="complete", counters=c, train_wall_s=round(wall, 1),
                      env_steps_per_s_overall=round(c["env_steps"] / wall, 1), nonfinite=nonfinite(run),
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
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
