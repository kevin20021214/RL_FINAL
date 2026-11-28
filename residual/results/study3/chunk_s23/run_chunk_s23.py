"""Study 3 CHUNK s2 / s3: one training run of CHUNKLIN-R0_s<k> (k = 1, 2, 3; only s2 and s3 are trained, s1 exists).
= results/study3/chunk/run_chunk.py's main (copied; that file is not touched) with the one change the user allowed: the
seed k comes from the name and goes where run_chunk.py has the literal 1 (config seed / env_seed, D.make_env(16, k),
DSRLChunk(..., "R0", k, ...), so gate_rng [k, 5]). Same class (dsrl_chunk.DSRLChunk, variant CHUNKLIN), 600,000 steps,
16 envs, R0, evaluation and checkpoint every 50,000 steps, same evaluate RNG behaviour.
Decision (the user, 2026-11-28, verbatim, rule 1's first sentence): 「實作一致性：CHUNKLIN-R0_s2、s3 沿用與 s1 完全相同的
DSRLChunk 訓練類別與設定（只換 seed，不另外改 evaluate RNG 行為，維持 3 個 seed 完全同碼；...）」.
config.yaml = run_chunk.config (CHUNKLIN) with seed / env_seed = k and code_sha256 + this file;
config_diff_chunk_s23.py lists every difference against runs/study3/chunk/CHUNKLIN-R0_s1/config.yaml.
Smoke mode (--smoke, --total <= 5,000): as run_chunk.py. --config_only <yaml>: write the main-run config.yaml (no Isaac,
no run dir; for config_diff_chunk_s23.py and prerun_numeric_check.py before the launch) and exit.
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py s3chunk_<NAME> -- scripts/env_sim.sh python \
    results/study3/chunk_s23/run_chunk_s23.py --name <NAME> --run_dir runs/study3/chunk/<NAME> --kit cache/kit_s3chunk_<name>
"""
import argparse
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study3/chunk"))
import run_chunk as RC  # noqa: E402  (puts results/study3/ronly on the path)
from chunk_map import CHUNKLIN, DIMS  # noqa: E402

RR, R6, R5, M, TOTAL = RC.RR, RC.R6, RC.R5, RC.M, RC.TOTAL
THIS = "results/study3/chunk_s23/run_chunk_s23.py"


def parse(name):
    """CHUNKLIN-R0_s<k> -> k (1, 2, 3); any other name raises."""
    m = re.fullmatch(r"CHUNKLIN-R0_s([123])", name)
    if not m:
        raise ValueError(f"not a CHUNKLIN run name: {name!r}")
    return int(m[1])


def config(args, run_id, seed, total):
    cfg = RC.config(args, run_id, CHUNKLIN, total)
    assert (cfg["seed"], cfg["env_seed"]) == (1, 1)  # run_chunk's literal seed: the only thing replaced
    cfg.update(seed=seed, env_seed=seed)
    cfg["code_sha256"][THIS] = R5.sha(THIS)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    p.add_argument("--config_only")
    args = p.parse_args()
    import yaml

    seed, mode = parse(args.name), CHUNKLIN
    assert (args.total is None) if not args.smoke else (args.total is not None and args.total <= 5000), \
        "--total only with --smoke, and <= 5,000 steps"
    total = args.total or TOTAL
    run = ROOT / args.run_dir
    if args.config_only:
        out = Path(args.config_only)
        assert not out.exists(), f"{out} exists"
        c = vars(args).copy()
        del c["config_only"]  # the launched run's args have no config_only key
        out.write_text(yaml.safe_dump(config(argparse.Namespace(**c), run.name, seed, total), sort_keys=False,
                                      allow_unicode=True))
        return
    del args.config_only
    art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
    assert art["checkpoint_root"] == R5.CKPT and R5.sha(f"{R5.CKPT}/model.safetensors") == art["files"]["model.safetensors"]
    conds = json.loads(Path(ROOT, R5.CONDS).read_text())["conditions"]
    assert len(conds) == 120 and [c["id"] for c in conds] == list(range(120))
    run.mkdir(parents=True, exist_ok=False)
    status = {"variant": mode, "group": f"{mode}-R0", "smoke": args.smoke, "start": time.time(), "stopped": None}
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        import dsrl_chunk  # imports t1rl.rl.dsrl, which needs the running app
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        cfg = config(args, run.name, seed, total)
        dim = DIMS[mode]
        assert dsrl_chunk.DIMS is DIMS and cfg["eps_steps"] == dsrl_chunk.X.EPS_STEPS
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = D.make_env(R6.N_ENV, seed)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / R5.CKPT), str(run / "logs/vla_server.log"))
        runner = dsrl_chunk.DSRLChunk(env, client, "R0", seed, str(run), device=env.device, variant=mode)
        if args.smoke:
            runner.warmup = 64
            runner.c["next_eval"] = runner.c["next_ckpt"] = 10 ** 12  # no evaluation; the end's save only
        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == cfg["log_std_init"]).all()
        assert runner.sac.actor.scale == 1.5 and n == dim == head.out_features // 2
        assert runner.sac.target_entropy == -0.5 * dim == cfg["dsrl"]["target_entropy"] and runner.arm["name"] == "R0"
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
