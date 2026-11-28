"""Study 3 CHUNK: one training run (Isaac process, env_isaaclab) = results/study3/ronly/run_ronly.py's sequence (copied;
that file is not touched) with dsrl_chunk.DSRLChunk. Names (seed 1 only, 600,000 env steps, arm R0, env seed 1):
  CHUNK80-R0_s1   actor 80 = 16 x 5 per-step corrections   (「完全自由版」)
  CHUNKLIN-R0_s1  actor 10 = start[5], end[5], linear in t (「平滑版」)
Decision (session c18c8ac2 transcript line 18251, the user, verbatim): 「排在後面」, replying to the proposal at line 18243
(two chunked-residual versions, 1 seed each, 600k steps, after the current GPU chain); the request at line ~18239:
「可以做一個每16步看一次 一次吐接下來16步的修正量」.
config.yaml = run_ronly.config's keys and values (RONLY-R0_s1's) with: group CHUNK80-R0 / CHUNKLIN-R0, milestone, variant
= the mode, variant_params.extra / target_entropy, dsrl.w_dim / target_entropy, dsrl_overrides.w_dim / target_entropy,
actor_dim (80 / 10), code_sha256 + the chunk files, and chunk.* (base, mode, mapping, critic action, decision).
config_diff_chunk.py lists every difference against runs/study3/ronly/RONLY-R0_s1/config.yaml.
Locked reading: see dsrl_chunk.py's docstring (far lift summed over 500k / 550k / 600k >= 36/180).
Smoke mode (--smoke, needs --total <= 5,000): warm-up 64 decisions, no evaluation, one save at the end (as RONLY).
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py s3chunk_<NAME> -- scripts/env_sim.sh python \
    results/study3/chunk/run_chunk.py --name <NAME> --run_dir runs/study3/chunk/<NAME> --kit cache/kit_s3chunk_<name>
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
sys.path.insert(0, str(ROOT / "results/study3/ronly"))
sys.path.insert(0, str(HERE))
import run_ronly as RR  # noqa: E402
from chunk_map import DIMS  # noqa: E402

R6, R5, M = RR.R6, RR.R5, RR.M
TOTAL = RR.TOTAL
CHUNK_CODE = [f"results/study3/chunk/{f}.py" for f in ("run_chunk", "dsrl_chunk", "chunk_map")]
DECISION = {"session": "c18c8ac2", "line": 18251, "quote": "排在後面", "proposal_line": 18243,
            "proposal": "two chunked-residual versions, 1 seed each, 600k steps, after the current GPU chain",
            "request_line": "~18239", "request_quote": "可以做一個每16步看一次 一次吐接下來16步的修正量"}
MAPPING = {"CHUNK80": "完全自由版: a [N, 80] step-major (a[:, 5 t + j] = step t, joint j); r = a / 1.5 as [N, 16, 5]",
           "CHUNKLIN": "平滑版: a [N, 10] = (start[5], end[5]); r[t] = (1 - t / 15) start / 1.5 + (t / 15) end / 1.5, t = 0..15"}


def parse(name):
    """NAME -> mode; any other name raises."""
    m = re.fullmatch(r"(CHUNK80|CHUNKLIN)-R0_s1", name)
    if not m:
        raise ValueError(f"not a CHUNK run name: {name!r}")
    return m[1]


def config(args, run_id, mode, total):
    cfg = RR.config(args, run_id, 1, total)
    dim, te = DIMS[mode], -0.5 * DIMS[mode]
    cfg.update(group=f"{mode}-R0", milestone="CHUNK GPU smoke" if args.smoke else "CHUNK training run", variant=mode)
    cfg["variant_params"].update(extra=dim, target_entropy=te)
    for k in ("dsrl", "dsrl_overrides"):
        cfg[k].update(w_dim=dim, target_entropy=te)
    cfg["actor_dim"] = dim
    cfg["code_sha256"].update({c: R5.sha(c) for c in CHUNK_CODE})
    cfg["chunk"] = {"base": "RONLY-R0_s1", "mode": mode, "mapping": MAPPING[mode],
                    "executed": "joints 0-4 of target t (0..15) = raw[t] + 0.20 r[t]; gripper and targets 16.. untouched",
                    "critic_action": f"the actor's {dim} numbers (zeros where the gate left the residual off)",
                    "gate": "RONLY's: one draw per env per 16-step chunk, gate_rng [seed, 5], eps = min(1, env_steps / 100000)",
                    "decision": DECISION}
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    args = p.parse_args()
    import yaml

    mode = parse(args.name)
    assert (args.total is None) if not args.smoke else (args.total is not None and args.total <= 5000), \
        "--total only with --smoke, and <= 5,000 steps"
    total = args.total or TOTAL
    run = ROOT / args.run_dir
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

        cfg = config(args, run.name, mode, total)
        dim = DIMS[mode]
        assert dsrl_chunk.DIMS is DIMS and cfg["eps_steps"] == dsrl_chunk.X.EPS_STEPS
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = D.make_env(R6.N_ENV, 1)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / R5.CKPT), str(run / "logs/vla_server.log"))
        runner = dsrl_chunk.DSRLChunk(env, client, "R0", 1, str(run), device=env.device, variant=mode)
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
