"""Study 6 Module 6A: train single-stage joint model A900_s1..s5 (DSRLM6, RES_a020, total=900,000 steps) from scratch.
Wraps frozen results/study4/gate2/run_s4g2.py unchanged; installs s6_guard.install() first (ZERO whitelist);
binds verified SO-101 URDF into ik3.URDF via urdf_s6.bind_verified_urdf() without modifying frozen ik3.py;
evaluates strictly on f5b_dev_n120.json (never touches any test/test2/test3 set).

Retains BOTH 3-checkpoint evaluation windows for downstream blind test3 comparison:
  - A900_mid: p500k, p550k, p600k
  - A900_end: p800k, p850k, p900k

Usage (repo root):
  Config dry-run (CPU):
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $PY \
        results/study6/train_a900/run_s6a_train.py --name A900_s4 --run_dir runs/study6/train_a900/A900_s4 \
        --kit cache/kit_s6_a900_A900_s4 --config_only /tmp/a900_s4.yaml
  GPU smoke (seed=0, total=10240):
    <lerobot_so101 python> results/study6/common/run_gpu_s6.py s6a_smoke_A900_s0 -- scripts/env_sim.sh python \
        results/study6/train_a900/run_s6a_train.py --name A900_s0 --run_dir runs/study6/train_a900_smoke/A900_s0 \
        --kit cache/kit_s6_a900_smoke --smoke --total 10240
  Formal run (via run_s6a_train.sh + run_gpu_s6.py):
    <lerobot_so101 python> results/study6/common/run_gpu_s6.py s6a_A900_s1 -- scripts/env_sim.sh python \
        results/study6/train_a900/run_s6a_train.py --name A900_s1 --run_dir runs/study6/train_a900/A900_s1 \
        --kit cache/kit_s6_a900_A900_s1
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results/study4/gate2"))
import run_s4g2 as G2R  # noqa: E402  (frozen Study 4 gate-2 runner, unchanged)

S3, R5, V1, M, sha = G2R.S3, G2R.R5, G2R.V1, G2R.M, G2R.sha
F5B = G2R.F5B
D_REL = "results/study6/train_a900"
RUN_ROOT = {False: "runs/study6/train_a900", True: "runs/study6/train_a900_smoke"}
REQUEST = "reviews/S6_request_20261208.md"
DESIGN = "results/study6/DESIGN_s6.md"
EVERY, N_ENV, N_DEV = G2R.EVERY, G2R.N_ENV, G2R.N_DEV
SMOKE_N, SMOKE_EVERY = G2R.SMOKE_N, G2R.SMOKE_EVERY
RES = G2R.RES

ARMS = {
    "A900": {
        "kind": "res",
        "base": "dsrl_m6.DSRLM6",
        "total": 900000,
        "act_dim": 37,
        "seeds": (1, 2, 3, 4, 5),
        "reference_run": "runs/study4/gate2/A_s1/config.yaml",
    },
}

CODE = G2R.CODE + [
    "results/study6/common/s6_guard.py",
    "results/study6/common/urdf_s6.py",
    "results/study6/common/run_gpu_s6.py",
    f"{D_REL}/run_s6a_train.py",
]


def parse(name: str, smoke: bool = False):
    m = re.fullmatch(r"(A900)_s(\d)", name)
    if not m:
        raise ValueError(f"not a Study 6A {'smoke ' if smoke else ''}run name: {name!r}")
    arm, seed = m[1], int(m[2])
    allowed = (0,) if smoke else ARMS[arm]["seeds"]
    if seed not in allowed:
        raise ValueError(f"seed {seed} not allowed for arm {arm} (want {allowed}): {name!r}")
    return arm, seed, ARMS[arm]


def total_of(arm: str, smoke: bool, arg):
    if smoke:
        assert arg == SMOKE_EVERY, f"A900 smoke requires --total {SMOKE_EVERY}, got {arg!r}"
        return arg
    assert arg is None, "--total is only allowed with --smoke"
    return ARMS[arm]["total"]


def check_run_dir(run_dir: str, name: str, smoke: bool) -> Path:
    exp = Path(RUN_ROOT[smoke]) / name
    assert Path(run_dir) == exp, f"refused: --run_dir {run_dir!r} is not {exp}"
    return exp


def target_entropy_of(arm: str) -> float:
    return -0.5 * ARMS[arm]["act_dim"]


def config(args, run_id: str, arm: str, seed: int, total: int, cond_path: str, cond_sha: str, root: Path = ROOT) -> dict:
    import yaml

    spec = ARMS[arm]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    sac = yaml.safe_load(Path(root, "configs/sac.yaml").read_text(encoding="utf-8"))
    files = S3.sft_expected(root)
    params = RES
    over = {"w_dim": spec["act_dim"], "w_scale": params["w_scale"], "target_entropy": params["target_entropy"]}
    if args.smoke:
        over["warmup_decisions"] = 64
    every = SMOKE_EVERY if args.smoke else EVERY
    ec = {"path": cond_path, "sha256": cond_sha, "n": SMOKE_N if args.smoke else N_DEV}
    if not args.smoke:
        ec["sha256_file"] = G2R.DEV_SHA
    return {
        "run_id": run_id,
        "study": "study6",
        "milestone": "S6 module 6A GPU smoke" if args.smoke else "S6 module 6A A900 training run",
        "name": args.name,
        "group": arm,
        "variant": "RES_a020",
        "variant_params": params,
        "arm": "R0",
        "seed": seed,
        "env_seed": seed,
        "total": total,
        "eval_every": every,
        "ckpt_every": every,
        "n_env": N_ENV,
        "args": vars(args),
        "dsrl": {**sac["dsrl"], **over},
        "dsrl_overrides": over,
        "network": sac["network"],
        "log_std_init": sac["dsrl"]["log_std_init"],
        "phi": "zero (R0)",
        "m": "OURS: m = 3 cm * (a_m / w_scale + 1)",
        "eps_steps": S3.EPS_STEPS,
        "sft_ckpt": {
            "path": S3.SFT,
            "model_sha256": files["model.safetensors"],
            "frozen_sha256_file": S3.FROZEN,
            "files": files,
        },
        "eval_conditions": ec,
        "training_conditions": {
            "reset": "f5b_env.make_env_f5b (frozen reset_divided_workspace, new params)",
            "f5b": {k: list(v) if isinstance(v, tuple) else v for k, v in F5B.items()},
        },
        "reference_run": spec["reference_run"],
        "guard": {
            "class": "run_s4b.S4BGuarded",
            "bases": ["s3_guards.EvalRngGuard", spec["base"]],
            "records": "evaluate: sac.gen equal; save: sac.gen / torch / cuda / gate_rng / warm_rng / filter_rng equal "
                       "(dsrl_g2.record_saves; W: around the write, after the flush)",
        },
        "authorisation": {
            "request": REQUEST,
            "request_sha256": sha(Path(root, REQUEST)),
            "design": DESIGN,
            "design_sha256": sha(Path(root, DESIGN)),
        },
        "kit_root": args.kit,
        "head": git("rev-parse", "HEAD"),
        "code_sha256": {c: sha(Path(root, c)) for c in CODE},
        "git_status_short_lines": len(git("status", "--short").splitlines()),
        "python": platform.python_version(),
        "sys_executable": sys.executable,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Study 6 Module 6A: A900 training runner.")
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    p.add_argument("--config_only")
    args = p.parse_args(argv)
    import yaml

    arm, seed, spec = parse(args.name, args.smoke)
    total = total_of(arm, args.smoke, args.total)
    check_run_dir(args.run_dir, args.name, args.smoke)
    run = ROOT / args.run_dir
    conds, cpath, csha = G2R.eval_conds(args.smoke)

    if args.config_only:
        out = Path(args.config_only)
        assert not out.exists(), f"{out} exists"
        c = vars(args).copy()
        del c["config_only"]
        out.write_text(
            yaml.safe_dump(config(argparse.Namespace(**c), run.name, arm, seed, total, cpath, csha),
                           sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return

    del args.config_only
    S3.verify_sft()
    run.mkdir(parents=True, exist_ok=False)
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {
        "name": args.name,
        "arm_name": arm,
        "seed": seed,
        "variant": "RES_a020",
        "total": total,
        "smoke": args.smoke,
        "start": time.time(),
        "stopped": None,
    }
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")  # noqa: E731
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

        urdf_s6.bind_verified_urdf(status)
        put()

        X = G2.X
        assert X.VARIANTS["RES_a020"] == RES and X.EPS_STEPS == S3.EPS_STEPS and X.W_DIM == 32
        env = make_env_f5b(N_ENV, seed)
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert not status["enable_enhanced_determinism"]

        cfg = config(args, run.name, arm, seed, total, cpath, csha)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

        cls = V1.guarded(G2.dsrl_m6.DSRLM6, G, rec)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / S3.SFT), str(run / "logs/vla_server.log"))
        runner = cls(env, client, "R0", seed, str(run), device=env.device, variant="RES_a020")
        rec["save_rng"].clear()
        G2.record_saves(runner, rec)
        if args.smoke:
            runner.warmup = 64

        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == cfg["log_std_init"]).all()
        assert runner.sac.actor.scale == 1.5 and n == spec["act_dim"] == head.out_features // 2
        assert runner.sac.target_entropy == cfg["dsrl"]["target_entropy"] == target_entropy_of(arm)
        assert runner.arm["name"] == "R0"
        status["step0_head"], status["step0_zero_head"] = G2.step0_head(runner)
        assert status["step0_zero_head"], status["step0_head"]
        status.update(
            ready_s=round(time.time() - status["start"], 1),
            act_dim=n,
            warmup_decisions=int(runner.warmup),
            target_entropy=runner.sac.target_entropy,
            start_env_steps=runner.c["env_steps"],
        )
        put()

        if not (run / "logs/episodes.jsonl").exists():
            (run / "logs/episodes.jsonl").touch()
        every, steps0 = cfg["eval_every"], runner.c["env_steps"]
        t0 = time.time()
        c = runner.run(conds, total, float("inf"), every, every, 0)
        wall = time.time() - t0

        ev = [json.loads(x) for x in (run / "logs/eval.jsonl").read_text(encoding="utf-8").splitlines()]
        status.update(
            stopped="complete",
            counters=c,
            train_wall_s=round(wall, 1),
            env_steps_per_s_overall=round((c["env_steps"] - steps0) / wall, 1),
            nonfinite=R5.nonfinite(run),
            eval_points=[e["eval_point"] for e in ev],
            eval_wall_s=[round(e["wall_s"], 1) for e in ev],
            termination_mismatch=sum(e["termination_mismatch"] for e in ev),
            gpu_memory=subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                capture_output=True, text=True,
            ).stdout.strip(),
        )
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        status["stopped"] = "error"
        traceback.print_exc()
    finally:
        status["s4b"] = {
            "guard": {k: rec[k] for k in ("class", "base", "mro", "mro_ok", "evaluate_calls")},
            "save_rng": rec["save_rng"],
            "smoke": args.smoke,
        }
        status["s4g2"] = {"records": getattr(runner, "s4g2_rec", []), "critic_calls": getattr(runner, "critic_calls", None)}
        status["checkpoints"] = sorted(int(q.stem[5:]) for q in (run / "ckpt").glob("step_*.pt"))
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
