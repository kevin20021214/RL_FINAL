"""Study 4 gate 1 stage 1B: one calibration training run (Isaac process, one GPU job). reports/S4_gate1b_design_20261203.md
section 2; the user's authorisation reviews/S4_gate1b_request_20261203.md section 二 (transcript line 13520).

= results/study3/m6/run_m6.py's main (its sequence, SFT checkpoint check, config.yaml / status.json layout, asserts; that file
is not touched) with these changes, fixed by the NAME:
  S4-1B-DSRL-s0  runner base: the frozen t1rl.rl.dsrl.DSRL, no dsrl_overrides (= study 2 DSRL-R0,
                 results/study2/jobs/s2_dsrl_R0_s1/run/config.yaml): w 32, scale 1.5, target entropy -16; 300,000 env steps
  S4-1B-RES-s0   runner base: results/study3/m6/dsrl_m6.DSRLM6, variant RES_a020 (= RES-R0, runs/study3/m6/RES-R0_s1/
                 config.yaml): 37 dims, alpha 0.20 rad, target entropy -18.5; 600,000 env steps
  both: arm R0, seed 0, env seed 0, 16 envs, env = c3far_env.make_env_c3far(16, 0) (C3 FAR training reset), evaluation and
  checkpoint every 50,000 env steps on results/study4/gate1a/conds/C3_frozen_n100.json (sha256 asserted = frozen_sha256.json's
  C3 entry; 100 conditions, ids 0-99).
Runner class = S4BGuarded(EvalRngGuard, base) (guarded(); EvalRngGuard = results/study3/common/s3_guards.py unchanged, FIRST
in the bases; built after M.launch because importing t1rl.rl.dsrl needs the app). Its constructor asserts that evaluate
resolves to EvalRngGuard.evaluate (else refuses) and binds two instance recorders:
  evaluate  sac.gen state before vs after each call -> {tag, env_steps, gen_state_equal}   (eval_s4a.py's recorder)
  save      before vs after each call: sac.gen, torch CPU RNG, torch CUDA RNGs (if CUDA), gate_rng (RES), the C3 FAR zone
            generator -> {env_steps, all_equal, differ}  (the reviewer's reply 20261203_072800 item 2: shown, not assumed)
status.json = run_m6's + name / total + "s4b" {guard {class, base, mro, mro_ok, evaluate_calls}, save_rng, smoke}.
config.yaml = run_m6's + training_conditions (C3FAR, make_env), eval_conditions {path, sha256, n}, reference_run, guard,
authorisation, code_sha256 incl. this file, c3far_env.py, s3_guards.py and the C3 file. The RES variant parameters and
EPS_STEPS are written here as constants (dsrl_x needs the app) and asserted = dsrl_x's after the launch.
--smoke: --total <= 5,000 required; warm-up 64 decisions; eval_every = ckpt_every = --total (evaluations at 0 and at the
end, a checkpoint at the end; the loop's first save at 256 steps also happens, as in every run); evaluation on the first 4
conditions of the C3 file. Never a result.
--config_only <path>: write the config.yaml the run would write (same function, no app, no run dir) and exit; every field
is there (none needs the app).
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py s4b_<dsrl|res>_s0 -- scripts/env_sim.sh python \
    results/study4/gate1b/run_s4b.py --name <NAME> --run_dir runs/study4/gate1b/<NAME> --kit cache/kit_s4b_<lower NAME>
"""
import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (HERE, ROOT / "results/study3/common", ROOT / "results/study3/m6", ROOT / "results/study3/m5"):
    sys.path.insert(0, str(_p))
import run_m5 as R5  # noqa: E402  (sha, nonfinite, CKPT / ARTIFACT / CODE; brings screen_m1 as R5.M)
from c3far_env import C3FAR  # noqa: E402

M = R5.M
D = "results/study4/gate1b"
THIS = f"{D}/run_s4b.py"
GUARDS = "results/study3/common/s3_guards.py"
CONDS = "results/study4/gate1a/conds/C3_frozen_n100.json"
FROZEN_SHA = "results/study4/gate1a/conds/frozen_sha256.json"
REQUEST = "reviews/S4_gate1b_request_20261203.md"
REQUEST_QUOTED_SHA256 = "dabbfefaf234ab4185446cdbd315e30d3121366db65e06c0f198064d1df2bf66"
LINE = 13520
EVERY, N_ENV, SEED, SMOKE_CONDS = 50000, 16, 0, 4
RES_PARAMS = {"extra": 5, "w_scale": 1.5, "alpha": 0.2, "target_entropy": -18.5}  # = dsrl_x.VARIANTS["RES_a020"] (asserted)
EPS_STEPS = 100000  # = dsrl_x.EPS_STEPS (asserted)
NAMES = {
    "S4-1B-DSRL-s0": {"group": "S4-1B-DSRL", "kind": "dsrl", "base": "t1rl.rl.dsrl.DSRL", "variant": None, "total": 300000,
                      "act_dim": 32, "target_entropy": -16.0, "final": (200000, 250000, 300000),
                      "reference_run": "results/study2/jobs/s2_dsrl_R0_s1/run/config.yaml"},
    "S4-1B-RES-s0": {"group": "S4-1B-RES", "kind": "res", "base": "dsrl_m6.DSRLM6", "variant": "RES_a020", "total": 600000,
                     "act_dim": 37, "target_entropy": -18.5, "final": (500000, 550000, 600000),
                     "reference_run": "runs/study3/m6/RES-R0_s1/config.yaml"},
}
CODE = R5.CODE + ["results/study3/m6/run_m6.py", "results/study3/m6/dsrl_m6.py", "configs/arms/R2.yaml",  # = run_m6.CODE
                  THIS, f"{D}/c3far_env.py", GUARDS, CONDS, "src/t1rl/envs/mdp/events.py", "src/t1rl/envs/t1_env_cfg.py"]


def parse(name):
    """NAME -> its NAMES entry; any other name raises."""
    if name not in NAMES:
        raise ValueError(f"not a stage-1B run name: {name!r} (one of {list(NAMES)})")
    return NAMES[name]


def eval_conds(smoke, root=ROOT):
    """The C3 frozen conditions (sha256 = frozen_sha256.json's, ids 0-99); smoke: the first 4."""
    h = R5.sha(Path(root, CONDS))
    assert h == json.loads(Path(root, FROZEN_SHA).read_text())[CONDS], f"{CONDS}: sha256 differs from {FROZEN_SHA}"
    conds = json.loads(Path(root, CONDS).read_text())["conditions"]
    assert [c["id"] for c in conds] == list(range(100)), "C3 file: ids are not 0-99"
    return (conds[:SMOKE_CONDS] if smoke else conds), h


def config(args, run_id, spec, total, cond_sha):
    import yaml

    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    sac = yaml.safe_load(Path(ROOT, "configs/sac.yaml").read_text())
    art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
    res = spec["kind"] == "res"
    over = {"w_dim": 32 + RES_PARAMS["extra"], "w_scale": RES_PARAMS["w_scale"],
            "target_entropy": RES_PARAMS["target_entropy"]} if res else {}
    over.update({"warmup_decisions": 64} if args.smoke else {})
    every = total if args.smoke else EVERY
    cfg = {"run_id": run_id, "study": "study4", "milestone": "S4 gate 1B GPU smoke" if args.smoke else "S4 gate 1B training run",
           "name": args.name, "group": spec["group"], "variant": spec["variant"], "variant_params": RES_PARAMS if res else None,
           "arm": "R0", "seed": SEED, "env_seed": SEED, "total": total, "eval_every": every, "ckpt_every": every,
           "n_env": N_ENV, "args": vars(args), "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over,
           "network": sac["network"], "log_std_init": sac["dsrl"]["log_std_init"], "phi": "zero (R0)",
           **({"m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": EPS_STEPS} if res else {}),
           "sft_ckpt": {"path": R5.CKPT, "model_sha256": art["files"]["model.safetensors"], "artifact": R5.ARTIFACT},
           "eval_conditions": {"path": CONDS, "sha256": cond_sha, "n": SMOKE_CONDS if args.smoke else 100},
           "training_conditions": {"reset": "c3far_env.make_env_c3far", "c3far": {k: list(v) if isinstance(v, tuple) else v
                                                                                 for k, v in C3FAR.items()}},
           "reference_run": spec["reference_run"],
           "guard": {"class": "run_s4b.S4BGuarded", "bases": ["s3_guards.EvalRngGuard", spec["base"]],
                     "records": "evaluate: sac.gen equal; save: sac.gen / torch / cuda / gate_rng / zone generator equal"},
           "authorisation": {"request": REQUEST, "quoted_part_sha256": REQUEST_QUOTED_SHA256, "transcript_line": LINE},
           "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: R5.sha(c) for c in CODE},
           "git_status_short_lines": len(git("status", "--short").splitlines()),
           "python": platform.python_version(), "sys_executable": sys.executable}
    return cfg


def rng_states(runner):
    """Every random stream the training loop draws from (compared around save())."""
    import torch

    gate = getattr(runner, "gate_rng", None)
    zone = getattr(runner.env, "c3far_zone_gen", None)
    return {"sac_gen": runner.sac.gen.get_state(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "gate_rng": gate.bit_generator.state if gate is not None else None,
            "zone_gen": zone.get_state() if zone is not None else None}


def same(a, b):
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def guarded(base, G, rec):
    """base with G.EvalRngGuard first; evaluate() and save() calls recorded in rec (module docstring)."""
    import torch

    class S4BGuarded(G.EvalRngGuard, base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            cls = type(self)
            owner = next(c for c in cls.__mro__ if "evaluate" in c.__dict__)
            rec["mro_ok"] = owner is G.EvalRngGuard and cls.evaluate is G.EvalRngGuard.evaluate \
                and cls.__mro__[1:3] == (G.EvalRngGuard, base)
            assert rec["mro_ok"], f"{cls.__name__}.evaluate resolves to {owner.__name__}, not EvalRngGuard"
            guarded_evaluate, base_save = cls.evaluate, cls.save

            def evaluate(conds, tag):
                before, es = self.sac.gen.get_state(), self.c["env_steps"]
                try:
                    return guarded_evaluate(self, conds, tag)
                finally:
                    rec["evaluate_calls"].append({"tag": tag, "env_steps": es,
                                                  "gen_state_equal": bool(torch.equal(before, self.sac.gen.get_state()))})

            # Expected to hold: D.DSRL.save only reads state dicts, sac.gen.get_state() and the buffer tensors, and writes
            # them with torch.save (recovery.save_checkpoint_pair); none of that draws a random number.
            def save():
                before = rng_states(self)
                try:
                    return base_save(self)
                finally:
                    after = rng_states(self)
                    differ = [k for k in before if not same(before[k], after[k])]
                    rec["save_rng"].append({"env_steps": self.c["env_steps"], "all_equal": not differ, "differ": differ})

            self.evaluate, self.save = evaluate, save  # instance attributes: the class's methods stay as they are

    rec.update({"class": f"run_s4b.{S4BGuarded.__name__}", "base": f"{base.__module__}.{base.__name__}",
                "mro": [f"{c.__module__}.{c.__name__}" for c in S4BGuarded.__mro__]})
    return S4BGuarded


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    p.add_argument("--config_only")
    args = p.parse_args(argv)
    import yaml

    spec = parse(args.name)
    assert (args.total is None) if not args.smoke else (args.total is not None and args.total <= 5000), \
        "--total only with --smoke, and <= 5,000 steps"
    total = args.total or spec["total"]
    run = ROOT / args.run_dir
    conds, cond_sha = eval_conds(args.smoke)
    if args.config_only:
        out = Path(args.config_only)
        assert not out.exists(), f"{out} exists"
        c = vars(args).copy()
        del c["config_only"]  # the launched run's args have no config_only key
        out.write_text(yaml.safe_dump(config(argparse.Namespace(**c), run.name, spec, total, cond_sha), sort_keys=False,
                                      allow_unicode=True))
        return
    del args.config_only
    art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
    assert art["checkpoint_root"] == R5.CKPT and R5.sha(f"{R5.CKPT}/model.safetensors") == art["files"]["model.safetensors"]
    run.mkdir(parents=True, exist_ok=False)
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {"name": args.name, "variant": spec["variant"], "total": total, "smoke": args.smoke, "start": time.time(),
              "stopped": None}
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        import s3_guards as G
        from c3far_env import make_env_c3far
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        if spec["kind"] == "res":
            import dsrl_m6

            X = dsrl_m6.X
            assert X.VARIANTS[spec["variant"]] == RES_PARAMS and X.EPS_STEPS == EPS_STEPS and X.W_DIM == 32
            base, kw = dsrl_m6.DSRLM6, {"variant": spec["variant"]}
        else:
            base, kw = D.DSRL, {}
        cls = guarded(base, G, rec)
        cfg = config(args, run.name, spec, total, cond_sha)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = make_env_c3far(N_ENV, SEED)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / R5.CKPT), str(run / "logs/vla_server.log"))
        runner = cls(env, client, "R0", SEED, str(run), device=env.device, **kw)
        if args.smoke:
            runner.warmup = 64
        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == cfg["log_std_init"]).all()
        assert runner.sac.actor.scale == 1.5 and n == spec["act_dim"] == head.out_features // 2
        assert runner.sac.target_entropy == spec["target_entropy"] == -0.5 * n and runner.arm["name"] == "R0"
        status.update(ready_s=round(time.time() - status["start"], 1), act_dim=n, warmup_decisions=int(runner.warmup),
                      target_entropy=runner.sac.target_entropy)
        put()
        every = cfg["eval_every"]
        t0 = time.time()
        c = runner.run(conds, total, float("inf"), every, every, 0)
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
        status["s4b"] = {"guard": {k: rec[k] for k in ("class", "base", "mro", "mro_ok", "evaluate_calls")},
                         "save_rng": rec["save_rng"], "smoke": args.smoke}
        status["checkpoints"] = sorted(int(q.stem[5:]) for q in (run / "ckpt").glob("step_*.pt"))
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
