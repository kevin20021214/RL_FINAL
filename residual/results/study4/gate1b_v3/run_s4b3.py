"""Study 4 gate 1 stage 1B-v3: one calibration training run (Isaac process, one GPU job). reports/S4_gate1b_v3_design_20261203.md
section 4; the user's authorisation reviews/S4_gate1b_v3_request_20261203.md section 二 (transcript line 15819).

= results/study4/gate1b_v2/run_s4b2.py (not touched) with F5-BRIDGE and the 10-cell calib set; that is
results/study4/gate1b/run_s4b.py (accepted 1B-v1; not touched; its guarded / rng_states / same are IMPORTED) with:
  S4-1B3-DSRL-s0  runner base: the frozen t1rl.rl.dsrl.DSRL, no dsrl_overrides (= study 2 DSRL-R0); 300,000 env steps
  S4-1B3-RES-s0   runner base: results/study3/m6/dsrl_m6.DSRLM6, variant RES_a020 (= RES-R0); 600,000 env steps
  both: arm R0, seed 0, env seed 0, 16 envs, env = f5b_env.make_env_f5b(16, 0) (F5-BRIDGE reset), evaluation and checkpoint
  every 50,000 env steps (and step 0).
  SFT base checkpoints/sft_locked (not run_m5's 10-demo CKPT): before anything (no run dir, no app) every file listed under
  "checkpoints/sft_locked/" in configs/frozen_sha256.json (9) is hashed and must match, and that list's model.safetensors
  entry must be the pinned SFT_MODEL_SHA256; VLAClient(ROOT / checkpoints/sft_locked). config.yaml sft_ckpt = {path,
  model_sha256, frozen_sha256_file, files {name: sha256}}.
  Evaluation set: results/study4/gate1b_v3/conds/f5b_calib_n100.json, sha256 = the value under its path key in
  conds/f5b_calib_sha256.json (else refused); 100 conditions, ids strictly increasing (candidate ids, not assumed 0-99),
  10 per cell (f5b_env.CELLS; 30 zone "inner" + 70 "outer"). --smoke: the first 10 of conds_smoke/f5b_smoke_candidates.json
  (20 conditions, ids 0-19; the first 10 = cells 0-9, one each, asserted; reviews/S4_gate1b_v3_smoke_decision_20261203.md).
  Every condition used: its "cell" key = cell(cup_x) and its "zone" = that cell's zone (else refused). cell(x) = the strict
  cell over the explicit 10-row table f5b_env.CELLS: ValueError for x in the bridge (0.89, 0.91) or outside [0.83, 1.05]
  (reviews/S4_gate1b_v3_design_decision_20261203.md item 1); it is applied to the condition file's own full-precision cup_x
  (the dicts read from the file, i.e. joined by id), never to rounded values. Extra keys ("cell", "zone", "same_pose_ok")
  are ignored by the runner: evaluate reads c["id"] and t1rl.data.conditions.state_arrays reads joint_offset / cup_x /
  wall_y / cup_clearance / wall_height.
  --config_only before the calib file exists: eval_conditions.sha256 null (a run without --config_only refuses).
Runner class = run_s4b.S4BGuarded(EvalRngGuard, base) from run_s4b.guarded (EvalRngGuard first; evaluate records sac.gen
before / after; save records sac.gen, torch CPU / CUDA, gate_rng (RES) before / after; the zone generator entry is always
None here: F5-BRIDGE draws no extra stream).
status.json / config.yaml layout = run_s4b's ("s4b" block kept so the layout matches 1B-v1).
--smoke: --total <= 10,240 (640 steps per env > the 592-step episode limit, so every env ends an episode before the
last evaluation; smoke decision item 1); warm-up 64; eval_every = ckpt_every = --total. Never a result.
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py s4b3_<dsrl|res>_s0 -- scripts/env_sim.sh python \
    results/study4/gate1b_v3/run_s4b3.py --name <NAME> --run_dir runs/study4/gate1b_v3/<NAME> --kit cache/kit_s4b3_<lower NAME>
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "results/study4/gate1b", HERE, ROOT / "results/study3/common", ROOT / "results/study3/m6",
           ROOT / "results/study3/m5"):
    sys.path.insert(0, str(_p))
import run_m5 as R5  # noqa: E402
import run_s4b as V1  # noqa: E402  (1B-v1, unchanged: guarded, rng_states, same, RES_PARAMS, EPS_STEPS)
from f5b_env import CELLS, F5B, cell_of  # noqa: E402

M = R5.M
D = "results/study4/gate1b_v3"
THIS = f"{D}/run_s4b3.py"
GUARDS = "results/study3/common/s3_guards.py"
CALIB = f"{D}/conds/f5b_calib_n100.json"
CALIB_SHA = f"{D}/conds/f5b_calib_sha256.json"
SMOKE_FILE = f"{D}/conds_smoke/f5b_smoke_candidates.json"
SFT = "checkpoints/sft_locked"
FROZEN = "configs/frozen_sha256.json"
SFT_MODEL_SHA256 = "f913c0b09aad2727756bc2d0174a02ed57e232c6d575986c9ab94774a1e658cd"
REQUEST = "reviews/S4_gate1b_v3_request_20261203.md"
REQUEST_QUOTED_SHA256 = "9d5ce28efab1c9f9d3c7777dc98ea0a3b15908f7b408d1c8c309e56b1185a48f"
LINE = 15819
EVERY, N_ENV, SEED, SMOKE_N, SMOKE_MAX = 50000, 16, 0, 10, 10240
RES_PARAMS, EPS_STEPS = V1.RES_PARAMS, V1.EPS_STEPS
NAMES = {
    "S4-1B3-DSRL-s0": {"group": "S4-1B3-DSRL", "kind": "dsrl", "base": "t1rl.rl.dsrl.DSRL", "variant": None, "total": 300000,
                       "act_dim": 32, "target_entropy": -16.0, "final": (200000, 250000, 300000),
                       "reference_run": "results/study2/jobs/s2_dsrl_R0_s1/run/config.yaml"},
    "S4-1B3-RES-s0": {"group": "S4-1B3-RES", "kind": "res", "base": "dsrl_m6.DSRLM6", "variant": "RES_a020", "total": 600000,
                      "act_dim": 37, "target_entropy": -18.5, "final": (500000, 550000, 600000),
                      "reference_run": "runs/study3/m6/RES-R0_s1/config.yaml"},
}
CODE = R5.CODE + ["results/study3/m6/run_m6.py", "results/study3/m6/dsrl_m6.py", "configs/arms/R2.yaml",  # = run_m6.CODE
                  THIS, f"{D}/f5b_env.py", GUARDS, "results/study4/gate1b/run_s4b.py", "src/t1rl/envs/mdp/events.py",
                  "src/t1rl/envs/t1_env_cfg.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(name):
    """NAME -> its NAMES entry; any other name raises."""
    if name not in NAMES:
        raise ValueError(f"not a stage-1B-v3 run name: {name!r} (one of {list(NAMES)})")
    return NAMES[name]


def sft_expected(root=ROOT):
    """{file name: sha256} of the 9 sft_locked entries in configs/frozen_sha256.json (model entry = the pinned value)."""
    fz = json.loads(Path(root, FROZEN).read_text())
    files = {k[len(SFT) + 1:]: v for k, v in fz.items() if k.startswith(SFT + "/")}
    assert len(files) == 9, f"{FROZEN}: {len(files)} {SFT} entries, not 9"
    assert files.get("model.safetensors") == SFT_MODEL_SHA256, f"{FROZEN}: model.safetensors entry is not the pinned sha256"
    return files


def verify_sft(root=ROOT):
    """Hash every sft_locked file against frozen_sha256.json; refuses on any difference."""
    files = sft_expected(root)
    bad = [f for f, h in files.items() if not Path(root, SFT, f).is_file() or sha(Path(root, SFT, f)) != h]
    assert not bad, f"{SFT}: files differ from {FROZEN}: {bad}"
    return files


def calib_sha(root=ROOT):
    """sha256 of the calib file, refused unless = the sha256 file's value under its path key."""
    h = sha(Path(root, CALIB))
    assert h == json.loads(Path(root, CALIB_SHA).read_text()).get(CALIB), f"{CALIB}: sha256 differs from {CALIB_SHA}"
    return h


def cell(x):
    """index of the CELLS row holding x; ValueError in the bridge (0.89, 0.91) or outside [0.83, 1.05]."""
    i = cell_of(x)
    if i is None:
        raise ValueError(f"cup_x {x!r} is in no cell (bridge (0.89, 0.91) or outside [0.83, 1.05])")
    return i


def cells_ok(conds, path):
    """every condition's "cell" = cell(cup_x) (full precision, from the file) and its "zone" = that cell's zone; else
    refused (AssertionError; ValueError from cell() for a cup_x in no cell)."""
    bad = [c["id"] for c in conds if c["cell"] != cell(c["cup_x"]) or c["zone"] != CELLS[c["cell"]][3]]
    assert not bad, f"{path}: cell / zone differs from cup_x for ids {bad}"


def eval_conds(smoke, root=ROOT):
    """-> (conditions, path, sha256). Main: the calib file (sha checked, 100 = 10 per cell = 30 inner + 70 outer, ids
    increasing); smoke: the first 10 of the smoke candidates (20, ids 0-19; cells 0-9 one each). Both: cell / zone =
    cup_x's."""
    if smoke:
        conds = json.loads(Path(root, SMOKE_FILE).read_text())["conditions"]
        assert [c["id"] for c in conds] == list(range(20)), f"{SMOKE_FILE}: ids are not 0-19"
        cells_ok(conds[:SMOKE_N], SMOKE_FILE)
        assert [c["cell"] for c in conds[:SMOKE_N]] == list(range(10)), f"{SMOKE_FILE}: the first 10 are not cells 0-9"
        return conds[:SMOKE_N], SMOKE_FILE, sha(Path(root, SMOKE_FILE))
    h = calib_sha(root)
    conds = json.loads(Path(root, CALIB).read_text())["conditions"]
    ids = [c["id"] for c in conds]
    assert len(conds) == 100 and all(a < b for a, b in zip(ids, ids[1:])), f"{CALIB}: not 100 conditions in id order"
    cells_ok(conds, CALIB)
    cell = [c["cell"] for c in conds]
    assert all(cell.count(i) == 10 for i in range(10)), f"{CALIB}: not 10 conditions per cell"
    z = [c["zone"] for c in conds]
    assert z.count("inner") == 30 and z.count("outer") == 70, f"{CALIB}: not 30 inner + 70 outer"
    return conds, CALIB, h


def config(args, run_id, spec, total, cond_path, cond_sha, root=ROOT):
    import yaml

    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    sac = yaml.safe_load(Path(root, "configs/sac.yaml").read_text())
    files = sft_expected(root)
    res = spec["kind"] == "res"
    over = {"w_dim": 32 + RES_PARAMS["extra"], "w_scale": RES_PARAMS["w_scale"],
            "target_entropy": RES_PARAMS["target_entropy"]} if res else {}
    over.update({"warmup_decisions": 64} if args.smoke else {})
    every = total if args.smoke else EVERY
    ec = {"path": cond_path, "sha256": cond_sha, "n": SMOKE_N if args.smoke else 100}
    if not args.smoke:
        ec["sha256_file"] = CALIB_SHA
    return {"run_id": run_id, "study": "study4",
            "milestone": "S4 gate 1B-v3 GPU smoke" if args.smoke else "S4 gate 1B-v3 training run",
            "name": args.name, "group": spec["group"], "variant": spec["variant"], "variant_params": RES_PARAMS if res else None,
            "arm": "R0", "seed": SEED, "env_seed": SEED, "total": total, "eval_every": every, "ckpt_every": every,
            "n_env": N_ENV, "args": vars(args), "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over,
            "network": sac["network"], "log_std_init": sac["dsrl"]["log_std_init"], "phi": "zero (R0)",
            **({"m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": EPS_STEPS} if res else {}),
            "sft_ckpt": {"path": SFT, "model_sha256": files["model.safetensors"], "frozen_sha256_file": FROZEN, "files": files},
            "eval_conditions": ec,
            "training_conditions": {"reset": "f5b_env.make_env_f5b (frozen reset_divided_workspace, new params)",
                                    "f5b": {k: list(v) if isinstance(v, tuple) else v for k, v in F5B.items()}},
            "reference_run": spec["reference_run"],
            "guard": {"class": "run_s4b.S4BGuarded", "bases": ["s3_guards.EvalRngGuard", spec["base"]],
                      "records": "evaluate: sac.gen equal; save: sac.gen / torch / cuda / gate_rng equal"},
            "authorisation": {"request": REQUEST, "quoted_part_sha256": REQUEST_QUOTED_SHA256, "transcript_line": LINE},
            "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: sha(Path(root, c)) for c in CODE},
            "git_status_short_lines": len(git("status", "--short").splitlines()),
            "python": platform.python_version(), "sys_executable": sys.executable}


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
    assert (args.total is None) if not args.smoke else (args.total is not None and args.total <= SMOKE_MAX), \
        "--total only with --smoke, and <= 10,240 steps"
    total = args.total or spec["total"]
    run = ROOT / args.run_dir
    if args.config_only:
        out = Path(args.config_only)
        assert not out.exists(), f"{out} exists"
        pending = not args.smoke and not (ROOT / CALIB).exists()
        _, cpath, csha = (None, CALIB, None) if pending else eval_conds(args.smoke)
        c = vars(args).copy()
        del c["config_only"]  # the launched run's args have no config_only key
        out.write_text(yaml.safe_dump(config(argparse.Namespace(**c), run.name, spec, total, cpath, csha), sort_keys=False,
                                      allow_unicode=True))
        return
    del args.config_only
    verify_sft()
    conds, cpath, csha = eval_conds(args.smoke)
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
        from f5b_env import make_env_f5b
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        if spec["kind"] == "res":
            import dsrl_m6

            X = dsrl_m6.X
            assert X.VARIANTS[spec["variant"]] == RES_PARAMS and X.EPS_STEPS == EPS_STEPS and X.W_DIM == 32
            base, kw = dsrl_m6.DSRLM6, {"variant": spec["variant"]}
        else:
            base, kw = D.DSRL, {}
        cls = V1.guarded(base, G, rec)
        cfg = config(args, run.name, spec, total, cpath, csha)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = make_env_f5b(N_ENV, SEED)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(ROOT / SFT), str(run / "logs/vla_server.log"))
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
