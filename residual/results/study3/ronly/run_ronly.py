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
import faulthandler
import json
import os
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

GATES = {
    "progressive": {"group": "RONLY-R0", "prefix": "RONLY-R0", "mode": None, "threshold": None},
    "critic-value": {"group": "RONLY-QADV-R0", "prefix": "RONLY-QADV-R0", "mode": "value", "threshold": 0.0},
    "critic-value-pretrained": {
        "group": "RONLY-QADV-PTC1M-R0", "prefix": "RONLY-QADV-PTC1M-R0", "mode": "value",
        "threshold": 0.0, "requires_critic_init": True,
    },
    "critic-value-frozen-score": {
        "group": "RONLY-QADV-FSC1M-R0", "prefix": "RONLY-QADV-FSC1M-R0", "mode": "value",
        "threshold": 0.0, "requires_critic_init": True, "separate_scoring_critic": True,
    },
    "critic-value-target-floor": {
        "group": "RONLY-QADV-FLOOR020-R0", "prefix": "RONLY-QADV-FLOOR020-R0", "mode": "value",
        "threshold": 0.0, "score_source": "target", "handoff_steps": 100000, "coverage_floor": 0.20,
    },
    "critic-lcb-target-floor": {
        "group": "RONLY-DCP-LCB050-FLOOR020-R0", "prefix": "RONLY-DCP-LCB050-FLOOR020-R0", "mode": "lcb",
        "threshold": 0.0, "beta": 0.5, "score_source": "target", "handoff_steps": 100000,
        "coverage_floor": 0.20,
    },
    "critic-lcb100-target-floor": {
        "group": "RONLY-DCP-LCB100-FLOOR020-R0", "prefix": "RONLY-DCP-LCB100-FLOOR020-R0", "mode": "lcb",
        "threshold": 0.0, "beta": 1.0, "score_source": "target", "handoff_steps": 100000,
        "coverage_floor": 0.20,
    },
    "critic-uncertainty-high": {
        "group": "RONLY-UNC050-R0", "prefix": "RONLY-UNC050-R0", "mode": "uncertainty_high", "threshold": 0.05,
    },
}

TRAINING_DISTRIBUTIONS = {
    "original": {
        "env_config": "configs/env.yaml",
        "eval_conditions": R5.CONDS,
        "group_tag": "",
        "description": "original independent-uniform f=4 reset distribution",
    },
    "hard-f5b-union": {
        "env_config": "configs/env_hard_f5b.yaml",
        "eval_conditions": "results/study4/conds/f5b_dev_n120.json",
        "group_tag": "-HARD-F5B",
        "description": (
            "independent-uniform bounding union of the original f=4 support and the "
            "Study4 F5-BRIDGE development-condition support"
        ),
    },
}


def gate_identity(gate, training_distribution="original"):
    """Return a collision-safe group/prefix for one gate and reset distribution."""
    base = GATES[gate]
    tag = TRAINING_DISTRIBUTIONS[training_distribution]["group_tag"]
    return {**base, "group": base["group"].removesuffix("-R0") + tag + "-R0",
            "prefix": base["prefix"].removesuffix("-R0") + tag + "-R0"}


def parse(name, gate="progressive", training_distribution="original"):
    """NAME -> seed for the selected timing gate; any other name raises."""
    if gate not in GATES:
        raise ValueError(f"unknown gate: {gate!r}")
    identity = gate_identity(gate, training_distribution)
    m = re.fullmatch(re.escape(identity["prefix"]) + r"_s([1-5])", name)
    if not m:
        raise ValueError(f"not a {gate} RONLY run name: {name!r}")
    return int(m[1])


def resolve_path(value):
    """Resolve an explicit input path without changing the historical defaults."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def config(args, run_id, seed, total, checkpoint=None, model_sha=None, artifact=None, training_env=None, eval_set=None,
           critic_init=None):
    """config.yaml of a RONLY run: run_m6.py's keys and order; values from dsrl_ronly.V / OVERRIDES' numbers."""
    import yaml

    sac = yaml.safe_load(Path(ROOT, "configs/sac.yaml").read_text())
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    v = {"extra": R_DIM, "w_scale": 1.5, "alpha": 0.2, "target_entropy": -0.5 * R_DIM}  # = dsrl_ronly.V (asserted in main)
    over = {"w_dim": R_DIM, "w_scale": v["w_scale"], "target_entropy": v["target_entropy"],
            **({"warmup_decisions": 64} if args.smoke else {})}
    gate_name = getattr(args, "gate", "progressive")
    distribution_name = getattr(args, "training_distribution", "original")
    gate = GATES[gate_name]
    identity = gate_identity(gate_name, distribution_name)
    requested_threshold = getattr(args, "gate_threshold", None)
    requested_handoff = getattr(args, "gate_handoff_steps", None)
    requested_floor = getattr(args, "gate_coverage_floor", None)
    requested_beta = getattr(args, "gate_beta", None)
    threshold = requested_threshold if requested_threshold is not None else gate["threshold"]
    handoff_steps = requested_handoff if requested_handoff is not None else gate.get("handoff_steps")
    coverage_floor = requested_floor if requested_floor is not None else gate.get("coverage_floor", 0.0)
    beta = requested_beta if requested_beta is not None else gate.get("beta", 0.0)
    timing = {"name": gate_name, "mode": gate["mode"], "threshold": threshold}
    if gate["mode"] is not None:
        timing.update({
            "score": "delta_i = Q_i(s, proposed_residual) - Q_i(s, zero); value=mean_i(delta_i), uncertainty=std_i(delta_i)",
            "bootstrap": (
                f"progressive Bernoulli gate through env_steps < {handoff_steps}; then "
                f"target-critic {'LCB' if gate['mode'] == 'lcb' else 'QADV'} with "
                f"a {coverage_floor:.3f} Bernoulli coverage floor only for rejected proposals during training"
                if handoff_steps is not None else
                "none; a pinned frozen scoring critic controls the gate from the first action; "
                "the independent SAC learning critic and target start fresh"
                if gate.get("separate_scoring_critic") else
                "none; the pinned pretrained critic controls training and evaluation from the first action"
                if gate.get("requires_critic_init") else
                "progressive Bernoulli gate until the first critic update; deterministic evaluation is off before then"
            ),
            "scoring_critic": (
                "frozen separate source critic" if gate.get("separate_scoring_critic") else
                "SAC Polyak target critic" if gate.get("score_source") == "target" else "SAC online critic"
            ),
            "privileged_state_diagnostic": True,
        })
        if handoff_steps is not None:
            timing.update({
                "score_source": gate.get("score_source", "online"),
                "handoff_steps": handoff_steps,
                "coverage_floor": coverage_floor,
                "coverage_scope": "training only, independently sample proposals rejected by the confident gate",
                "deterministic_evaluation": (
                    "no coverage sampling; execute iff mean target-critic delta-Q - beta * ensemble std > threshold"
                    if gate["mode"] == "lcb" else
                    "no coverage sampling; execute iff mean target-critic delta-Q > threshold"
                ),
            })
            if gate["mode"] == "lcb":
                timing["uncertainty_beta"] = beta
        if gate_name == "critic-uncertainty-high" and requested_threshold is None:
            timing["threshold_calibration"] = (
                "fixed development threshold 0.05; approximately the replay mean and between median 0.033089 "
                "and p75 0.068287 of delta-Q std at RONLY-R0_s1 step 550144"
            )
    code = CODE + (["results/study3/ronly/dsrl_critic_gate.py", "src/t1rl/rl/critic_gate.py"]
                   if gate["mode"] is not None else [])
    milestone = "RONLY GPU smoke" if args.smoke else (
        "RONLY training extension" if getattr(args, "extend_total", None) else "RONLY training run"
    )
    if training_env is None:
        env_path = ROOT / "configs/env.yaml"
        env_payload = yaml.safe_load(env_path.read_text())
        training_env = {"path": "configs/env.yaml", "sha256": R5.sha(str(env_path)),
                        "sampling": "independent_uniform",
                        "ranges": env_payload["init_distribution"]["ranges"],
                        "includes_original_support": True, "f5b_conditions_in_support": False,
                        "replays_frozen_conditions": False}
    if eval_set is None:
        eval_set = {"path": R5.CONDS, "sha256": R5.sha(R5.CONDS)}
    if checkpoint is None:
        historical = ROOT / R5.CKPT
        portable = ROOT.parent / "large_files/checkpoints/smolvla_weak_n10_study2"
        checkpoint = R5.CKPT if (historical / "model.safetensors").is_file() else str(portable)
    if model_sha is None:
        model_sha = R5.sha(str(Path(checkpoint) / "model.safetensors"))
    if artifact is None and Path(ROOT, R5.ARTIFACT).is_file():
        artifact = R5.ARTIFACT
    return {"run_id": run_id, "study": "study3", "milestone": milestone,
            "name": args.name, "group": identity["group"], "variant": VARIANT, "variant_params": v, "arm": "R0", "seed": seed,
            "env_seed": seed, "total": total, "eval_every": R6.EVERY, "ckpt_every": R6.EVERY, "n_env": R6.N_ENV,
            "args": vars(args), "dsrl": {**sac["dsrl"], **over}, "dsrl_overrides": over, "network": sac["network"],
            "log_std_init": sac["dsrl"]["log_std_init"], "phi": "zero (R0)",
            "m": "OURS: m = 3 cm * (a_m / w_scale + 1)", "eps_steps": 100000,
            "sft_ckpt": {"path": str(checkpoint), "model_sha256": model_sha,
                         "artifact": str(artifact) if artifact is not None else None},
            "eval_conditions": {"path": eval_set["path"], "sha256": eval_set["sha256"],
                                "n": 120, "used": not args.smoke},
            "training_distribution": distribution_name,
            "training_environment": training_env,
            "training_conditions": TRAINING_DISTRIBUTIONS[distribution_name]["description"],
            "kit_root": args.kit, "head": git("rev-parse", "HEAD"), "code_sha256": {c: R5.sha(c) for c in code},
            "git_status_short_lines": len(git("status", "--short").splitlines()),
            "python": platform.python_version(), "sys_executable": sys.executable,
            "physical_gpu": os.environ.get("T1RL_PHYSICAL_GPU"),
            "isaac_device": os.environ.get("T1RL_ISAAC_DEVICE"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "sim_device_override": os.environ.get("T1RL_SIM_DEVICE"),
            "renderer_cuda_index": os.environ.get("T1RL_RENDERER_CUDA_INDEX"),
            "init_no_renderer_wait_idle": os.environ.get("T1RL_INIT_NO_RENDERER_WAIT_IDLE"),
            "warp_exts_override": os.environ.get("T1RL_WARP_EXTS"),
            "ronly": True, "actor_dim": R_DIM,
            "w_sent": "exact zeros [N, 50, 32] at every decision, training and evaluation",
            "residual_timing": timing,
            "critic_init": critic_init,
            "request": ({"path": REQUEST, "sha256": R5.sha(REQUEST)}
                        if Path(ROOT, REQUEST).is_file() else None)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--total", type=int)
    p.add_argument("--extend-total", type=int,
                   help="with --resume, explicitly extend a completed non-smoke run to this total env-step budget")
    p.add_argument("--resume", action="store_true",
                   help="resume the newest verified model/replay checkpoint pair in an existing run directory")
    p.add_argument("--gate", choices=GATES, default="progressive")
    p.add_argument("--training-distribution", choices=TRAINING_DISTRIBUTIONS, default="original",
                   help="training reset support; hard-f5b-union also switches native eval to F5-BRIDGE")
    p.add_argument("--gate-threshold", type=float,
                   help="override the selected gate threshold (defaults: value=0, uncertainty-high=0.05)")
    p.add_argument("--gate-handoff-steps", type=int,
                   help="override the delayed critic handoff (smoke/ablation use; formal target-floor default=100000)")
    p.add_argument("--gate-coverage-floor", type=float,
                   help="override rejected-proposal training coverage floor (formal target-floor default=0.20)")
    p.add_argument("--gate-beta", type=float,
                   help="override LCB uncertainty penalty beta (formal DCP-LCB default=0.5)")
    p.add_argument("--critic-init-model",
                   help="exact model.pt used to initialize only critic and target for critic-value-pretrained")
    p.add_argument("--critic-init-expected-sha256",
                   help="required pinned SHA-256 for --critic-init-model")
    p.add_argument("--checkpoint", default=R5.CKPT,
                   help="SmolVLA checkpoint; relative paths are resolved from residual/")
    p.add_argument("--artifact", default=R5.ARTIFACT,
                   help="selected-checkpoint artifact JSON used to validate the model hash")
    p.add_argument("--skip-artifact-validation", action="store_true",
                   help="record the directly computed model hash when the historical artifact is unavailable")
    p.add_argument("--init-portable-kit", action="store_true",
                   help="create a fresh cache/data-only Kit root and the local GPU-lock file")
    p.add_argument("--dump-stack-after", type=float,
                   help="diagnostic: dump every Python thread after this many stalled seconds")
    args = p.parse_args()
    import yaml

    if args.dump_stack_after:
        faulthandler.dump_traceback_later(args.dump_stack_after, repeat=True)

    distribution = TRAINING_DISTRIBUTIONS[args.training_distribution]
    seed = parse(args.name, args.gate, args.training_distribution)
    env_config = resolve_path(distribution["env_config"]).resolve()
    eval_conditions_path = resolve_path(distribution["eval_conditions"]).resolve()
    env_payload = yaml.safe_load(env_config.read_text())
    eval_payload = json.loads(eval_conditions_path.read_text())
    conds = eval_payload["conditions"]
    if len(conds) != 120 or [c["id"] for c in conds] != list(range(120)):
        raise ValueError(f"invalid evaluation condition set: {eval_conditions_path}")
    ranges = env_payload.get("init_distribution", {}).get("ranges", {})
    required_ranges = {"wall_y", "wall_height", "cup_x", "cup_clearance"}
    if set(ranges) != required_ranges:
        raise ValueError(f"invalid training reset ranges in {env_config}: {ranges}")
    if args.training_distribution == "hard-f5b-union":
        original = yaml.safe_load((ROOT / "configs/env.yaml").read_text())["init_distribution"]["ranges"]
        for key in required_ranges:
            values = [float(c[key]) for c in conds]
            lo, hi = map(float, ranges[key])
            if lo > min(float(original[key][0]), min(values)) or hi < max(float(original[key][1]), max(values)):
                raise ValueError(f"hard reset support does not cover original + F5-BRIDGE for {key}")
    os.environ["T1RL_ENV_CONFIG"] = str(env_config)
    training_env = {
        "path": str(env_config.relative_to(ROOT)), "sha256": R5.sha(str(env_config)),
        "sampling": env_payload["init_distribution"].get("sampling", "independent_uniform"),
        "ranges": ranges,
        "includes_original_support": True,
        "f5b_conditions_in_support": args.training_distribution == "hard-f5b-union",
        "replays_frozen_conditions": False,
    }
    eval_set = {"path": str(eval_conditions_path.relative_to(ROOT)),
                "sha256": R5.sha(str(eval_conditions_path))}
    if args.smoke:
        if args.total is None or args.total > 5000 or args.extend_total is not None:
            raise ValueError("smoke requires --total <= 5,000 and cannot use --extend-total")
    elif args.total is not None:
        raise ValueError("--total is smoke-only; use --resume --extend-total to extend a formal run")
    if args.extend_total is not None and (not args.resume or args.extend_total <= TOTAL):
        raise ValueError(f"--extend-total requires --resume and a target greater than {TOTAL}")
    total = args.extend_total or args.total or TOTAL
    run = ROOT / args.run_dir
    gate = GATES[args.gate]
    identity = gate_identity(args.gate, args.training_distribution)
    handoff_steps = args.gate_handoff_steps if args.gate_handoff_steps is not None else gate.get("handoff_steps")
    coverage_floor = args.gate_coverage_floor if args.gate_coverage_floor is not None else gate.get("coverage_floor", 0.0)
    beta = args.gate_beta if args.gate_beta is not None else gate.get("beta", 0.0)
    if (args.gate_handoff_steps is not None or args.gate_coverage_floor is not None) and \
            args.gate not in ("critic-value-target-floor", "critic-lcb-target-floor",
                              "critic-lcb100-target-floor"):
        raise ValueError("gate handoff/coverage overrides are only valid with a target-floor gate")
    if args.gate_beta is not None and args.gate not in ("critic-lcb-target-floor", "critic-lcb100-target-floor"):
        raise ValueError("gate beta override is only valid with an LCB target-floor gate")
    if handoff_steps is not None and handoff_steps <= 0:
        raise ValueError("gate handoff steps must be positive")
    if not 0.0 <= coverage_floor < 1.0:
        raise ValueError("gate coverage floor must be in [0, 1)")
    if beta < 0:
        raise ValueError("gate beta must be non-negative")
    critic_init_model = resolve_path(args.critic_init_model).resolve() if args.critic_init_model else None
    if gate.get("requires_critic_init"):
        if critic_init_model is None or not args.critic_init_expected_sha256:
            raise ValueError(f"{args.gate} requires --critic-init-model and --critic-init-expected-sha256")
        if not critic_init_model.is_file():
            raise FileNotFoundError(f"critic init model not found: {critic_init_model}")
        critic_init_sha = R5.sha(str(critic_init_model))
        if critic_init_sha != args.critic_init_expected_sha256:
            raise ValueError(f"critic init SHA-256 mismatch: {critic_init_sha}")
    else:
        if critic_init_model is not None or args.critic_init_expected_sha256 is not None:
            raise ValueError("critic init arguments are only valid with critic-value-pretrained")
        critic_init_sha = None
    checkpoint = resolve_path(args.checkpoint).resolve()
    model = checkpoint / "model.safetensors"
    if not model.is_file():
        raise FileNotFoundError(f"checkpoint model not found: {model}")
    model_sha = R5.sha(str(model))
    artifact = None if args.skip_artifact_validation else resolve_path(args.artifact).resolve()
    if artifact is not None:
        art = json.loads(artifact.read_text())
        assert model_sha == art["files"]["model.safetensors"], "checkpoint does not match artifact"
    kit = resolve_path(args.kit)
    if args.resume:
        if not run.is_dir():
            raise FileNotFoundError(f"resume run directory not found: {run}")
        if args.init_portable_kit:
            kit.mkdir(parents=True, exist_ok=False)
            (kit / "cache").mkdir()
            (kit / "data").mkdir()
            (ROOT / "run_state").mkdir(exist_ok=True)
            (ROOT / "run_state/gpu.lock").touch(exist_ok=True)
        elif not kit.is_dir():
            raise FileNotFoundError(f"resume Kit directory not found: {kit}")
        saved_cfg = yaml.safe_load((run / "config.yaml").read_text())
        expected_group = identity["group"]
        expected_threshold = args.gate_threshold if args.gate_threshold is not None else GATES[args.gate]["threshold"]
        checks = {
            "name": args.name, "group": expected_group, "seed": seed, "env_seed": seed,
            "n_env": R6.N_ENV,
        }
        if args.extend_total is None:
            checks["total"] = total
        elif not isinstance(saved_cfg.get("total"), int) or total <= saved_cfg["total"]:
            raise ValueError(f"extension target {total} must exceed saved total {saved_cfg.get('total')!r}")
        mismatches = [f"{k}: saved={saved_cfg.get(k)!r}, requested={v!r}"
                      for k, v in checks.items() if saved_cfg.get(k) != v]
        saved_timing = saved_cfg.get("residual_timing")
        requested_timing = {"name": args.gate, "threshold": expected_threshold}
        if handoff_steps is not None:
            requested_timing.update({"score_source": gate.get("score_source", "online"),
                                     "handoff_steps": handoff_steps, "coverage_floor": coverage_floor})
            if gate["mode"] == "lcb":
                requested_timing["uncertainty_beta"] = beta
        if saved_timing is not None and any(saved_timing.get(k) != v for k, v in requested_timing.items()):
            mismatches.append(f"residual_timing: saved={saved_timing!r}, requested={requested_timing!r}")
        if args.gate == "progressive" and saved_timing is None and saved_cfg.get("group") == "RONLY-R0":
            pass  # backward-compatible baseline created before residual_timing metadata existed
        elif saved_timing is None:
            mismatches.append("saved config has no residual_timing metadata")
        if saved_cfg.get("sft_ckpt", {}).get("model_sha256") != model_sha:
            mismatches.append("SFT checkpoint hash differs")
        if saved_cfg.get("training_distribution", "original") != args.training_distribution:
            mismatches.append("training distribution differs")
        saved_env = saved_cfg.get("training_environment")
        if args.training_distribution != "original" and (
            not saved_env or saved_env.get("sha256") != training_env["sha256"]
        ):
            mismatches.append("training environment config hash differs")
        saved_critic_init = saved_cfg.get("critic_init")
        if gate.get("requires_critic_init") and (
            saved_critic_init is None or saved_critic_init.get("sha256") != critic_init_sha
        ):
            mismatches.append("pretrained critic checkpoint hash differs")
        if mismatches:
            raise ValueError("resume configuration differs: " + "; ".join(mismatches))
    elif args.init_portable_kit:
        kit.mkdir(parents=True, exist_ok=False)
        (kit / "cache").mkdir()
        (kit / "data").mkdir()
        (ROOT / "run_state").mkdir(exist_ok=True)
        (ROOT / "run_state/gpu.lock").touch(exist_ok=True)
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    gate_threshold = args.gate_threshold if args.gate_threshold is not None else gate["threshold"]
    if args.resume:
        status = json.loads((run / "status.json").read_text())
        status.pop("error", None)
        status.update(stopped=None, resume_count=int(status.get("resume_count", 0)) + 1,
                      resume_start=time.time(), resume_kit_root=str(kit))
        if args.extend_total is not None:
            status.setdefault("extension_attempts", []).append({
                "start": status["resume_start"], "requested_total": total,
                "prior_status_env_steps": status.get("counters", {}).get("env_steps"),
                "prior_train_wall_s": status.get("train_wall_s"), "stopped": None,
            })
    else:
        status = {"variant": VARIANT, "group": identity["group"], "gate": args.gate,
                  "training_distribution": args.training_distribution,
                  "gate_threshold": gate_threshold, "smoke": args.smoke, "start": time.time(), "stopped": None}
    put = lambda: (run / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(kit)
    sim = env = client = None
    code = 1
    try:
        sim = M.launch()
        sys.path.insert(0, str(HERE))
        import dsrl_ronly  # imports t1rl.rl.dsrl, which needs the running app
        if gate["mode"] is not None:
            import dsrl_critic_gate
            if args.smoke:
                # A 2,048-step smoke has only eight 16-env chunks, below the
                # normal 50-chunk cadence.  Flush each chunk so the smoke can
                # prove that bootstrap handed control to the critic gate.
                dsrl_ronly.X.LOG_EVERY = 1
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        critic_init_state = None
        critic_init = None
        if critic_init_model is not None:
            import torch

            critic_init_state = torch.load(
                critic_init_model, map_location="cpu", mmap=True, weights_only=False,
            )
            missing = {"critic", "target", "counters"} - set(critic_init_state)
            if missing:
                raise ValueError(f"critic init checkpoint missing keys: {sorted(missing)}")
            source_steps = critic_init_state["counters"].get("env_steps")
            if not isinstance(source_steps, int) or source_steps < TOTAL:
                raise ValueError(f"critic init checkpoint is not a trained formal checkpoint: {source_steps!r}")
            source_run = critic_init_model.parents[3]
            source_cfg = yaml.safe_load((source_run / "config.yaml").read_text())
            expected_source_group = gate_identity("progressive", args.training_distribution)["group"]
            if source_cfg.get("group") != expected_source_group or source_cfg.get("arm") != "R0":
                raise ValueError("critic init must come from a compatible progressive RONLY-R0 baseline")
            separated = bool(gate.get("separate_scoring_critic"))
            critic_init = {
                "path": str(critic_init_model), "sha256": critic_init_sha,
                "source_run": str(source_run), "source_group": source_cfg["group"],
                "source_seed": source_cfg["seed"], "source_env_steps": source_steps,
                "loaded_components": (["frozen_scoring_critic"] if separated else ["critic", "target"]),
                "reset_components": (["actor", "critic", "target", "log_alpha", "actor_optimizer",
                                      "critic_optimizer", "alpha_optimizer", "replay", "counters", "rng"]
                                     if separated else
                                     ["actor", "log_alpha", "actor_optimizer", "critic_optimizer",
                                      "alpha_optimizer", "replay", "counters", "rng"]),
                "critic_frozen": separated,
                "scoring_critic_role": "gate_only" if separated else "gate_and_learning",
                "learning_critic_init": "fresh" if separated else "pretrained_and_finetuned",
            }

        cfg = config(args, run.name, seed, total, checkpoint, model_sha, artifact, training_env, eval_set,
                     critic_init=critic_init)
        assert cfg["variant_params"] == dsrl_ronly.V and {k: cfg["dsrl_overrides"][k] for k in dsrl_ronly.OVERRIDES} \
            == dsrl_ronly.OVERRIDES and cfg["eps_steps"] == dsrl_ronly.X.EPS_STEPS
        if not args.resume:
            (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        env = D.make_env(R6.N_ENV, seed)
        (run / "logs").mkdir(exist_ok=True)
        client = VLAClient(str(checkpoint), str(run / "logs/vla_server.log"))
        if gate["mode"] is None:
            runner = dsrl_ronly.DSRLRonly(env, client, "R0", seed, str(run), device=env.device)
        else:
            runner = dsrl_critic_gate.DSRLCriticGate(
                env, client, "R0", seed, str(run), device=env.device,
                gate_mode=gate["mode"], gate_threshold=gate_threshold,
                pretrained_gate_ready=bool(critic_init and args.resume),
                separate_scoring_critic=bool(gate.get("separate_scoring_critic")),
                score_source=gate.get("score_source", "online"),
                handoff_steps=handoff_steps, coverage_floor=coverage_floor, gate_beta=beta,
            )
        if critic_init_state is not None and gate.get("separate_scoring_critic"):
            runner.initialize_frozen_scoring_critic(critic_init_state)
            del critic_init_state
            if not args.resume:
                status["critic_init"] = critic_init
                status["critic_gate_ready_from_env_steps"] = 0
                status["separate_scoring_critic"] = True
                status["learning_critic_init"] = "fresh"
        elif critic_init_state is not None and not args.resume:
            runner.initialize_pretrained_critic(critic_init_state)
            del critic_init_state
            status["critic_init"] = critic_init
            status["critic_gate_ready_from_env_steps"] = 0
        if args.resume:
            from t1rl.rl.recovery import new_attempt

            attempt = new_attempt(str(run), cfg, resume=True)
            runner.attempt_id, runner.attempt_segment = attempt["attempt_id"], attempt["segment"]
            status["resume_checkpoint"] = runner.load_latest()
            status["resume_from_env_steps"] = int(runner.c["env_steps"])
            status["resume_attempt_id"] = attempt["attempt_id"]
            if args.extend_total is not None:
                status["extension_attempts"][-1].update(
                    attempt_id=attempt["attempt_id"], from_env_steps=int(runner.c["env_steps"]),
                    resume_checkpoint=status["resume_checkpoint"],
                )
        if args.smoke:
            runner.warmup = 64
            runner.c["next_eval"] = runner.c["next_ckpt"] = 10 ** 12  # no evaluation; the end's save only
        head, n = runner.sac.actor.head, runner.buf.w.shape[1]
        if not args.resume:
            assert not head.weight.any() and not head.bias[:n].any() and (head.bias[n:] == cfg["log_std_init"]).all()
        assert runner.sac.actor.scale == 1.5 and n == R_DIM == head.out_features // 2
        assert runner.sac.target_entropy == -2.5 == -0.5 * n and runner.arm["name"] == "R0"
        ready_from = status["resume_start"] if args.resume else status["start"]
        status.update(ready_s=round(time.time() - ready_from, 1), act_dim=n, warmup_decisions=int(runner.warmup),
                      target_entropy=runner.sac.target_entropy)
        put()
        t0 = time.time()
        c = runner.run(conds, total, float("inf"), R6.EVERY, R6.EVERY, 0)
        wall = time.time() - t0
        ev = [json.loads(x) for x in (run / "logs/eval.jsonl").read_text().splitlines()] \
            if (run / "logs/eval.jsonl").exists() else []
        segment_steps = c["env_steps"] - (status.get("resume_from_env_steps", 0) if args.resume else 0)
        status.update(stopped="complete", counters=c, train_wall_s=round(wall, 1),
                      env_steps_per_s_overall=round(segment_steps / wall, 1), nonfinite=R5.nonfinite(run),
                      eval_points=[e["eval_point"] for e in ev],
                      eval_wall_s=[round(e["wall_s"], 1) for e in ev],
                      termination_mismatch=sum(e["termination_mismatch"] for e in ev),
                      gpu_memory=subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                                 "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
        if args.extend_total is not None:
            status["extension_attempts"][-1].update(
                stopped="complete", end=time.time(), completed_env_steps=int(c["env_steps"]),
                segment_train_wall_s=round(wall, 1), eval_points_added=[
                    e["eval_point"] for e in ev if e["eval_point"] > saved_cfg["total"]
                ],
            )
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        status["stopped"] = "error"
        if args.extend_total is not None and status.get("extension_attempts"):
            status["extension_attempts"][-1].update(stopped="error", end=time.time())
        traceback.print_exc()
    finally:
        faulthandler.cancel_dump_traceback_later()
        status["checkpoints"] = sorted(int(q.stem[5:]) for q in (run / "ckpt").glob("step_*.pt"))
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
