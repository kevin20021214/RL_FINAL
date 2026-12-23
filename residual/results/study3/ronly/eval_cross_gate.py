"""Evaluation-only cross-gate study for a final RONLY checkpoint.

Loads a final actor/critic checkpoint, never the replay or optimizers, then
evaluates one frozen condition set under a registered execution-gate set.  One
simulator and VLA process are reused for every gate of a policy/seed.  Source
training runs are read-only; all artifacts go below ``--out``.
"""

import argparse
import faulthandler
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import run_m6 as R6  # noqa: E402

R5, M = R6.R5, R6.M
DEFAULT_STEP = 600064
STANDARD_GATES = [
    {"label": "always", "mode": "value", "threshold": -1.0e9,
     "rule": "always on (implemented as mean delta-Q > -1e9)"},
    {"label": "qadv_m010", "mode": "value", "threshold": -0.01,
     "rule": "mean_i[Q_i(s,r)-Q_i(s,0)] > -0.01"},
    {"label": "qadv_000", "mode": "value", "threshold": 0.0,
     "rule": "mean_i[Q_i(s,r)-Q_i(s,0)] > 0"},
    {"label": "qadv_p005", "mode": "value", "threshold": 0.005,
     "rule": "mean_i[Q_i(s,r)-Q_i(s,0)] > 0.005"},
    {"label": "unc050", "mode": "uncertainty_high", "threshold": 0.05,
     "rule": "std_i[Q_i(s,r)-Q_i(s,0)] > 0.05"},
]
FROZEN_ABLATION_GATES = [
    {"label": "always", "mode": "value", "threshold": -1.0e9,
     "rule": "no critic gate: always execute the proposed residual"},
    {"label": "frozen_qadv_000", "mode": "value", "threshold": 0.0,
     "rule": "frozen source mean_i[Q_i(s,r)-Q_i(s,0)] > 0"},
]
PRIMARY_1M_GATES = [
    {"label": "always", "mode": "value", "threshold": -1.0e9, "beta": 0.0,
     "score_source": "target", "rule": "always execute the proposed residual"},
    {"label": "target_qadv_000", "mode": "value", "threshold": 0.0, "beta": 0.0,
     "score_source": "target", "rule": "mean target-critic delta-Q > 0"},
    {"label": "target_lcb_b050", "mode": "lcb", "threshold": 0.0, "beta": 0.5,
     "score_source": "target", "rule": "mean target-critic delta-Q - 0.5 * ensemble std > 0"},
]
LCB_BETA_ABLATION_GATES = PRIMARY_1M_GATES + [
    {"label": "target_lcb_b100", "mode": "lcb", "threshold": 0.0, "beta": 1.0,
     "score_source": "target", "rule": "mean target-critic delta-Q - 1.0 * ensemble std > 0"},
]
BASE_ONLY_GATES = [
    {"label": "residual_off", "mode": "value", "threshold": 1.0e30, "beta": 0.0,
     "score_source": "target", "rule": "base VLA only: never execute the proposed residual"},
]
NATIVE_GATE_BY_GROUP = {
    "RONLY-R0": PRIMARY_1M_GATES[0],
    "RONLY-HARD-F5B-R0": PRIMARY_1M_GATES[0],
    "RONLY-QADV-FLOOR020-R0": PRIMARY_1M_GATES[1],
    "RONLY-QADV-FLOOR020-HARD-F5B-R0": PRIMARY_1M_GATES[1],
    "RONLY-DCP-LCB050-FLOOR020-R0": PRIMARY_1M_GATES[2],
    "RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0": PRIMARY_1M_GATES[2],
    "RONLY-DCP-LCB100-FLOOR020-R0": LCB_BETA_ABLATION_GATES[3],
    "RONLY-DCP-LCB100-FLOOR020-HARD-F5B-R0": LCB_BETA_ABLATION_GATES[3],
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified_state(run, runner, step):
    """Load the committed final model after checking its manifest and shapes."""
    path = run / "ckpt" / f"step_{step:08d}.pt"
    digest = sha(path)
    commits = [json.loads(p.read_text()) for p in (run / "ckpt/commits").glob("*.json")]
    matches = [c for c in commits if c["env_steps"] == step and c["model"]["sha256"] == digest]
    if not matches:
        raise ValueError(f"{path}: no matching committed manifest")
    state = torch.load(path, map_location=runner.dev, weights_only=False)
    if state["counters"]["env_steps"] != step:
        raise ValueError(f"checkpoint counter mismatch: {state['counters']['env_steps']}")
    sac = runner.sac
    for key in ("actor", "critic", "target"):
        module, saved = getattr(sac, key), state[key]
        want = module.state_dict()
        if set(saved) != set(want) or any(saved[k].shape != want[k].shape for k in want):
            raise ValueError(f"{key} state shapes differ from RONLY runner")
        module.load_state_dict(saved)
    sac.gen.set_state(state["gen"].cpu() if hasattr(state["gen"], "cpu") else state["gen"])
    runner.c = dict(state["counters"])
    if runner.c["n_critic"] <= 0:
        raise ValueError("critic gate requested from an untrained critic")
    return path, digest, matches[-1]


def complete_gate(gate_dir, step):
    required = [
        gate_dir / "eval" / f"eval_{step:08d}.json",
        gate_dir / "eval" / f"actions_{step:08d}.npz",
        gate_dir / "eval" / f"critic_gate_{step:08d}.npz",
        gate_dir / "gate.json",
    ]
    return all(p.is_file() for p in required)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--policy_name", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--env_seed", type=int)
    p.add_argument("--gate-set", choices=("standard", "frozen_ablation", "primary_1m",
                                           "lcb_beta_ablation_1m", "native_1m", "base_only"),
                   default="standard")
    p.add_argument("--conditions", default=R5.CONDS,
                   help="Condition JSON, absolute or relative to the residual repository root")
    p.add_argument("--step", type=int, default=DEFAULT_STEP)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-portable-kit", action="store_true")
    p.add_argument("--dump-stack-after", type=float, default=600)
    args = p.parse_args()
    if args.step <= 0:
        raise ValueError("--step must be positive")
    run, out = ROOT / args.run_dir, ROOT / args.out
    if args.gate_set == "native_1m":
        source_group_hint = yaml.safe_load((run / "config.yaml").read_text()).get("group")
        if source_group_hint not in NATIVE_GATE_BY_GROUP:
            raise ValueError(f"native_1m is not registered for source group: {source_group_hint!r}")
        gates = [dict(NATIVE_GATE_BY_GROUP[source_group_hint])]
    else:
        source_group_hint = None
        gates = (STANDARD_GATES if args.gate_set == "standard" else
                 FROZEN_ABLATION_GATES if args.gate_set == "frozen_ablation" else
                 PRIMARY_1M_GATES if args.gate_set == "primary_1m" else LCB_BETA_ABLATION_GATES)
        if args.gate_set == "base_only":
            gates = BASE_ONLY_GATES
    if args.gate_set == "frozen_ablation" and args.seed % 2 == 0:
        gates = list(reversed(gates))  # counterbalance evaluation order across seeds
    elif args.gate_set in ("primary_1m", "lcb_beta_ablation_1m"):
        shift = (args.seed - 1) % len(gates)
        gates = gates[shift:] + gates[:shift]  # rotate order across five paired seeds
    if args.dump_stack_after:
        faulthandler.dump_traceback_later(args.dump_stack_after, repeat=True)

    cond_path = Path(args.conditions).expanduser()
    if not cond_path.is_absolute():
        cond_path = ROOT / cond_path
    if not cond_path.is_file():
        raise FileNotFoundError(cond_path)
    cond_payload = json.loads(cond_path.read_text())
    conds = cond_payload["conditions"]
    expected_n = cond_payload.get("n", len(conds))
    condition_ids = [c.get("id") for c in conds]
    if (not isinstance(expected_n, int) or expected_n <= 0 or len(conds) != expected_n
            or not all(isinstance(x, int) for x in condition_ids)
            or len(set(condition_ids)) != expected_n):
        raise ValueError(f"invalid condition set: {cond_path}")
    cond_sha = sha(cond_path)
    try:
        cond_display = str(cond_path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        cond_display = str(cond_path.resolve())
    kit = Path(args.kit).expanduser()
    if not kit.is_absolute():
        kit = ROOT / kit
    env_seed = args.seed if args.env_seed is None else args.env_seed
    if not run.is_dir() or out.resolve().is_relative_to(run.resolve()):
        raise ValueError((run, out))
    if args.resume:
        if not out.is_dir():
            raise FileNotFoundError(out)
        status = json.loads((out / "status.json").read_text())
        if status.get("gate_set") != args.gate_set:
            raise ValueError(f"resume gate set mismatch: {status.get('gate_set')} != {args.gate_set}")
        if status.get("step", DEFAULT_STEP) != args.step:
            raise ValueError(f"resume step mismatch: {status.get('step')} != {args.step}")
        if status.get("conditions", {}).get("sha256") != cond_sha:
            raise ValueError("resume condition-set hash mismatch")
        status.pop("error", None)
        status.pop("ready_s", None)
        status.update(stopped=None, resume_count=int(status.get("resume_count", 0)) + 1,
                      resume_start=time.time(), kit_root=str(kit))
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "logs").mkdir()
        status = {"policy_name": args.policy_name, "seed": args.seed, "env_seed": env_seed,
                  "training_run": str(run), "start": time.time(), "stopped": None,
                  "gate_set": args.gate_set, "step": args.step, "gates": {},
                  "gate_order": [g["label"] for g in gates]}
    if args.init_portable_kit:
        kit.mkdir(parents=True, exist_ok=False)
        (kit / "cache").mkdir()
        (kit / "data").mkdir()
    if not (kit / "cache").is_dir() or (kit / "logs").exists():
        raise ValueError(f"Kit root is not fresh: {kit}")

    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(kit)
    sim = env = client = None
    code = 1
    try:
        source_cfg = yaml.safe_load((run / "config.yaml").read_text())
        source_status = json.loads((run / "status.json").read_text())
        if source_group_hint is not None and source_cfg.get("group") != source_group_hint:
            raise ValueError("source group changed after native gate selection")
        if source_cfg["seed"] != args.seed or source_status.get("stopped") != "complete":
            raise ValueError("source run seed/status mismatch")
        if source_status["counters"]["env_steps"] != args.step or source_status.get("nonfinite") != 0:
            raise ValueError("source final checkpoint is not a valid completed run")
        if args.gate_set == "frozen_ablation" and source_cfg.get("group") != "RONLY-QADV-FSC1M-R0":
            raise ValueError("frozen_ablation requires a separated-critic training run")
        checkpoint = Path(source_cfg["sft_ckpt"]["path"])
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        model = checkpoint / "model.safetensors"
        if sha(model) != source_cfg["sft_ckpt"]["model_sha256"]:
            raise ValueError("SFT checkpoint hash differs from training config")

        condition_record = {"path": cond_display, "sha256": cond_sha, "n": len(conds)}
        for key in ("name", "set", "seed", "per_cell", "ranges", "cells"):
            if key in cond_payload:
                condition_record[key] = cond_payload[key]
        status.update(source_group=source_cfg["group"], source_config_sha256=sha(run / "config.yaml"),
                      source_status_sha256=sha(run / "status.json"), conditions=condition_record,
                      sft_checkpoint=str(checkpoint),
                      sft_model_sha256=sha(model), physical_gpu=os.environ.get("T1RL_PHYSICAL_GPU"),
                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), python=platform.python_version(),
                      sys_executable=sys.executable,
                      code_sha256={
                          "results/study3/ronly/eval_cross_gate.py": sha(__file__),
                          "results/study3/ronly/dsrl_critic_gate.py": sha(HERE / "dsrl_critic_gate.py"),
                          "results/study3/ronly/dsrl_ronly.py": sha(HERE / "dsrl_ronly.py"),
                          "src/t1rl/rl/critic_gate.py": sha(ROOT / "src/t1rl/rl/critic_gate.py"),
                      })
        if os.environ.get("T1RL_GPU_SPECIFIC_LOCK") == "1":
            physical_gpu = os.environ.get("T1RL_PHYSICAL_GPU")
            if physical_gpu is None or not physical_gpu.isdigit():
                raise ValueError("T1RL_GPU_SPECIFIC_LOCK requires numeric T1RL_PHYSICAL_GPU")
            gpu_lock = ROOT / "run_state" / f"gpu{physical_gpu}.lock"
            gpu_lock.touch(exist_ok=True)
            M.GPU_LOCK = str(gpu_lock)
            status["gpu_lock"] = {"scope": "physical_gpu", "path": str(gpu_lock)}
        put()

        sim = M.launch()
        sys.path.insert(0, str(HERE))
        import dsrl_critic_gate
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        env = D.make_env(R6.N_ENV, env_seed)
        client = VLAClient(str(checkpoint), str(out / "logs/vla_server.log"))
        runner = dsrl_critic_gate.DSRLCriticGate(
            env, client, "R0", args.seed, str(out), device=env.device,
            gate_mode="value", gate_threshold=0.0,
            separate_scoring_critic=args.gate_set == "frozen_ablation",
            score_source="target" if args.gate_set in ("primary_1m", "lcb_beta_ablation_1m", "native_1m", "base_only")
            else "online",
        )
        if args.gate_set == "frozen_ablation":
            critic_init = source_cfg.get("critic_init") or {}
            scoring_path = Path(critic_init.get("path", ""))
            if not scoring_path.is_absolute():
                scoring_path = ROOT / scoring_path
            scoring_sha = sha(scoring_path)
            if (scoring_sha != critic_init.get("sha256") or not critic_init.get("critic_frozen")
                    or critic_init.get("scoring_critic_role") != "gate_only"):
                raise ValueError("frozen scoring critic provenance mismatch")
            scoring_state = torch.load(scoring_path, map_location="cpu", mmap=True, weights_only=False)
            runner.initialize_frozen_scoring_critic(scoring_state)
            status["scoring_critic"] = {"path": str(scoring_path), "sha256": scoring_sha,
                                        "source_env_steps": scoring_state["counters"]["env_steps"],
                                        "frozen": True, "role": "gate_only"}
            del scoring_state
        ckpt_path, ckpt_sha, manifest = verified_state(run, runner, args.step)
        status.update(checkpoint={"step": args.step, "path": str(ckpt_path), "sha256": ckpt_sha,
                                  "generation": manifest["generation"]}, n_critic=runner.c["n_critic"])
        obs, _ = env.reset()
        runner._reset_all(obs)
        status["ready_s"] = round(time.time() - status.get("resume_start", status["start"]), 1)
        put()

        for gate in gates:
            label, gate_dir = gate["label"], out / gate["label"]
            if complete_gate(gate_dir, args.step):
                ev = json.loads((gate_dir / "eval" / f"eval_{args.step:08d}.json").read_text())
                status["gates"][label] = {**gate, "stopped": "complete", "summary": ev["summary"],
                                           "reused": True}
                put()
                continue
            (gate_dir / "eval").mkdir(parents=True, exist_ok=True)
            (gate_dir / "logs").mkdir(parents=True, exist_ok=True)
            (gate_dir / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
            runner.run_dir = str(gate_dir)
            runner.gate_mode, runner.gate_threshold = gate["mode"], float(gate["threshold"])
            runner.gate_beta = float(gate.get("beta", 0.0))
            runner.score_source = gate.get("score_source", runner.score_source)
            runner.c["env_steps"] = args.step
            t0 = time.time()
            summary = runner.evaluate(conds, f"cross_{label}")
            gate_artifact = gate_dir / "eval" / f"critic_gate_{args.step:08d}.npz"
            if not complete_gate(gate_dir, args.step) or summary["termination_mismatch"] != 0:
                raise RuntimeError(f"incomplete gate evaluation: {label}")
            status["gates"][label] = {**gate, "stopped": "complete", "summary": summary,
                                       "wall_s": round(time.time() - t0, 1),
                                       "critic_gate_sha256": sha(gate_artifact)}
            put()
        status.update(stopped="complete", termination_mismatch=sum(
            g["summary"]["termination_mismatch"] for g in status["gates"].values()), end=time.time())
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        status["stopped"] = "error"
        status["end"] = time.time()
        traceback.print_exc()
    finally:
        faulthandler.cancel_dump_traceback_later()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
