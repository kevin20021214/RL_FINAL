"""Evaluation-only cross-gate study for a final RONLY checkpoint.

Loads a final actor/critic checkpoint, never the replay or optimizers, then
evaluates the same 120 conditions under a registered execution-gate set.  One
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import run_m6 as R6  # noqa: E402

R5, M = R6.R5, R6.M
STEP = 600064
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


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified_state(run, runner):
    """Load the committed final model after checking its manifest and shapes."""
    path = run / "ckpt" / f"step_{STEP:08d}.pt"
    digest = sha(path)
    commits = [json.loads(p.read_text()) for p in (run / "ckpt/commits").glob("*.json")]
    matches = [c for c in commits if c["env_steps"] == STEP and c["model"]["sha256"] == digest]
    if not matches:
        raise ValueError(f"{path}: no matching committed manifest")
    state = torch.load(path, map_location=runner.dev, weights_only=False)
    if state["counters"]["env_steps"] != STEP:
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


def complete_gate(gate_dir):
    required = [
        gate_dir / "eval" / f"eval_{STEP:08d}.json",
        gate_dir / "eval" / f"actions_{STEP:08d}.npz",
        gate_dir / "eval" / f"critic_gate_{STEP:08d}.npz",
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
    p.add_argument("--gate-set", choices=("standard", "frozen_ablation"), default="standard")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-portable-kit", action="store_true")
    p.add_argument("--dump-stack-after", type=float, default=600)
    args = p.parse_args()
    gates = STANDARD_GATES if args.gate_set == "standard" else FROZEN_ABLATION_GATES
    if args.gate_set == "frozen_ablation" and args.seed % 2 == 0:
        gates = list(reversed(gates))  # counterbalance evaluation order across seeds
    if args.dump_stack_after:
        faulthandler.dump_traceback_later(args.dump_stack_after, repeat=True)

    run, out = ROOT / args.run_dir, ROOT / args.out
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
        status.pop("error", None)
        status.update(stopped=None, resume_count=int(status.get("resume_count", 0)) + 1,
                      resume_start=time.time(), kit_root=str(kit))
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "logs").mkdir()
        status = {"policy_name": args.policy_name, "seed": args.seed, "env_seed": env_seed,
                  "training_run": str(run), "start": time.time(), "stopped": None,
                  "gate_set": args.gate_set, "gates": {}, "gate_order": [g["label"] for g in gates]}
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
        import yaml

        source_cfg = yaml.safe_load((run / "config.yaml").read_text())
        source_status = json.loads((run / "status.json").read_text())
        if source_cfg["seed"] != args.seed or source_status.get("stopped") != "complete":
            raise ValueError("source run seed/status mismatch")
        if source_status["counters"]["env_steps"] != STEP or source_status.get("nonfinite") != 0:
            raise ValueError("source final checkpoint is not a valid completed run")
        if args.gate_set == "frozen_ablation" and source_cfg.get("group") != "RONLY-QADV-FSC1M-R0":
            raise ValueError("frozen_ablation requires a separated-critic training run")
        cond_path = ROOT / R5.CONDS
        conds = json.loads(cond_path.read_text())["conditions"]
        if len(conds) != 120 or [c["id"] for c in conds] != list(range(120)):
            raise ValueError("development condition set changed")
        checkpoint = Path(source_cfg["sft_ckpt"]["path"])
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        model = checkpoint / "model.safetensors"
        if sha(model) != source_cfg["sft_ckpt"]["model_sha256"]:
            raise ValueError("SFT checkpoint hash differs from training config")

        status.update(source_group=source_cfg["group"], source_config_sha256=sha(run / "config.yaml"),
                      source_status_sha256=sha(run / "status.json"), conditions={"path": R5.CONDS,
                      "sha256": sha(cond_path), "n": len(conds)}, sft_checkpoint=str(checkpoint),
                      sft_model_sha256=sha(model), physical_gpu=os.environ.get("T1RL_PHYSICAL_GPU"),
                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), python=platform.python_version(),
                      sys_executable=sys.executable,
                      code_sha256={
                          "results/study3/ronly/eval_cross_gate.py": sha(__file__),
                          "results/study3/ronly/dsrl_critic_gate.py": sha(HERE / "dsrl_critic_gate.py"),
                          "results/study3/ronly/dsrl_ronly.py": sha(HERE / "dsrl_ronly.py"),
                          "src/t1rl/rl/critic_gate.py": sha(ROOT / "src/t1rl/rl/critic_gate.py"),
                      })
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
        ckpt_path, ckpt_sha, manifest = verified_state(run, runner)
        status.update(checkpoint={"step": STEP, "path": str(ckpt_path), "sha256": ckpt_sha,
                                  "generation": manifest["generation"]}, n_critic=runner.c["n_critic"])
        obs, _ = env.reset()
        runner._reset_all(obs)
        status["ready_s"] = round(time.time() - status.get("resume_start", status["start"]), 1)
        put()

        for gate in gates:
            label, gate_dir = gate["label"], out / gate["label"]
            if complete_gate(gate_dir):
                ev = json.loads((gate_dir / "eval" / f"eval_{STEP:08d}.json").read_text())
                status["gates"][label] = {**gate, "stopped": "complete", "summary": ev["summary"],
                                           "reused": True}
                put()
                continue
            (gate_dir / "eval").mkdir(parents=True, exist_ok=True)
            (gate_dir / "logs").mkdir(parents=True, exist_ok=True)
            (gate_dir / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
            runner.run_dir = str(gate_dir)
            runner.gate_mode, runner.gate_threshold = gate["mode"], float(gate["threshold"])
            runner.c["env_steps"] = STEP
            t0 = time.time()
            summary = runner.evaluate(conds, f"cross_{label}")
            gate_artifact = gate_dir / "eval" / f"critic_gate_{STEP:08d}.npz"
            if not complete_gate(gate_dir) or summary["termination_mismatch"] != 0:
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
