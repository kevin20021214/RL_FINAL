"""P0: evaluate fixed Cartesian EE offsets on identical frozen-VLA conditions.

Example (the direction must match the pilot experiment's declared frame):

    scripts/p0.sh --direction 1 0 0 --frame env --out runs/p0_env_x

The default arms are 0, 1, 2, 3, 4, and 5 cm along ``direction`` plus a
negative 4 cm control.  No policy is trained and SmolVLA always receives zero
flow noise.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from t1rl.analysis.p0 import build_report, cup_support, distance_bin
from t1rl.app import ROOT, close, launch

IK_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
S3_IK_PATH = Path(ROOT, "residual", "results", "study3", "m1_screen", "ik3.py")
_ik_spec = importlib.util.spec_from_file_location("_t1rl_study3_ik3", S3_IK_PATH)
if _ik_spec is None or _ik_spec.loader is None:
    raise ImportError(f"cannot load Study 3 IK module: {S3_IK_PATH}")
_ik3 = importlib.util.module_from_spec(_ik_spec)
_ik_spec.loader.exec_module(_ik3)
IK_ITERS, IK_DAMPING, IK_TOL, TCP = _ik3.ITERS, _ik3.LAM, _ik3.TOL, _ik3.TCP


class CartesianOffsetCorrector:
    """Apply Study 3's target-space, five-joint iterative-DLS TCP shift."""

    def __init__(self):
        self.tcp = TCP()

    @torch.no_grad()
    def apply_chunk(self, base_chunk, magnitude_m, unit_direction, active, n_steps=16):
        if base_chunk.ndim != 3 or base_chunk.shape[2] != 6:
            raise ValueError(f"expected [N,T,6] chunk, got {tuple(base_chunk.shape)}")
        if active.shape != (len(base_chunk),):
            raise ValueError(f"expected active shape {(len(base_chunk),)}, got {tuple(active.shape)}")
        if not 0 < n_steps <= base_chunk.shape[1]:
            raise ValueError(f"n_steps must be in 1..{base_chunk.shape[1]}, got {n_steps}")
        n = len(base_chunk)
        corrected = base_chunk.clone()
        diagnostics = {
            "active": torch.zeros(n, n_steps, dtype=torch.bool, device=base_chunk.device),
            "achieved_offset_m": torch.zeros(n, n_steps, device=base_chunk.device),
            "delta_q_norm_rad": torch.zeros(n, n_steps, device=base_chunk.device),
            "clipped_joint_values": torch.zeros(n, n_steps, dtype=torch.long, device=base_chunk.device),
            "solve_failed": torch.zeros(n, n_steps, dtype=torch.bool, device=base_chunk.device),
        }
        if magnitude_m == 0 or not active.any():
            return corrected, diagnostics

        rows = active.detach().cpu().numpy().astype(bool)
        raw = base_chunk.detach().cpu().numpy().astype(np.float32, copy=True)
        raw_targets = raw[rows, :n_steps].reshape(-1, 6)
        direction = unit_direction.detach().cpu().numpy().astype(float)
        requested = np.broadcast_to(magnitude_m * direction, (len(raw_targets), 3)).copy()
        shifted = self.tcp.shift(raw_targets, requested)
        before, attempted_after = self.tcp(raw_targets), self.tcp(shifted)
        attempted_vector = attempted_after - before
        failed = np.linalg.norm(attempted_vector - requested, axis=1) > max(
            1e-5, abs(magnitude_m) * 1e-3
        )
        # An approximate IK target is not a safe correction. Keep the frozen
        # VLA target for each failed row and expose the failure in diagnostics.
        shifted[failed] = raw_targets[failed]

        out = raw.copy()
        out[rows, :n_steps] = shifted.reshape(rows.sum(), n_steps, 6)
        corrected = torch.from_numpy(out).to(device=base_chunk.device, dtype=base_chunk.dtype)

        achieved_vector = self.tcp(shifted) - before
        achieved = np.linalg.norm(achieved_vector, axis=1).reshape(rows.sum(), n_steps)
        delta_q = np.linalg.norm(shifted[:, :5] - raw_targets[:, :5], axis=1).reshape(rows.sum(), n_steps)
        lo = np.minimum(self.tcp.lo, raw_targets[:, :5])
        hi = np.maximum(self.tcp.hi, raw_targets[:, :5])
        at_limit = (np.isclose(shifted[:, :5], lo, atol=1e-6) | np.isclose(shifted[:, :5], hi, atol=1e-6))
        clipped = at_limit.sum(1).reshape(rows.sum(), n_steps)
        failed = failed.reshape(rows.sum(), n_steps)

        row_idx = torch.from_numpy(rows).to(base_chunk.device)
        diagnostics["active"][row_idx] = True
        diagnostics["achieved_offset_m"][row_idx] = torch.as_tensor(
            achieved, device=base_chunk.device, dtype=base_chunk.dtype
        )
        diagnostics["delta_q_norm_rad"][row_idx] = torch.as_tensor(
            delta_q, device=base_chunk.device, dtype=base_chunk.dtype
        )
        diagnostics["clipped_joint_values"][row_idx] = torch.from_numpy(clipped).to(base_chunk.device)
        diagnostics["solve_failed"][row_idx] = torch.from_numpy(failed).to(base_chunk.device)
        return corrected, diagnostics


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _append_jsonl(path, rows):
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_json(path, value):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def _git_metadata():
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short")}


def _arm_magnitudes(magnitudes, reverse_cm):
    arms = [float(x) for x in magnitudes]
    if 0.0 not in arms:
        arms.insert(0, 0.0)
    if reverse_cm:
        arms.append(-abs(float(reverse_cm)))
    return list(dict.fromkeys(arms))


def _empty_correction():
    return {
        "joint_dim": len(IK_JOINTS),
        "applied_steps": 0,
        "achieved_offset_cm_sum": 0.0,
        "delta_q_norm_rad_sum": 0.0,
        "clipped_joint_values": 0,
        "solve_failures": 0,
    }


def evaluate_arm(cenv, policy, corrector, conditions, checkpoint, repeat, signed_magnitude_cm, spec, completed, path):
    """Evaluate one signed offset, appending each completed condition batch."""
    from t1rl.envs.stages import OUTCOMES
    from t1rl.loop.chunk_env import T_EP, first_entries
    from t1rl.rl.agents.base import EXEC_STEPS

    stages = torch.tensor(spec["stages"], device=cenv.dev)
    direction = torch.tensor(spec["direction"], device=cenv.dev)
    magnitude_m = signed_magnitude_cm / 100.0
    for start in range(0, len(conditions), cenv.N):
        batch = conditions[start:start + cenv.N]
        pending = [c for c in batch if (checkpoint, repeat, float(signed_magnitude_cm), c["id"]) not in completed]
        if not pending:
            continue
        # A partial resumed batch is safe: reset/evaluate only the missing conditions.
        batch, b = pending, len(pending)
        cenv.reset_to(batch)
        records = []
        for condition in batch:
            d_out, side = cup_support(condition["cup_x"])
            records.append({
                "checkpoint": checkpoint,
                "repeat": repeat,
                "signed_magnitude_cm": float(signed_magnitude_cm),
                "condition_id": condition["id"],
                "condition": condition,
                "cup_x": condition["cup_x"],
                "cup_distance_to_support_m": d_out,
                "cup_distance_bin_cm": distance_bin(d_out),
                "cup_side": side,
                "outcome": "timeout",
                "length": T_EP,
                "stages": [[0, 0]],
                "correction": _empty_correction(),
            })
        done = np.zeros(b, dtype=bool)
        gate = torch.zeros(cenv.N, dtype=torch.bool, device=cenv.dev)
        corrected_chunk = chunk_diag = None
        for t in range(T_EP):
            if t % EXEC_STEPS == 0:
                obs, _, chunk, _ = policy.decide(*cenv.observe(), deterministic=True)
                gate = torch.isin(obs.stage, stages)
                gate[b:] = False
                corrected_chunk, chunk_diag = corrector.apply_chunk(chunk, magnitude_m, direction, gate, EXEC_STEPS)
            j = t % EXEC_STEPS
            act = cenv.last_target.clone()
            act[:b] = corrected_chunk[:b, j]
            stage, reason = cenv.eval_step(act)
            for i in np.nonzero(~done)[0]:
                rec = records[i]
                if stage[i] != rec["stages"][-1][1]:
                    rec["stages"].append([t + 1, int(stage[i])])
                if chunk_diag["active"][i, j]:
                    corr = rec["correction"]
                    corr["applied_steps"] += 1
                    corr["achieved_offset_cm_sum"] += float(chunk_diag["achieved_offset_m"][i, j]) * 100
                    corr["delta_q_norm_rad_sum"] += float(chunk_diag["delta_q_norm_rad"][i, j])
                    corr["clipped_joint_values"] += int(chunk_diag["clipped_joint_values"][i, j])
                    corr["solve_failures"] += int(chunk_diag["solve_failed"][i, j])
                if reason[i]:
                    rec["outcome"], rec["length"], done[i] = OUTCOMES[reason[i]], t + 1, True
            if done.all():
                break
        for rec in records:
            rec["stage_sequence"] = rec.pop("stages")
            rec["first_entry_steps"] = first_entries(rec["stage_sequence"])
        _append_jsonl(path, records)
        completed.update((checkpoint, repeat, float(signed_magnitude_cm), r["condition_id"]) for r in records)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--direction", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    p.add_argument("--frame", choices=("env",), required=True, help="Study 3 TCP frame; env-local XYZ")
    p.add_argument("--study-configs", nargs="+", default=["configs/study2.yaml", "configs/study1.yaml"])
    p.add_argument("--conditions", help="override each study config's condition file")
    p.add_argument("--magnitudes-cm", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--reverse-cm", type=float, default=4.0, help="negative-direction control; 0 disables it")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-conditions", type=int, help="debug/smoke-test subset")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--task", default="Move the cup over the wall and place it in the tray")
    return p.parse_args()


def main():
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    if any(s not in range(5) for s in args.stages):
        raise ValueError("stages must be in 0..4")
    direction = np.asarray(args.direction, dtype=np.float64)
    if not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("direction must be a finite nonzero vector")
    if any(not np.isfinite(x) or x < 0 for x in args.magnitudes_cm):
        raise ValueError("magnitudes-cm must contain finite nonnegative values; use reverse-cm for the control")
    if not np.isfinite(args.reverse_cm) or args.reverse_cm < 0:
        raise ValueError("reverse-cm must be finite and nonnegative")
    if args.max_conditions is not None and args.max_conditions < 1:
        raise ValueError("max-conditions must be positive")
    direction = (direction / np.linalg.norm(direction)).tolist()
    arms = _arm_magnitudes(args.magnitudes_cm, args.reverse_cm)

    studies = []
    for config_path in args.study_configs:
        full = os.path.join(ROOT, config_path)
        cfg = yaml.safe_load(open(full))
        cond_path = os.path.join(ROOT, args.conditions or cfg["eval_conditions"])
        checkpoint_path = os.path.join(ROOT, cfg["start_checkpoint"])
        model_path = os.path.join(checkpoint_path, "model.safetensors")
        checkpoint_config_path = os.path.join(checkpoint_path, "config.json")
        studies.append({
            "name": Path(config_path).stem,
            "config": config_path,
            "checkpoint": cfg["start_checkpoint"],
            "conditions": os.path.relpath(cond_path, ROOT),
            "conditions_sha256": _sha256(cond_path),
            "checkpoint_config_sha256": _sha256(checkpoint_config_path),
            "checkpoint_model_sha256": _sha256(model_path),
            "checkpoint_model_bytes": os.path.getsize(model_path),
            "n_env": cfg["n_env"],
        })
    if len({s["n_env"] for s in studies}) != 1:
        raise ValueError("all P0 study configs must use the same n_env")

    spec = {
        "schema_version": 1,
        "studies": studies,
        "direction": direction,
        "frame": args.frame,
        "magnitudes_cm": arms,
        "repeats": args.repeats,
        "stages": sorted(set(args.stages)),
        "ik_frame": "gripper_frame_link",
        "ik_joints": list(IK_JOINTS),
        "ik_solver": "Study 3 target-space iterative finite-difference DLS",
        "ik_damping_m": IK_DAMPING,
        "ik_iterations": IK_ITERS,
        "ik_tolerance_m": IK_TOL,
        "ik_failure_fallback": "unchanged frozen-VLA joint target",
        "max_conditions": args.max_conditions,
        "task": args.task,
    }
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "run_config.json")
    results_path = os.path.join(args.out, "episodes.jsonl")
    if os.path.exists(manifest_path):
        old = json.load(open(manifest_path))
        if not args.resume:
            raise FileExistsError(f"{manifest_path} exists; use --resume or a new --out")
        if old["spec"] != spec:
            raise ValueError("resume spec does not match the existing run_config.json")
    else:
        _write_json(manifest_path, {"created_unix": time.time(), "spec": spec, "git": _git_metadata()})

    prior = _load_jsonl(results_path)
    completed = {
        (r["checkpoint"], r["repeat"], float(r["signed_magnitude_cm"]), r["condition_id"]) for r in prior
    }
    app = launch(headless=True, enable_cameras=True)
    env, vla = None, None
    try:
        from t1rl.loop.chunk_env import ChunkEnv, make_env
        from t1rl.loop.train import Policy
        from t1rl.rl.agents.template import ZeroNoiseAgent
        from t1rl.vla.client import VLAClient

        env = make_env(studies[0]["n_env"], seed=0)
        cenv = ChunkEnv(env)
        cenv.reset()
        corrector = CartesianOffsetCorrector()
        agent = ZeroNoiseAgent(n_env=cenv.N, device=env.device)
        for study in studies:
            conditions = json.load(open(os.path.join(ROOT, study["conditions"])))["conditions"]
            if args.max_conditions:
                conditions = conditions[:args.max_conditions]
            log_path = os.path.join(args.out, f"vla_{study['name']}.log")
            vla = VLAClient(os.path.join(ROOT, study["checkpoint"]), log_path, task=args.task)
            policy = Policy(agent, vla, env.device)
            try:
                for repeat in range(args.repeats):
                    for magnitude in arms:
                        evaluate_arm(cenv, policy, corrector, conditions, study["name"], repeat, magnitude,
                                     spec, completed, results_path)
                        records = _load_jsonl(results_path)
                        _write_json(os.path.join(args.out, "report.json"), build_report(records))
                        print(f"[P0] {study['name']} repeat={repeat} offset={magnitude:+g} cm complete", flush=True)
            finally:
                vla.close()
                vla = None
    finally:
        if vla is not None:
            vla.close()
        close(app, env)


if __name__ == "__main__":
    main()
