"""Record labeled Inner, Outer, and fixed-wall 18 cm rollout demos.

This is a presentation artifact generator, not an evaluation protocol.  Every
clip replays one condition whose outcome is already present in a completed
evaluation artifact, then asserts that the recorded replay has the same strict
outcome.  Run through ``scripts/run_when_gate_demos_gpu2.sh``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "results/study3/ronly"))
import eval_cross_gate as E  # noqa: E402

R6, M = E.R6, E.M
STEP = 1_000_192
FPS = 60.0
OUT = ROOT.parent / "docs/videos/when_gate_demos"

F5B_CONDS = "results/study4/conds/f5b_dev_n120.json"
H180_CONDS = "results/study6/conds/fixwall_test_h180_n240.json"

PROG_RUN = "runs/study4/hard_f5b_training/RONLY-HARD-F5B-R0_s1_20261210_165924_gpu0_a1"
QADV_RUN = "runs/study4/hard_f5b_training/RONLY-QADV-FLOOR020-HARD-F5B-R0_s1_20261211_052551_gpu0_a1"
LCB_RUN = "runs/study4/hard_f5b_training/RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0_s1_20261212_162441_gpu0_a1"

DEMOS = (
    {
        "scenario": "Inner", "condition_file": F5B_CONDS, "condition_id": 1,
        "training_run": PROG_RUN, "training_policy": "Progressive baseline",
        "deployment_gate": "Always", "gate_mode": "value", "threshold": -1.0e30, "beta": 0.0,
        "reference_eval": "runs/study4/lcb100_cross_gate/hard_f5b/RONLY-HARD-F5B-R0_s1/always/eval/eval_01000192.json",
        "expected": "strict", "filename": "inner_progressive_hard_s1_cond001_success.mp4",
    },
    {
        "scenario": "Inner", "condition_file": F5B_CONDS, "condition_id": 51,
        "training_run": PROG_RUN, "training_policy": "Progressive baseline",
        "deployment_gate": "Always", "gate_mode": "value", "threshold": -1.0e30, "beta": 0.0,
        "reference_eval": "runs/study4/lcb100_cross_gate/hard_f5b/RONLY-HARD-F5B-R0_s1/always/eval/eval_01000192.json",
        "expected": "fall", "filename": "inner_progressive_hard_s1_cond051_failure.mp4",
    },
    {
        "scenario": "Outer", "condition_file": F5B_CONDS, "condition_id": 3,
        "training_run": QADV_RUN, "training_policy": "QADV-floor",
        "deployment_gate": "Target-QADV > 0", "gate_mode": "value", "threshold": 0.0, "beta": 0.0,
        "reference_eval": "runs/study4/lcb100_cross_gate/hard_f5b/RONLY-QADV-FLOOR020-HARD-F5B-R0_s1/target_qadv_000/eval/eval_01000192.json",
        "expected": "strict", "filename": "outer_qadv_floor_hard_s1_cond003_success.mp4",
    },
    {
        "scenario": "Outer", "condition_file": F5B_CONDS, "condition_id": 9,
        "training_run": QADV_RUN, "training_policy": "QADV-floor",
        "deployment_gate": "Target-QADV > 0", "gate_mode": "value", "threshold": 0.0, "beta": 0.0,
        "reference_eval": "runs/study4/lcb100_cross_gate/hard_f5b/RONLY-QADV-FLOOR020-HARD-F5B-R0_s1/target_qadv_000/eval/eval_01000192.json",
        "expected": "timeout", "filename": "outer_qadv_floor_hard_s1_cond009_failure.mp4",
    },
    {
        "scenario": "Outer", "condition_file": F5B_CONDS, "condition_id": 9,
        "training_run": PROG_RUN, "training_policy": "Progressive baseline",
        "deployment_gate": "Always", "gate_mode": "value", "threshold": -1.0e30, "beta": 0.0,
        "reference_eval": "runs/study4/lcb100_cross_gate/hard_f5b/RONLY-HARD-F5B-R0_s1/always/eval/eval_01000192.json",
        "expected": "timeout", "filename": "outer_progressive_hard_s1_cond009_failure.mp4",
    },
    {
        "scenario": "18 cm OOD", "condition_file": H180_CONDS, "condition_id": 0,
        "training_run": LCB_RUN, "training_policy": "DCP-LCB (beta=0.5)",
        "deployment_gate": "Target-LCB beta=0.5 > 0", "gate_mode": "lcb", "threshold": 0.0, "beta": 0.5,
        "reference_eval": "runs/study6/h180_test_native_1m/RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0_s1/target_lcb_b050/eval/eval_01000192.json",
        "expected": "strict", "filename": "h180_dcp_lcb050_hard_s1_cond000_success.mp4",
    },
    {
        "scenario": "18 cm OOD", "condition_file": H180_CONDS, "condition_id": 9,
        "training_run": LCB_RUN, "training_policy": "DCP-LCB (beta=0.5)",
        "deployment_gate": "Target-LCB beta=0.5 > 0", "gate_mode": "lcb", "threshold": 0.0, "beta": 0.5,
        "reference_eval": "runs/study6/h180_test_native_1m/RONLY-DCP-LCB050-FLOOR020-HARD-F5B-R0_s1/target_lcb_b050/eval/eval_01000192.json",
        "expected": "timeout", "filename": "h180_dcp_lcb050_hard_s1_cond009_failure.mp4",
    },
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_condition(spec: dict) -> tuple[dict, str]:
    path = ROOT / spec["condition_file"]
    payload = json.loads(path.read_text())
    condition = payload["conditions"][spec["condition_id"]]
    assert int(condition["id"]) == spec["condition_id"]
    if spec["scenario"] in ("Inner", "Outer"):
        assert condition["zone"].lower() == spec["scenario"].lower()
    else:
        assert abs(float(condition["wall_height"]) - 0.18) < 1e-9
    return condition, sha(path)


def verify_reference(spec: dict) -> dict:
    doc = json.loads((ROOT / spec["reference_eval"]).read_text())
    matches = [ep for ep in doc["episodes"] if int(ep["cond"]) == spec["condition_id"]]
    assert len(matches) == 1 and matches[0]["outcome"] == spec["expected"], (spec, matches)
    return matches[0]


def load_policy(runner, spec: dict) -> dict:
    run = ROOT / spec["training_run"]
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    status = json.loads((run / "status.json").read_text())
    assert cfg["seed"] == 1 and status["stopped"] == "complete"
    assert status["counters"]["env_steps"] == STEP and status["nonfinite"] == 0
    ckpt, digest, manifest = E.verified_state(run, runner, STEP)
    runner.gate_mode = spec["gate_mode"]
    runner.gate_threshold = float(spec["threshold"])
    runner.gate_beta = float(spec["beta"])
    runner.score_source = "target"
    return {
        "source_group": cfg["group"], "run": spec["training_run"],
        "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": digest,
        "checkpoint_generation": manifest["generation"],
    }


def annotate(frame_rgb: np.ndarray, spec: dict, cond: dict, gate_on: bool) -> np.ndarray:
    rgb = np.asarray(frame_rgb[..., :3], dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    canvas = np.zeros((bgr.shape[0] + 112, bgr.shape[1], 3), dtype=np.uint8)
    canvas[112:] = bgr
    outcome = "SUCCESS" if spec["expected"] == "strict" else "FAILURE"
    color = (80, 230, 80) if spec["expected"] == "strict" else (80, 120, 255)
    lines = (
        f"{spec['scenario']} | {outcome} | condition {spec['condition_id']:03d} | residual {'ON' if gate_on else 'OFF'}",
        f"Hard-F5B union, 1M steps, seed 1 | {spec['training_policy']} | gate: {spec['deployment_gate']}",
        f"cup_x={cond['cup_x']:.3f} m | wall={100 * cond['wall_height']:.1f} cm | left: wrist camera | right: table camera",
    )
    for y, line in zip((30, 63, 96), lines):
        cv2.putText(canvas, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color if y == 30 else (235, 235, 235),
                    2 if y == 30 else 1, cv2.LINE_AA)
    cv2.putText(canvas, "WRIST", (18, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "TABLE", (bgr.shape[1] // 2 + 18, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def record_one(runner, spec: dict, cond: dict, provenance: dict) -> dict:
    work = OUT / Path(spec["filename"]).stem
    (work / "eval").mkdir(parents=True, exist_ok=False)
    (work / "logs").mkdir()
    runner.run_dir = str(work)
    runner.c["env_steps"] = STEP
    video = OUT / spec["filename"]
    partial = OUT / (spec["filename"] + ".partial.mp4")
    writer = None
    frames = 0
    gate_on_frames = 0
    original_step = runner._step

    def capture_step(action):
        nonlocal writer, frames, gate_on_frames
        result = original_step(action)
        runner.env.sim.render()
        cameras = []
        for name in ("wrist", "table"):
            image = runner.env.scene[f"{name}_camera"].data.output["rgb"][0].detach().cpu().numpy()[..., :3]
            cameras.append(image)
        combined = np.concatenate(cameras, axis=1)
        gate_on = bool(runner._gate_ev and runner._gate_ev[-1]["on"][0])
        canvas = annotate(combined, spec, cond, gate_on)
        if writer is None:
            writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                     (canvas.shape[1], canvas.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f"could not open video writer: {partial}")
        writer.write(canvas)
        frames += 1
        gate_on_frames += int(gate_on)
        return result

    runner._step = capture_step
    try:
        summary = runner.evaluate([cond], Path(spec["filename"]).stem)
    finally:
        runner._step = original_step
        if writer is not None:
            writer.release()

    eval_path = work / "eval" / f"eval_{STEP:08d}.json"
    observed = json.loads(eval_path.read_text())["episodes"][0]
    assert summary["n"] == 1 and summary["termination_mismatch"] == 0
    assert (observed["outcome"] == "strict") == (spec["expected"] == "strict"), (spec["filename"], observed)
    partial.replace(video)
    return {
        **{k: spec[k] for k in ("scenario", "condition_file", "condition_id", "training_policy",
                                "deployment_gate", "expected", "filename", "reference_eval")},
        **provenance,
        "condition_sha256": sha(ROOT / spec["condition_file"]),
        "cup_x_m": cond["cup_x"], "wall_height_m": cond["wall_height"],
        "observed_outcome": observed["outcome"], "episode_length": observed["length"],
        "frames": frames, "fps": FPS, "residual_on_frame_fraction": gate_on_frames / frames,
        "video_sha256": sha(video), "eval_artifact": str(eval_path.relative_to(ROOT.parent)),
    }


def write_readme(records: list[dict]) -> None:
    lines = [
        "# When-to-Add Residual RL rollout demos", "",
        "All clips use hard-F5B-union training, a 1M-step seed-1 checkpoint, and the policy's native deployment gate. "
        "Each condition was selected from an existing complete evaluation and its success/failure class was asserted again during recording. "
        "A non-success subtype (fall versus timeout) can change when extra per-step rendering is enabled. "
        "Extra rendering is for visualization, so these clips are presentation artifacts rather than new aggregate evidence.", "",
        "| Scenario | Outcome | Training setting / gate | Condition | Video |", "|---|---|---|---:|---|",
    ]
    for r in records:
        outcome = "success" if r["observed_outcome"] == "strict" else r["observed_outcome"]
        lines.append(f"| {r['scenario']} | {outcome} | {r['training_policy']} / {r['deployment_gate']} | "
                     f"{r['condition_id']} | [{r['filename']}]({r['filename']}) |")
    lines += ["", "See `manifest.json` for checkpoint, condition-set, reference-evaluation, and video hashes."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "status.json"
    prior = json.loads(status_path.read_text()) if status_path.is_file() else {"clips": []}
    completed = {r["filename"]: r for r in prior.get("clips", []) if (OUT / r["filename"]).is_file()}
    status = {"start": time.time(), "stopped": None, "physical_gpu": 2,
              "cuda_visible_devices": str(torch.cuda.current_device()), "python": platform.python_version(),
              "clips": list(completed.values())}
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    sim = env = client = None
    code = 1
    try:
        references = {spec["filename"]: verify_reference(spec) for spec in DEMOS}
        first_cfg = yaml.safe_load((ROOT / DEMOS[0]["training_run"] / "config.yaml").read_text())
        checkpoint = Path(first_cfg["sft_ckpt"]["path"])
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint

        M.KIT_ROOT = os.environ["T1RL_DEMO_KIT"]
        gpu_lock = ROOT / "run_state/gpu2.lock"
        gpu_lock.touch(exist_ok=True)
        M.GPU_LOCK = str(gpu_lock)
        status["gpu_lock"] = {"scope": "physical_gpu", "path": str(gpu_lock)}
        sim = M.launch()
        sys.path.insert(0, str(ROOT / "results/study3/ronly"))
        import dsrl_critic_gate
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        env = D.make_env(R6.N_ENV, 1)
        client = VLAClient(str(checkpoint), str(OUT / "vla_server.log"))
        runner = dsrl_critic_gate.DSRLCriticGate(
            env, client, "R0", 1, str(OUT / "runner"), device=env.device,
            gate_mode="value", gate_threshold=0.0, score_source="target",
        )
        obs, _ = env.reset()
        runner._reset_all(obs)

        current_run = None
        provenance = None
        for spec in DEMOS:
            if spec["filename"] in completed:
                print(f"[demo] reuse {spec['filename']}", flush=True)
                continue
            if spec["training_run"] != current_run:
                provenance = load_policy(runner, spec)
                current_run = spec["training_run"]
            else:
                runner.gate_mode = spec["gate_mode"]
                runner.gate_threshold = float(spec["threshold"])
                runner.gate_beta = float(spec["beta"])
            cond, _ = load_condition(spec)
            record = record_one(runner, spec, cond, provenance)
            record["reference_episode"] = references[spec["filename"]]
            status["clips"].append(record)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            print(f"[demo] complete {spec['filename']} outcome={record['observed_outcome']} frames={record['frames']}", flush=True)

        manifest = {"protocol": "presentation_rollout_replay_v1", "created_at": time.time(), "clips": status["clips"]}
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        write_readme(status["clips"])
        status.update(stopped="complete", end=time.time())
        code = 0
    except BaseException:
        status.update(stopped="error", end=time.time(), error=traceback.format_exc())
        traceback.print_exc()
    finally:
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        M.shutdown(sim, env, client, code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
