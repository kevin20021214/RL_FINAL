#!/usr/bin/env python3
"""Convert a training-aligned SO-101 SkillGen run into a LeRobot v0.5 dataset.

Input run layout (created by ``generate_dataset.py``)::

    datasets/generated_skillgen_run/
    ├── dataset.hdf5
    └── videos/
        ├── wrist/
        │   ├── demo_000000.mp4
        │   └── ...
        └── table/
            ├── demo_000000.mp4
            └── ...

Raw SkillGen actions are Hybrid IK and are deliberately rejected by this converter. New runs made
by this repository's ``generate_dataset.py`` directly include aligned pre-step observations and
final ActionManager ``joint_pos_target`` values. Older runs must first pass through
``replay_skillgen_joint_targets.py``. This converter maps either correct format directly to
LeRobot; it never uses ``q[t+1]`` as a proxy action.

LeRobot's SO-101 follower defaults to degrees for the five arm motors and 0..100 for the gripper,
so those are the default output units.  Run this script in the ``lerobot_so101`` conda environment.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.video import RGBEncoderConfig


JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
MOTOR_FEATURE_NAMES = [f"{name}.pos" for name in JOINT_NAMES]
CAMERA_HEIGHT = 480
CAMERA_WIDTH = 640


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="SkillGen run directory containing dataset.hdf5 and videos/.",
    )
    parser.add_argument(
        "--input_file",
        type=Path,
        default=None,
        help="Optional HDF5 path; defaults to <dataset_dir>/dataset.hdf5.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,  # t1rl：必填，預設值會寫進唯讀的 SRC_DEMOS/lerobot
        help="LeRobot output root (must be under ROOT).",
    )
    parser.add_argument(
        "--repo_id",
        default="local/so101_skillgen",
        help="LeRobot repository identifier stored in metadata (local conversion does not upload).",
    )
    parser.add_argument(
        "--task",
        default="Move the cup over the wall and place it in the tray",
        help="Language task attached to every frame.",
    )
    parser.add_argument("--fps", type=int, default=60, help="Dataset/video FPS.")
    parser.add_argument(
        "--joint_units",
        choices=("lerobot", "radians"),
        default="lerobot",
        help="'lerobot': arm degrees + gripper 0..100; 'radians': raw simulator radians.",
    )
    parser.add_argument("--vcodec", default="h264", help="Codec used for LeRobot camera videos.")
    parser.add_argument(
        "--include_failed_replays",
        action="store_true",
        help="Include episodes whose Hybrid-IK replay did not satisfy the final success condition.",
    )
    parser.add_argument(
        "--reset_tolerance",
        type=float,
        default=1e-4,
        help="Maximum reset observation error [rad] relative to the stored initial state.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    return parser.parse_args()


def numeric_demo_key(name: str) -> int:
    try:
        return int(name.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Unexpected HDF5 demo name: {name!r}") from exc


def to_lerobot_joint_units(joint_position_rad: np.ndarray, units: str) -> np.ndarray:
    """Convert Isaac joint radians to the SOFollower feature units used by LeRobot."""
    q = np.asarray(joint_position_rad, dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != len(JOINT_NAMES):
        raise ValueError(f"Expected joint trajectory (T, 6), got {q.shape}.")
    if units == "radians":
        return q.copy()

    q_out = np.rad2deg(q).astype(np.float32)
    # Simulator gripper range is -10..100 degrees; SOFollower exposes it as calibrated 0..100.
    q_out[:, 5] = np.clip((q_out[:, 5] + 10.0) * (100.0 / 110.0), 0.0, 100.0)
    return q_out


def read_joint_names(group: h5py.Group) -> list[str]:
    encoded_names = group.attrs.get("joint_names")
    if encoded_names is None:
        # Direct generate_dataset.py output is explicitly recorded in canonical order. Replayed
        # datasets carry the attribute because they may be consumed independently.
        return JOINT_NAMES.copy()
    if isinstance(encoded_names, bytes):
        encoded_names = encoded_names.decode("utf-8")
    import json

    names = list(json.loads(str(encoded_names)))
    if sorted(names) != sorted(JOINT_NAMES):
        raise ValueError(f"{group.name} joint names do not match SO-101: {names}")
    return names


def load_aligned_episode(group: h5py.Group, reset_tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Load pre-step states and true targets, validating frame 0 against initial_state."""
    required_paths = (
        "observations/joint_position",
        "observations/joint_velocity",
        "joint_pos_target",
        "initial_state/articulation/robot/joint_position",
        "initial_state/articulation/robot/joint_velocity",
    )
    missing = [path for path in required_paths if path not in group]
    if missing:
        raise KeyError(
            f"{group.name} is not a joint-target replay (missing {missing}). Run "
            "scripts/replay_skillgen_joint_targets.py first; q[t+1] fallback is intentionally disabled."
        )

    stored_names = read_joint_names(group)
    reorder = [stored_names.index(name) for name in JOINT_NAMES]
    q_rad = np.asarray(group["observations/joint_position"], dtype=np.float32)[:, reorder]
    qd_rad = np.asarray(group["observations/joint_velocity"], dtype=np.float32)[:, reorder]
    target_rad = np.asarray(group["joint_pos_target"], dtype=np.float32)[:, reorder]
    initial_q = np.asarray(group["initial_state/articulation/robot/joint_position"], dtype=np.float32)[0, reorder]
    initial_qd = np.asarray(group["initial_state/articulation/robot/joint_velocity"], dtype=np.float32)[0, reorder]

    if q_rad.shape != target_rad.shape or q_rad.shape != qd_rad.shape:
        raise ValueError(
            f"{group.name} alignment mismatch: q={q_rad.shape}, qd={qd_rad.shape}, "
            f"target={target_rad.shape}."
        )
    if q_rad.ndim != 2 or q_rad.shape[1] != len(JOINT_NAMES) or q_rad.shape[0] == 0:
        raise ValueError(f"{group.name} has invalid aligned trajectory shape: {q_rad.shape}")
    if not np.isfinite(q_rad).all() or not np.isfinite(qd_rad).all() or not np.isfinite(target_rad).all():
        raise ValueError(f"{group.name} contains NaN or infinity.")

    reset_q_error = float(np.max(np.abs(q_rad[0] - initial_q)))
    reset_qd_error = float(np.max(np.abs(qd_rad[0] - initial_qd)))
    if reset_q_error > reset_tolerance or reset_qd_error > reset_tolerance:
        raise ValueError(
            f"{group.name} frame 0 is not the true reset observation: "
            f"q_error={reset_q_error:.3e}, qd_error={reset_qd_error:.3e}, "
            f"tolerance={reset_tolerance:.3e}."
        )
    return q_rad, target_rad


def resolve_video_dir(dataset_dir: Path, h5_path: Path) -> Path:
    preferred = dataset_dir / "videos"
    if preferred.is_dir():
        return preferred
    # Backward compatibility with runs generated before the single-folder layout change.
    legacy = h5_path.parent / f"{h5_path.stem}_videos"
    if legacy.is_dir():
        return legacy
    raise FileNotFoundError(f"No video directory found at {preferred} or {legacy}.")


def read_split_video(video_path: Path, expected_frames: int):
    """Yield wrist/table RGB frames from a legacy 1280x480 side-by-side MP4."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        frame_index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if bgr.shape[:2] != (CAMERA_HEIGHT, CAMERA_WIDTH * 2):
                raise ValueError(
                    f"{video_path} frame {frame_index} has shape {bgr.shape}; "
                    f"expected ({CAMERA_HEIGHT}, {CAMERA_WIDTH * 2}, 3)."
                )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield np.ascontiguousarray(rgb[:, :CAMERA_WIDTH]), np.ascontiguousarray(rgb[:, CAMERA_WIDTH:])
            frame_index += 1
        if frame_index != expected_frames:
            raise ValueError(
                f"Frame/action mismatch for {video_path.name}: video={frame_index}, HDF5={expected_frames}."
            )
    finally:
        capture.release()


def read_camera_videos(wrist_path: Path, table_path: Path, expected_frames: int):
    """Yield synchronized RGB frames from the independent 640x480 camera MP4s."""
    wrist_capture = cv2.VideoCapture(str(wrist_path))
    table_capture = cv2.VideoCapture(str(table_path))
    if not wrist_capture.isOpened() or not table_capture.isOpened():
        wrist_capture.release()
        table_capture.release()
        raise RuntimeError(f"Unable to open camera videos: wrist={wrist_path}, table={table_path}")

    try:
        for frame_index in range(expected_frames):
            wrist_ok, wrist_bgr = wrist_capture.read()
            table_ok, table_bgr = table_capture.read()
            if not wrist_ok or not table_ok:
                raise ValueError(
                    f"Frame/action mismatch for demo {wrist_path.stem}: camera videos ended at "
                    f"frame {frame_index}, HDF5={expected_frames}."
                )
            for camera_name, path, bgr in (
                ("wrist", wrist_path, wrist_bgr),
                ("table", table_path, table_bgr),
            ):
                if bgr.shape[:2] != (CAMERA_HEIGHT, CAMERA_WIDTH):
                    raise ValueError(
                        f"{path} {camera_name} frame {frame_index} has shape {bgr.shape}; "
                        f"expected ({CAMERA_HEIGHT}, {CAMERA_WIDTH}, 3)."
                    )
            yield (
                np.ascontiguousarray(cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2RGB)),
                np.ascontiguousarray(cv2.cvtColor(table_bgr, cv2.COLOR_BGR2RGB)),
            )

        wrist_extra, _ = wrist_capture.read()
        table_extra, _ = table_capture.read()
        if wrist_extra or table_extra:
            raise ValueError(
                f"Frame/action mismatch for demo {wrist_path.stem}: one or both camera videos "
                f"contain more than {expected_frames} frames."
            )
    finally:
        wrist_capture.release()
        table_capture.release()


def resolve_demo_videos(video_dir: Path, demo_id: int) -> tuple[Path, Path | None]:
    """Return (wrist, table), or (legacy_combined, None) for old generated runs."""
    filename = f"demo_{demo_id:06d}.mp4"
    wrist_path = video_dir / "wrist" / filename
    table_path = video_dir / "table" / filename
    if wrist_path.is_file() and table_path.is_file():
        return wrist_path, table_path
    if wrist_path.exists() != table_path.exists():
        raise FileNotFoundError(
            f"Incomplete camera pair for demo_{demo_id}: wrist={wrist_path.is_file()}, "
            f"table={table_path.is_file()}."
        )

    legacy_path = video_dir / filename
    if legacy_path.is_file():
        return legacy_path, None
    raise FileNotFoundError(
        f"Missing videos for demo_{demo_id}: expected {wrist_path} and {table_path}, "
        f"or legacy combined video {legacy_path}."
    )


def make_features() -> dict:
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": MOTOR_FEATURE_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": MOTOR_FEATURE_NAMES,
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.table": {
            "dtype": "video",
            "shape": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
    }


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    h5_path = (args.input_file or (dataset_dir / "dataset.hdf5")).expanduser().resolve()
    output_dir = (args.output_dir or (dataset_dir / "lerobot")).expanduser().resolve()
    video_dir = resolve_video_dir(dataset_dir, h5_path)

    if not h5_path.is_file():
        raise FileNotFoundError(f"Input HDF5 not found: {h5_path}")
    if args.fps <= 0:
        raise ValueError(f"--fps must be positive, got {args.fps}.")
    if args.reset_tolerance < 0:
        raise ValueError(f"--reset_tolerance must be non-negative, got {args.reset_tolerance}.")

    # Validate the replay format before touching an existing LeRobot output. This prevents an old
    # q[t+1]-based SkillGen run from silently producing another incorrectly supervised dataset.
    with h5py.File(h5_path, "r") as source:
        if "data" not in source:
            raise KeyError(f"{h5_path} does not contain the Isaac Lab 'data' group.")
        all_demo_names = sorted(source["data"].keys(), key=numeric_demo_key)
        if not all_demo_names:
            raise ValueError(f"No demos found in {h5_path}.")
        # Fail with the explicit replay instruction before interpreting replay_success attributes.
        load_aligned_episode(source["data"][all_demo_names[0]], args.reset_tolerance)
        demo_names = [
            name
            for name in all_demo_names
            if args.include_failed_replays
            or bool(
                source["data"][name].attrs.get(
                    "replay_success", source["data"][name].attrs.get("success", False)
                )
            )
        ]
        failed_replays = len(all_demo_names) - len(demo_names)
        if not demo_names:
            raise ValueError(
                "No successful replay episodes are available. Inspect replay_success in the replay HDF5, "
                "or pass --include_failed_replays only if failed trajectories are intentionally wanted."
            )
        # Check every eligible episode before deleting --output_dir. Shape/reset validation is
        # repeated during conversion when the arrays are actually consumed.
        for demo_name in demo_names:
            load_aligned_episode(source["data"][demo_name], args.reset_tolerance)

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output_dir}. Pass --overwrite to replace it.")
        shutil.rmtree(output_dir)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=output_dir,
        fps=args.fps,
        robot_type="so101_follower",
        features=make_features(),
        use_videos=True,
        image_writer_threads=4,
        video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(
            vcodec=args.vcodec,
            pix_fmt="yuv420p",
            g=2,
            crf=18,
            preset="veryfast" if args.vcodec in ("h264", "libx264") else None,
            video_backend="pyav",
        ),
    )

    total_frames = 0
    with h5py.File(h5_path, "r") as source:
        total_episodes = len(demo_names)
        conversion_start = time.monotonic()
        print(
            f"[convert] found {len(all_demo_names)} joint-target episodes; converting "
            f"{total_episodes} successful episodes and excluding {failed_replays} failed replays. "
            "Progress will be reported every 10 episodes.",
            flush=True,
        )

        for episode_index, demo_name in enumerate(demo_names):
            source_demo_id = numeric_demo_key(demo_name)
            group = source["data"][demo_name]
            q_rad, target_rad = load_aligned_episode(group, args.reset_tolerance)
            q = to_lerobot_joint_units(q_rad, args.joint_units)
            targets = to_lerobot_joint_units(target_rad, args.joint_units)
            num_frames = q.shape[0]
            wrist_video_path, table_video_path = resolve_demo_videos(video_dir, source_demo_id)
            if table_video_path is None:
                frame_iterator = read_split_video(wrist_video_path, num_frames)
                source_description = f"legacy combined {wrist_video_path.name}"
            else:
                frame_iterator = read_camera_videos(wrist_video_path, table_video_path, num_frames)
                source_description = f"wrist/{wrist_video_path.name} + table/{table_video_path.name}"

            decoded_frames = 0
            for t, (wrist_rgb, table_rgb) in enumerate(frame_iterator):
                dataset.add_frame(
                    {
                        "observation.state": q[t],
                        "action": targets[t],
                        "observation.images.wrist": wrist_rgb,
                        "observation.images.table": table_rgb,
                        "task": args.task,
                    }
                )
                decoded_frames += 1

            dataset.save_episode(parallel_encoding=True)
            total_frames += decoded_frames
            completed_episodes = episode_index + 1
            if completed_episodes % 10 == 0 or completed_episodes == total_episodes:
                elapsed_seconds = max(time.monotonic() - conversion_start, 1e-6)
                episodes_per_minute = completed_episodes / elapsed_seconds * 60.0
                remaining_episodes = total_episodes - completed_episodes
                eta_seconds = remaining_episodes / max(completed_episodes / elapsed_seconds, 1e-6)
                print(
                    f"[convert] progress: {completed_episodes}/{total_episodes} episodes "
                    f"({completed_episodes / total_episodes:.1%}), {total_frames} frames, "
                    f"{episodes_per_minute:.1f} episodes/min, ETA {eta_seconds / 60.0:.1f} min; "
                    f"last={demo_name} ({source_description})",
                    flush=True,
                )

    print("[convert] all episodes converted; finalizing LeRobot metadata and videos...", flush=True)
    dataset.finalize()
    print(
        f"[convert] done: {len(demo_names)} episodes, {total_frames} frames\n"
        f"[convert] LeRobot dataset: {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
