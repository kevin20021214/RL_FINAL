"""Shared runtime setup for the experiment entry points."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
RESIDUAL_ROOT = ROOT / "residual"


def runtime_environment(gpu: int, hf_home: Path, *, legacy_isaac: bool, external_warp: Path | None) -> dict[str, str]:
    """Return the environment used by the historical single-run launchers."""
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "T1RL_PHYSICAL_GPU": str(gpu),
            "T1RL_ISAAC_DEVICE": "cuda:0",
            "T1RL_SIM_DEVICE": "cuda:0",
            "T1RL_HF_HOME": str(hf_home),
            "HF_HOME": str(hf_home),
            "HF_LEROBOT_HOME": str(ROOT / "cache/lerobot"),
            "TORCH_HOME": str(ROOT / "cache/torch"),
            "TMPDIR": str(ROOT / "cache/tmp"),
            "PYTHONPYCACHEPREFIX": str(ROOT / "cache/pycache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMNI_KIT_ACCEPT_EULA": env.get("OMNI_KIT_ACCEPT_EULA", "YES"),
        }
    )
    old_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(RESIDUAL_ROOT / "src") + (os.pathsep + old_pythonpath if old_pythonpath else "")
    if legacy_isaac:
        env["T1RL_RENDERER_CUDA_INDEX"] = "0"
        env["T1RL_INIT_NO_RENDERER_WAIT_IDLE"] = "1"
    else:
        env.pop("T1RL_RENDERER_CUDA_INDEX", None)
        env.pop("T1RL_INIT_NO_RENDERER_WAIT_IDLE", None)
    if external_warp is None:
        env.pop("T1RL_WARP_EXTS", None)
    else:
        extension = external_warp / "omni.warp.core/config/extension.toml"
        if not extension.is_file():
            raise FileNotFoundError(f"missing NVIDIA Warp extension: {extension}")
        env["T1RL_WARP_EXTS"] = str(external_warp)
    return env


def display_command(command: Iterable[str]) -> str:
    return shlex.join(str(item) for item in command)


def run_commands(commands: list[list[str]], env: dict[str, str], *, execute: bool) -> None:
    for index, command in enumerate(commands, start=1):
        print(f"[{index}/{len(commands)}] {display_command(command)}", flush=True)
        if execute:
            Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
            subprocess.run(command, cwd=RESIDUAL_ROOT, env=env, check=True)
