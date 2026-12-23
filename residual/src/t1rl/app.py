"""Starts Isaac Sim for all sim programs.

- --portable-root: Kit writes its log, cache and settings to KIT_ROOT, not to the conda env.
- launch() takes the GPU lock first and does not start when another run holds it.
- Isaac Sim can hang. A process that does not call heartbeat() for two times expected_gap_s ends itself.
"""
import fcntl
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KIT_ROOT = os.path.join(ROOT, "cache", "kit")
GPU_LOCK = os.path.join(ROOT, "run_state", "gpu.lock")
_state = {}


def heartbeat(note=""):
    _state.update(last=time.time(), note=note)


def _watchdog():
    while True:
        time.sleep(10)
        idle = time.time() - _state["last"]
        if idle > 2 * _state["gap"]:
            hard_exit(3, f"no progress for {idle:.0f} s, last note {_state['note']!r}")


def hard_exit(code, reason):
    print(f"[t1rl.app] exit {code}: {reason}", flush=True)
    os._exit(code)


def register(expected_gap_s: float = 600.0):
    """Starts the watchdog. The SmolVLA server uses it too."""
    _state["gap"] = expected_gap_s
    heartbeat("launch")
    threading.Thread(target=_watchdog, daemon=True).start()


def gpu_lock():
    os.makedirs(os.path.dirname(GPU_LOCK), exist_ok=True)
    _state["lock"] = fd = os.open(GPU_LOCK, os.O_RDWR | os.O_CREAT, 0o644)  # held until the process ends
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another run holds the GPU lock {GPU_LOCK}")


def launch(headless: bool = True, expected_gap_s: float = 600.0, **kwargs):
    """expected_gap_s: the longest expected time between two heartbeat() calls, start-up included."""
    gpu_lock()
    register(expected_gap_s)

    from isaaclab.app import AppLauncher

    # Isaac Lab 2.2 selects the renderer with /renderer/activeGpu, whose
    # graphics-device index is not remapped by CUDA_VISIBLE_DEVICES.  Newer
    # Isaac Lab selects by CUDA index instead.  Backport that behavior only
    # when explicitly requested by a single-GPU launcher; physics already uses
    # the masked CUDA index supplied through ``device``.
    renderer_cuda_index = os.environ.get("T1RL_RENDERER_CUDA_INDEX")
    if renderer_cuda_index is not None:
        if not renderer_cuda_index.isdigit():
            raise ValueError(f"T1RL_RENDERER_CUDA_INDEX must be a non-negative integer, got {renderer_cuda_index!r}")
        original_resolve = AppLauncher._resolve_device_settings

        def resolve_device_by_cuda_index(launcher, launcher_args):
            original_resolve(launcher, launcher_args)
            launcher_args["active_gpu"] = None

        AppLauncher._resolve_device_settings = resolve_device_by_cuda_index
        cuda_selector = f"--/renderer/multiGpu/activeCudaGpus={renderer_cuda_index},"
        kwargs["kit_args"] = f"{kwargs.get('kit_args', '')} {cuda_selector}".strip()

    kit_args = f"--portable-root {KIT_ROOT} " + kwargs.pop("kit_args", "")
    app = AppLauncher(headless=headless, kit_args=kit_args.strip(), **kwargs).app
    heartbeat("app ready")
    return app


def close(app, env=None):
    """Closes the env first: app.close() hangs if the env is still open. The watchdog ends a close that takes more than 2 minutes."""
    if env is not None:
        env.close()
    _state["gap"] = 60
    heartbeat("closing")
    sys.stdout.flush()
    app.close()
