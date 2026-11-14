"""Start Isaac Sim (sim process) and small process helpers.

The study code also kept a GPU lock, PID records and a watchdog here; the shared
version keeps only what training needs. `heartbeat`/`register` stay as no-ops so
the VLA server (copied unchanged) still imports.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def launch(headless: bool = True, **kwargs):
    """Start Isaac Sim before importing anything from isaaclab / t1rl.envs."""
    from isaaclab.app import AppLauncher

    return AppLauncher(headless=headless, **kwargs).app


def close(app, env=None):
    """Close the env first; app.close() hangs if the env is still open."""
    if env is not None:
        env.close()
    sys.stdout.flush()
    app.close()


def heartbeat(note=""):
    pass


def register(*args, **kwargs):
    pass
