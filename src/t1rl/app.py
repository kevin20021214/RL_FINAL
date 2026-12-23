"""Start Isaac Sim (sim process) and small process helpers.

`heartbeat` and `register` do nothing here; the VLA server calls them.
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
