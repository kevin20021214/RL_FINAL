"""Start-up and shutdown of Isaac Sim for all training and evaluation programs. KIT_ROOT (set by the caller) is a fresh copy of
cache/kit with only its cache/ and data/ folders, because Kit rewrites its logs at every start."""
import os
import sys

MAIN = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
GPU_LOCK = f"{MAIN}/run_state/gpu.lock"
KIT_ROOT = f"{MAIN}/cache/kit_s3m1"


def launch():
    from t1rl import app

    assert os.path.realpath(app.ROOT) == MAIN, app.ROOT
    assert os.path.isdir(os.path.join(KIT_ROOT, "cache")) and not os.path.exists(os.path.join(KIT_ROOT, "logs")), KIT_ROOT
    app.KIT_ROOT, app.GPU_LOCK = KIT_ROOT, GPU_LOCK  # app.launch() reads these module globals at call time
    kit_args = ""
    if warp_exts := os.environ.get("T1RL_WARP_EXTS"):
        warp_exts = os.path.realpath(warp_exts)
        assert os.path.isfile(os.path.join(warp_exts, "omni.warp.core/config/extension.toml")), warp_exts
        assert os.path.isfile(os.path.join(warp_exts, "omni.warp/config/extension.toml")), warp_exts
        kit_args += f" --ext-folder {warp_exts}"
        experience = os.path.join(MAIN, "configs/isaaclab.python.headless.rendering.warp19.kit")
    else:
        experience = ""
    device = os.environ.get("T1RL_ISAAC_DEVICE", "cuda:0")
    return app.launch(headless=True, expected_gap_s=1800, enable_cameras=True, device=device,
                      kit_args=kit_args, experience=experience)


def shutdown(sim, env, client, code):
    """app.close() can end the process with exit code 0, so an error ends through hard_exit()."""
    from t1rl.app import close, hard_exit

    if code == 0 and sim is not None:
        try:
            if client is not None:
                client.close()
        finally:
            close(sim, env)
        return
    try:
        if client is not None:
            client.close()
        if env is not None:
            env.close()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        hard_exit(code or 1, "error, see above")
