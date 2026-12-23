"""SO-101 Bench, single object -> plastic bin (bench_bin1): paths, the 16 objects and timing. No Isaac import.

The benchmark (cloned under large_files/so101_bench/repo, commit 470e09e2 + port62.patch) is
imported for its constants, layout sampler and termination rules; this folder only adds what the When-gate trainer
(results/study3/ronly) needs from an environment.
"""
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # residual/
MAIN = Path(subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                           capture_output=True, text=True, check=True).stdout.strip()).parent
DATA = Path(os.environ.get("SO101_BENCH_DATA", MAIN / "large_files/so101_bench"))
BENCH = DATA / "repo"
BENCH_PKG = BENCH / "source/so101_bench"

# env i always holds object i (the USD of an env is fixed at start-up). All: one rigid body, "seen" split, exactly 20
# single-object bin demonstrations each in so101_bench_sim.
KNOWN = ("altoids container", "black pen", "black tape", "blue bowl", "blue pliers", "blue scissors", "flower pot",
         "green clip", "grey toy car", "pink eraser", "red tape", "white pen", "yellow screwdriver", "yellow toy car",
         "yellow wires", "cardboard box")
# BIN1_OBJECT=<name>: every env holds that object. No demonstration that SmolVLA was trained on shows the toothbrush.
ALL_OBJECTS = (*KNOWN, "purple toothbrush")
ONLY = os.environ.get("BIN1_OBJECT", "")
assert not ONLY or ONLY in ALL_OBJECTS, ONLY
OBJECTS = (ONLY,) * len(KNOWN) if ONLY else KNOWN
N_ENV = len(OBJECTS)
TASK = "Place each object in the plastic bin"  # the demonstrations' string for single-object bin episodes

HZ, DECIMATION = 30, 8
HOLD_STEPS = math.ceil(1.5 * HZ)        # the official evaluator holds the initial pose for 1.5 s of the 30 s budget ...
POLICY_STEPS = 30 * HZ - HOLD_STEPS     # ... so a policy gets 855 steps. Here the hold is skipped (settled start).
CONFIRM_STEPS = 5 * HZ                  # success / failure must hold 5 s
T_EP = 1008                             # hard cap = 63 chunks of 16 > 855 + 149 (a confirmation may run past the budget)
MAX_JOINT_STEP_RAD = math.radians(15.0)
CONTACT_N = 0.05                        # ROBOT_CONTACT_FORCE_THRESHOLD_N
BIN_MOVE_LIMIT_M = 0.5 * 0.0254         # BIN_DISPLACEMENT_LIMIT_M
MIN_SUCCESS_AGE_S, MIN_FAILURE_AGE_S = 0.5, 1.0


def bench_scripts():
    """The benchmark's own Isaac-free loader: scripts/task_generation.py (constants, layouts, benchmark)."""
    p = str(BENCH / "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    import task_generation

    return task_generation


def fresh_kit(name):
    """A Kit root holding only the warm cache/ and data/ of the main tree's cache/kit (screen_m1.launch refuses one with logs/).
    One folder per job name, rebuilt on every start, so folders do not pile up."""
    src, dst = MAIN / "residual/cache/kit", ROOT / f"cache/kit_bin1_{name}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for d in ("cache", "data"):
        shutil.copytree(src / d, dst / d, symlinks=True) if (src / d).is_dir() else (dst / d).mkdir()
    return str(dst)
