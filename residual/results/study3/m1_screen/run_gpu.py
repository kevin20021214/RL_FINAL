"""Run one study-3 GPU process and record it in results/study3/gpu_ledger.jsonl (stdlib only; the pilot's gpu_run.py
with the 2 h probe budget replaced by a hang guard). Run it with the full lerobot_so101 python path (executor prompt 5).

GPU time = wall clock of the process from start to exit (its VLA servers are children, inside the same window).
Before starting: the GPU must have no compute process and the shared GPU lock must be free, else exit 75 (no waiting).
The child gets PROBE_DEADLINE = start + PLAN_CAP (it starts no batch it cannot finish by then); its process group is
SIGKILLed at start + KILL_AT so a hang cannot hold the GPU. Either one firing is a stop to report, not a retry.
usage: <lerobot_so101 python> results/study3/m1_screen/run_gpu.py <name> -- <cmd ...>
"""
import fcntl
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

PLAN_CAP, KILL_AT = 4 * 3600, 4.5 * 3600  # expected ~1.3 h; these only catch a run that went wrong
MAIN = Path(__file__).resolve().parents[3]  # RL_FINAL copy: repo root (residual/), was an absolute path
GPU_LOCK = MAIN / "run_state/gpu.lock"
LEDGER = MAIN / "results/study3/gpu_ledger.jsonl"


def gpu_busy():
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    # NFS requires a write-capable descriptor for an exclusive flock.
    fd = os.open(GPU_LOCK, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = ""
    except BlockingIOError:
        locked = "gpu.lock held"
    finally:
        os.close(fd)  # closing releases the test lock
    return "; ".join(x for x in (apps, locked) if x)


def main(name, cmd):
    log = lambda rec: LEDGER.open("a").write(json.dumps(rec) + "\n")  # noqa: E731
    head = subprocess.run(["git", "-C", str(MAIN), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    base = {"name": name, "launcher": sys.executable, "launcher_python": platform.python_version(), "head": head,
            "cmd": cmd, "env": {k: os.environ.get(k) for k in ("PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES")}}
    busy = gpu_busy()
    if busy:
        log({**base, "skipped": f"GPU busy: {busy}", "seconds": 0})
        print("GPU busy:", busy, flush=True)
        return 75
    start = time.time()
    deadline = start + PLAN_CAP
    p = subprocess.Popen(cmd, cwd=MAIN, start_new_session=True, env={**os.environ, "PROBE_DEADLINE": str(deadline)})
    killed = False
    while p.poll() is None:
        if time.time() > start + KILL_AT:
            os.killpg(p.pid, signal.SIGKILL)  # own process group: the screen and its VLA servers only
            killed = True
            p.wait()
        time.sleep(2)
    end = time.time()
    log({**base, "start": start, "end": end, "seconds": round(end - start, 1), "rc": p.returncode, "killed": killed,
         "deadline": deadline, "start_local": time.strftime("%F %T", time.localtime(start)),
         "end_local": time.strftime("%F %T", time.localtime(end))})
    print(f"{name}: {end - start:.0f} s, rc {p.returncode}, killed {killed}", flush=True)
    return 0 if p.returncode == 0 and not killed else 1


if __name__ == "__main__":
    i = sys.argv.index("--")
    sys.exit(main(sys.argv[1], sys.argv[i + 1:]))
