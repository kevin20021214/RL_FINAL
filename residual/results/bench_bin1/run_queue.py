"""Job queue of bench_bin1, one GPU job at a time. Standard library only.
  setsid nohup python3 results/bench_bin1/run_queue.py --gpus 0,1,2,3 --phases bc,base > runs/bench_bin1/queue.out 2>&1 &
Phases, in order; each one needs the ones before it:
  bc     BC SmolVLA, 30k steps
  base   every checkpoint on dev -> select_base.py -> test and probe rollouts of the chosen one -> fit_features.py
  smoke  the three gates, 2,048 steps each
  seed1  three arms, seed 1, then their final test evaluations -> go_nogo.py (exit code 3 = stop and report; never continues by itself)
  rest   seeds 2-5 (needs go.json)
The simulator checks (sim_check.py settle / replay / speed) come first and are read by a person: base refuses to start without settled.json.
Rules: a GPU must be empty, or listed in --share with enough free memory; never two of our jobs on one GPU; after a start at least one GPU of the machine
must keep 6 GiB free (below that the machine kills the largest user). Jobs that were killed start again (training from its last checkpoint, or
from scratch if it has none); two Python errors in a row, or MAX_TRY starts, stop the queue. When the GPU quota is nearly used up a training run is asked to
save and end (STOP file) and continues after the 0:00 reset.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = "runs/bench_bin1"
ARMS = ("progressive", "critic-value-target-floor", "critic-lcb-target-floor")
PHASES = ("bc", "base", "smoke", "seed1", "rest")
MAX_TRY, KEEP_FREE_MIB, RATE = 20, 6500, 1.3
STOP_AT_S = 900          # quota seconds left at which a running training is asked to save
MIN_TRAIN_S = 2 * 3600   # a training run starts only with this much quota left
SIM_MIB, BC_MIB = 17000, 16500  # measured: 16.5 GB for a training run (simulator + VLA + SAC), 16 GB for BC
BC_STEPS = range(5000, 30001, 5000)
ALPHA, TAG = 0.20, ""     # residual bound; --alpha 0.05 puts the runs in train_a005/ and final_a005/ (summary.py reads BIN1_TAG)


@dataclass
class Job:
    name: str
    out: str                    # folder; "" for CPU steps
    cmd: list
    kind: str                   # train | eval | bc | cpu
    done: object = None         # CPU / BC: callable
    need_s: int = 1800
    mib: int = SIM_MIB
    env: dict = field(default_factory=dict)


def ckpt(step):
    return f"{R}/bc/checkpoints/{step:06d}/pretrained_model"


def sim(*a):
    return ["scripts/gpu_isolate.sh", "{gpu}", "scripts/env_sim.sh", "python", "results/bench_bin1/run_bin1.py", *a]


def cpu(*a):
    return ["scripts/env_vla.sh", "python", *a]


def train_job(gate, seed, smoke=False):
    d = f"{R}/{'smoke' if smoke else 'train'}{TAG}/{gate}_s{seed}{'_smoke' if smoke else ''}"
    return Job(f"{Path(d).name}{TAG}", d, sim("train", "--gate", gate, "--seed", str(seed), *(["--smoke"] if smoke else []), "--alpha", str(ALPHA),
                                             "--run_dir", d), "eval" if smoke else "train")


def eval_job(gate, seed):
    d = f"{R}/final{TAG}/{gate}_s{seed}"
    return Job(f"final_{gate}_s{seed}{TAG}", d, sim("eval", "--run_dir", f"{R}/train{TAG}/{gate}_s{seed}", "--out", d), "eval", need_s=3600)


def jobs(phase):
    if phase == "bc":
        return [Job("bc", f"{R}/bc", ["results/bench_bin1/train_bc.sh", "{gpu}", f"{R}/bc"], "bc", lambda: (ROOT / ckpt(30000) / "model.safetensors").exists(),
                    MIN_TRAIN_S, BC_MIB)]
    if phase == "base":
        dev = [f"{R}/base/dev_{s:06d}" for s in BC_STEPS]
        # 30k first: the earlier checkpoints matter only if it is above 40 % (select_base.py), so otherwise they are skipped
        j = [Job(Path(d).name, d, sim("base", "--ckpt", ckpt(s), "--set", "dev", "--out", d), "eval",
                 None if d == dev[-1] else lambda d=d: complete(d) or (complete(dev[-1]) and status(dev[-1])["summary"]["success_strict"] <= 0.40))
             for s, d in sorted(zip(BC_STEPS, dev), reverse=True)]
        j.append(Job("select_base", "", cpu("results/bench_bin1/select_base.py", *dev), "cpu", (HERE / "base.json").exists))
        for s, extra in (("test", ()), ("probe", ("--record",))):
            j.append(Job(f"base_{s}", f"{R}/base/{s}", sim("base", "--ckpt", "{base}", "--set", s, *extra, "--out", f"{R}/base/{s}"), "eval"))
        j.append(Job("fit_features", "", cpu("results/bench_bin1/fit_features.py", f"{R}/base/probe"), "cpu", (HERE / "attn_query_bin1.json").exists))
        return j
    if phase == "smoke":
        return [train_job(g, 1, True) for g in ARMS]
    seeds = (1,) if phase == "seed1" else (2, 3, 4, 5)
    # seed 1: the two critic gates first; the progressive control had no success in training after 20k steps in its first 188k
    arms = (*ARMS[1:], ARMS[0]) if phase == "seed1" else ARMS
    j = [f(g, s) for s in seeds for f in (train_job, eval_job) for g in arms]
    if phase == "seed1":
        j.append(Job(f"go_nogo{TAG}", "", cpu("results/bench_bin1/go_nogo.py"), "cpu", (HERE / f"go{TAG}.json").exists))
    return j


def missing(phase):
    """What the phase needs before it starts, or None."""
    need = {"base": ["settled.json"], "smoke": ["settled.json", "base.json", "attn_query_bin1.json"], "seed1": ["base.json", "attn_query_bin1.json"],
            "rest": [f"go{TAG}.json"]}.get(phase, [])
    return next((f for f in need if not (HERE / f).exists()), None)


def status(out):
    try:
        return json.loads((ROOT / out / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def running(out):
    """A live process of this user whose command line has the job's folder as a whole argument (also finds jobs of an earlier queue)."""
    r = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "--", re.escape(out) + r"( |$)"], capture_output=True, text=True).stdout.split()
    return [int(p) for p in r if int(p) != os.getpid()]


def complete(out):
    return status(out).get("stopped") == "complete"


def logs_of(j):
    return [ROOT / R / "logs" / f"{j.name}.log", *([ROOT / j.out / "logs/vla_server.log"] if j.out else [])]


def out_of_memory(j, before):
    """The last start ended because the GPU was full: other people's jobs may come onto a GPU that was empty at the start (seen twice), so this is
    retried on a free GPU and not counted as a Python error. MAX_TRY still limits it. before: log sizes at the start, so only new text counts."""
    t = ""
    for f in logs_of(j):
        if f.exists():
            n, size = before.get(f, 0), f.stat().st_size
            with open(f, "rb") as h:
                h.seek(max(n if n <= size else 0, size - 50000))  # a smaller file is a new one (folder moved aside)
                t += h.read().decode(errors="replace")
    return bool(re.search(r"CUDA out of memory|OutOfMemoryError|ERROR_OUT_OF_DEVICE_MEMORY", t))


def commits(j):
    return {f.name for f in (ROOT / j.out / "ckpt/commits").glob("*.json")} if j.out else set()


def is_done(j):
    return bool(j.done()) if j.done else complete(j.out)


def mode(j):
    """new | resume | redo (folder without anything to continue from: moved aside first)"""
    d = ROOT / j.out
    if not d.exists():
        return "new"
    if j.kind == "train":
        return "resume" if list((d / "ckpt/commits").glob("*.json")) else "redo"
    if j.kind == "bc":
        return "resume" if (d / "checkpoints/last").exists() else "redo"
    return "new" if j.out.startswith(f"{R}/final") else "redo"  # run_bin1.py eval keeps its finished gates


def smi(q, what="gpu"):
    t = subprocess.run(["nvidia-smi", f"--query-{what}={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
    return [[c.strip() for c in ln.split(",")] for ln in t.splitlines() if ln.strip()]


def pick_gpu(gpus, share, mib, G=None, P=None, uid=None):
    """First usable GPU index or None. G: [index, uuid, used, total]; P: [uuid, pid]."""
    G = G or smi("index,uuid,memory.used,memory.total")
    P = smi("gpu_uuid,pid", "compute-apps") if P is None else P
    owner = uid or (lambda p: os.stat(f"/proc/{p}").st_uid if os.path.exists(f"/proc/{p}") else None)
    free = {int(g[0]): int(g[3]) - int(g[2]) for g in G}
    for i, uuid, used, _ in G:
        i, pids = int(i), [p for u, p in P if u == uuid]
        if i not in gpus or any(owner(p) == os.getuid() for p in pids):
            continue
        if not (not pids and int(used) < 1024 or i in share):
            continue
        after = {**free, i: free[i] - mib}
        if after[i] >= 500 and max(after.values()) >= KEEP_FREE_MIB:
            return i
    return None


def quota_left():
    try:
        t = subprocess.run(["ws-status"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"GPU quota remaining[: ]+([\d.]+)", re.sub(r"\x1b\[[0-9;]*m", "", t))
    return float(m[1]) if m else None


class Queue:
    def __init__(self, a):
        self.gpus, self.share = [int(g) for g in a.gpus.split(",")], [int(g) for g in a.share.split(",") if g]
        self.tries, self.errors, self.said = {}, {}, None
        (ROOT / R / "logs").mkdir(parents=True, exist_ok=True)

    def log(self, msg, once=False):
        if once and msg == self.said:
            return
        self.said = msg
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(ROOT / R / "logs/queue.log", "a") as f:
            f.write(line + "\n")

    def start(self, j, gpu):
        m = mode(j) if j.out else "new"
        if m == "redo":
            aside = ROOT / f"{j.out}_incomplete_{datetime.datetime.now():%m%d%H%M%S}"
            shutil.move(ROOT / j.out, aside)
            self.log(f"{j.name}: nothing to continue from, moved to {aside.name}")
        (ROOT / j.out).parent.mkdir(parents=True, exist_ok=True)
        base = json.loads((HERE / "base.json").read_text())["checkpoint"] if "{base}" in j.cmd else ""
        cmd = [c.replace("{gpu}", str(gpu)).replace("{base}", base) for c in j.cmd]
        if j.kind == "train" and m == "resume":
            cmd.append("--resume")
        log = open(ROOT / R / "logs" / f"{j.name}.log", "a")
        self.log(f"start {j.name} ({m}) on {'CPU' if gpu is None else f'GPU {gpu}'}")
        env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "6"} if gpu is None else {})}
        return subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)

    def watch(self, j, proc):
        """Wait for the job; ask a training run to save when the quota is nearly gone."""
        while (proc.poll() is None) if proc else running(j.out):
            q = quota_left() if j.kind == "train" else None
            if q is not None and q < STOP_AT_S and not (ROOT / j.out / "STOP").exists():
                self.log(f"{j.name}: {q:.0f} s of GPU quota left, asking it to save and end")
                (ROOT / j.out / "STOP").touch()
            time.sleep(60 if j.kind != "cpu" else 2)
        return proc.returncode if proc else None

    def run(self, j):
        """True when the job is complete, False when the queue must stop."""
        while not is_done(j):
            if j.out and running(j.out):
                self.log(f"{j.name} is already running", once=True)
                self.watch(j, None)
                continue
            if self.errors.get(j.name, 0) >= 2 or self.tries.get(j.name, 0) >= MAX_TRY:
                self.log(f"STOP: {j.name} failed, see {R}/logs/{j.name}.log")
                return False
            gpu = None
            if j.kind != "cpu":
                q, need = quota_left(), (MIN_TRAIN_S if j.kind in ("train", "bc") else j.need_s) * RATE
                if q is not None and q < need:
                    self.log(f"waiting for GPU quota to start {j.name}", once=True)
                    time.sleep(600)
                    continue
                gpu = pick_gpu(self.gpus, self.share, j.mib)
                if gpu is None:
                    self.log(f"waiting for a GPU to start {j.name}", once=True)
                    time.sleep(300)
                    continue
            self.tries[j.name] = self.tries.get(j.name, 0) + 1
            t0, before = time.time(), {f: f.stat().st_size for f in logs_of(j) if f.exists()}
            done0 = commits(j)
            code = self.watch(j, self.start(j, gpu))
            st = status(j.out).get("stopped") if j.out else None
            self.log(f"{j.name} ended with {code}, status {st}, {(time.time() - t0) / 60:.0f} min")
            if j.kind == "cpu" and code:
                self.log(f"STOP: {j.name} returned {code} (3 = a decision for a person), see {R}/logs/{j.name}.log")
                return False
            # a kill from outside has no Python error in status.json: not counted as a failure
            failed = st == "error" or (code not in (0, None) and code > 0 and code != 137)
            if failed and j.kind != "cpu" and out_of_memory(j, before):
                self.log(f"{j.name}: the GPU was full, trying again")
                failed = False
            elif failed and j.kind == "train" and commits(j) - done0:  # e.g. a PhysX GPU crash (error 700) after hours: not a repeated failure
                self.log(f"{j.name}: failed after saving new checkpoints, continuing from the last one")
                failed = False
            self.errors[j.name] = self.errors.get(j.name, 0) + 1 if failed else 0
            if not is_done(j):
                time.sleep(60)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--share", default="", help="GPUs that may be used next to other people's jobs")
    p.add_argument("--phases", required=True)
    p.add_argument("--dry", action="store_true", help="print the jobs and their state")
    p.add_argument("--alpha", type=float, choices=(0.05, 0.10, 0.20), default=0.20, help="residual bound (rad)")
    a = p.parse_args()
    global ALPHA, TAG
    ALPHA, TAG = a.alpha, "" if a.alpha == 0.20 else f"_a{round(a.alpha * 100):03d}"
    os.environ["BIN1_TAG"] = TAG  # for go_nogo.py
    phases = a.phases.split(",")
    assert all(x in PHASES for x in phases) and phases == sorted(phases, key=PHASES.index), phases
    os.chdir(ROOT)
    q = None if a.dry else Queue(a)
    for ph in phases:
        if a.dry:
            print(f"[{ph}] missing: {missing(ph)}")
            for j in jobs(ph):
                print("  done " if is_done(j) else "  todo ", j.name, "|", " ".join(j.cmd))
            continue
        if m := missing(ph):
            q.log(f"STOP: phase {ph} needs {m}")
            sys.exit(3)
        for j in jobs(ph):
            if not q.run(j):
                sys.exit(3)
        q.log(f"phase {ph} complete")


if __name__ == "__main__":
    main()
