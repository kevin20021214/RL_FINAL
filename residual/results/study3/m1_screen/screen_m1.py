"""Study 3 M1 screen, closed loop (Isaac process, env_isaaclab). Inference only: no training, no parameter changes.

Policy: frozen SmolVLA checkpoints driven by the repo's own t1rl.rl.dsrl.DSRL.evaluate with the untrained R0 actor
(zero output layer, deterministic w = 0), exactly as the pilot experiment 2 (probe2.py, branch probe/interface-probe2,
ca3a57a4), whose isolation and wrapper pattern this file copies. Nothing under src/, configs/ or a study-1/2 folder is
written. Per batch (one evaluate() call, <= 16 episodes, each env its own spec) Screen wraps the VLA client and replaces
runner._step:
  * push (REF4a, items 1, 2, 3, 6, 11, 12): after DENOISE every executed joint target of an env with a push vector d is
    also solved by ik3.TCP.shift (TCP + d in env-local x/y/z, joints 0-4, gripper copied); at each step the shifted or
    the raw target is executed according to the env's rule: always | from segment k until the first grasp (off from the
    first decision after stage >= 1, the pilot's timing b) | segments < n only | after a missed close (first step whose
    executed gripper target < 0 rad; no stage >= 1 in that step and the next 19 -> push from step close + 20 until
    the first grasp, same off rule, or the episode end).
  * joint_add (item 4): a constant angle added to one joint target (1, 2 or 3) at every step.
  * gain (item 5): joints 0-4 of the executed target = q + k (a_base - q), q = measured joint position at that step.
  * noise (item 7): the env's w row replaced at DENOISE by one U(lo, hi)^32 draw per episode (seeded by placement and
    draw), repeated along the 50 positions as DSRL.evaluate does.
  * per segment: the VLA server (checkpoint, task string, denoising steps: items 8, 10, 11, 12) and D.CH, the number
    of executed steps per chunk (item 9; restored to 16 after the segment).
  Rows without an active change pass through untouched (bit-identical, counted in checks.jsonl). The state and images
  sent to SmolVLA are never touched. The gripper target is never changed.
Records per decision: t, true state, w; per step: cup, ee, jaw, joint position after and before the step, raw and executed
target, change flags, stage, live, termination reason (copies of buffers the env already computed).
usage (main worktree root): PROBE_DEADLINE=<epoch> PYTHONDONTWRITEBYTECODE=1 scripts/env_sim.sh python \
    results/study3/m1_screen/screen_m1.py <plan.json> <out_dir>
"""
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ik3 import ITERS, LAM, TCP  # noqa: E402

MAIN = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))  # RL_FINAL copy: repo root (was an absolute path)
# meow2 (4 GPUs): one lock per visible GPU, so one job per GPU instead of one per machine
# (scripts/gpu_isolate.sh exposes one GPU as CUDA device 0 and names the physical one in T1RL_PHYSICAL_GPU)
_GPU_TAG = (os.environ.get("T1RL_PHYSICAL_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES", "")).replace(",", "_")
GPU_LOCK = f"{MAIN}/run_state/gpu{_GPU_TAG}.lock" if _GPU_TAG else f"{MAIN}/run_state/gpu.lock"
KIT_ROOT = f"{MAIN}/cache/kit_s3m1"  # fresh copy of cache/kit's cache/ and data/ only (Kit rewrites logs at launch)
N_ENV, GRIP = 16, 5


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gpu_lock_readonly(what):
    """The pilot's read-only flock on the shared GPU lock (its holder record is never rewritten)."""
    # Some Linux/filesystem combinations reject LOCK_EX on an O_RDONLY fd with EBADF (When-gate branch fix);
    # O_CREAT so a fresh checkout / a new GPU has its lock file. The file is never written.
    os.makedirs(os.path.dirname(GPU_LOCK), exist_ok=True)
    fd = os.open(GPU_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"GPU lock {GPU_LOCK} is held by another job; refusing to run {what}")
    Path(GPU_LOCK + ".holder.txt").write_text(f"pid {os.getpid()} cmd {what}\n")
    gpu_lock_readonly.fd = fd  # held until the process exits


def check_stale_report_only():
    """t1rl.app.check_stale without side effects: never removes a PID record, never kills (pilot, decision agent Q3)."""
    from t1rl import app

    os.makedirs(app.PID_DIR, exist_ok=True)
    known = set()
    for name in os.listdir(app.PID_DIR):
        try:
            with open(os.path.join(app.PID_DIR, name)) as f:
                known.add(json.load(f)["pid"])
        except (OSError, ValueError, KeyError):
            continue
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    others = [ln for ln in out.splitlines() if ln and int(ln.split(",")[0]) not in known | {os.getpid()}]
    for ln in others:
        app._log(f"GPU process not in pid list (not touched): {ln}")
    return others


def launch():
    from t1rl import app, frozen

    assert os.path.realpath(app.ROOT) == MAIN, app.ROOT
    assert os.path.isdir(os.path.join(KIT_ROOT, "cache")) and not os.path.exists(os.path.join(KIT_ROOT, "logs")), KIT_ROOT
    app.KIT_ROOT = KIT_ROOT  # launch() and register() read these module globals at call time
    app.check_stale = check_stale_report_only
    frozen.gpu_lock = gpu_lock_readonly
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


def steps_client(ckpt, log_path, num_steps, start_timeout=900):
    """t1rl.rl.vla_client.VLAClient.__init__ with the server module swapped for vla_server_steps.py (item 10)."""
    from t1rl.app import ROOT, heartbeat
    from t1rl.rl.vla_client import VLAClient
    from t1rl.vla import shm as S

    c = VLAClient.__new__(VLAClient)
    c.ch = S.Channel(create=True)
    cmd = [os.path.join(ROOT, "scripts", "env_vla.sh"), "python", "-u", os.path.join(HERE, "vla_server_steps.py"),
           "--num_steps", str(num_steps), "--shm", c.ch.name, "--ckpt", str(ckpt), "--client_pid", str(os.getpid())]
    c.log = open(log_path, "a")
    child_env = os.environ.copy()
    if gpu := os.environ.get("T1RL_PHYSICAL_GPU"):
        child_env["CUDA_VISIBLE_DEVICES"] = gpu
    c.proc = subprocess.Popen(cmd, stdout=c.log, stderr=subprocess.STDOUT, cwd=ROOT, env=child_env)
    t0 = time.time()
    while c.ch.hdr[S.STATUS] != S.READY:
        if c.proc.poll() is not None:
            raise RuntimeError(f"VLA server exited with {c.proc.returncode}; see {log_path}")
        if time.time() - t0 > start_timeout:
            c.close()
            raise TimeoutError("VLA server did not become ready")
        heartbeat("waiting for VLA server")
        time.sleep(1)
    return c


def make_client(cfg, log_path):
    from t1rl.rl.vla_client import VLAClient

    ckpt = os.path.join(MAIN, cfg["ckpt"])
    if cfg["num_steps"] is None:
        return VLAClient(ckpt, log_path, task=cfg["task"])
    assert cfg["task"] is None
    return steps_client(ckpt, log_path, cfg["num_steps"])


def cup_extent(env):
    """Cup bounding box relative to its root (env 0 after reset), for the cup centre (the first probe's function)."""
    try:
        import isaaclab.sim as sim_utils
        import omni.usd
        from pxr import Usd, UsdGeom

        cup = env.scene["cup"]
        path = sim_utils.find_matching_prim_paths(cup.cfg.prim_path)[0]
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            omni.usd.get_context().get_stage().GetPrimAtPath(path)).ComputeAlignedRange()
        root = cup.data.root_pos_w[0].cpu().numpy().astype(float)
        return {"prim": path, "min_rel": [float(v) for v in np.array(box.GetMin()) - root],
                "max_rel": [float(v) for v in np.array(box.GetMax()) - root]}
    except Exception as exc:  # recorded; the analysis then stops and says so
        return {"error": repr(exc)}


class Screen:
    def __init__(self, D, S, runner, inner):
        from t1rl.envs.stages import PRIV

        self.D, self.S, self.runner, self.inner, self.tcp = D, S, runner, inner, TCP()
        self.sl = {k: PRIV[k] for k in ("cup_pos", "ee_pos", "jaw_pos")}

    def begin(self, specs, ch):
        b = len(specs)
        self.specs, self.b, self.ch, self.t, self.ik_s = specs, b, ch, 0, 0.0
        assert all(bool(s["push"]) + bool(s["joint_add"]) + bool(s["gain"]) + bool(s["noise"]) <= 1 for s in specs)
        self.d = np.array([s["push"] or [0.0, 0.0, 0.0] for s in specs], float)
        self.rule = [s["rule"] or {"kind": None} for s in specs]
        assert all((r["kind"] is None) == (not s["push"]) for r, s in zip(self.rule, specs))
        self.jadd = np.zeros((b, 6), np.float32)
        for i, s in enumerate(specs):
            if s["joint_add"]:
                j, v = s["joint_add"]
                assert j in (1, 2, 3)  # never the gripper
                self.jadd[i, j] = np.float32(v)
        self.has_jadd = self.jadd.any(1)
        self.gain = np.array([s["gain"] or 0.0 for s in specs])
        self.w = [np.random.default_rng(s["noise"]["seed"]).uniform(s["noise"]["lo"], s["noise"]["hi"], 32)
                  .astype(np.float32) if s["noise"] else None for s in specs]
        self.grasped, self.grasp_dec, self.alive = np.zeros(b, bool), np.zeros(b, bool), np.ones(b, bool)
        self.close_t, self.trig_t = np.full(b, -1), np.full(b, -1)
        self.dec, self.trace = [], []
        self.chk = {"w_rows_zero_noise": 0, "w_rows_exact_zero": 0, "w_rows_replaced": 0, "act_in_rows": 0,
                    "act_in_equals_vla": 0, "exec_rows_plain": 0, "exec_plain_equals_vla": 0, "exec_rows_changed": 0,
                    "exec_changed_equals_planned": 0, "exec_push_rows": 0, "exec_push_equals_shift": 0,
                    "gripper_rows": 0, "gripper_untouched": 0, "prefix_t": [], "denoise_t": []}

    # ---- VLA client interface used by DSRL._act ----
    def send(self, images, state, noise=None, want_features=False, phase=0, n=None):
        S, b = self.S, self.b
        if phase == S.PREFIX:
            self.chk["prefix_t"].append(self.t)
            self.grasp_dec = self.grasped.copy()  # "until the first grasp" ends at the first decision after it
            self.cur = {"t": self.t, "q": np.array(state[:b], np.float32, copy=True), "w": np.zeros((b, 32), np.float32)}
            self.dec.append(self.cur)
        elif phase == S.DENOISE:
            self.chk["denoise_t"].append(self.t)
            zero = [i for i in range(b) if self.w[i] is None]
            self.chk["w_rows_zero_noise"] += len(zero)
            self.chk["w_rows_exact_zero"] += sum(not np.asarray(noise[i]).any() for i in zero)
            if len(zero) < b:
                noise = np.array(noise, np.float32, copy=True)
                assert noise.shape[1:] == (50, 32), noise.shape
                for i in range(b):
                    if self.w[i] is not None:
                        noise[i] = self.w[i]  # same w at all 50 positions, as DSRL's w[:, None, :].expand
                        self.cur["w"][i] = self.w[i]
                        self.chk["w_rows_replaced"] += 1
        self.phase = phase
        return self.inner.send(images, state, noise, want_features, phase, n)

    def wait(self):
        a, lat, f = self.inner.wait()
        if self.phase == self.S.DENOISE:
            raw = np.array(a[:self.b, :self.ch], np.float32, copy=True)
            sh = raw.copy()
            rows = (self.d != 0).any(1)
            if rows.any():
                t0 = time.perf_counter()
                sh[rows] = self.tcp.shift(raw[rows].reshape(-1, 6),
                                          np.repeat(self.d[rows], self.ch, 0)).reshape(-1, self.ch, 6)
                self.ik_s += time.perf_counter() - t0
            self.cur.update(raw=raw, shift=sh)
        return a, lat, f

    def push_on(self):
        t, j = self.t, self.t // self.ch
        on = np.zeros(self.b, bool)
        for i, r in enumerate(self.rule):
            kind = r["kind"]
            if kind == "always":
                on[i] = True
            elif kind == "from_seg_until_grasp":
                on[i] = j >= r["k"] and not self.grasp_dec[i]
            elif kind == "first_segs":
                on[i] = j < r["n"]
            elif kind == "after_missed_close":
                on[i] = 0 <= self.trig_t[i] <= t and not self.grasp_dec[i]
            else:
                assert kind is None, kind
        return on

    # ---- replaces runner._step for one batch ----
    def step(self, act):
        import torch

        r, b, c, k = self.runner, self.b, self.chk, self.t % self.ch
        raw = self.cur["raw"][:, k]
        q_pre = np.array(r.robot.data.joint_pos[:b].cpu().numpy(), np.float32, copy=True)
        push = self.push_on()
        ex = raw.copy()
        ex[push] = self.cur["shift"][push, k]
        ex[self.has_jadd] += self.jadd[self.has_jadd]
        g = self.gain > 0
        ex[g, :5] = (q_pre[g, :5] + self.gain[g, None] * (raw[g, :5] - q_pre[g, :5])).astype(np.float32)
        on = push | self.has_jadd | g
        a_in = act[:b].cpu().numpy()
        c["act_in_rows"] += b
        c["act_in_equals_vla"] += sum(a_in[i].tobytes() == raw[i].tobytes() for i in range(b))
        if on.any():
            act = act.clone()
            act[:b] = torch.from_numpy(ex).to(act.device)
        a_out = act[:b].cpu().numpy()
        for i in range(b):
            if on[i]:
                c["exec_rows_changed"] += 1
                c["exec_changed_equals_planned"] += a_out[i].tobytes() == ex[i].tobytes()
                if push[i]:
                    c["exec_push_rows"] += 1
                    c["exec_push_equals_shift"] += a_out[i].tobytes() == self.cur["shift"][i, k].tobytes()
            else:
                c["exec_rows_plain"] += 1
                c["exec_plain_equals_vla"] += a_out[i].tobytes() == raw[i].tobytes()
            c["gripper_rows"] += 1
            c["gripper_untouched"] += a_out[i, GRIP].tobytes() == raw[i, GRIP].tobytes()
        obs, reason = self.D.DSRL._step(r, act)
        snap = lambda x: np.array(x[:b].cpu().numpy(), copy=True)  # noqa: E731  (never a view of a live buffer)
        p, st, why, live = snap(r.term.last_priv), snap(r.term.last_stage), snap(reason), self.alive.copy()
        self.trace.append({"cup": p[:, self.sl["cup_pos"]], "ee": p[:, self.sl["ee_pos"]], "jaw": p[:, self.sl["jaw_pos"]],
                           "q": snap(r.robot.data.joint_pos), "q_pre": q_pre, "raw": raw, "exec": a_out.copy(),
                           "on": on, "push": push, "stage": st, "live": live, "why": why})
        self.close_t[(self.close_t < 0) & live & (a_out[:, GRIP] < 0.0)] = self.t
        self.grasped |= live & (st >= 1)
        for i, rule in enumerate(self.rule):  # item 2: no stage >= 1 in the close step and the next window - 1 steps
            if rule["kind"] == "after_missed_close" and self.trig_t[i] < 0 and self.close_t[i] >= 0 and live[i] \
                    and not self.grasped[i] and self.t - self.close_t[i] >= rule["window"] - 1:
                assert rule["close_th"] == 0.0 and rule["window"] == 20
                self.trig_t[i] = self.t + 1
        self.alive &= why == 0
        self.t += 1
        return obs, reason

    def end(self):
        T, c = self.t, self.chk
        tr = {k: np.stack([x[k] for x in self.trace]) for k in self.trace[0]}
        dec = {k: np.stack([d[k] for d in self.dec]) for k in ("q", "w")}
        dec["t"] = np.array([d["t"] for d in self.dec])
        c["decision_rule_ok"] = c["prefix_t"] == list(range(0, T, self.ch)) and c["denoise_t"] == c["prefix_t"]
        c["ik_s"] = round(self.ik_s, 3)
        del c["prefix_t"], c["denoise_t"]
        return tr, dec, c, {"close_t": self.close_t.copy(), "trig_t": self.trig_t.copy()}


def episode_rows(specs, detail, tr, ev, seg, batch_id, batch_s):
    eps = detail["episodes"]
    assert [e["cond"] for e in eps] == [s["ep"] for s in specs]
    rows = []
    for i, (s, e) in enumerate(zip(specs, eps)):
        ms = max(st for _, st in e["stages"])
        live = tr["live"][:, i] & (np.arange(len(tr["live"])) < e["length"])
        rows.append({**{k: v for k, v in s.items() if k != "cond"}, "cup_x": s["cond"]["cup_x"], "segment": seg,
                     "batch": batch_id, "slot": i, "batch_s": round(batch_s, 2), "outcome": e["outcome"],
                     "env_outcome": e["env_outcome"], "length": e["length"], "stages": e["stages"], "max_stage": ms,
                     "grasp": ms >= 1, "lift": ms >= 2, "success": e["outcome"] == "strict", "legacy": e["legacy"],
                     "close_t": int(ev["close_t"][i]), "push_start_t": int(ev["trig_t"][i]),
                     "n_steps_changed": int((tr["on"][:, i] & live).sum()),
                     "n_steps_pushed": int((tr["push"][:, i] & live).sum())})
    return rows


def shutdown(sim, env, client, code):
    """Same order as results/study2_guard_v1/stop_protocol.close_isaac (the first probe's shutdown)."""
    from t1rl.app import close, hard_exit, release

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
        release()
        hard_exit(code or 1, "S3 M1 screen exit without app.close")


def main(plan_path, out):
    plan = json.loads(Path(plan_path).read_text())
    deadline = float(os.environ["PROBE_DEADLINE"])
    out.mkdir(parents=True, exist_ok=False)
    status = {"plan": str(plan_path), "start": time.time(), "deadline": deadline, "batches": 0, "episodes": 0,
              "stopped": None, "segments_done": [], "servers": []}
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    sim = env = client = None
    code = 1
    try:
        sim = launch()
        from t1rl.app import heartbeat
        from t1rl.rl import dsrl as D
        from t1rl.vla import shm as S

        assert D.CH == 16 and D.CHUNK == 50
        env = D.make_env(N_ENV, 0)  # env seed 0, as the zero-actor baseline evaluator and the pilot
        runner = screen = cfg = None
        est, batch_id = 25.0, 0
        for seg in plan["segments"]:
            name, specs_all = seg["name"], seg["episodes"]
            if seg["server"] != cfg:
                t0 = time.time()
                if client is not None:
                    client.close()
                    client = None
                client = make_client(seg["server"], str(out / f"vla_server_{name}.log"))
                cfg = seg["server"]
                status["servers"].append({"segment": name, **cfg, "ready_s": round(time.time() - t0, 1)})
            if runner is None:
                runner = D.DSRL(env, client, "R0", 0, str(out / "run"), device=env.device)
                head = runner.sac.actor.head
                assert not head.weight.any() and not head.bias[:32].any() and runner.c["env_steps"] == 0  # w = 0
                obs, _ = env.reset()
                runner._reset_all(obs)
                screen = Screen(D, S, runner, client)
                git = lambda *a: subprocess.run(["git", "-C", MAIN, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
                meta = {"kit_root": KIT_ROOT, "n_env": N_ENV, "env_seed": 0, "arm_cfg": "R0 (zero actor)",
                        "joint_names": list(runner.robot.data.joint_names),
                        "body_names": list(runner.robot.data.body_names), "cup_extent": cup_extent(env),
                        "sys_executable": sys.executable, "python": platform.python_version(),
                        "torch": __import__("torch").__version__, "head": git("rev-parse", "HEAD"),
                        "git_status_short_lines": len(git("status", "--short").splitlines()),
                        "plan_sha256": sha(plan_path),
                        "code_sha256": {f: sha(os.path.join(HERE, f)) for f in
                                        ("screen_m1.py", "ik3.py", "vla_server_steps.py")},
                        "ckpt_model_sha256": {c: sha(os.path.join(MAIN, c, "model.safetensors"))
                                              for c in sorted({s["server"]["ckpt"] for s in plan["segments"]})},
                        "ik": {"lam": LAM, "iters": ITERS, "lo": screen.tcp.lo.tolist(), "hi": screen.tcp.hi.tolist()},
                        "launched_at": time.time()}
                assert meta["joint_names"] == ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
                                               "gripper"]
                (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
                status["ready_s"] = round(time.time() - status["start"], 1)
            screen.inner, runner.client = client, client
            t_seg = time.time()
            D.CH = seg["ch"]  # DSRL.evaluate reads the module global at call time
            try:
                for k in range(0, len(specs_all), N_ENV):
                    specs = specs_all[k:k + N_ENV]
                    if time.time() + est > deadline:
                        status["stopped"] = f"deadline before batch {batch_id} (segment {name}, episode {k})"
                        raise StopIteration
                    heartbeat(f"s3m1 batch {batch_id}")
                    runner.c["env_steps"] = batch_id  # evaluate() names its detail file after this counter only
                    screen.begin(specs, seg["ch"])
                    runner.client, runner._step = screen, screen.step
                    t0 = time.time()
                    try:
                        runner.evaluate([dict(s["cond"], id=s["ep"]) for s in specs], f"s3m1_{batch_id}")
                    finally:
                        runner.client = client
                        runner.__dict__.pop("_step", None)
                    bs = time.time() - t0
                    est = max(est, 1.3 * bs)
                    detail = json.loads((out / "run" / "eval" / f"eval_{batch_id:08d}.json").read_text())
                    tr, dec, chk, ev = screen.end()
                    chk["termination_mismatch"] = len(detail["mismatch"])
                    np.savez_compressed(out / f"batch_{batch_id:04d}.npz", ep=np.array([s["ep"] for s in specs]),
                                        **{f"tr_{k2}": v for k2, v in tr.items()},
                                        **{f"dec_{k2}": v for k2, v in dec.items()}, **ev)
                    with open(out / "checks.jsonl", "a") as f:
                        f.write(json.dumps({"batch": batch_id, "segment": name, "ch": seg["ch"], "batch_s": round(bs, 2),
                                            **chk}) + "\n")
                    with open(out / "episodes.jsonl", "a") as f:
                        for row in episode_rows(specs, detail, tr, ev, name, batch_id, bs):
                            f.write(json.dumps(row) + "\n")
                    status.update(batches=batch_id + 1, episodes=status["episodes"] + len(specs),
                                  last_batch_s=round(bs, 1), segment=name, elapsed_s=round(time.time() - status["start"], 1))
                    put()
                    batch_id += 1
            finally:
                D.CH = 16
            status["segments_done"].append({"name": name, "seconds": round(time.time() - t_seg, 1)})
            gate = seg.get("gate")
            if gate:  # reference lines must fall inside the request's tolerance before anything else runs
                rows = [json.loads(x) for x in open(out / "episodes.jsonl")]
                got = {st: {g: sum(r["grasp"] for r in rows if r["segment"] == name and r["setting"] == st
                                   and r["group"] == g) for g in rng} for st, rng in gate.items()}
                status["gate"] = {"want": gate, "got": got}
                if any(not lo <= got[st][g] <= hi for st, rng in gate.items() for g, (lo, hi) in rng.items()):
                    status["stopped"] = f"gate failed after {name}: {got} not in {gate}"
                    raise StopIteration
            put()
        status["stopped"] = status["stopped"] or "plan complete"
        code = 0
    except StopIteration:
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        shutdown(sim, env, client, code)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
