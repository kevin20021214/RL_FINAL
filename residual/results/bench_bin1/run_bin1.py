"""bench_bin1 jobs in the simulator process. Run from residual/ as
    scripts/gpu_isolate.sh <gpu> scripts/env_sim.sh python results/bench_bin1/run_bin1.py <command> ...
  base  --ckpt DIR --set dev|test|probe --out DIR [--record]   the frozen SmolVLA alone (zero noise, residual exactly 0); --record saves
                                                       features and true state for fit_features.py
  train --gate progressive|critic-value-target-floor|critic-lcb-target-floor --seed 1..5 --run_dir DIR [--resume] [--smoke]
  eval  --run_dir DIR --out DIR [--set test]           the final checkpoint with its own gate and with the residual always on
Training follows results/study3/ronly/run_ronly.py: the same GATES table, trainer classes, sparse R0 reward, 16 envs, SAC settings and 50k-step
evaluation / checkpoint period. It stops at 1M steps. A file named STOP in the run folder makes the run save and end ("paused"); --resume continues
it (queue.py uses this before the GPU quota runs out). base.json (written by select_base.py) names the frozen SmolVLA.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE, HERE.parent / "study3/m1_screen", HERE.parent / "study3/ronly"):
    sys.path.insert(0, str(q))
from bin1_common import HZ, N_ENV, OBJECTS, POLICY_STEPS, ROOT, T_EP, TASK, fresh_kit  # noqa: E402

TOTAL, EVERY = 1_000_000, 50_000
ARMS = ("progressive", "critic-value-target-floor", "critic-lcb-target-floor")
ALWAYS = {"mode": "value", "threshold": -1.0e9, "beta": 0.0, "score_source": "target"}  # eval_cross_gate.PRIMARY_1M_GATES "always"
SMOKE = {"total": 2048, "warmup": 64, "handoff": 1024}
ALPHAS = (0.05, 0.10, 0.20)  # residual bound in rad; 0.20 = When-gate (dsrl_ronly.V); 0.05 chosen after probe_bound.py (2026-12-18)


def set_alpha(r, alpha):
    """The trainers read the bound only from r.v["alpha"] (dsrl_x._act, dsrl_critic_gate); everything else stays dsrl_ronly.V."""
    assert alpha in ALPHAS and set(r.v) == {"extra", "w_scale", "alpha", "target_entropy"}, (alpha, r.v)
    r.v = {**r.v, "alpha": float(alpha)}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_name(gate, seed):
    return f"{gate}_s{seed}"


def nonfinite(run):
    """run_m5.nonfinite: non-finite numbers in the logs."""
    bad = 0
    for name in ("train", "stability", "m5_train", "eval"):
        p = run / "logs" / f"{name}.jsonl"
        for line in p.read_text().splitlines() if p.exists() else []:
            bad += sum(isinstance(v, float) and not math.isfinite(v) for v in json.loads(line).values())
    return bad


def code_sha():
    files = [*sorted(HERE.glob("*.py")), HERE / "port62.patch", HERE / "settled.json", *(ROOT / f for f in (
        "src/t1rl/rl/dsrl.py", "src/t1rl/rl/sac.py", "src/t1rl/rl/buffer.py", "src/t1rl/rl/critic_gate.py", "results/study3/m5/dsrl_x.py",
        "results/study3/ronly/dsrl_ronly.py", "results/study3/ronly/dsrl_critic_gate.py", "configs/sac.yaml", "configs/arms/R0.yaml"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files if f.exists()}


def stop_file(run_dir):
    """Replaces dsrl's budget_boundary (polled at every chunk): its stop path saves a checkpoint pair and drops a half-finished evaluation."""
    if (Path(run_dir) / "STOP").exists():
        from t1rl.rl.budget import BudgetStopRequested

        raise BudgetStopRequested({"reason": "stop_file"})


class Session:
    """Simulator + VLA server + trainer modules, always shut down in the order the other studies use."""

    def __init__(self, kit_name, status_path, status):
        self.kit_name, self.path, self.status = kit_name, status_path, status
        self.sim = self.env = self.client = None

    def put(self):
        self.path.write_text(json.dumps(self.status, indent=1) + "\n")

    def start(self, ckpt, log, seed):
        import screen_m1 as M

        self.M, t0 = M, time.time()
        M.KIT_ROOT = fresh_kit(self.kit_name)
        self.sim = M.launch()
        import dsrl_critic_gate
        import dsrl_ronly

        import bin1_patch

        self.R, self.G, self.D = dsrl_ronly, dsrl_critic_gate, dsrl_ronly.D
        bin1_patch.install(self.D)
        import bin1_env

        assert bin1_env.SETTLED, "settled.json is missing: run sim_check.py settle first"
        self.env = self.D.make_env(N_ENV, seed)
        self.client = bin1_patch.Bin1VLAClient(str(ckpt), str(log))
        self.status["ready_s"] = round(time.time() - t0, 1)
        self.put()

    def run(self, body):
        code = 1
        self.put()
        try:
            body(self)
            self.status["stopped"] = "paused" if self.status.get("paused") else "complete"
            code = 0
        except BaseException:
            self.status.update(stopped="error", error=traceback.format_exc())
            traceback.print_exc()
        finally:
            self.status["end"] = time.time()
            self.put()
            sys.stdout.flush()
            if hasattr(self, "M"):
                self.M.shutdown(self.sim, self.env, self.client, code)
        sys.exit(code)


def per_object(path):
    ep = json.loads(Path(path).read_text())["episodes"]
    return {o: sum(e["outcome"] == "strict" for e in ep if e["object"] == o) / max(1, sum(e["object"] == o for e in ep)) for o in OBJECTS}


# ---------------------------------------------------------------- base
def cmd_base(a):
    import bin1_conds

    out, conds = ROOT / a.out, bin1_conds.load(a.set)
    ckpt = Path(a.ckpt).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    S = Session(f"base_{out.name}", out / "status.json", {
        "command": "base", "checkpoint": str(ckpt), "model_sha256": sha(ckpt / "model.safetensors"), "set": a.set,
        "set_sha256": bin1_conds.sha(a.set), "start": time.time(), "stopped": None, "code_sha256": code_sha()})

    def body(S):
        import numpy as np

        import bin1_features

        bin1_features.ALLOW_UNFITTED = True  # the untrained actor returns exactly 0 whatever the feature is
        S.start(ckpt, out / "logs/vla_server.log", 0)
        r = S.R.DSRLRonly(S.env, S.client, "R0", 0, str(out), device=S.env.device)
        assert not r.sac.actor.head.weight.any()
        rec = []
        if a.record:
            act = r._act

            def recording(img, q, low, deterministic, during=None):
                wait = r.client.client.wait
                got = {}

                def spy():
                    x = wait()
                    if x[2] is not None:
                        got["f"] = x[2].astype(np.float16)
                    return x

                r.client.client.wait = spy
                try:
                    res = act(img, q, low, deterministic, during)
                finally:
                    del r.client.client.wait
                rec.append((got["f"], r.priv.cpu().numpy(), r.env.episode_length_buf.cpu().numpy()))
                return res

            r._act = recording
        obs, _ = S.env.reset()
        r._reset_all(obs)
        summ = r.evaluate(conds, a.set)
        z = np.load(out / "eval/actions_00000000.npz")
        exec_diff = float(np.abs(z["raw"] - z["exec"]).max())
        assert exec_diff == 0, "the executed targets are not the SmolVLA's own"
        S.status.update(summary={k: v for k, v in summ.items() if k != "per_condition_outcome"}, exec_minus_vla_max=exec_diff,
                        per_object=per_object(out / "eval/eval_00000000.json"))
        if a.record:
            np.savez(out / "features.npz", feat=np.stack([x[0] for x in rec]), priv=np.stack([x[1] for x in rec]), t=np.stack([x[2] for x in rec]))

    S.run(body)


# ---------------------------------------------------------------- train
def cmd_train(a):
    import yaml

    import bin1_conds
    import bin1_features
    import run_ronly

    run, name = ROOT / a.run_dir, run_name(a.gate, a.seed)
    total = SMOKE["total"] if a.smoke else a.total
    assert a.total % EVERY == 0 and run.name == name + ("_smoke" if a.smoke else ""), (run.name, name)
    base = json.loads((HERE / "base.json").read_text())
    ckpt = Path(base["checkpoint"])
    gate = run_ronly.GATES[a.gate]
    handoff = (SMOKE["handoff"] if a.smoke else gate["handoff_steps"]) if gate["mode"] else None
    key = {"name": name, "gate": a.gate, "gate_params": gate, "handoff_steps": handoff, "seed": a.seed, "total": total, "n_env": N_ENV, "eval_every": EVERY,
           "ckpt_every": EVERY, "base_model_sha256": sha(ckpt / "model.safetensors"), "features_sha256": bin1_features.sha(),
           "curve_sha256": bin1_conds.sha("curve"), "smoke": a.smoke, "residual_alpha_rad": a.alpha}
    assert key["base_model_sha256"] == base["model_sha256"]
    if a.resume:
        old = yaml.safe_load((run / "config.yaml").read_text())
        diff = {k: (old.get(k), v) for k, v in key.items() if old.get(k) != v}
        assert not diff, f"resume configuration differs: {diff}"
        status = json.loads((run / "status.json").read_text())
        status.pop("error", None)
        status.update(stopped=None, resume_count=status.get("resume_count", 0) + 1, resume_start=time.time())
    else:
        run.mkdir(parents=True, exist_ok=False)
        (run / "logs").mkdir()
        status = {"command": "train", "name": name, "start": time.time(), "stopped": None}
    S = Session(run.name, run / "status.json", status)

    def body(S):
        import torch

        S.start(ckpt, run / "logs/vla_server.log", a.seed)
        D = S.D
        sac_cfg = D.load_cfgs("R0")[0]
        cfg = {**key, "study": "bench_bin1", "task": TASK, "objects": list(OBJECTS), "arm": "R0", "base": base, "dsrl": {**sac_cfg["dsrl"], **S.R.OVERRIDES},
               "network": sac_cfg["network"], "eps_steps": S.R.X.EPS_STEPS, "control_hz": HZ, "chunk": D.CH,
               "policy_steps": POLICY_STEPS, "t_ep_cap": T_EP, "head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                                                         capture_output=True, text=True).stdout.strip(),
               "code_sha256": code_sha(), "physical_gpu": os.environ.get("T1RL_PHYSICAL_GPU"), "torch": str(torch.__version__)}
        if not a.resume:
            (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        if gate["mode"] is None:
            r = S.R.DSRLRonly(S.env, S.client, "R0", a.seed, str(run), device=S.env.device)
        else:
            r = S.G.DSRLCriticGate(S.env, S.client, "R0", a.seed, str(run), device=S.env.device, gate_mode=gate["mode"], gate_threshold=gate["threshold"],
                                   score_source=gate["score_source"], handoff_steps=handoff, coverage_floor=gate["coverage_floor"],
                                   gate_beta=gate.get("beta", 0.0))
        set_alpha(r, a.alpha)
        from t1rl.rl.recovery import new_attempt

        at = new_attempt(str(run), cfg, resume=a.resume)
        r.attempt_id, r.attempt_segment = at["attempt_id"], at["segment"]
        if a.resume:
            S.status["resume_checkpoint"] = r.load_latest()
            S.status["resume_from"] = start = int(r.c["env_steps"])
            S.env.layout_rng.seed(f"train:{a.seed}:{at['segment']}")  # new placements, not the run's first ones again
        else:
            start, head, n = 0, r.sac.actor.head, r.buf.w.shape[1]
            assert not head.weight.any() and not head.bias[:n].any() and n == 5 and r.sac.target_entropy == -2.5 and r.sac.actor.scale == 1.5
        if a.smoke:
            S.R.X.LOG_EVERY, r.warmup = 1, SMOKE["warmup"]
            r.c["next_eval"] = r.c["next_ckpt"] = 10 ** 12
        D.budget_boundary, r.on_budget_stop = stop_file, lambda receipt: None
        (run / "STOP").unlink(missing_ok=True)
        S.put()
        t0 = time.time()
        c = r.run(bin1_conds.load("curve"), total, float("inf"), EVERY, EVERY, 0)
        if a.smoke:  # one deterministic evaluation batch after the handoff
            r.evaluate(bin1_conds.load("curve")[:N_ENV], "smoke")
        S.status["paused"] = r.budget_stop is not None
        ev = [json.loads(x) for x in (run / "logs/eval.jsonl").read_text().splitlines()]
        S.status.update(counters=c, train_wall_s=round(time.time() - t0, 1), env_steps_per_s=round((c["env_steps"] - start) / (time.time() - t0), 1),
                        nonfinite=nonfinite(run), eval_points=[e["eval_point"] for e in ev], termination_mismatch=sum(e["termination_mismatch"] for e in ev),
                        curve=[e["success_strict"] for e in ev])

    S.run(body)


# ---------------------------------------------------------------- final evaluation
def cmd_eval(a):
    import yaml

    import bin1_conds
    import run_ronly

    run, out = ROOT / a.run_dir, ROOT / a.out
    cfg, st = yaml.safe_load((run / "config.yaml").read_text()), json.loads((run / "status.json").read_text())
    assert st["stopped"] == "complete" and st["nonfinite"] == 0, "not a valid finished run"
    step = st["counters"]["env_steps"]
    g = run_ronly.GATES[cfg["gate"]]
    own = ALWAYS if g["mode"] is None else {"mode": g["mode"], "threshold": g["threshold"], "beta": g.get("beta", 0.0), "score_source": g["score_source"]}
    gates = {"always": ALWAYS} if g["mode"] is None else {"own": own, "always": ALWAYS}
    if cfg["seed"] % 2 == 0:
        gates = dict(reversed(gates.items()))  # counterbalanced order
    ckpt = Path(cfg["base"]["checkpoint"])
    assert sha(ckpt / "model.safetensors") == cfg["base_model_sha256"]
    out.mkdir(parents=True, exist_ok=True)  # finished gates are kept when an interrupted evaluation is started again
    (out / "logs").mkdir(exist_ok=True)
    S = Session(f"eval_{run.name}", out / "status.json", {
        "command": "eval", "run": str(run), "name": cfg["name"], "gate": cfg["gate"], "seed": cfg["seed"], "step": step, "set": a.set,
        "residual_alpha_rad": cfg["residual_alpha_rad"], "set_sha256": bin1_conds.sha(a.set), "start": time.time(), "stopped": None, "gates": {},
        "code_sha256": code_sha()})

    def body(S):
        import eval_cross_gate

        S.start(ckpt, out / "logs/vla_server.log", cfg["seed"])
        r = S.G.DSRLCriticGate(S.env, S.client, "R0", cfg["seed"], str(out), device=S.env.device, gate_mode="value", gate_threshold=0.0, score_source="target")
        set_alpha(r, cfg["residual_alpha_rad"])
        _, S.status["checkpoint_sha256"], _ = eval_cross_gate.verified_state(run, r, step)
        obs, _ = S.env.reset()
        r._reset_all(obs)
        for label, gp in gates.items():
            d = out / label
            f = d / f"eval/eval_{step:08d}.json"
            if not (d / f"eval/critic_gate_{step:08d}.npz").exists():
                for sub in ("eval", "logs"):
                    (d / sub).mkdir(parents=True, exist_ok=True)
                r.run_dir, r.gate_mode, r.gate_threshold = str(d), gp["mode"], float(gp["threshold"])
                r.gate_beta, r.score_source, r.c["env_steps"] = float(gp["beta"]), gp["score_source"], step
                r.evaluate(bin1_conds.load(a.set), f"{a.set}_{label}")
            summ = json.loads(f.read_text())["summary"]
            assert summ["termination_mismatch"] == 0, summ["termination_mismatch"]
            S.status["gates"][label] = {**gp, "summary": {k: v for k, v in summ.items() if k != "per_condition_outcome"}, "per_object": per_object(f)}
            S.put()

    S.run(body)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("base")
    q.add_argument("--ckpt", required=True)
    q.add_argument("--set", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--record", action="store_true")
    q = sub.add_parser("train")
    q.add_argument("--gate", choices=ARMS, required=True)
    q.add_argument("--seed", type=int, choices=range(1, 6), required=True)
    q.add_argument("--run_dir", required=True)
    q.add_argument("--total", type=int, default=TOTAL)
    q.add_argument("--resume", action="store_true")
    q.add_argument("--smoke", action="store_true")
    q.add_argument("--alpha", type=float, choices=ALPHAS, default=0.20)
    q = sub.add_parser("eval")
    q.add_argument("--run_dir", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--set", default="test")
    a = p.parse_args()
    {"base": cmd_base, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
