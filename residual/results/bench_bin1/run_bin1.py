"""SmolVLA alone on a set of placements, and the functions that all Bench programs share (Session, sha, code_sha, nonfinite). Run from residual/ as
    scripts/env_sim.sh python results/bench_bin1/run_bin1.py base --ckpt DIR --set dev|test|probe --out DIR [--record]
Zero noise, residual exactly 0. --record saves the features and the true state for fit_features.py. base.json (written by select_base.py) names
the frozen SmolVLA that all RL runs use.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE, HERE.parent / "study3/m1_screen", HERE.parent / "study3/ronly"):
    sys.path.insert(0, str(q))
from bin1_common import N_ENV, OBJECTS, ROOT, fresh_kit  # noqa: E402

EVERY = 50_000  # env steps between two checkpoints


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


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


class Session:
    """Simulator + VLA server + trainer modules, always shut down in the same order."""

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
        self.env = self.D.make_env(N_ENV, seed)
        self.client = bin1_patch.Bin1VLAClient(str(ckpt), str(log))
        self.status["ready_s"] = round(time.time() - t0, 1)
        self.put()

    def run(self, body):
        code = 1
        self.put()
        try:
            body(self)
            self.status["stopped"] = "complete"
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


def main():
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True).add_parser("base")
    q.add_argument("--ckpt", required=True)
    q.add_argument("--set", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--record", action="store_true")
    cmd_base(p.parse_args())


if __name__ == "__main__":
    main()
