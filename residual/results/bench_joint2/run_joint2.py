"""Training, stage 1 (dsrl_joint2.DSRLJoint2). BIN1_OBJECT names the object that every env holds. Run from residual/ as
    scripts/env_sim.sh python results/bench_joint2/run_joint2.py --seed 1 --run_dir DIR/joint2_s1 --total 200000
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench_bin1")]
import run_bin1 as B  # noqa: E402  (puts bench_bin1, study3/m1_screen and study3/ronly on sys.path)
from bin1_common import OBJECTS, ROOT  # noqa: E402

PERIOD = 100_000  # env steps between two records of the training loop
STATS = HERE / "input_stats.npz"


def no_eval(conds, tag):
    """Takes the place of the trainer's evaluate(): no evaluation during training."""
    return {"success_strict": float("nan"), "wilson_ci": None, "termination_mismatch": 0}


def train(arm, a, build, **extra):
    """One training run. build(S, run folder) -> the runner; extra: more fields of config.yaml."""
    import yaml

    run, name = ROOT / a.run_dir, f"{arm}_s{a.seed}"
    assert a.total % PERIOD == 0 and run.name == name, (run.name, name)
    base = json.loads((B.HERE / "base.json").read_text())
    ckpt = Path(base["checkpoint"])
    assert B.sha(ckpt / "model.safetensors") == base["model_sha256"]
    run.mkdir(parents=True, exist_ok=False)
    (run / "logs").mkdir()
    code = {str(f.relative_to(ROOT)): B.sha(f) for d in ("bench_joint2", "bench_joint3") for f in sorted((HERE.parent / d).glob("*.py"))}
    (run / "config.yaml").write_text(yaml.safe_dump({
        "name": name, "arm": arm, "objects": list(OBJECTS), "seed": a.seed, "total": a.total, "base": base, "base_model_sha256": base["model_sha256"],
        "input_stats_sha256": B.sha(STATS), **extra, "code_sha256": {**B.code_sha(), **code}}, sort_keys=False))
    S = B.Session(name, run / "status.json", {"command": "train", "name": name, "start": time.time(), "stopped": None})

    def body(S):
        S.start(ckpt, run / "logs/vla_server.log", a.seed)
        r = build(S, str(run))
        r.evaluate = no_eval
        t0 = time.time()
        counters = r.run([], a.total, float("inf"), PERIOD, B.EVERY)
        S.status.update(counters=counters, train_wall_s=round(time.time() - t0, 1), nonfinite=B.nonfinite(run))

    S.run(body)


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--total", type=int, required=True)
    return p


if __name__ == "__main__":
    a = args().parse_args()

    def build(S, run):
        import dsrl_joint2 as J2  # needs the running simulator

        return J2.DSRLJoint2(S.env, S.client, "R0", a.seed, run, device=S.env.device)

    train("joint2", a, build)
