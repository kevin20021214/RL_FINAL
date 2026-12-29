"""Training, stage 2 (dsrl_joint3.DSRLJoint3). BIN1_OBJECT names the object that every env holds. Run from residual/ as
    scripts/env_sim.sh python results/bench_joint3/run_joint3.py --seed 1 --run_dir DIR/joint3_s1 --total 300000 --head DIR/pose_head.pt --taught DIR/taught.pt --prior DIR/joint2_s1
--gate mean|lcb: the critic gate also decides in training (dsrl_joint3.GATES).
A run loads the taught actor, copies the replay buffer of the finished stage 1 run (--prior) and makes PRETRAIN critic updates before step 0.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench_joint2")]
import run_joint2 as RJ  # noqa: E402  (puts bench_bin1 and the study3 trainers on sys.path)

B, ROOT, STATS = RJ.B, RJ.ROOT, RJ.STATS
PRETRAIN = 20_000


def last_buffer(run):
    """The newest committed replay buffer of a finished run and its sha256."""
    assert json.loads((run / "status.json").read_text())["stopped"] == "complete", f"{run} is not a finished run"
    c = max((json.loads(p.read_text()) for p in (run / "ckpt/commits").glob("*.json")), key=lambda c: (c["env_steps"], c["created_at"]))
    path = run / "ckpt" / c["buffer"]["path"]
    assert B.sha(path) == c["buffer"]["sha256"], "the replay buffer differs from its manifest"
    return path, c["buffer"]["sha256"]


if __name__ == "__main__":
    p = RJ.args()
    p.add_argument("--head", required=True)
    p.add_argument("--taught", required=True)
    p.add_argument("--prior", required=True)
    p.add_argument("--gate", type=lambda g: "mean" if g == "qadv" else g, choices=("none", "mean", "lcb"), default="none")
    a = p.parse_args()
    prior, prior_sha = last_buffer(ROOT / a.prior)

    def build(S, run):
        import dsrl_joint3 as J3  # needs the running simulator
        from pose_head import PoseHead

        r = J3.DSRLJoint3(S.env, S.client, "R0", a.seed, run, device=S.env.device, head=PoseHead.load(ROOT / a.head, S.env.device))
        r.beta = J3.GATES[a.gate]
        r.load_taught(ROOT / a.taught)
        r.prefill(prior)
        r.pretrain(PRETRAIN)
        return r

    RJ.train("joint3", a, build, head_file=a.head, head_sha256=B.sha(ROOT / a.head), taught_sha256=B.sha(ROOT / a.taught), prior_run=a.prior,
             prior_buffer_sha256=prior_sha, pretrain=PRETRAIN, gate=a.gate)
