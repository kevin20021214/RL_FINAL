"""Test of a finished stage 2 model with the critic gate. No training. Run from residual/ as
    [BIN1_OBJECT="purple toothbrush"] scripts/env_sim.sh python results/bench_gate/run_gate.py --run_dir DIR/joint3_s1 --out DIR/gate/new_s1
With BIN1_OBJECT: every env holds the object that RL was trained on. Without it: env i holds object i of the 16 objects that SmolVLA was trained on and RL was not.
gates: always  RL's action wherever the policy acts
       lcb   RL's action only if mean - 0.5 std over the 10 critics of Q(s, RL's action) - Q(s, 0) is above 0; else noise and residual are 0 = SmolVLA alone
       mean    as lcb without the std term
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_joint3"))
import run_joint3 as J  # noqa: E402
from bin1_common import OBJECTS, ROOT  # noqa: E402

B, MODES, BETA = J.B, {"always": None, "lcb": "lcb", "mean": "value"}, 0.5


class GateActor:
    """The trained actor; at a closed gate it returns 0. rec: per decision the batch, its number in the batch, the stage and the gate."""

    def __init__(self, r, act_mask):
        self.r, self.actor, self.scale, self.mask = r, r.sac.actor, r.sac.actor.scale, act_mask
        inputs = r.inp.actor

        def keep(low):  # _act calls this just before the actor
            self.low = low
            return inputs(low)

        r.inp.actor = keep

    def start(self, gate):
        self.gate, self.rec, self.batch = gate, [], -1

    def __call__(self, feat, x, **kw):
        import torch
        from t1rl.rl.critic_gate import decide

        r, low = self.r, self.low
        if bool((r.env.episode_length_buf == 0).all()):  # a new batch of 16 placements
            self.batch, self.m = self.batch + 1, 0
        stage = r.term.machine.stage.to(r.dev)
        a, logp = self.actor(feat, x, **kw)
        a, on = torch.where(self.mask(stage, low), a, 0.0), torch.ones(len(a), dtype=torch.bool, device=a.device)
        if MODES[self.gate]:
            c = r.inp.critic(low, r.priv, stage)
            on = decide(r.sac.critic(feat, c, a), r.sac.critic(feat, c, torch.zeros_like(a)), MODES[self.gate], 0.0, BETA)[0]
        self.rec.append({"batch": self.batch, "m": self.m, "stage": stage.cpu().numpy(), "on": on.cpu().numpy()})
        self.m += 1
        return torch.where(on[:, None], a, 0.0), logp


def main():
    import yaml

    import bin1_conds

    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", default="test")
    p.add_argument("--n", type=int, default=128, help="the first n placements of the set")
    p.add_argument("--gates", default=",".join(MODES))
    a = p.parse_args()
    run, out, gates, conds = ROOT / a.run_dir, ROOT / a.out, ["lcb" if g == "lcb05" else g for g in a.gates.split(",")], bin1_conds.load(a.set)[: a.n]
    assert set(gates) <= set(MODES) and len(conds) == a.n
    cfg, st = yaml.safe_load((run / "config.yaml").read_text()), json.loads((run / "status.json").read_text())
    assert cfg["arm"] == "joint3" and st["stopped"] == "complete" and st["nonfinite"] == 0, "not a valid finished stage 2 run"
    assert cfg["input_stats_sha256"] == B.sha(J.STATS) and cfg["head_sha256"] == B.sha(ROOT / cfg["head_file"]), "input files differ from the training run"
    ckpt = Path(cfg["base"]["checkpoint"])
    assert B.sha(ckpt / "model.safetensors") == cfg["base_model_sha256"]
    (out / "logs").mkdir(parents=True)
    S = B.Session(f"gate_{out.name}", out / "status.json", {"command": "gate", "run": str(run), "seed": cfg["seed"], "objects": list(OBJECTS), "set": a.set, "n": a.n,
                                                            "gates": {}, "start": time.time(), "stopped": None})

    def body(S):
        import eval_cross_gate

        S.start(ckpt, out / "logs/vla_server.log", cfg["seed"])
        import dsrl_joint3 as J3  # needs the running simulator
        from pose_head import PoseHead

        r = J3.DSRLJoint3(S.env, S.client, "R0", cfg["seed"], str(out / "runner"), device=S.env.device, head=PoseHead.load(ROOT / cfg["head_file"], S.env.device))
        eval_cross_gate.verified_state(run, r, st["counters"]["env_steps"])
        r.sac.actor = g = GateActor(r, J3.act_mask)
        obs, _ = S.env.reset()
        r._reset_all(obs)
        for gate in gates:
            for x in ("eval", "logs"):
                (out / gate / x).mkdir(parents=True)
            r.run_dir = str(out / gate)
            g.start(gate)
            summ = r.evaluate(conds, gate)
            np.savez_compressed(out / gate / "eval/gate.npz", **{k: np.stack([x[k] for x in g.rec]) for k in g.rec[0]})
            assert summ["termination_mismatch"] == 0, summ["termination_mismatch"]
            S.status["gates"][gate] = summ["success_strict"]
            S.put()

    S.run(body)


if __name__ == "__main__":
    main()
