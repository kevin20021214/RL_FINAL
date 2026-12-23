"""Pictures for the pose head: random placements of the object with the arm at poses that a policy visits. No policy runs and physics does not step.
Every batch resets the 16 envs to fresh placements (the training sampler, own random stream), puts the arm at a chosen pose through the reset event itself, renders
3 times as after every reset, and stores both images at 1/4 size, the joints and the true state (recording.py).
Arm poses: arm_bank.npz (20,000 poses before the grasp, from an earlier training run on the blue pliers). Three quarters of the samples take a pose whose gripper is at a random
distance of 0-12 cm from the object, the rest any pose; half of all samples then make 0-10 steps of the teacher towards the object; joints 0-4 get noise.
    scripts/env_sim.sh python results/bench_joint3/collect_pose.py --out DIR/teleport
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

import kinematics as K  # first: it sets the import paths
import run_bin1 as B
from bin1_common import ROOT
from bin1_stages import PRIV

RENDERS, NOISE, BATCHES = 3, 0.02, 2000  # NOISE in rad


class Arms:
    """Arm poses for given placements."""

    def __init__(self, seed):
        import torch
        from teacher import Teacher

        self.t, self.torch, self.g = Teacher(), torch, np.random.default_rng([seed, 21])
        self.q = np.load(K.HERE / "arm_bank.npz")["q"].astype(float)
        self.xy = self.t.fk(torch.from_numpy(self.q))[0].numpy()[:, :2]

    def __call__(self, conds):
        g, n, T = self.g, len(conds), self.torch.from_numpy
        obj, yaw = np.array([c["obj_pos"] for c in conds], float), np.array([c["obj_yaw"] for c in conds], float)
        d = np.linalg.norm(self.xy[None] - obj[:, None, :2], axis=2)
        goal, pick = np.where(g.random(n) < 0.75, g.uniform(0, 0.12, n), np.nan), g.integers(0, len(self.q), n)
        for i in np.flatnonzero(goal == goal):
            pick[i] = g.choice(np.argsort(np.abs(d[i] - goal[i]))[:50])  # one of the 50 poses closest to the wanted distance
        q, steps = T(self.q[pick]), np.where(g.random(n) < 0.5, g.integers(0, 11, n), 0)
        for k in range(10):
            r = self.t(q, T(obj), T(yaw), q[:, 5], q[:, 5], sweeps=20)
            q[:, :5] += r * T(steps > k)[:, None]
        q[:, :5] += T(g.normal(0, NOISE, (n, 5)))
        low = self.t.fk(q)[0][:, 2] < 0.004  # below the table: use the bank's pose
        return self.torch.where(low[:, None], T(self.q[pick]), q).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    out, base = ROOT / a.out, json.loads((B.HERE / "base.json").read_text())
    (out / "logs").mkdir(parents=True)
    S = B.Session("collect_pose", out / "status.json", {"command": "collect_pose", "seed": a.seed, "start": time.time(), "stopped": None})

    def body(S):
        import bin1_conds
        import torch
        from recording import Recorder

        S.start(Path(base["checkpoint"]), out / "logs/vla_server.log", 0)
        import bin1_env as E

        env, arms, rng, settled, N = S.env, Arms(a.seed), random.Random(f"pose:{a.seed}"), E.SETTLED, S.env.num_envs
        rec = Recorder(out / "rows", BATCHES * N)
        for b in range(BATCHES):
            conds = [bin1_conds.sample(i, rng) for i in range(N)]
            q = arms(conds)
            E.SETTLED = {**settled, "robot_q": q.tolist()}  # reset_bin1 writes this pose
            obs, _ = env.reset_to(conds, torch.arange(N, device=env.device))
            for _ in range(RENDERS):
                env.sim.render()
            img = np.stack([env.scene[f"{c}_camera"].data.output["rgb"].cpu().numpy() for c in ("wrist", "table")], 1)
            priv, now = obs["critic_priv"].cpu().numpy(), env.scene["robot"].data.joint_pos.cpu().numpy()
            assert np.abs(now - q).max() < 1e-5 and np.abs(K.gripper_body(now) - priv[:, PRIV["ee_pos"]]).max() < 1e-3
            rec.add(img, now, priv, 0)
            if b % 50 == 49:
                S.D.heartbeat(f"pictures: batch {b + 1}")
        rec.close()
        S.status["rows"] = rec.n

    S.run(body)


if __name__ == "__main__":
    main()
