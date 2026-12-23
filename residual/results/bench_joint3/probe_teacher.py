"""SmolVLA with the teacher (label.py) on the 64 "curve" placements: no training, no critic. Before the lift the teacher's offset is added to the 16 executed targets,
and noise 5 follows label.gripper_noise (constant over the chunk, the other 31 values are 0). The teacher reads the simulator's object pose here.
DIR/teacher/rows keeps the small images and the true state of every decision (recording.py): the pose head's error is measured on them; they are not used for training.
    scripts/env_sim.sh python results/bench_joint3/probe_teacher.py --out DIR/teacher
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import kinematics as K  # first: it sets the import paths
import run_bin1 as B
from bin1_common import ROOT
from bin1_stages import PRIV


class Client:
    """The VLA client; DENOISE gets the noise that next_w holds."""

    def __init__(self, client):
        self.client, self.next_w = client, None

    def send(self, images, state, noise=None, **kw):
        return self.client.send(images, state, noise if noise is None else self.next_w, **kw)

    def __getattr__(self, k):
        return getattr(self.client, k)


def main():
    import bin1_conds

    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out, base, conds = ROOT / a.out, json.loads((B.HERE / "base.json").read_text()), bin1_conds.load("curve")
    for sub in ("eval", "logs"):
        (out / sub).mkdir(parents=True)
    S = B.Session("probe_teacher", out / "status.json", {"command": "probe_teacher", "n": len(conds), "start": time.time(), "stopped": None})

    def body(S):
        import torch
        from label import gripper_noise
        from recording import Recorder
        from teacher import Teacher

        S.start(Path(base["checkpoint"]), out / "logs/vla_server.log", 0)
        CH, teach, t = S.D.CH, Teacher(), lambda x: torch.from_numpy(np.asarray(x, np.float64))
        r = S.R.DSRLRonly(S.env, S.client, "R0", 0, str(out), device=S.env.device)
        assert not r.sac.actor.head.weight.any()  # the untrained actor returns exactly 0
        cl = r.client.client = Client(r.client.client)
        act, rec = r._act, Recorder(out / "rows", 64 * len(conds))

        def step(img, q, low, deterministic, during=None):
            priv, stage = r.priv.cpu().numpy().astype(float), r.term.machine.stage.cpu().numpy().copy()  # at the chunk start
            if bool((r.env.episode_length_buf == 0).all()):  # a new batch of placements
                assert np.abs(K.gripper_body(q) - priv[:, PRIV["ee_pos"]]).max() < 1e-3
            obj, yaw = t(priv[:, PRIV["obj_pos"]]), t(2 * np.arctan2(priv[:, 6], priv[:, 3]))
            last = r.last_target.cpu().double()
            cl.next_w = np.zeros((len(stage), S.D.CHUNK, 32), np.float32)
            cl.next_w[:, :, 5] = np.where(stage <= 1, gripper_noise(teach, t(q), last, obj, yaw).numpy(), 0)[:, None]
            feat, a_, ex = act(img, q, low, deterministic, during)
            rec.add(img, q, priv, stage)
            ex = ex.cpu().numpy()
            off = np.where((stage <= 1)[:, None], teach(t(ex[:, CH - 1]), obj, yaw, t(q)[:, 5], last[:, 5]).numpy(), 0)
            ex[:, :CH, :5] = (ex[:, :CH, :5].astype(np.float64) + off[:, None]).astype(np.float32)
            return feat, a_, torch.from_numpy(ex).to(S.env.device)

        r._act = step
        obs, _ = S.env.reset()
        r._reset_all(obs)
        summ = r.evaluate(conds, "teacher")
        rec.close()
        S.status.update(success=summ["success_strict"], rows=rec.n)

    S.run(body)


if __name__ == "__main__":
    main()
