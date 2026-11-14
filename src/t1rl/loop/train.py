"""Train an agent on the T1 task with the frozen SmolVLA. Run through scripts/train.sh.

    scripts/train.sh --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0

Order per decision (same as the study): observe -> send PREFIX to the VLA server -> agent.update()
while it runs -> features -> agent.act -> DENOISE -> env.step_chunk -> agent.observe.
Every `eval_every` env steps: deterministic evaluation on the fixed conditions.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from t1rl.app import ROOT, close, launch


def log(run_dir, name, rec):
    with open(os.path.join(run_dir, f"{name}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


class Policy:
    """Agent + frozen SmolVLA: one call = one decision for every env."""

    def __init__(self, agent, vla, device):
        from t1rl.vla import shm as S
        from t1rl.vla.features import features_v1

        self.agent, self.vla, self.dev, self.S, self.features_v1 = agent, vla, device, S, features_v1

    def decide(self, img, q, low, priv, stage, rem, deterministic, during=None):
        from t1rl.rl.agents.base import CHUNK_LEN, DecisionObs

        self.vla.send(img, q, phase=self.S.PREFIX)
        stats = during() if during else None  # learn while SmolVLA computes the prefix
        _, _, feats = self.vla.wait()
        obs = DecisionObs(torch.from_numpy(self.features_v1(feats)).to(self.dev).float(), low, priv, stage, rem)
        w = self.agent.act(obs, deterministic)
        noise = w[:, None, :].expand(-1, CHUNK_LEN, -1) if w.dim() == 2 else w
        self.vla.send(None, None, noise.cpu().numpy(), phase=self.S.DENOISE, n=len(w))
        chunk, _, _ = self.vla.wait()
        return obs, w, torch.from_numpy(chunk).to(self.dev), stats


def evaluate(cenv, policy, conds, step, run_dir):
    """Deterministic evaluation on fixed conditions, 16 at a time. Success = strict success."""
    from t1rl.analysis.stats import wilson
    from t1rl.envs.stages import OUTCOMES
    from t1rl.loop.chunk_env import T_EP, first_entries
    from t1rl.rl.agents.base import EXEC_STEPS

    t0, recs = time.time(), []
    cenv.interrupt_all()
    for s0 in range(0, len(conds), cenv.N):
        batch = conds[s0: s0 + cenv.N]
        b = len(batch)
        cenv.reset_to(batch)
        rec = [{"cond": c["id"], "outcome": "timeout", "length": T_EP, "stages": [[0, 0]]} for c in batch]
        done = np.zeros(b, bool)
        for t in range(T_EP):
            if t % EXEC_STEPS == 0:
                _, _, chunk, _ = policy.decide(*cenv.observe(), deterministic=True)
            act = cenv.last_target.clone()
            act[:b] = chunk[:b, t % EXEC_STEPS]
            st, reason = cenv.eval_step(act)
            for i in np.nonzero(~done)[0]:
                r = rec[i]
                if st[i] != r["stages"][-1][1]:
                    r["stages"].append([t + 1, int(st[i])])
                if reason[i]:
                    r["outcome"], r["length"], done[i] = OUTCOMES[reason[i]], t + 1, True
            if done.all():
                break
        recs += rec
    for r in recs:
        r["first_entry_steps"] = first_entries(r["stages"])
    n, k = len(recs), sum(r["outcome"] == "strict" for r in recs)
    summ = {"env_steps": step, "success_strict": k / n, "successes": k, "n": n, "wilson_ci": list(wilson(k, n)),
            "fall_rate": sum(r["outcome"] == "fall" for r in recs) / n,
            "stage_reach_rate": [sum(r["first_entry_steps"][j] >= 0 for r in recs) / n for j in range(5)],
            "mean_length": float(np.mean([r["length"] for r in recs])), "wall_s": time.time() - t0}
    log(run_dir, "eval", summ)
    with open(os.path.join(run_dir, f"eval_{step:08d}.json"), "w") as f:
        json.dump({"summary": summ, "episodes": recs}, f)
    cenv.reset()
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/study2.yaml")
    p.add_argument("--agent", default="sac_noise", help="a key of t1rl.rl.agents.AGENTS")
    p.add_argument("--arm", default="R0", help="reward arm for sac_noise: R0, R2, R2_study1, R3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--total", type=int, help="override total env steps (all 16 envs counted)")
    p.add_argument("--eval-only", action="store_true", help="evaluate the start checkpoint once and exit")
    a = p.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, a.config)))
    total = a.total or cfg["total_env_steps"]
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), "config_values": cfg}, open(os.path.join(a.out, "run_config.json"), "w"), indent=1)

    app = launch(headless=True, enable_cameras=True)
    env, vla = None, None
    try:
        from t1rl.loop.chunk_env import ChunkEnv, make_env
        from t1rl.rl.agents import AGENTS
        from t1rl.vla.client import VLAClient

        torch.manual_seed(a.seed)
        env = make_env(cfg["n_env"], a.seed)
        cenv = ChunkEnv(env, a.out)
        ckpt = os.path.join(ROOT, cfg["start_checkpoint"])
        vla = VLAClient(ckpt, os.path.join(a.out, "vla_server.log"))
        agent = AGENTS[a.agent](n_env=cfg["n_env"], arm=a.arm, seed=a.seed, device=env.device)
        policy = Policy(agent, vla, env.device)
        conds = json.load(open(os.path.join(ROOT, cfg["eval_conditions"])))["conditions"]
        cenv.reset()
        if a.eval_only:
            print("[eval]", evaluate(cenv, policy, conds, 0, a.out), flush=True)
            return
        next_eval, next_ckpt, t0 = 0, cfg["ckpt_every"], time.time()
        while True:
            if cenv.env_steps >= next_eval:
                s = evaluate(cenv, policy, conds, cenv.env_steps, a.out)
                print(f"[eval @{cenv.env_steps}] success {s['successes']}/{s['n']} {s['wilson_ci']}", flush=True)
                next_eval += cfg["eval_every"]
            if cenv.env_steps >= next_ckpt:
                torch.save({"env_steps": cenv.env_steps, "agent": agent.state_dict()},
                           os.path.join(a.out, f"agent_{cenv.env_steps:08d}.pt"))
                next_ckpt += cfg["ckpt_every"]
            if cenv.env_steps >= total:
                break
            obs, w, chunk, stats = policy.decide(*cenv.observe(), deterministic=False, during=agent.update)
            agent.observe(obs, w, cenv.step_chunk(chunk))
            if stats:
                log(a.out, "train", {"env_steps": cenv.env_steps, "wall_s": time.time() - t0, **stats})
        torch.save({"env_steps": cenv.env_steps, "agent": agent.state_dict()}, os.path.join(a.out, "agent_final.pt"))
    finally:
        if vla is not None:
            vla.close()
        close(app, env)


if __name__ == "__main__":
    main()
