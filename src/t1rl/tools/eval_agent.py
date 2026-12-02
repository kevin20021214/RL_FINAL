"""Evaluate a saved agent (agent_*.pt from loop/train.py) on a condition set, e.g. the held-out T_wide.

    scripts/eval_agent.sh --config configs/eval_twide.yaml --agent sac_noise \
        --load runs/r0_s0/agent_final.pt --repeats 2 --out runs/r0_s0/twide

`loop/train.py --eval-only` evaluates a freshly built agent (w = 0 for sac_noise), so it cannot score a
trained one. This script builds the same env, SmolVLA server and agent as loop/train.py, loads the agent
weights, and calls loop/train.py's own evaluate(). Without --load it scores the fresh agent, which is
how to get the "before RL" number on the same condition set.
Each repeat writes eval_<repeat>.json (the number is the repeat, not env steps); repeats differ only
by the simulator's GPU nondeterminism. Not yet run on a GPU (2026-12-02).
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import yaml

from t1rl.app import ROOT, close, launch


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/eval_twide.yaml")
    p.add_argument("--agent", default="sac_noise", help="a key of t1rl.rl.agents.AGENTS (the one that was trained)")
    p.add_argument("--arm", default="R0", help="reward arm the agent was built with (does not change acting)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load", help="agent checkpoint (agent_*.pt); omit to evaluate the fresh agent")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = yaml.safe_load(open(os.path.join(ROOT, a.config)))
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), "config_values": cfg}, open(os.path.join(a.out, "run_config.json"), "w"), indent=1)

    app = launch(headless=True, enable_cameras=True)
    env, vla = None, None
    try:
        from t1rl.loop.chunk_env import ChunkEnv, make_env
        from t1rl.loop.train import Policy, evaluate
        from t1rl.rl.agents import AGENTS
        from t1rl.vla.client import VLAClient

        torch.manual_seed(a.seed)
        env = make_env(cfg["n_env"], a.seed)
        cenv = ChunkEnv(env, a.out)
        vla = VLAClient(os.path.join(ROOT, cfg["start_checkpoint"]), os.path.join(a.out, "vla_server.log"))
        agent = AGENTS[a.agent](n_env=cfg["n_env"], arm=a.arm, seed=a.seed, device=env.device)
        if a.load:
            agent.load_state_dict(torch.load(a.load, map_location=env.device)["agent"])
        policy = Policy(agent, vla, env.device)
        conds = json.load(open(os.path.join(ROOT, cfg["eval_conditions"])))["conditions"]
        cenv.reset()
        for r in range(a.repeats):
            s = evaluate(cenv, policy, conds, r, a.out)
            print(f"[eval {r}] success {s['successes']}/{s['n']} {s['wilson_ci']}", flush=True)
    finally:
        if vla is not None:
            vla.close()
        close(app, env)


if __name__ == "__main__":
    main()
