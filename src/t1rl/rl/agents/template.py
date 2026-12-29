"""Copy this file to start a new RL algorithm, then register it in `agents/__init__.py`.

Run it with:  PYTHONPATH=src python -m t1rl.loop.train --agent my_agent --arm R0 --seed 0
"""
from __future__ import annotations

import torch

from t1rl.rl.agents.base import NOISE_DIM, Agent, ChunkOutcome, DecisionObs


class ZeroNoiseAgent(Agent):
    """Always returns w = 0: SmolVLA alone with a fixed noise. A baseline and a minimal example."""

    def __init__(self, n_env: int, device: str = "cuda:0", **_):
        self.n_env, self.device = n_env, device

    def act(self, obs: DecisionObs, deterministic: bool) -> torch.Tensor:
        # Change here: map obs.features [N, 960] and obs.low [N, 19] to noise [N, 32].
        return torch.zeros(len(obs.low), NOISE_DIM, device=obs.low.device)

    def observe(self, obs: DecisionObs, action: torch.Tensor, outcome: ChunkOutcome) -> None:
        # Change here: store (obs, action, outcome) in your buffer. outcome.r is the raw reward;
        # add your own shaping (see t1rl.rl.reward and phi/*.json for the study's Phi tables).
        pass

    def update(self) -> dict | None:
        # Change here: gradient steps. Called once per decision while SmolVLA computes features.
        return None
