"""Expressivity check: can any noise in the DSRL action space solve a condition?

`RandomNoiseAgent` draws w uniformly from [-scale, scale]^32 at every decision, also when the loop asks
for a deterministic action, and never learns. Evaluate it K times with different seeds:

    for s in 1 2 3 4 5 6 7 8; do
        scripts/train.sh --config configs/study2.yaml --agent random_noise --eval-only --seed $s --out runs/expr/s$s
    done
    PYTHONPATH=src python -m t1rl.analysis.run_report --best-of runs/expr/s*

A condition that no seed ever solves (or grasps) is out of reach of this action space, and RL over it is
unlikely to learn there. The study's own check of this kind found 0 grasps in 512 tries at the far cups.
"""
from __future__ import annotations

import torch

from t1rl.rl.agents.base import NOISE_DIM, Agent, ChunkOutcome, DecisionObs


class RandomNoiseAgent(Agent):
    def __init__(self, n_env: int, seed: int = 0, device: str = "cuda:0", scale: float = 1.5, **_):
        self.n_env, self.device, self.scale = n_env, device, scale  # 1.5 = configs/sac.yaml w_scale
        self.gen = torch.Generator(device=device).manual_seed(10_000 + seed)

    def act(self, obs: DecisionObs, deterministic: bool) -> torch.Tensor:
        u = torch.rand(len(obs.low), NOISE_DIM, generator=self.gen, device=self.device)
        return (2 * u - 1) * self.scale

    def observe(self, obs: DecisionObs, action: torch.Tensor, outcome: ChunkOutcome) -> None:
        pass
