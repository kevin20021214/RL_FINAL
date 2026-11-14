"""The RL interface. To try a new RL algorithm, subclass `Agent` (see `template.py`).

How one decision works (16 envs in lockstep, one decision every 16 sim steps):

    sim  --images, joint state-->  VLA server (frozen SmolVLA)  --features [N, 960]-->  Agent.act
    Agent.act  --noise w [N, 32]-->  VLA server  --action chunk [N, 50, 6]-->  sim runs the first 16 steps
    sim  --ChunkOutcome-->  Agent.observe

The agent never sees Isaac Lab or LeRobot. It picks the *noise* that SmolVLA's flow-matching
head starts from (DSRL); SmolVLA itself never changes. Reward shaping (Phi, R3) is part of the
agent, because it is part of the RL algorithm; the env only reports raw events.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

NOISE_DIM = 32  # SmolVLA action-expert width; the noise has shape [50, 32] per env
CHUNK_LEN = 50  # actions SmolVLA returns per call
EXEC_STEPS = 16  # actions executed per decision (60 Hz sim -> one decision every 16 steps)
N_STAGES = 5  # 0 not grasped, 1 grasped, 2 lifted, 3 over the wall, 4 in the tray; success ends the episode


@dataclass
class DecisionObs:
    """What the agent sees at one decision. All tensors live on the sim device, first dim = env."""

    features: torch.Tensor  # [N, 960] frozen SmolVLA prefix features (bf16 values as float)
    low: torch.Tensor  # [N, 19] joint pos (6), joint vel (6), seconds left (1), last joint target (6)
    priv: torch.Tensor  # [N, 38] privileged sim state; use it for a critic only, not the actor
    stage: torch.Tensor  # [N] long, current task stage 0..4 (see N_STAGES)
    remaining: torch.Tensor  # [N] seconds left in the 592-step episode


@dataclass
class ChunkOutcome:
    """What happened while the env executed the chunk chosen at the last decision."""

    r: torch.Tensor  # [N, 16] raw reward per executed step: 1.0 on the strict-success step, else 0
    k: torch.Tensor  # [N] long, steps actually executed (< 16 when the episode ended inside the chunk)
    first_entry: torch.Tensor  # [N, 16, 5] bool, first time this episode entered stage j at step i
    success: torch.Tensor  # [N] bool, episode ended with strict success
    fall: torch.Tensor  # [N] bool, episode ended because the cup fell
    timeout: torch.Tensor  # [N] bool, episode hit 592 steps

    @property
    def done(self) -> torch.Tensor:
        """Episode ended inside this chunk; the next DecisionObs of that env starts a new episode."""
        return self.success | self.fall | self.timeout


class Agent(ABC):
    """Override `act`, `observe` and `update`. The training loop calls them in this order:

        update()          # while the VLA server computes features (free time on the GPU)
        act(obs, False)   # training action
        observe(obs, w, outcome)
    and `act(obs, True)` during evaluation.
    """

    @abstractmethod
    def act(self, obs: DecisionObs, deterministic: bool) -> torch.Tensor:
        """Return noise w: [N, 32] (repeated over the 50 chunk positions) or [N, 50, 32]."""

    @abstractmethod
    def observe(self, obs: DecisionObs, action: torch.Tensor, outcome: ChunkOutcome) -> None:
        """Store one transition per env. The next observation of env i is the next `obs` passed
        to `act`, unless `outcome.done[i]` (then do not bootstrap)."""

    def update(self) -> dict | None:
        """Learn from stored data. Return a dict of scalars to log, or None."""
        return None

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass
