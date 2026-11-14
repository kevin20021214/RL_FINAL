"""CPU tests of the RL interface (no Isaac Lab, no SmolVLA)."""
import torch

from t1rl.rl.agents import AGENTS
from t1rl.rl.agents.base import EXEC_STEPS, N_STAGES, NOISE_DIM, ChunkOutcome, DecisionObs

N = 4


def obs(stage=0):
    return DecisionObs(torch.randn(N, 960), torch.randn(N, 19), torch.randn(N, 38),
                       torch.full((N,), stage, dtype=torch.long), torch.full((N,), 9.0))


def outcome(done=False):
    end = torch.tensor([done] + [False] * (N - 1))
    return ChunkOutcome(torch.zeros(N, EXEC_STEPS), torch.full((N,), EXEC_STEPS), torch.zeros(N, EXEC_STEPS, N_STAGES, dtype=torch.bool),
                        end, torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool))


def test_every_registered_agent_runs_one_decision():
    for name, cls in AGENTS.items():
        agent = cls(n_env=N, arm="R0", seed=0, device="cpu")
        o = obs()
        w = agent.act(o, deterministic=False)
        assert w.shape[0] == N and w.shape[-1] == NOISE_DIM, name
        agent.observe(o, w, outcome())
        agent.update()


def test_sac_noise_learns_after_warmup_for_every_arm():
    for arm in ["R0", "R2", "R2_study1", "R3"]:
        agent = AGENTS["sac_noise"](n_env=N, arm=arm, seed=0, device="cpu",
                                    overrides={"warmup_decisions": 8, "batch": 8, "replay_size_decisions": 64})
        assert agent.update() is None  # nothing stored yet
        for t in range(4):
            o = obs(stage=t % N_STAGES)
            agent.observe(o, agent.act(o, False), outcome(done=t == 3))
        stats = agent.update()
        assert stats["n_critic"] > 0 and all(torch.isfinite(torch.tensor(v)) for v in stats.values()), arm
        o = obs()
        fresh = AGENTS["sac_noise"](n_env=N, arm=arm, seed=1, device="cpu",
                                    overrides={"warmup_decisions": 8, "batch": 8, "replay_size_decisions": 64})
        fresh.load_state_dict(agent.state_dict())
        assert torch.equal(agent.act(o, deterministic=True), fresh.act(o, deterministic=True)), arm
