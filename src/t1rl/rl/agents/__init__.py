"""Agent registry: add one line here for a new algorithm."""
from t1rl.rl.agents.sac_noise import SACNoiseAgent
from t1rl.rl.agents.template import ZeroNoiseAgent

AGENTS = {
    "sac_noise": SACNoiseAgent,  # default, the study's DSRL + SAC
    "zero_noise": ZeroNoiseAgent,  # SmolVLA alone (w = 0)
}
