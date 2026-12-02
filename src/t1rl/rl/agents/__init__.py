"""Agent registry: add one line here for a new algorithm."""
from t1rl.rl.agents.random_noise import RandomNoiseAgent
from t1rl.rl.agents.sac_noise import SACNoise6Agent, SACNoiseAgent
from t1rl.rl.agents.template import ZeroNoiseAgent

AGENTS = {
    "sac_noise": SACNoiseAgent,  # default, the study's DSRL + SAC
    "sac_noise6": SACNoise6Agent,  # opt-in: learns only the 6 noise dims SmolVLA outputs, alpha floor (not yet run on a GPU)
    "zero_noise": ZeroNoiseAgent,  # SmolVLA alone (w = 0)
    "random_noise": RandomNoiseAgent,  # expressivity check with --eval-only: uniform random w, no learning
}
