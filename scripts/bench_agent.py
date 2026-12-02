"""Time the DSRL agent's work per decision on a GPU, without Isaac Lab or SmolVLA.

    scripts/env_sim.sh python scripts/bench_agent.py                 # current code
    scripts/env_sim.sh python scripts/bench_agent.py --legacy        # the study's per-row add and valid() per batch
    scripts/env_sim.sh python scripts/bench_agent.py --agent sac_noise6

Fills the replay buffer with random decisions of 16 envs, then times the calls the training loop makes per
decision: update() (64 critic and 16 actor steps with the default config) and act() + observe().
Compare update_ms with the SmolVLA prefix latency (prefix_ms_warmup in train.jsonl, or vla_latency_ms in
the study's logs/system.jsonl). The update runs while SmolVLA computes the prefix; if it is longer, the
difference is added to every decision. --legacy does not undo the polyak change (foreach lerp).
"""
import argparse
import statistics
import time

import torch

from t1rl.rl.agents import AGENTS
from t1rl.rl.agents.base import EXEC_STEPS, N_STAGES, ChunkOutcome, DecisionObs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--agent", default="sac_noise")
    p.add_argument("--n-env", type=int, default=16)
    p.add_argument("--fill", type=int, default=20000, help="rows in the buffer before timing (>= warmup)")
    p.add_argument("--decisions", type=int, default=40)
    p.add_argument("--legacy", action="store_true")
    a = p.parse_args()
    dev, N = a.device, a.n_env
    agent = AGENTS[a.agent](n_env=N, arm="R0", seed=0, device=dev)
    g = torch.Generator(device=dev).manual_seed(0)

    def decision(t):
        rem = torch.full((N,), (592 - 16 * (t % 37)) / 60, device=dev)
        obs = DecisionObs(torch.randn(N, 960, generator=g, device=dev), torch.randn(N, 19, generator=g, device=dev),
                          torch.randn(N, 38, generator=g, device=dev),
                          torch.randint(0, N_STAGES, (N,), generator=g, device=dev), rem)
        end = torch.rand(N, generator=g, device=dev) < 0.03
        out = ChunkOutcome(r=torch.zeros(N, EXEC_STEPS, device=dev), k=torch.full((N,), EXEC_STEPS, device=dev),
                           first_entry=torch.zeros(N, EXEC_STEPS, N_STAGES, dtype=torch.bool, device=dev),
                           success=end, fall=torch.zeros_like(end), timeout=torch.zeros_like(end))
        return obs, out

    for t in range(a.fill // N):  # fill without updates
        obs, out = decision(t)
        agent.observe(obs, agent.act(obs, False), out)
    agent.new_rows = 0
    if a.legacy:
        buf, sample = agent.buf, agent.buf.sample

        def observe(obs, w, out):  # the study's per-row add
            for i in range(N):
                buf.add(i, obs.features[i], obs.low[i], obs.priv[i], obs.stage[i], obs.remaining[i], w[i, : agent.w_dim],
                        out.r[i], out.k[i], out.first_entry[i], bool(out.success[i]), bool(out.fall[i]), bool(out.timeout[i]))
            agent.new_rows += N

        def sample_fresh(batch, generator=None):  # valid() before every batch
            buf._valid_key = None
            return sample(batch, generator)

        agent.observe, buf.sample = observe, sample_fresh

    upd, obs_ms = [], []
    for t in range(a.decisions + 3):
        obs, out = decision(t)
        torch.cuda.synchronize() if dev.startswith("cuda") else None
        t0 = time.perf_counter()
        agent.update()  # its float() results sync the GPU
        t1 = time.perf_counter()
        agent.observe(obs, agent.act(obs, False), out)
        torch.cuda.synchronize() if dev.startswith("cuda") else None
        t2 = time.perf_counter()
        if t >= 3:  # skip the first calls (allocator, cuBLAS setup)
            upd.append(1000 * (t1 - t0))
            obs_ms.append(1000 * (t2 - t1))
    print(f"{a.agent}{' --legacy' if a.legacy else ''} on {dev}: update {statistics.median(upd):.1f} ms per decision "
          f"({agent.utd * N} critic steps), act + observe {statistics.median(obs_ms):.1f} ms (medians of {a.decisions})")


if __name__ == "__main__":
    main()
