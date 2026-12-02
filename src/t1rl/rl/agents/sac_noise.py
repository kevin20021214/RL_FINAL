"""Default agent: DSRL with SAC over SmolVLA's noise (the method used in study 1 and study 2).

The networks (`t1rl.rl.sac`), replay buffer (`t1rl.rl.buffer`) and reward/PBRS code
(`t1rl.rl.reward`) come from the study code. This file moves the update logic that used to
live inside the training loop behind the `Agent` interface.

Changes on 2026-12-02 (not yet run on a GPU). Apart from the first one, the default `sac_noise` computes the
same numbers as before: checked on CPU against the original code for R0, R2 and R3 (all weights, optimizer
states and buffer tensors equal); tests/test_fixes.py checks the rewritten buffer writes and sampling.
- Episode boundaries without a done flag: the loop resets every env after an evaluation, so the
  last training row before the evaluation must not bootstrap from the first state after it. The
  study code cut these links in `_reset_all`; this agent cuts them when `remaining` goes up.
- `observe` writes the 16 rows in one call (`DSRLBuffer.add_batch`), and the buffer computes its
  valid rows once per `update` instead of once per batch.
- `update` also returns wall-clock timings (`update_ms`, `wait_ms`, `decision_ms`), so
  train.jsonl shows whether the SAC update is longer than the SmolVLA prefix it runs beside.
- Options in configs/sac.yaml: `w_dim` < 32 learns only the first `w_dim` noise dims (the rest stay
  0), and `alpha_min` puts a floor under the SAC temperature. `SACNoise6Agent` uses both.
"""
from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F
import yaml

from t1rl.app import ROOT
from t1rl.envs.stages import PRIV_DIM
from t1rl.rl import reward as R
from t1rl.rl.agents.base import N_STAGES, NOISE_DIM, Agent, ChunkOutcome, DecisionObs
from t1rl.rl.buffer import DSRLBuffer
from t1rl.rl.sac import SAC

FEAT_DIM, LOW_DIM = 960, 19


def load_arm(arm: str) -> dict:
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "arms", f"{arm}.yaml")))


class SACNoiseAgent(Agent):
    def __init__(self, n_env: int, arm: str = "R0", seed: int = 0, device: str = "cuda:0", overrides: dict | None = None):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "sac.yaml")))
        d, net = {**cfg["dsrl"], **(overrides or {})}, cfg["network"]
        self.arm, self.dev, self.N = load_arm(arm), device, n_env
        self.w_dim = int(d["w_dim"])  # noise dims the actor controls; dims w_dim..31 are sent as 0
        assert 1 <= self.w_dim <= NOISE_DIM, self.w_dim
        self.phi, self.mode, self.gamma, self.lam = R.make_phi(self.arm, ROOT), self.arm["pbrs_mode"], d["gamma_per_step"], 1.0
        self.sac = SAC(FEAT_DIM, LOW_DIM, LOW_DIM + PRIV_DIM + N_STAGES, self.w_dim, hidden=net["hidden"], layers=net["layers"],
                       n_critics=d["n_critics"], critic_subset=d["critic_subset"], lr_actor=d["lr_actor"],
                       lr_critic=d["lr_critic"], lr_alpha=d["lr_alpha"], polyak=d["polyak"],
                       target_entropy=d["target_entropy"], gamma=self.gamma, lam=self.lam, scale=d["w_scale"],
                       zero_init_actor=d["zero_init_actor"], log_std_init=d["log_std_init"], init_alpha=d["init_alpha"],
                       device=device, seed=seed, alpha_min=d.get("alpha_min"))
        self.buf = DSRLBuffer(d["replay_size_decisions"], n_env, FEAT_DIM, LOW_DIM, w_dim=self.w_dim, device=device)
        self.B, self.utd, self.actor_every, self.warmup = d["batch"], d["critic_updates_per_datum"], \
            d["actor_every_n_critic_updates"], d["warmup_decisions"]
        self.n_critic, self.n_actor, self.new_rows = 0, 0, 0
        self._last_rem = None  # remaining seconds at each env's previous decision
        # timings (perf_counter seconds): see update()
        self._t_update_start = self._t_update_end = None
        self._wait_s = self._warmup_wait_s = None
        self._warmup_waits = []

    def act(self, obs: DecisionObs, deterministic: bool) -> torch.Tensor:
        if not deterministic and self._t_update_end is not None:
            # time from the end of update() to the features arriving = the part of the SmolVLA prefix
            # that the update did not cover (about 0 when the update is the slower of the two)
            self._wait_s, self._t_update_end = time.perf_counter() - self._t_update_end, None
        with torch.no_grad():
            w, _ = self.sac.actor(obs.features, obs.low, generator=self.sac.gen, deterministic=deterministic)
        if self.w_dim < NOISE_DIM:
            w = torch.cat([w, w.new_zeros(len(w), NOISE_DIM - self.w_dim)], 1)
        return w

    def observe(self, obs: DecisionObs, action: torch.Tensor, outcome: ChunkOutcome) -> None:
        # Inside an episode `remaining` drops by 16/60 s per decision. If it did not drop, the env started a
        # new episode without a done flag (the loop resets all envs after an evaluation): do not link the
        # previous row to this one.
        if self._last_rem is not None:
            for i in torch.nonzero(obs.remaining >= self._last_rem).flatten().tolist():
                self.buf.end_episode(i)
        self._last_rem = obs.remaining.clone()
        self.buf.add_batch(obs.features, obs.low, obs.priv, obs.stage, obs.remaining, action[:, : self.w_dim],
                           outcome.r, outcome.k, outcome.first_entry, outcome.success, outcome.fall, outcome.timeout)
        self.new_rows += self.N

    def _batch(self):
        b_ = self.buf
        sel, nxt = b_.sample(self.B, self.sac.gen)
        low_c = lambda i: torch.cat([b_.low[i], b_.priv[i], F.one_hot(b_.stage[i], N_STAGES).float()], 1)  # noqa: E731
        succ = b_.success[sel]
        b = {"feat": b_.feat[sel].float(), "low_a": b_.low[sel], "low_c": low_c(sel), "act": b_.w[sel],
             "feat2": b_.feat[nxt].float(), "low_a2": b_.low[nxt], "low_c2": low_c(nxt), "r": b_.r[sel], "k": b_.k[sel],
             "success": succ, "done": succ | b_.fall[sel] | b_.timeout[sel]}
        if self.arm.get("reward") == "r3":  # R3: the critic learns the milestone reward directly (Phi = 0)
            b["r_shaped"] = R.r3_reward(b["r"], b_.first_entry[sel], b["k"], succ, self.gamma)
        return b, self.phi(b_.stage[sel], b_.remaining[sel]), self.phi(b_.stage[nxt], b_.remaining[nxt])

    def update(self) -> dict | None:
        t0 = time.perf_counter()
        decision_s = None if self._t_update_start is None else t0 - self._t_update_start
        self._t_update_start = t0
        n_new, self.new_rows = self.new_rows, 0
        if n_new == 0 or self.buf.writes < self.warmup:
            if self._wait_s is not None:  # no update ran, so the wait is the whole prefix latency
                self._warmup_waits.append(self._wait_s)
            self._t_update_end = time.perf_counter()
            return None
        if self._warmup_wait_s is None and self._warmup_waits:
            self._warmup_wait_s = sorted(self._warmup_waits)[len(self._warmup_waits) // 2]
        acc = {}
        for _ in range(self.utd * n_new):
            b, ps, ps2 = self._batch()
            for k, v in self.sac.critic_step(b, self.mode, ps, ps2).items():
                acc[k] = acc.get(k, 0) + v  # stays on the GPU; one sync below
            self.n_critic += 1
            if self.n_critic % self.actor_every == 0:
                for k, v in self.sac.actor_step(b, self.mode, ps).items():
                    acc[k] = acc.get(k, 0) + v
                self.n_actor += 1
        out = {"n_critic": self.n_critic, "n_actor": self.n_actor, "alpha": float(self.sac.alpha),
               **{k: float(v) / (self.utd * n_new) for k, v in acc.items()}}
        self._t_update_end = time.perf_counter()
        out["update_ms"] = 1000 * (self._t_update_end - t0)  # includes the GPU work (float() above syncs)
        for name, s in (("wait_ms", self._wait_s), ("decision_ms", decision_s), ("prefix_ms_warmup", self._warmup_wait_s)):
            if s is not None:
                out[name] = 1000 * s
        return out

    def state_dict(self) -> dict:
        s = self.sac
        return {"actor": s.actor.state_dict(), "critic": s.critic.state_dict(), "target": s.target.state_dict(),
                "log_alpha": s.log_alpha.detach().clone(), "oa": s.oa.state_dict(), "oc": s.oc.state_dict(),
                "oal": s.oal.state_dict(), "n_critic": self.n_critic, "n_actor": self.n_actor}

    def load_state_dict(self, state: dict) -> None:
        s = self.sac
        for k in ("actor", "critic", "target", "oa", "oc", "oal"):
            getattr(s, k).load_state_dict(state[k])
        with torch.no_grad():
            s.log_alpha.copy_(state["log_alpha"])
        self.n_critic, self.n_actor = state["n_critic"], state["n_actor"]


class SACNoise6Agent(SACNoiseAgent):
    """Opt-in variant (not yet run on a GPU). SmolVLA returns only the first 6 of its 32 padded action
    dims (vla/server.py: denoise), so the other 26 noise dims reach the joints only through the network.
    This variant learns noise dims 0..5 and sends 0 for the rest (0 is the default agent's starting
    noise). The target entropy keeps the study's rule of -0.5 per learned dim, and alpha has a floor, so
    the temperature can rise again if the 6 dims stop exploring. Compare it with `sac_noise` on the
    same seeds before using it for results."""

    VARIANT = {"w_dim": 6, "target_entropy": -3.0, "alpha_min": 1.0e-4}

    def __init__(self, n_env: int, arm: str = "R0", seed: int = 0, device: str = "cuda:0", overrides: dict | None = None):
        super().__init__(n_env, arm, seed, device, {**self.VARIANT, **(overrides or {})})
