"""Default agent: DSRL with SAC over SmolVLA's noise (the method used in study 1 and study 2).

The networks (`t1rl.rl.sac`), replay buffer (`t1rl.rl.buffer`) and reward/PBRS code
(`t1rl.rl.reward`) are copied unchanged from the study code. This file only moves the
update logic that used to live inside the training loop behind the `Agent` interface.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import yaml

from t1rl.app import ROOT
from t1rl.envs.stages import PRIV_DIM
from t1rl.rl import reward as R
from t1rl.rl.agents.base import N_STAGES, Agent, ChunkOutcome, DecisionObs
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
        self.phi, self.mode, self.gamma, self.lam = R.make_phi(self.arm, ROOT), self.arm["pbrs_mode"], d["gamma_per_step"], 1.0
        self.sac = SAC(FEAT_DIM, LOW_DIM, LOW_DIM + PRIV_DIM + N_STAGES, d["w_dim"], hidden=net["hidden"], layers=net["layers"],
                       n_critics=d["n_critics"], critic_subset=d["critic_subset"], lr_actor=d["lr_actor"],
                       lr_critic=d["lr_critic"], lr_alpha=d["lr_alpha"], polyak=d["polyak"],
                       target_entropy=d["target_entropy"], gamma=self.gamma, lam=self.lam, scale=d["w_scale"],
                       zero_init_actor=d["zero_init_actor"], log_std_init=d["log_std_init"], init_alpha=d["init_alpha"],
                       device=device, seed=seed)
        self.buf = DSRLBuffer(d["replay_size_decisions"], n_env, FEAT_DIM, LOW_DIM, device=device)
        self.B, self.utd, self.actor_every, self.warmup = d["batch"], d["critic_updates_per_datum"], \
            d["actor_every_n_critic_updates"], d["warmup_decisions"]
        self.n_critic, self.n_actor, self.new_rows = 0, 0, 0

    def act(self, obs: DecisionObs, deterministic: bool) -> torch.Tensor:
        with torch.no_grad():
            w, _ = self.sac.actor(obs.features, obs.low, generator=self.sac.gen, deterministic=deterministic)
        return w

    def observe(self, obs: DecisionObs, action: torch.Tensor, outcome: ChunkOutcome) -> None:
        for i in range(self.N):
            self.buf.add(i, obs.features[i], obs.low[i], obs.priv[i], obs.stage[i], obs.remaining[i], action[i],
                         outcome.r[i], outcome.k[i], outcome.first_entry[i],
                         bool(outcome.success[i]), bool(outcome.fall[i]), bool(outcome.timeout[i]))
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
        n_new, self.new_rows = self.new_rows, 0
        if n_new == 0 or self.buf.writes < self.warmup:
            return None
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
        return {"n_critic": self.n_critic, "n_actor": self.n_actor, "alpha": float(self.sac.alpha),
                **{k: float(v) / (self.utd * n_new) for k, v in acc.items()}}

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
