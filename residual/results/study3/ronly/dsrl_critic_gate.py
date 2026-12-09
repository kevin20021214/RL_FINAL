"""RONLY with critic-controlled residual timing.

The residual representation, SAC, reward and VLA flow are identical to
DSRLRonly.  Only the per-decision execution gate changes.  Before the first
critic update, training uses RONLY's progressive Bernoulli gate to collect
action coverage; evaluation keeps the residual off.  Afterwards:

* value: apply when mean_i[Q_i(s,r)-Q_i(s,0)] > margin.
* uncertainty_high: apply when std_i[Q_i(s,r)-Q_i(s,0)] > threshold.

The critic observes privileged state, so these arms are simulator diagnostics,
not deployable policies.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

import dsrl_ronly as RO
from t1rl.rl import critic_gate as G

X, D = RO.X, RO.D


class DSRLCriticGate(RO.DSRLRonly):
    def __init__(self, *args, gate_mode="value", gate_threshold=0.0, gate_beta=0.0,
                 pretrained_gate_ready=False, separate_scoring_critic=False,
                 score_source="online", handoff_steps=None, coverage_floor=0.0, **kwargs):
        if gate_mode not in G.MODES:
            raise ValueError(gate_mode)
        self.gate_mode = gate_mode
        self.gate_threshold = float(gate_threshold)
        if gate_beta < 0:
            raise ValueError(f"gate_beta must be non-negative, got {gate_beta}")
        self.gate_beta = float(gate_beta)
        self.pretrained_gate_ready = bool(pretrained_gate_ready)
        self.separate_scoring_critic = bool(separate_scoring_critic)
        if score_source not in ("online", "target"):
            raise ValueError(f"invalid score source: {score_source!r}")
        if handoff_steps is not None and handoff_steps <= 0:
            raise ValueError(f"handoff_steps must be positive, got {handoff_steps}")
        if not 0.0 <= coverage_floor < 1.0:
            raise ValueError(f"coverage_floor must be in [0, 1), got {coverage_floor}")
        self.score_source = score_source
        self.handoff_steps = handoff_steps
        self.coverage_floor = float(coverage_floor)
        self.scoring_critic = None
        self._gate_ev = None
        super().__init__(*args, **kwargs)

    def initialize_pretrained_critic(self, state):
        """Warm-start only online/target critics; keep all new-run state fresh."""
        if self.c["env_steps"] != 0 or self.c["n_critic"] != 0 or self.buf.writes != 0:
            raise RuntimeError("pretrained critic initialization is only valid before interaction")
        self.sac.critic.load_state_dict(state["critic"], strict=True)
        self.sac.target.load_state_dict(state["target"], strict=True)
        if not all(torch.isfinite(p).all() for net in (self.sac.critic, self.sac.target) for p in net.parameters()):
            raise ValueError("pretrained critic contains non-finite parameters")
        self.pretrained_gate_ready = True

    def initialize_frozen_scoring_critic(self, state):
        """Load a pinned gate-only critic while leaving SAC's learning critic fresh."""
        if not self.separate_scoring_critic:
            raise RuntimeError("runner was not configured for a separate scoring critic")
        if self.c["env_steps"] != 0 or self.c["n_critic"] != 0 or self.buf.writes != 0:
            raise RuntimeError("frozen scorer initialization is only valid before interaction")
        if self.scoring_critic is not None:
            raise RuntimeError("frozen scorer is already initialized")
        self.scoring_critic = G.frozen_copy(self.sac.critic, state["critic"])
        self.pretrained_gate_ready = True

    def _scores(self, feat, low, residual):
        stage = self.term.machine.stage
        low_c = torch.cat([low, self.priv, F.one_hot(stage, D.N_STAGES).float()], 1)
        scorer = (self.scoring_critic if self.separate_scoring_critic else
                  self.sac.target if self.score_source == "target" else self.sac.critic)
        if scorer is None:
            raise RuntimeError("separate scoring critic was not initialized")
        with torch.no_grad():
            q_res = scorer(feat, low_c, residual)
            q_zero = scorer(feat, low_c, torch.zeros_like(residual))
            return G.decide(q_res, q_zero, self.gate_mode, self.gate_threshold, self.gate_beta)

    def _act(self, img, q, low, deterministic, during=None):
        self.client.send(img, q, phase=D.S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
        with torch.no_grad():
            residual, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=deterministic)

        # RONLY: VLA flow noise is exactly zero at every decision.
        zero_noise = np.zeros((len(residual), D.CHUNK, X.W_DIM), dtype=np.float32)
        self.client.send(None, None, zero_noise, phase=D.S.DENOISE, n=len(residual))
        raw, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1

        proposed = residual.cpu().numpy()
        r = proposed.astype(np.float64) / self.sac.actor.scale
        critic_on, q_adv, q_unc = self._scores(feat, low, residual)
        confident_on = critic_on.cpu().numpy()
        coverage_sample = np.zeros(len(r), dtype=bool)
        critic_trained = self.pretrained_gate_ready or self.c["n_critic"] > 0
        bootstrap_eps = X.eps_of(self.c["env_steps"])
        handoff_active = self.handoff_steps is not None and self.c["env_steps"] >= self.handoff_steps
        if self.handoff_steps is not None and not handoff_active:
            on = np.ones(len(r), dtype=bool) if deterministic else self.gate_rng.random(len(r)) < bootstrap_eps
            bootstrap = 1.0
        elif self.handoff_steps is not None:
            if deterministic:
                on = confident_on
            else:
                on, coverage_sample = G.add_rejected_coverage(
                    confident_on, self.gate_rng.random(len(r)), self.coverage_floor,
                )
            bootstrap = 0.0
        elif critic_trained:
            on = confident_on
            bootstrap = 0.0
        elif deterministic:
            on = np.zeros(len(r), dtype=bool)
            bootstrap = 1.0
        else:
            on = self.gate_rng.random(len(r)) < bootstrap_eps
            bootstrap = 1.0

        executed = X.apply_res(raw, r, self.v["alpha"], on, D.CH)
        action = residual.clone()
        if not on.all():
            action[torch.from_numpy(~on).to(action.device)] = 0.0

        stat = {
            "w_abs": 0.0,
            "w_gt15": 0.0,
            "eps": bootstrap_eps,
            "res_on": float(on.mean()),
            "res_rad": float(np.linalg.norm(self.v["alpha"] * r[on], axis=1).mean()) if on.any() else 0.0,
            "gate_bootstrap": bootstrap,
            "gate_pretrained": float(self.pretrained_gate_ready),
            "gate_separate_scorer": float(self.separate_scoring_critic),
            "gate_target_scorer": float(self.score_source == "target"),
            "gate_handoff_active": float(handoff_active),
            "gate_coverage_floor": self.coverage_floor,
            "gate_coverage_sample": float(coverage_sample.mean()),
            "gate_confident_on": float(confident_on.mean()),
            "gate_beta": self.gate_beta,
            "gate_score": float((q_adv if self.gate_mode == "value" else q_unc
                                 if self.gate_mode == "uncertainty_high" else
                                 q_adv - self.gate_beta * q_unc).mean()),
            "q_adv": float(q_adv.mean()),
            "q_unc": float(q_unc.mean()),
            "q_adv_positive": float((q_adv > 0).float().mean()),
        }
        if deterministic and self._ev is not None:
            padded = np.concatenate([np.zeros((len(proposed), X.W_DIM), dtype=np.float32), proposed], axis=1)
            self._ev.append({
                "t": int(self.env.episode_length_buf[0]),
                "a": padded,
                "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                "exec": np.array(executed[:, :D.CH], np.float32, copy=True),
            })
            if self._gate_ev is not None:
                self._gate_ev.append({
                    "on": on.copy(),
                    "confident_on": confident_on.copy(),
                    "coverage_sample": coverage_sample.copy(),
                    "q_adv": q_adv.cpu().numpy().astype(np.float32),
                    "q_unc": q_unc.cpu().numpy().astype(np.float32),
                    "proposal": proposed.astype(np.float32),
                    "executed_action": action.cpu().numpy().astype(np.float32),
                })
        elif not deterministic:
            self._train_log(stat)
        return feat, action, torch.from_numpy(executed).to(self.dev)

    def evaluate(self, conds, tag):
        self._gate_ev = []
        steps = self.c["env_steps"]
        try:
            summary = super().evaluate(conds, tag)
            trace = self._gate_ev
        finally:
            self._gate_ev = None
        np.savez_compressed(
            os.path.join(self.run_dir, "eval", f"critic_gate_{steps:08d}.npz"),
            mode=np.array(self.gate_mode),
            threshold=np.array(self.gate_threshold, dtype=np.float32),
            beta=np.array(self.gate_beta, dtype=np.float32),
            **{k: np.stack([row[k] for row in trace]) for k in
               ("on", "confident_on", "coverage_sample", "q_adv", "q_unc", "proposal", "executed_action")},
        )
        return summary
