"""RL on the frozen SmolVLA, stage 1 ("joint2"): one SAC actor with 11 outputs a = (w [6], r [5]), scale 1.5 tanh. No teaching. Stage 2 (bench_joint3) starts from
its replay buffer. The trainer, the SAC and the buffer of t1rl are unchanged; this file subclasses them.

noise      SmolVLA's flow noise [N, 50, 32]: dims 0-5 = a[:, :6] / 1.5 on all 50 steps, dims 6-31 = 0.
residual   joints 0-4 of the 16 executed targets += ALPHA * a[:, 6:] / 1.5. In training it is on with probability min(1, env_steps / 100k), else r = 0 is stored.
mask       m(s) = the object is not lifted yet (stage 0 or 1). Where m = 0: a = 0 is executed and stored, the target uses a' = 0, the actor and alpha losses
           skip the row.
Phi        potential by stage, offset mode (Q = Phi + f).
inputs     the buffer keeps raw values; input_norm.Norm is applied to every batch and before the actor.
target     minimum of SUBSET random target critics, no entropy term, clipped to TD_CLIP.
actor      m = 1 rows, penalty PENALTY * |a / 1.5|^2, gradient clip; no step before ACTOR_START env steps.
"""
import numpy as np
import torch

import dsrl_ronly as R
from bin1_common import HZ, POLICY_STEPS
from input_norm import Norm
from t1rl.rl import reward as Rw
from t1rl.rl.sac import SAC

D, X = R.D, R.X
W_USED, R_DIM, ALPHA = 6, 5, 0.05  # noise values, residual joints, bound of the residual (rad)
PHI = (0.0, 0.0, 0.4, 0.6, 0.8)
TD_CLIP, SUBSET, ACTOR_START, PENALTY, GRAD_CLIP = (0.0, 2.0), 5, 50_000, 0.01, 10.0
OVERRIDES = {"w_dim": W_USED + R_DIM, "w_scale": 1.5, "target_entropy": -0.5 * (W_USED + R_DIM), "critic_subset": SUBSET}


def stage_on(stage):
    return stage <= 1


class SACJ2(SAC):
    """b["m"] = m(s); b["am2"]: where the outputs act in s'."""

    def target_q(self, b, phi_s2):
        with torch.no_grad():
            a2 = torch.where(b["am2"], self.actor(b["feat2"], b["low_a2"], generator=self.gen)[0], 0.0)
            idx = torch.randperm(self.E, generator=self.gen, device=a2.device)[: self.S]
            f2 = self.target(b["feat2"], b["low_c2"], a2)[idx].min(0).values
            return Rw.critic_target_offset(b["r"], b["k"], b["success"], b["done"], phi_s2, f2, self.gamma, self.lam).clamp(*TD_CLIP)

    def critic_step(self, b, mode, phi_s=None, phi_s2=None):
        assert mode == "offset"
        y = self.target_q(b, phi_s2)
        q = self.lam * phi_s + self.critic(b["feat"], b["low_c"], b["act"])
        loss = (q - y).pow(2).mean()
        self.oc.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), GRAD_CLIP)
        self.oc.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                pt.lerp_(p, self.polyak)
        return {"critic_loss": loss.detach(), "q_mean": q.detach().mean(), "q_min": q.detach().min(), "grad_norm": gn}

    def actor_step(self, b, mode, phi_s=None):
        m = b["m"].to(self.dtype)
        n = m.sum().clamp(min=1.0)
        a, logp = self.actor(b["feat"], b["low_a"], generator=self.gen)
        f = self.critic(b["feat"], b["low_c"], a).mean(0)
        pen = PENALTY * (a / self.actor.scale).pow(2).sum(1)
        loss = ((self.alpha * logp - f + pen) * m).sum() / n
        self.oa.zero_grad()
        loss.backward()
        on = bool(m.any())  # Adam moves the weights even on a zero gradient (momentum), so skip the step
        if on:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), GRAD_CLIP)
            self.oa.step()
        al = -(self.log_alpha * (logp.detach() + self.target_entropy) * m).sum() / n
        self.oal.zero_grad()
        al.backward()
        if on:
            self.oal.step()
        return {"actor_loss": loss.detach(), "entropy": -(logp.detach() * m).sum() / n}


class DSRLJoint2(D.DSRL):
    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0"):
        super().__init__(env, client, arm_name, seed, run_dir, device=device, dsrl_overrides=OVERRIDES)
        assert self.mode == "offset" and self.arm.get("reward") is None  # R0: sparse success only
        self.buf = D.DSRLBuffer(self.buf.cap, self.N, D.FEAT_DIM, D.LOW_DIM, w_dim=W_USED + R_DIM, device=device)
        self.phi = lambda stage, rem: Rw.phi_table(stage, PHI)
        self.sac.__class__ = SACJ2  # same object, parameters and optimisers
        self.norm, self.seed = Norm(device), seed
        self.actor_every0, self.actor_start = self.actor_every, ACTOR_START

    def _observe(self):
        img, q, low, priv, stage, _ = super()._observe()
        rem = (POLICY_STEPS - self.env.episode_length_buf).clamp(min=0).float().to(low.device) / HZ
        low[:, 12] = rem / 30.0  # the definition that input_stats.npz was made with
        return img, q, low, priv, stage, rem

    def _act(self, img, q, low, deterministic, during=None):
        S, N, scale = D.S, self.N, self.sac.actor.scale
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, feats = self.client.wait()
        feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
        m = stage_on(self.term.machine.stage).to(self.dev)
        with torch.no_grad():
            a = self.sac.actor(self.norm.feat(feat), self.norm.low(low), generator=self.sac.gen, deterministic=deterministic)[0]
        a = torch.where(m[:, None], a, 0.0)
        eps = 1.0 if deterministic else X.eps_of(self.c["env_steps"])
        on = np.random.default_rng([self.seed, 5, self.c["env_steps"]]).random(N) < eps
        a[torch.from_numpy(~on).to(a.device), W_USED:] = 0.0  # a is the executed action, stored in the buffer
        an = a.cpu().numpy()
        w = np.zeros((N, D.CHUNK, X.W_DIM), np.float32)
        w[:, :, :W_USED] = an[:, None, :W_USED] / scale
        self.client.send(None, None, w, phase=S.DENOISE, n=N)
        raw, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        ex = X.apply_res(raw, an[:, W_USED:].astype(np.float64) / scale, ALPHA, on, D.CH)
        return feat, a, torch.from_numpy(ex).to(self.dev)

    def _batch(self):
        b, ps, ps2 = super()._batch()
        for s in ("", "2"):
            b["m" + s] = stage_on(b["low_c" + s][:, -D.N_STAGES:].argmax(1))
            b["feat" + s] = self.norm.feat(b["feat" + s])
            b["low_a" + s], b["low_c" + s] = self.norm.low(b["low_a" + s]), self.norm.low(b["low_c" + s])
        b["am2"] = b["m2"][:, None]
        return b, ps, ps2

    def _update(self, n_new):
        self.actor_every = self.actor_every0 if self.c["env_steps"] >= self.actor_start else 10 ** 12  # 10 ** 12: critic steps only
        super()._update(n_new)

    def stability_log(self, lo, hi):
        """No record: the parent calls the actor on raw buffer rows, which this actor does not take."""
