"""RL on the frozen SmolVLA, stage 2 ("joint3"): stage 1's arm (dsrl_joint2.DSRLJoint2) with a pose head instead of the camera feature, and a teacher.

inputs     inputs.py: the actor sees the joints and the object pose read by the pose head; the critics also see the simulator's state. feat = one zero column.
           The critics do not see the joint offsets, but where the gripper is after them (AfterCritic).
buffer     low = [low 19 | EST | LAB | VALID]. _act fills the last three in place, because train_chunk stores that same tensor.
execution  as stage 1, but the noise acts in stages 0 and 1, the residual there only while the gripper does not close or hold something (label.res_on), and at
           every such decision (no progressive draw). act_mask is applied to the executed and stored action, to a' in the target, and in the actor loss
           before the critics and the penalty.
actor      below ACTOR_START env steps: teaching only, loss = bc = |tanh(mu) - label| summed over the 11 outputs. Then stage 1's loss + BC_W * bc on the
           taught rows, stage 1's action penalty on the other rows (the jaws close or hold the handle). BC_W is a threshold: RL moves an output away from
           the label only where the slope of Q is larger.
start      load_taught (offline teaching), prefill (rows of the finished stage 1 run), pretrain (critics only).
batches    MixBuffer: one half from this run's own rows, one half from all rows.
critics    target rule, clip and update are stage 1's.
gate       GATES: the critic gate in training. From ACTOR_START env steps on, a decision executes and stores the policy's action only where mean - beta * std over the
           target critics of Q(s, a) - Q(s, 0) is above 0, and in TRY of the other decisions, so that they are still tried; else 0 = SmolVLA alone.
"""
import numpy as np
import torch

import dsrl_joint2 as J2
import inputs as I
from label import label, res_on
from t1rl.rl.critic_gate import decide
from teacher import BOUND

D, X = J2.D, J2.X
W_USED, ACT, ALPHA, stage_on = J2.W_USED, J2.W_USED + J2.R_DIM, J2.ALPHA, J2.stage_on
ACTOR_START, BC_W = 50_000, 0.1
LOG_STD = [-2.3] * 5 + [-1.6] + [-2.3] * 5  # at the start of the run; noise 5 moves the gripper, the others move the arm
GATES, TRY = {"none": None, "mean": 0.0, "lcb": 0.5}, 0.2  # beta of each gate; share of the rejected decisions that run all the same
MIX_FULL = 2_000  # own rows (32k env steps) from which on the own half of a batch is complete
assert ALPHA == BOUND


def act_mask(stage, low):
    """[n], [n, LOW] -> [n, 11] bool: where the noise and the residual act."""
    return torch.cat([stage_on(stage)[:, None].expand(-1, W_USED), res_on(stage, low)[:, None].expand(-1, J2.R_DIM)], 1)


class MixBuffer(D.DSRLBuffer):
    """One half of a batch comes from this run's own rows (stamp > n_prior), one half from all rows. While there are fewer than MIX_FULL own rows, their half
    is smaller in proportion. With uniform batches only 9 % of the rows would come from the current policy at 100k steps."""
    n_prior = 0

    def sample(self, batch, generator=None):
        v = self.valid()
        own, pick = v[self.stamp[v] > self.n_prior], lambda x, n: x[torch.randint(len(x), (n,), generator=generator, device=x.device)]
        k = int(batch / 2 * min(1.0, len(own) / MIX_FULL))
        sel = torch.cat([pick(own, k), pick(v, batch - k)]) if k else pick(v, batch)
        return sel, self.next_idx[sel].clamp(min=0)


class AfterCritic(torch.nn.Module):
    """The ensemble critic with the residual replaced by its effect: where the gripper is relative to the object after the offset (kinematics, differentiable).
    With the 5 joint offsets as input, a policy that follows the critics finds values that are not real and leaves the grasp point."""

    def __init__(self, net, inp, scale):
        super().__init__()
        self.net, self.inp, self.scale = net, inp, scale

    def forward(self, feat, low, act):
        x, q, pose = low[:, :-I.RAW], low[:, -I.RAW:-4], low[:, -4:]
        after = self.inp.geom(torch.cat([q[:, :5] + ALPHA * act[:, W_USED:] / self.scale, q[:, 5:]], 1), pose)
        return self.net(feat, torch.cat([x, after], 1), torch.cat([act[:, :W_USED], torch.zeros_like(act[:, W_USED:])], 1))


class SACJ3(J2.SACJ2):
    """b["lab"], b["valid"]: the teacher's action / 1.5 and its use (label.label); b["am"], b["am2"]: act_mask of s and s'. DSRLJoint3._update sets bc_only."""
    bc_only = True

    def actor_step(self, b, mode, phi_s=None):
        """Stage 1's loss + BC_W * bc, the penalty only on rows that are not taught; with bc_only the loss is bc and alpha does not change."""
        head = {}
        hook = self.actor.head.register_forward_hook(lambda mod, x, out: head.update(out=out))
        a, logp = self.actor(b["feat"], b["low_a"], generator=self.gen)
        hook.remove()
        m, v = b["m"].to(self.dtype), (b["valid"] > 0 if self.bc_only else b["valid"] == 1).to(self.dtype)
        n = m.sum().clamp(min=1.0)
        bc = ((torch.tanh(head["out"][:, :a.shape[1]]) - b["lab"]).abs().sum(1) * v).sum() / v.sum().clamp(min=1.0)
        if self.bc_only:
            loss, on = bc, bool(v.any())
        else:
            a = torch.where(b["am"], a, 0.0)
            f = self.critic(b["feat"], b["low_c"], a).mean(0)
            pen = J2.PENALTY * (a / self.actor.scale).pow(2).sum(1) * (1 - v)
            loss, on = ((self.alpha * logp - f + pen) * m).sum() / n + BC_W * bc, bool(b["m"].any())
        if on:  # Adam moves the weights even on a zero gradient (momentum), so skip the step
            self.oa.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), J2.GRAD_CLIP)
            self.oa.step()
            if not self.bc_only:
                al = -(self.log_alpha * (logp.detach() + self.target_entropy) * m).sum() / n
                self.oal.zero_grad()
                al.backward()
                self.oal.step()
        return {"actor_loss": loss.detach(), "entropy": -(logp.detach() * m).sum() / n}


class DSRLJoint3(J2.DSRLJoint2):
    beta = None  # one of GATES; None = no gate in training

    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", head=None):
        super().__init__(env, client, arm_name, seed, run_dir, device=device)
        cfg = D.load_cfgs(arm_name)[0]
        d, net = {**cfg["dsrl"], **J2.OVERRIDES}, cfg["network"]  # the same values dsrl.DSRL gave the parent's SAC
        self.sac = SACJ3(1, I.A_DIM, I.C_DIM + I.GEOM, ACT, hidden=net["hidden"], layers=net["layers"], n_critics=d["n_critics"], critic_subset=d["critic_subset"],
                         lr_actor=d["lr_actor"], lr_critic=d["lr_critic"], lr_alpha=d["lr_alpha"], polyak=d["polyak"], target_entropy=d["target_entropy"],
                         gamma=self.gamma, lam=self.lam, scale=d["w_scale"], zero_init_actor=d["zero_init_actor"], log_std_init=d["log_std_init"],
                         init_alpha=d["init_alpha"], device=device, seed=seed)
        self.buf = MixBuffer(self.buf.cap, self.N, 1, I.LOW, w_dim=ACT, device=device)
        self.inp, self.head, self.actor_start = I.Inputs(device), head, ACTOR_START
        self.sac.critic, self.sac.target = (AfterCritic(c, self.inp, d["w_scale"]) for c in (self.sac.critic, self.sac.target))  # the optimiser keeps the same weights

    # ---------- start of a run ----------
    def load_taught(self, path):
        head = self.sac.actor.head
        self.sac.actor.load_state_dict(torch.load(path, map_location=self.dev, weights_only=True)["actor"])
        with torch.no_grad():
            head.weight[ACT:] = 0.0
            head.bias[ACT:] = torch.tensor(LOG_STD)

    def prefill(self, path):
        """Rows of a stage 1 replay buffer. The end of SmolVLA's own chunk is the next row's last target minus the executed residual, so a row without a next row
        has no label. The pose error is drawn per row; the pose head's real error is similar within an episode."""
        s, b, dev = torch.load(path, map_location="cpu", mmap=True, weights_only=False), self.buf, self.dev
        n = s["writes"]
        assert n <= len(s["stamp"]) and n <= b.cap and b.writes == 0 and s["w"].shape[1] == ACT, "wrapped or not a stage 1 buffer"
        for k in ("priv", "stage", "remaining", "w", "r", "k", "first_entry", "success", "fall", "timeout", "next_idx", "next_stamp", "stamp"):
            getattr(b, k)[:n] = s[k][:n].to(dev)
        b.low[:n, :I.LOW_DIM] = s["low"][:n].to(dev)
        b.ptr, b.writes, b.n_prior = n % b.cap, n, n
        low, priv, nxt = b.low[:n], b.priv[:n], b.next_idx[:n].clamp(min=0)
        pose, noise = I.true_pose(priv), torch.randn(n, 3, generator=self.sac.gen, device=dev)
        yaw = torch.atan2(pose[:, 3], pose[:, 2]) + noise[:, 2] * self.head.sd_yaw
        low[:, I.EST] = torch.cat([pose[:, :2] + noise[:, :2] * self.head.sd_xy, torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]], 1)
        raw = low[nxt][:, I.TARGET].double()
        raw[:, :5] -= ALPHA * b.w[:n, W_USED:].double() / self.sac.actor.scale
        lab, valid = label(self.inp.teach, raw, low, priv, b.stage[:n])
        valid *= (b.next_idx[:n] >= 0) & (b.stamp[nxt] == b.next_stamp[:n])
        low[:, I.LAB], low[:, I.VALID] = lab * (valid > 0)[:, None], valid.float()

    def pretrain(self, n):
        """n critic updates on the prefilled rows; the target policy is the taught actor."""
        for i in range(n):
            if i % 500 == 0:
                D.heartbeat(f"critic pretraining {i}")
            b, ps, ps2 = self._batch()
            self.sac.critic_step(b, self.mode, ps, ps2)

    # ---------- trainer ----------
    def _observe(self):
        img, q, low, priv, stage, rem = super()._observe()
        return img, q, torch.cat([low, low.new_zeros(self.N, I.LOW - I.LOW_DIM)], 1), priv, stage, rem

    def _gate(self, feat, low, stage, a):
        c = self.inp.critic(low, self.priv, stage)
        on = decide(self.sac.target(feat, c, a), self.sac.target(feat, c, torch.zeros_like(a)), "lcb", 0.0, self.beta)[0]
        tried = np.random.default_rng([self.seed, 6, self.c["env_steps"]]).random(self.N) < TRY
        return on | torch.from_numpy(tried).to(self.dev)

    def _act(self, img, q, low, deterministic, during=None):
        S, N, scale = D.S, self.N, self.sac.actor.scale
        self.client.send(img, q, phase=S.PREFIX)
        if during is not None:
            during()
        _, lat1, _ = self.client.wait()
        low[:, I.EST] = self.head(img, low[:, I.Q])  # in place: train_chunk stores this tensor
        stage, feat = self.term.machine.stage.to(self.dev), torch.zeros(N, 1, device=self.dev)
        with torch.no_grad():  # a is the executed action, stored in the buffer
            a = torch.where(act_mask(stage, low), self.sac.actor(feat, self.inp.actor(low), generator=self.sac.gen, deterministic=deterministic)[0], 0.0)
            if self.beta is not None and not deterministic and self.c["env_steps"] >= self.actor_start:
                a = torch.where(self._gate(feat, low, stage, a)[:, None], a, 0.0)
        an = a.cpu().numpy()
        w = np.zeros((N, D.CHUNK, X.W_DIM), np.float32)
        w[:, :, :W_USED] = an[:, None, :W_USED] / scale
        self.client.send(None, None, w, phase=S.DENOISE, n=N)
        raw, lat2, _ = self.client.wait()
        self._sys["vla_ms"] += lat1 + lat2
        self._sys["vla_n"] += 1
        ex = X.apply_res(raw, an[:, W_USED:].astype(np.float64) / scale, ALPHA, np.ones(N, bool), D.CH)
        if not deterministic:
            lab, valid = label(self.inp.teach, torch.from_numpy(raw[:, D.CH - 1]).to(self.dev), low, self.priv, stage)
            low[:, I.LAB], low[:, I.VALID] = lab, valid.float()
        return feat, a, torch.from_numpy(ex).to(self.dev)

    def _batch(self):
        b, ps, ps2 = D.DSRL._batch(self)  # raw rows: low_a = low, low_c = [low | priv | stage one-hot]
        low, low_c = torch.cat([b["low_a"], b["low_a2"]]), torch.cat([b["low_c"], b["low_c2"]])  # s and s' together: half the kinematics calls
        stage = low_c[:, -D.N_STAGES:].argmax(1)
        b["lab"], b["valid"] = b["low_a"][:, I.LAB], b["low_a"][:, I.VALID]
        for k, x in (("m", stage_on(stage)), ("am", act_mask(stage, low)), ("low_a", self.inp.actor(low)), ("low_c", self.inp.critic(low, low_c[:, I.LOW:-D.N_STAGES], stage))):
            b[k], b[k + "2"] = x.chunk(2)
        return b, ps, ps2

    def _update(self, n_new):
        self.sac.bc_only = self.c["env_steps"] < self.actor_start
        D.DSRL._update(self, n_new)
