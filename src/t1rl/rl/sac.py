"""SAC（§3.6、§3.7；PI：隱藏層 512、2 層）。DSRL 與 residual 共用。

critic：n_critics 個 LayerNorm MLP（批次矩陣乘的 ensemble），target 隨機取 critic_subset 個的最小值。
actor：tanh 壓縮的 Gaussian，乘上 scale（DSRL：w = 1.5·tanh(·)；residual 另外處理上限）。
PBRS：
  mode="offset"（寫法二，主）：Q_i = λΦ(s) + f_i，target critic 同樣加偏移；critic 學 f。
  mode="shaped"（寫法一）：reward 先加 λ(γ^k Φ' − Φ)，critic 直接學 f。
兩者對 f、actor、α 的梯度數學上相同（Φ 對動作是常數），tests/test_pbrs_equivalence.py 驗證。
所有隨機性（ensemble 子集合、actor 取樣雜訊）都走傳入的 generator，可重現。
"""
import math

import torch
import torch.nn as nn

from t1rl.rl import reward as R


class EnsembleLinear(nn.Module):
    def __init__(self, e, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.empty(e, i, o))
        self.b = nn.Parameter(torch.zeros(e, 1, o))
        for k in range(e):
            nn.init.kaiming_uniform_(self.w.data[k].T, a=math.sqrt(5))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class Critic(nn.Module):
    """f_i(s, a)，i = 1..E。輸入：特徵（先投影）、低維（actor 的低維 + critic_priv + 階段 one-hot）、動作。"""

    def __init__(self, feat_dim, low_dim, act_dim, hidden=512, layers=2, n_critics=10, proj=256):
        super().__init__()
        self.E = n_critics
        self.proj = nn.Linear(feat_dim, proj)
        dims = [proj + low_dim + act_dim] + [hidden] * layers
        self.ls = nn.ModuleList(EnsembleLinear(n_critics, a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.ns = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.out = EnsembleLinear(n_critics, hidden, 1)

    def forward(self, feat, low, act):
        x = torch.cat([self.proj(feat), low, act], -1).unsqueeze(0).expand(self.E, -1, -1)
        for lin, ln in zip(self.ls, self.ns):
            x = torch.relu(ln(lin(x)))
        return self.out(x).squeeze(-1)  # [E, B]


class Actor(nn.Module):
    def __init__(self, feat_dim, low_dim, act_dim, hidden=512, layers=2, proj=256, scale=1.0, zero_init=False,
                 log_std_init=None):
        super().__init__()
        self.proj = nn.Linear(feat_dim, proj)
        dims = [proj + low_dim] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*mods)
        self.head = nn.Linear(hidden, 2 * act_dim)
        if zero_init:  # 輸出層權重與 bias 為 0：確定性輸出 = scale·tanh(0) = 0（DSRL：w = 0 即方案 b；residual：等於 SFT）
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        if log_std_init is not None:  # 配 zero_init：初始 std 與狀態無關，全為 exp(log_std_init)
            nn.init.constant_(self.head.bias[act_dim:], log_std_init)
        self.scale = scale

    def forward(self, feat, low, generator=None, deterministic=False):
        mu, log_std = self.head(self.body(torch.cat([self.proj(feat), low], -1))).chunk(2, -1)
        log_std = log_std.clamp(-5.0, 2.0)
        std = log_std.exp()
        eps = torch.randn(mu.shape, generator=generator, dtype=mu.dtype, device=mu.device)
        u = mu if deterministic else mu + std * eps
        a = torch.tanh(u)
        logp = (-0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1) \
            - torch.log(self.scale * (1 - a.pow(2)) + 1e-6).sum(-1)
        return self.scale * a, logp


class SAC:
    def __init__(self, feat_dim, actor_low_dim, critic_low_dim, act_dim, *, hidden=512, layers=2, n_critics=10,
                 critic_subset=2, lr_actor=1e-4, lr_critic=3e-4, lr_alpha=3e-4, polyak=0.005, target_entropy=-16.0,
                 gamma=0.999, lam=1.0, scale=1.5, zero_init_actor=False, log_std_init=None, init_alpha=1.0, device="cpu",
                 dtype=torch.float32, seed=0, alpha_min=None):
        torch.manual_seed(seed)
        kw = dict(hidden=hidden, layers=layers)
        self.actor = Actor(feat_dim, actor_low_dim, act_dim, scale=scale, zero_init=zero_init_actor,
                           log_std_init=log_std_init, **kw).to(device, dtype)
        self.critic = Critic(feat_dim, critic_low_dim, act_dim, n_critics=n_critics, **kw).to(device, dtype)
        self.target = Critic(feat_dim, critic_low_dim, act_dim, n_critics=n_critics, **kw).to(device, dtype)
        self.target.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.full((1,), math.log(init_alpha), device=device, dtype=dtype, requires_grad=True)
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.oal = torch.optim.Adam([self.log_alpha], lr=lr_alpha)
        self.E, self.S, self.polyak, self.target_entropy = n_critics, critic_subset, polyak, target_entropy
        self.gamma, self.lam, self.dtype = gamma, lam, dtype
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)
        # α 的下限（None = 沒有下限，同研究程式）。熵高於目標時 α 只會一直變小；有下限時，熵掉到目標以下
        # 才能在合理的步數內把 α 調回來。
        self.log_alpha_min = None if alpha_min is None else math.log(alpha_min)
        # polyak 用 foreach 一次更新所有參數（原本每個參數一個 kernel）；公式和 lerp_ 相同。
        self._params, self._target_params = list(self.critic.parameters()), list(self.target.parameters())

    @property
    def alpha(self):
        return self.log_alpha.exp().detach()

    def critic_step(self, b, mode, phi_s=None, phi_s2=None):
        """b：dict，feat/low_a/low_c/act、feat2/low_a2/low_c2、r [B, K]、k、success、done（bool）。
        mode="offset"：phi_s、phi_s2 為 Φ(s)、Φ(s')；mode="shaped"：b["r_shaped"] 已含 shaping。"""
        with torch.no_grad():
            a2, logp2 = self.actor(b["feat2"], b["low_a2"], generator=self.gen)
            idx = torch.randperm(self.E, generator=self.gen, device=a2.device)[: self.S]
            soft_next = self.target(b["feat2"], b["low_c2"], a2)[idx].min(0).values - self.alpha * logp2
            if mode == "offset":
                y = R.critic_target_offset(b["r"], b["k"], b["success"], b["done"], phi_s2, soft_next, self.gamma, self.lam)
            else:
                y = R.critic_target_plain(b["r_shaped"], b["k"], b["done"], soft_next, self.gamma)
        f = self.critic(b["feat"], b["low_c"], b["act"])
        q = self.lam * phi_s + f if mode == "offset" else f
        loss = (q - y).pow(2).mean()
        self.oc.zero_grad()
        loss.backward()
        gn = torch.nn.utils.get_total_norm([p.grad for p in self.critic.parameters()])
        self.oc.step()
        with torch.no_grad():
            torch._foreach_lerp_(self._target_params, self._params, self.polyak)
        # 回傳 tensor 不轉 float：不強迫 GPU 同步（訓練迴圈在等 VLA 時做更新）
        return {"critic_loss": loss.detach(), "q_mean": q.detach().mean(), "q_min": q.detach().min(), "grad_norm": gn}

    def actor_step(self, b, mode, phi_s=None):
        a, logp = self.actor(b["feat"], b["low_a"], generator=self.gen)
        f = self.critic(b["feat"], b["low_c"], a).mean(0)
        q = self.lam * phi_s + f if mode == "offset" else f  # Φ(s) 對動作是常數，不影響梯度
        loss = (self.alpha * logp - q).mean()
        self.oa.zero_grad()
        loss.backward()
        self.oa.step()
        al = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.oal.zero_grad()
        al.backward()
        self.oal.step()
        if self.log_alpha_min is not None:
            with torch.no_grad():
                self.log_alpha.clamp_(min=self.log_alpha_min)
        return {"actor_loss": loss.detach(), "entropy": -logp.detach().mean()}
