"""residual 的純 torch 部分（不需要 Isaac Sim，可單元測試）：動作組合、修正量上限、actor 低維輸入、ResidualSAC、MaskedResidualBuffer。
說明見 t1rl.rl.residual。residual 專用的新檔。"""
import os

import torch
import torch.nn.functional as F
import yaml

from t1rl.envs.stages import PRIV_DIM
from t1rl.rl import reward as R
from t1rl.rl.buffer import ResidualBuffer
from t1rl.rl.sac import SAC
from t1rl.vla.features import DIM as FEAT_DIM

LOW_DIM, CH = 19, 16  # 同 t1rl.rl.dsrl（那裡 import Isaac Lab，這裡不 import）

ACT = 6
LOW_R = LOW_DIM + CH * ACT + CH  # 131
REM_IDX = 12  # low 裡剩餘秒數的位置（q 6、qd 6、rem 1、last_target 6）
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "configs", "residual.yaml")


def load_cfg():
    """configs/residual.yaml（PI 2026-11-05 M8 決定 2：residual 的超參數只從這裡讀）。"""
    return yaml.safe_load(open(CFG_PATH))


def limit_at(cfg, env_steps, device):
    """修正量上限 s（rad）：0 → schedule_steps 線性由起點放寬到終點。"""
    f = min(1.0, env_steps / cfg["correction_schedule_steps"])
    arm, grip = cfg["correction_limit_rad"]["arm"], cfg["correction_limit_rad"]["gripper"]
    return torch.tensor([arm[0] + f * (arm[1] - arm[0])] * 5 + [grip[0] + f * (grip[1] - grip[0])], device=device)


def compose(b, tu, s, lo, hi):
    """a = clip(b + s·tanh(u))，clip 範圍 [min(b, lo), max(b, hi)]（不比 b 更超出軟限位；tanh(u) = 0 → a ≡ b）。"""
    return torch.minimum(torch.maximum(b + s * tu, torch.minimum(b, lo)), torch.maximum(b, hi))


def low_r(low19, bchunk, j):
    """low19 [N,19]、bchunk [N,16,6]、j = chunk 內第幾步 → [N,131]。"""
    ph = F.one_hot(torch.full((len(low19),), j, device=low19.device), CH).float()
    return torch.cat([low19, bchunk.flatten(1), ph], 1)


class ResidualSAC(SAC):
    """SAC（t1rl.rl.sac，不改）＋ residual 的動作組合與修正量懲罰。actor scale = 1：actor 輸出 tanh(u)。
    b dict 另需 base / base2（b 的這一步 target）、s（上限）、lo / hi（軟限位）。"""

    def __init__(self, *a, penalty=0.01, f_clip=None, **kw):
        super().__init__(*a, scale=1.0, **kw)
        self.penalty, self.f_clip = penalty, f_clip  # f_clip = (lo, hi)：TD target 在 f 空間的裁切範圍；None = 不裁

    def clip_target(self, y, phi_s):
        """寫法二 q = λΦ(s) + f：y_f = y − λΦ(s) 裁到 [lo, hi] 後再平移回 Q 空間（PI 2026-11-06 M8 決定 1）。回傳 (y, 被裁比例)。"""
        if self.f_clip is None:
            return y, torch.zeros((), device=y.device)
        yf = y - self.lam * phi_s
        yc = yf.clamp(*self.f_clip)
        return self.lam * phi_s + yc, (yc != yf).float().mean()

    def critic_step(self, b, mode, phi_s=None, phi_s2=None):
        with torch.no_grad():
            tu2, logp2 = self.actor(b["feat2"], b["low_a2"], generator=self.gen)
            a2 = compose(b["base2"], tu2, b["s"], b["lo"], b["hi"])
            idx = torch.randperm(self.E, generator=self.gen, device=a2.device)[: self.S]
            soft_next = self.target(b["feat2"], b["low_c2"], a2)[idx].min(0).values - self.alpha * logp2
            y = R.critic_target_offset(b["r"], b["k"], b["success"], b["done"], phi_s2, soft_next, self.gamma, self.lam)
            y, clip_frac = self.clip_target(y, phi_s)
        q = self.lam * phi_s + self.critic(b["feat"], b["low_c"], b["act"])
        loss = (q - y).pow(2).mean()
        self.oc.zero_grad()
        loss.backward()
        gn = torch.nn.utils.get_total_norm([p.grad for p in self.critic.parameters()])
        self.oc.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                pt.lerp_(p, self.polyak)
        return {"critic_loss": loss.detach(), "q_mean": q.detach().mean(), "q_min": q.detach().min(), "grad_norm": gn,
                "td_clip_frac": clip_frac}

    def actor_step(self, b, mode, phi_s=None):
        tu, logp = self.actor(b["feat"], b["low_a"], generator=self.gen)
        a = compose(b["base"], tu, b["s"], b["lo"], b["hi"])
        q = self.critic(b["feat"], b["low_c"], a).mean(0)  # λΦ(s) 對動作是常數，不影響梯度
        pen = tu.pow(2).sum(-1)
        loss = (self.alpha * logp - q + self.penalty * pen).mean()
        self.oa.zero_grad()
        loss.backward()
        self.oa.step()
        al = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.oal.zero_grad()
        al.backward()
        self.oal.step()
        return {"actor_loss": loss.detach(), "entropy": -logp.detach().mean(), "penalty": pen.detach().mean()}


class MaskedResidualBuffer(ResidualBuffer):
    """ResidualBuffer（[T, N_env] 排列、s' = 同一個 env 的 t+1、特徵每 16 步一列 bf16）＋ valid：
    保持靜止的步、被評估或 resume 中斷而沒有 s' 的步不抽。"""

    def __init__(self, T, n_env, device):
        super().__init__(T, n_env, LOW_R, ACT, PRIV_DIM, FEAT_DIM, device=device)
        self.valid = torch.zeros(T, n_env, dtype=torch.bool, device=device)
        self.last_row = None  # DSRL._reset_all 會設；這裡不用

    def add_step(self, low, priv, act, stage, r, done, success, dec_row, valid):
        self.valid[self.t % self.T] = torch.as_tensor(valid, device=self.device)
        super().add_step(low, priv, act, stage, r, done, success, dec_row)

    def cut(self):
        """最新一步之後接的不是同一個 episode（評估中斷、resume）：沒終止的就作廢。"""
        if self.t:
            t = (self.t - 1) % self.T
            self.valid[t] &= self.done[t]

    def sample(self, batch, generator=None):
        tt, ee, nx = super().sample(batch, generator)
        for _ in range(100):  # 拒絕抽樣：valid 佔絕大多數
            bad = ~self.valid[tt, ee]
            if not bad.any():
                return tt, ee, nx
            t2, e2, n2 = super().sample(int(bad.sum()), generator)
            tt[bad], ee[bad], nx[bad] = t2, e2, n2
        raise RuntimeError("buffer 裡可抽的 transition 太少")

    def n_valid(self):
        return int(self.valid[: self.filled].sum()) if self.filled < self.T else int(self.valid.sum())

    FIELDS = ("low", "priv", "act", "stage", "r", "done", "success", "dec_row", "feat", "valid")
