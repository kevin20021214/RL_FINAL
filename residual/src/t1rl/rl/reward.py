"""Reward 與 PBRS（§3.4、§3.6）。torch，CPU/GPU 都可。buffer 只存原始 reward，shaping 在取樣時計算。

一筆 DSRL transition = 一次決策：k ≤ 16 個實際執行步、每步原始 reward r_j、起點與終點的階段（與剩餘時間）、
終止旗標（success / fall / timeout，三者都不 bootstrap）、每步的 first-entry mask。residual 是 k = 1 的特例。

寫法一（R3 與等價性測試）：r' = Σ γ^j r_j + λ(γ^k Φ' − Φ(s))，Φ' = 1（success）／0（fall、timeout）／Φ(s')。
寫法二（主）：Q = λΦ(s) + f；target y = Σ γ^j r_j + λγ^k·1[success] + (1 − done)·γ^k·(λΦ(s') + min f_targ − α log π)。
"""
import torch

K_STAGES = 5


def discounted_sum(r: torch.Tensor, k: torch.Tensor, gamma: float) -> torch.Tensor:
    """r [B, Kmax]、k [B] → Σ_{j<k} γ^j r_j。超過 k 的位置不計。"""
    j = torch.arange(r.shape[1], device=r.device, dtype=r.dtype)
    mask = (j[None] < k[:, None]).to(r.dtype)
    return (r * mask * gamma ** j[None]).sum(1)


def chunk_discount(k: torch.Tensor, gamma: float, dtype=torch.float32) -> torch.Tensor:
    return gamma ** k.to(dtype)


def shaped_reward(r, k, phi_s, phi_s2, success, done, gamma, lam=1.0):
    """寫法一。done = success | fall | timeout。"""
    gk = chunk_discount(k, gamma, r.dtype)
    phi_next = torch.where(success, torch.ones_like(phi_s2), torch.where(done, torch.zeros_like(phi_s2), phi_s2))
    return discounted_sum(r, k, gamma) + lam * (gk * phi_next - phi_s)


def critic_target_offset(r, k, success, done, phi_s2, soft_next, gamma, lam=1.0):
    """寫法二的 target y（Q 尺度）。soft_next = min_{i∈S} f_targ,i(s', a') − α log π(a'|s')。"""
    gk = chunk_discount(k, gamma, r.dtype)
    notdone = (~done).to(r.dtype)
    return discounted_sum(r, k, gamma) + lam * gk * success.to(r.dtype) + notdone * gk * (lam * phi_s2 + soft_next)


def critic_target_plain(r_shaped, k, done, soft_next, gamma):
    """寫法一的 target（f 尺度）：y = r' + (1 − done) γ^k soft_next。"""
    return r_shaped + (~done).to(r_shaped.dtype) * chunk_discount(k, gamma, r_shaped.dtype) * soft_next


def r3_bonus(first_entry: torch.Tensor, k: torch.Tensor, gamma: float, n_stages: int = K_STAGES) -> torch.Tensor:
    """R3：每段第一次進入給 1/K（階段 1..K-1），領過不再給、退回不扣。first_entry [B, Kmax, n_stages]：
    第 j 步是不是該段在本 episode 第一次進入。bonus = Σ_{新進入的段} γ^j / K。"""
    j = torch.arange(first_entry.shape[1], device=first_entry.device, dtype=torch.float32)
    mask = (j[None] < k[:, None]).float()
    fe = first_entry[:, :, 1:].float().sum(-1)  # 階段 0 是預設，不給分
    return (fe * mask * gamma ** j[None]).sum(1) / n_stages


def r3_reward(r, first_entry, k, success, gamma, n_stages: int = K_STAGES):
    """R3（PI 2026-11-05）：成功視為第五個里程碑。原始 reward（成功那一步 1）+ 首次進入階段 1..4 各 1/K + 成功時 1/K，
    K = 5；沒有 PBRS 的終端項，掉落與 timeout 不扣分。成功一定是 chunk 的最後一步（第 k 步），折扣 γ^(k−1)。"""
    succ = success.to(r.dtype) * gamma ** (k - 1).to(r.dtype) / n_stages
    return discounted_sum(r, k, gamma) + r3_bonus(first_entry, k, gamma, n_stages) + succ


# ---- Φ 查表 ----
def phi_r0(stage):
    return torch.zeros_like(stage, dtype=torch.float32)


def phi_r1(stage, n_stages: int = K_STAGES):
    return stage.float() / n_stages


def phi_table(stage, table):
    """R2-frozen：table [5]。"""
    return torch.as_tensor(table, dtype=torch.float32, device=stage.device)[stage]


def r2t_bin(stage, remaining_s, T_k, edges):
    """R2-T 的時間桶：r = 剩餘時間 / T_k[stage]，邊界 edges（例如 0.5、0.75、1.0、1.5），回傳 0..len(edges)。"""
    Tk = torch.as_tensor(T_k, dtype=torch.float32, device=stage.device)[stage]
    r = remaining_s.float() / Tk
    return torch.bucketize(r, torch.as_tensor(edges, dtype=torch.float32, device=stage.device), right=True)


def phi_r2t(stage, remaining_s, table, T_k, edges):
    """R2-T：table [5, 5]（階段 × 時間桶）；剩 0 秒 Φ = 0。"""
    v = torch.as_tensor(table, dtype=torch.float32, device=stage.device)[stage, r2t_bin(stage, remaining_s, T_k, edges)]
    return torch.where(remaining_s <= 0, torch.zeros_like(v), v)


def make_phi(arm: dict, root: str):
    """configs/arms 的設定 → Φ(stage, remaining_s)。R2-frozen、R2-T 讀凍結的表（M6），檔案 sha256 必須和設定記的一樣。"""
    import hashlib
    import json
    import os

    if arm["phi"] == "zero":
        return lambda st, rem: phi_r0(st)
    if arm["phi"] == "stage_linear":
        return lambda st, rem: phi_r1(st)
    path = os.path.join(root, arm["phi_file"])
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == arm["phi_sha256"], f"{path} 和 arm 設定記的 hash 不同"
    d = json.load(open(path))
    if arm["phi"] == "r2_table":
        return lambda st, rem: phi_table(st, d["table"])
    assert arm["phi"] == "r2t_table", arm["phi"]
    return lambda st, rem: phi_r2t(st, rem, d["table"], d["T_k_s"], d["ratio_edges"])
