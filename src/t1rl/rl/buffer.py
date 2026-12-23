"""Replay buffer。只存原始 reward、階段、mask，不存加過分的 reward（Φ 換表不影響 buffer）。

DSRLBuffer：一列 = 一次決策。s' 用 next_idx 指向同一 env 下一次決策的那一列，不複製特徵；
  ring 覆寫後，指向被覆寫列的 transition 自動失效（以寫入戳記核對）。終止的 transition 不需要 s'。
特徵一律 bf16。
"""
import torch


class DSRLBuffer:
    def __init__(self, cap, n_env, feat_dim, low_dim, priv_dim=38, w_dim=32, kmax=16, n_stages=5, device="cpu"):
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        self.cap, self.device = cap, device
        self.feat, self.low, self.priv = z(cap, feat_dim, dt=torch.bfloat16), z(cap, low_dim), z(cap, priv_dim)
        self.stage, self.remaining = z(cap, dt=torch.long), z(cap)
        self.w, self.r, self.k = z(cap, w_dim), z(cap, kmax), z(cap, dt=torch.long)
        self.first_entry = z(cap, kmax, n_stages, dt=torch.bool)
        self.success, self.fall, self.timeout = (z(cap, dt=torch.bool) for _ in range(3))
        self.next_idx = torch.full((cap,), -1, dtype=torch.long, device=device)
        self.next_stamp, self.stamp = z(cap, dt=torch.long), z(cap, dt=torch.long)
        self.ptr, self.writes = 0, 0
        self.last_row = [-1] * n_env  # 每個 env 上一次決策寫在哪一列（等它的 s'）

    def add(self, env_id, feat, low, priv, stage, remaining, w, r, k, first_entry, success, fall, timeout):
        i = self.ptr
        self.writes += 1
        for name, val in (("feat", feat), ("low", low), ("priv", priv), ("stage", stage), ("remaining", remaining),
                          ("w", w), ("r", r), ("k", k), ("first_entry", first_entry), ("success", success),
                          ("fall", fall), ("timeout", timeout)):
            getattr(self, name)[i] = torch.as_tensor(val, device=self.device)
        self.stamp[i], self.next_idx[i] = self.writes, -1
        prev = self.last_row[env_id]
        if prev >= 0 and not self.done_row(prev):
            self.next_idx[prev], self.next_stamp[prev] = i, self.writes
        self.last_row[env_id] = -1 if (success or fall or timeout) else i
        self.ptr = (i + 1) % self.cap
        return i

    def done_row(self, i):
        return bool(self.success[i] or self.fall[i] or self.timeout[i])

    def valid(self):
        n = min(self.writes, self.cap)
        idx = torch.arange(n, device=self.device)
        done = self.success[:n] | self.fall[:n] | self.timeout[:n]
        nxt = self.next_idx[:n]
        has_next = (nxt >= 0) & (self.stamp[nxt.clamp(min=0)] == self.next_stamp[:n])
        return idx[done | has_next]

    def sample(self, batch, generator=None):
        v = self.valid()
        sel = v[torch.randint(len(v), (batch,), generator=generator, device=v.device)]
        nxt = self.next_idx[sel].clamp(min=0)  # 終止的 transition 不用 s'，用 0 佔位，done mask 會遮掉
        return sel, nxt
