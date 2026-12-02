"""Replay buffer（§3.7、§3.8）。只存原始 reward、階段、mask，不存加過分的 reward（Φ 換表不影響 buffer）。

DSRLBuffer：一列 = 一次決策。s' 用 next_idx 指向同一 env 下一次決策的那一列，不複製特徵；
  ring 覆寫後，指向被覆寫列的 transition 自動失效（以寫入戳記核對）。終止的 transition 不需要 s'。
ResidualBuffer：每步資料排成 [T, N_env, ·]；s' 是同一個 env 的 t+1；done 的那一步不 bootstrap。
  特徵每 16 步才更新一次，存在另一張決策表 [T_dec, N_env, F]，每步只存它的列號，省顯存。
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
        self._valid_key, self._valid = None, None  # valid() 的快取，寫入新列後才重算（見 sample）

    def end_episode(self, env_id):
        """這個 env 的 episode 被外部結束，沒有 done 旗標（例如評估前後的 reset）。上一列不接下一列，
        之後不會被抽到。研究程式在 _reset_all 裡做同一件事（last_row = -1）。"""
        self.last_row[env_id] = -1

    def add_batch(self, feat, low, priv, stage, remaining, w, r, k, first_entry, success, fall, timeout):
        """env 0..n-1 各寫一列。結果和依序呼叫 add(0, ...)、add(1, ...)、… 逐位元相同，
        但每欄只寫一次，而且只同步 GPU 一次（原本每個 env 每欄寫一次，每個 env 同步約 4 次）。"""
        n = len(self.last_row)
        assert len(feat) == n and self.cap >= 2 * n, "add_batch needs one row per env and cap >= 2 * n_env"
        dev = self.device
        rows_cpu = [(self.ptr + i) % self.cap for i in range(n)]
        rows = torch.tensor(rows_cpu, device=dev)
        stamps = self.writes + 1 + torch.arange(n, device=dev)
        for name, val in (("feat", feat), ("low", low), ("priv", priv), ("stage", stage), ("remaining", remaining),
                          ("w", w), ("r", r), ("k", k), ("first_entry", first_entry), ("success", success),
                          ("fall", fall), ("timeout", timeout)):
            buf = getattr(self, name)
            buf[rows] = torch.as_tensor(val, device=dev).to(buf.dtype)
        self.stamp[rows], self.next_idx[rows] = stamps, -1
        done = (torch.as_tensor(success, device=dev) | torch.as_tensor(fall, device=dev)
                | torch.as_tensor(timeout, device=dev)).cpu().tolist()  # 唯一的一次同步
        # last_row 只存寫入時沒有終止的列，而且都是上一次決策寫的（位置 ptr-n..ptr-1）。cap >= 2n 時，
        # 這些列不會被這一批覆寫，所以 add() 裡的 done_row(prev) 在這裡一定是 False，不必讀 GPU。
        link = [i for i in range(n) if self.last_row[i] >= 0]
        if link:
            prev = torch.tensor([self.last_row[i] for i in link], device=dev)
            sel = torch.tensor(link, device=dev)
            self.next_idx[prev], self.next_stamp[prev] = rows[sel], stamps[sel]
        self.last_row = [-1 if done[i] else rows_cpu[i] for i in range(n)]
        self.writes += n
        self.ptr = (self.ptr + n) % self.cap
        return rows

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
        # valid() 掃過整個 buffer，boolean 索引時還要同步 GPU。它只在寫入新列後才會變，所以同一次 update
        # 的多次抽樣共用一份（每個決策點從 64 次降到 1 次）。抽到的列和每次重算完全相同。
        key = (self.writes, self.ptr)
        if self._valid_key != key:
            self._valid, self._valid_key = self.valid(), key
        v = self._valid
        sel = v[torch.randint(len(v), (batch,), generator=generator, device=v.device)]
        nxt = self.next_idx[sel].clamp(min=0)  # 終止的 transition 不用 s'，用 0 佔位，done mask 會遮掉
        return sel, nxt


class ResidualBuffer:
    def __init__(self, T, n_env, low_dim, act_dim=6, priv_dim=38, feat_dim=960, dec_T=None, device="cpu"):
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        self.T, self.n_env, self.device = T, n_env, device
        dec_T = dec_T or (T // 16 + 2)
        self.low, self.priv, self.act = z(T, n_env, low_dim), z(T, n_env, priv_dim), z(T, n_env, act_dim)
        self.stage, self.r = z(T, n_env, dt=torch.uint8), z(T, n_env)
        self.done, self.success = z(T, n_env, dt=torch.bool), z(T, n_env, dt=torch.bool)
        self.dec_row = z(T, n_env, dt=torch.int32)
        self.feat = z(dec_T, n_env, feat_dim, dt=torch.bfloat16)
        self.dec_T, self.t, self.dec_t, self.filled = dec_T, 0, 0, 0

    def add_decision_features(self, feat):
        """chunk 邊界呼叫：feat [n_env, F]。回傳寫入的列號。"""
        row = self.dec_t % self.dec_T
        self.feat[row] = torch.as_tensor(feat, device=self.device)
        self.dec_t += 1
        return row

    def add_step(self, low, priv, act, stage, r, done, success, dec_row):
        t = self.t % self.T
        for name, val in (("low", low), ("priv", priv), ("act", act), ("stage", stage), ("r", r), ("done", done),
                          ("success", success)):
            getattr(self, name)[t] = torch.as_tensor(val, device=self.device)
        self.dec_row[t] = int(dec_row)
        self.t += 1
        self.filled = min(self.filled + 1, self.T)

    def sample(self, batch, generator=None):
        """回傳 (t, env, t_next)。只抽 s' 已寫入的步（最新一步不抽）。"""
        n = self.filled - 1
        if self.filled < self.T:
            tt = torch.randint(n, (batch,), generator=generator, device=self.device)
        else:  # ring 已滿：避開最新寫入的那一步（它的 t+1 是最舊的資料）
            newest = (self.t - 1) % self.T
            off = torch.randint(self.T - 1, (batch,), generator=generator, device=self.device)
            tt = (newest + 1 + off) % self.T
        ee = torch.randint(self.n_env, (batch,), generator=generator, device=self.device)
        return tt, ee, (tt + 1) % self.T

    def bytes(self):
        return sum(x.element_size() * x.nelement() for x in (self.low, self.priv, self.act, self.stage, self.r, self.done,
                                                             self.success, self.dec_row, self.feat))
