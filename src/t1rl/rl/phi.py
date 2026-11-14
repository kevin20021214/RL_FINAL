"""Φ 的估計（§3.5，M6 用；M4 先測）。numpy/scipy，CPU。

輸入是決策點層級的狀態列表：每個狀態有 episode id、階段、剩餘時間（秒）、從這個狀態到 strict 成功還要幾次決策
（失敗的 episode 為 None）。
R2：每段 Φ = 該段所有狀態的 0.984^決策數 平均（失敗記 0），即折扣版 MC；另報不折扣的成功比例與 Beta(1,1) 後驗 95% 區間。
    不做 isotonic。
R2-T：（階段, 時間桶）格子，桶 = r = 剩餘時間 / T_k 依邊界切；樣本少於 n_min 的格子和隔壁時間桶合併；
     同段內沿時間 isotonic（剩的時間越少 Φ 不能越高，即 Φ 隨時間桶遞增）；剩 0 秒 Φ = 0 在查表時處理。
O1：把一個沒意義的條件插成新階段，比較有無它的 Φ 表。

v2（PI 2026-11-05，M06 決定 2）：每個 episode 在每一格只投一票。票值 = 該 episode 第一次落入這一格時的 0.984^決策數（失敗 0），
Φ = 落入過這一格的 episode 的平均票值；另報不打折的 P(成功 | 落入過)、Beta(1,1) 95% 區間、episode 數。R2-T 的合併以 episode 數計。
v1 的狀態加權讓失敗後卡住的 episode 在久留的格子裡多投票（M06 報告 v1 第 3.3 節）。
"""
import numpy as np
from scipy.stats import beta

GAMMA_CHUNK = 0.999 ** 16


def state_values(to_success, gamma_chunk=GAMMA_CHUNK):
    """to_success：每個狀態到成功的決策數（int）或 None/負數（失敗）→ 折扣值與是否成功。"""
    succ = np.array([d is not None and d >= 0 for d in to_success])
    d = np.array([d if (d is not None and d >= 0) else 0 for d in to_success], dtype=float)
    return np.where(succ, gamma_chunk ** d, 0.0), succ


def estimate_r2(stages, to_success, n_stages=5, gamma_chunk=GAMMA_CHUNK):
    v, succ = state_values(to_success, gamma_chunk)
    stages = np.asarray(stages)
    out = []
    for k in range(n_stages):
        m = stages == k
        n, s = int(m.sum()), int(succ[m].sum())
        out.append({"stage": k, "n": n, "phi": float(v[m].mean()) if n else 0.0,
                    "success_ratio": s / n if n else 0.0,
                    "beta95": [float(beta.ppf(0.025, 1 + s, 1 + n - s)), float(beta.ppf(0.975, 1 + s, 1 + n - s))]})
    return out


def _pava_increasing(y, w):
    """加權 pool-adjacent-violators：回傳遞增的擬合值。"""
    blocks = [[float(yi), float(wi), 1] for yi, wi in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            wsum = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wsum if wsum > 0 else (a[0] + b[0]) / 2, wsum, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for yv, _, c in blocks:
        out += [yv] * c
    return np.array(out)


def time_bin(stages, remaining_s, T_k, edges):
    r = np.asarray(remaining_s, float) / np.asarray(T_k, float)[np.asarray(stages)]
    return np.searchsorted(np.asarray(edges, float), r, side="right")


def estimate_r2t(stages, remaining_s, to_success, T_k, edges, n_min=50, n_stages=5, gamma_chunk=GAMMA_CHUNK):
    """回傳 table [n_stages, n_bins]、每格樣本數、合併紀錄。"""
    v, _ = state_values(to_success, gamma_chunk)
    stages = np.asarray(stages)
    bins = time_bin(stages, remaining_s, T_k, edges)
    nb = len(edges) + 1
    table, counts, merges = np.zeros((n_stages, nb)), np.zeros((n_stages, nb), int), []
    for k in range(n_stages):
        sums = np.array([v[(stages == k) & (bins == b)].sum() for b in range(nb)])
        cnt = np.array([int(((stages == k) & (bins == b)).sum()) for b in range(nb)])
        groups = [[b] for b in range(nb)]
        # 樣本不足的格子和隔壁（樣本較少的那一邊優先）合併，直到每組 ≥ n_min 或只剩一組
        while len(groups) > 1:
            gc = [cnt[g].sum() for g in groups]
            small = [i for i, c in enumerate(gc) if c < n_min]
            if not small:
                break
            i = min(small, key=lambda j: gc[j])
            nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
            j = min(nbrs, key=lambda x: gc[x])
            a, b = sorted((i, j))
            merges.append({"stage": k, "merged": groups[a] + groups[b]})
            groups[a] = groups[a] + groups[b]
            del groups[b]
        gval = [sums[g].sum() / cnt[g].sum() if cnt[g].sum() else 0.0 for g in groups]
        gw = [cnt[g].sum() for g in groups]
        iso = _pava_increasing(gval, gw)  # 時間桶越大（剩越多時間）Φ 不能越小
        for g, val in zip(groups, iso):
            table[k, g] = val
            counts[k, g] = cnt[g].sum()
    return table, counts, merges


def insert_fake_stage(stages, condition, after_stage=0):
    """O1：在 after_stage 之後插一個沒意義的階段：原階段 > after_stage 的往後移一格；
    原階段 == after_stage 且 condition 成立的，變成新階段 after_stage + 1。"""
    stages = np.asarray(stages)
    cond = np.asarray(condition, bool)
    out = np.where(stages > after_stage, stages + 1, stages)
    return np.where((stages == after_stage) & cond, after_stage + 1, out)


def _first_votes(ep, t, v, succ, mask):
    """mask 內每個 episode 第一次（t 最小）的票值與是否成功。"""
    idx = np.nonzero(mask)[0]
    first = {}
    for i in idx[np.argsort(t[idx], kind="stable")]:
        first.setdefault(ep[i], i)
    sel = np.array(list(first.values()), dtype=int)
    return v[sel], succ[sel]


def _cell(vals, s):
    n, k = len(vals), int(s.sum())
    return {"n_episodes": n, "phi": float(vals.mean()) if n else 0.0, "success_ratio": k / n if n else 0.0,
            "beta95": [float(beta.ppf(0.025, 1 + k, 1 + n - k)), float(beta.ppf(0.975, 1 + k, 1 + n - k))]}


def estimate_r2_ep(stages, ep, t, to_success, n_stages=5, gamma_chunk=GAMMA_CHUNK):
    """v2 的 R2：每段每個 episode 一票（第一次落入該段的決策點）。不做 isotonic。"""
    v, succ = state_values(to_success, gamma_chunk)
    stages, ep, t = np.asarray(stages), np.asarray(ep), np.asarray(t)
    return [{"stage": k, **_cell(*_first_votes(ep, t, v, succ, stages == k))} for k in range(n_stages)]


def estimate_r2t_ep(stages, remaining_s, ep, t, to_success, T_k, edges, n_min=50, n_stages=5, gamma_chunk=GAMMA_CHUNK):
    """v2 的 R2-T：（階段, 時間桶）每格每個 episode 一票。episode 數少於 n_min 的格子和隔壁（episode 較少的那一邊）合併，
    合併後的格子重新取每個 episode 第一次落入的票；同段沿時間 isotonic（以 episode 數加權）。回傳 table、episode 數、合併紀錄、每組明細。"""
    v, succ = state_values(to_success, gamma_chunk)
    stages, ep, t = np.asarray(stages), np.asarray(ep), np.asarray(t)
    bins = time_bin(stages, remaining_s, T_k, edges)
    nb = len(edges) + 1
    table, counts, merges, detail = np.zeros((n_stages, nb)), np.zeros((n_stages, nb), int), [], []
    for k in range(n_stages):
        groups = [[b] for b in range(nb)]
        cells = lambda: [_cell(*_first_votes(ep, t, v, succ, (stages == k) & np.isin(bins, g))) for g in groups]  # noqa: E731
        while len(groups) > 1:
            gc = [c["n_episodes"] for c in cells()]
            small = [i for i, c in enumerate(gc) if c < n_min]
            if not small:
                break
            i = min(small, key=lambda j: gc[j])
            j = min([x for x in (i - 1, i + 1) if 0 <= x < len(groups)], key=lambda x: gc[x])
            a, b = sorted((i, j))
            merges.append({"stage": k, "merged": groups[a] + groups[b]})
            groups[a] = groups[a] + groups[b]
            del groups[b]
        cs = cells()
        iso = _pava_increasing([c["phi"] for c in cs], [c["n_episodes"] for c in cs])
        for g, c, val in zip(groups, cs, iso):
            table[k, g], counts[k, g] = val, c["n_episodes"]
            detail.append({"stage": k, "bins": g, **c, "phi_isotonic": float(val)})
    return table, counts, merges, detail
