"""actor 與 critic 用的 SmolVLA 特徵，v1（M4 探針選定，之後凍結，所有 run 共用）。只依賴 numpy。

選定：attention-pool（960 維）。在 VLA server 回傳的 32 個網格 token（2 台相機 × 4×4，每個 960 維，見 t1rl.vla.prefix）上，
用單一 query 做 softmax 加權平均：權重 = softmax(((token − μ) / σ) · q / √960)，輸出 = Σ 權重 × 原始 token。
q、μ、σ 在探針的訓練 episode（fixtures/probe/rollouts_v1.npz 的條件 0–39）上學好後凍結，存在
fixtures/probe/attn_query_v1.npy（3 × 960：q、μ、σ）。held-out R²：杯子位置 0.902、杯子到 EE 0.914（results/m04_probe.json）。
"""
import hashlib
import os

import numpy as np

from t1rl.vla.prefix import D

VERSION = "v1"
DIM = D
# This Study-3 package lives one directory below the main repository sources;
# share the repository's Git-tracked frozen probe parameters.
_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "fixtures", "probe", "attn_query_v1.npy"
)
PARAMS_SHA256 = "3cb0a8972e9004d1d3d33f1454db02777e0ad65a30ce3da2cf3006c6feb95709"
_q = _mu = _sd = None


def params_sha256() -> str:
    return hashlib.sha256(open(_PATH, "rb").read()).hexdigest()


def _load():
    global _q, _mu, _sd
    if _q is None:
        assert params_sha256() == PARAMS_SHA256, "features v1 的凍結參數被改過"
        _q, _mu, _sd = np.load(_PATH).astype(np.float32)
    return _q, _mu, _sd


def features_v1(server_feats: np.ndarray) -> np.ndarray:
    """server_feats [n, FEAT_DIM]（t1rl.vla.prefix 的配置：前 960 為 mean，其後為 32 個網格 token）→ [n, 960] float32。"""
    q, mu, sd = _load()
    tok = server_feats[:, D:].reshape(len(server_feats), 32, D).astype(np.float32)
    logits = ((tok - mu) / sd) @ q / np.sqrt(D)
    w = np.exp(logits - logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    # NumPy 2 (NEP 50) promotes float32 / np.sqrt(D) (a float64 scalar) to float64; NumPy 1.x (the study's env) kept
    # float32. Cast back so the documented float32 contract holds on both (a no-op on NumPy 1.x).
    return (w[..., None] * tok).sum(1).astype(np.float32, copy=False)
