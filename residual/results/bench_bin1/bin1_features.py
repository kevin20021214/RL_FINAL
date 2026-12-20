"""SmolVLA attention-pool feature [n, 960] for bench_bin1: t1rl.vla.features with a query re-fitted on this task (fit_features.py).
T1's query was fitted to the cup's position, so it does not carry over. Frozen and shared by all runs: the sha is in attn_query_bin1.json."""
import hashlib
import json

import numpy as np

from bin1_common import HERE
from t1rl.vla.prefix import D

PATH, META = HERE / "attn_query_bin1.npy", HERE / "attn_query_bin1.json"
_p = None


def sha():
    return hashlib.sha256(PATH.read_bytes()).hexdigest()


def pool(server_feats, q, mu, sd):
    """Same computation as t1rl.vla.features.features_v1: softmax(((tok - mu) / sd) . q / sqrt(960)) over the 32 grid tokens."""
    tok = server_feats[:, D:].reshape(len(server_feats), 32, D).astype(np.float32)
    logits = ((tok - mu) / sd) @ q / np.float32(np.sqrt(D))
    w = np.exp(logits - logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return (w[..., None] * tok).sum(1).astype(np.float32, copy=False)


def features(server_feats):
    global _p
    if _p is None:
        if not PATH.exists():  # base evaluation before the fit: the untrained actor outputs 0 whatever the feature is
            assert ALLOW_UNFITTED, "attn_query_bin1.npy is missing: run fit_features.py"
            _p = np.zeros(D, np.float32), np.zeros(D, np.float32), np.ones(D, np.float32)
        else:
            assert sha() == json.loads(META.read_text())["sha256"], "the frozen feature parameters were changed"
            _p = tuple(np.load(PATH).astype(np.float32))
    return pool(server_feats, *_p)


ALLOW_UNFITTED = False
