"""Study 3 CHUNK: the actor output -> executed targets mapping (pure numpy; no Isaac / t1rl import, so the CPU health check
can use it). Definitions: dsrl_chunk.py's docstring. Decision: the user, session c18c8ac2 line 18251, 「排在後面」.
"""
import numpy as np

CHUNK80, CHUNKLIN = "CHUNK80", "CHUNKLIN"
DIMS = {CHUNK80: 16 * 5, CHUNKLIN: 10}
ALPHA, SCALE = 0.2, 1.5  # = RONLY's alpha (rad) and tanh scale; dsrl_chunk asserts it
W_T = (np.arange(16) / 15.0)[None, :, None]


def corr(a, mode, scale=SCALE):
    """actor output a [N, DIMS[mode]] -> r [N, 16, 5] float64 in (-1, 1). CHUNK80: step-major, a[:, 5 t + j] = step t,
    joint j. CHUNKLIN: a = (start[5], end[5]); r[t] = (1 - t / 15) start + (t / 15) end (step 0 = start, step 15 = end
    bit for bit; = start + (end - start) t / 15)."""
    r = np.asarray(a, np.float64) / scale
    assert r.shape[1:] == (DIMS[mode],), (r.shape, mode)
    if mode == CHUNK80:
        return r.reshape(len(r), 16, 5)
    return (1 - W_T) * r[:, None, :5] + W_T * r[:, None, 5:]


def apply_chunk(chunk, r, alpha, on):
    """chunk float32 [N, 50, 6], r [N, 16, 5], on bool [N] -> a copy with joints 0-4 of targets 0..15 += alpha r[t] on
    the rows that are on and have a non-zero r (float64 sum cast to float32, as dsrl_x.apply_res; other rows, the
    gripper and targets 16.. bit-identical)."""
    out = chunk.copy()
    rows = on & (r != 0).any((1, 2))
    out[rows, :16, :5] = (chunk[rows, :16, :5].astype(np.float64) + alpha * r[rows]).astype(np.float32)
    return out
