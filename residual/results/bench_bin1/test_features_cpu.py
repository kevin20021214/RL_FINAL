"""fit_features.py on synthetic tokens: the object's position sits in one of 32 tokens, which the mean hides. The fit must find it."""
import numpy as np

import fit_features as F
from select_base import choose

rng = np.random.default_rng(0)
n, D = 2400, F.D
y = rng.uniform(-0.2, 0.2, (n, 6))
tok = rng.normal(0, 1, (n, 32, D)).astype(np.float32)
A, key = rng.normal(0, 1, (6, D)), 3 * rng.normal(0, 1, D)
hit = rng.integers(0, 32, n)
tok[np.arange(n), hit] += (5 * y @ A + key).astype(np.float32)
feat = np.concatenate([tok.mean(1), tok.reshape(n, -1)], 1).astype(np.float16)
split = np.digitize(rng.uniform(size=n), [0.7, 0.8])
p, best = F.fit(feat, y, split, steps=1500)
r = F.evaluate(p, feat, y, split)
print({k: v.round(2) for k, v in r.items()}, "best step", best[2])
assert r["attention_pool"].min() > 0.9 > r["mean_pool"].max()
t = np.array([[0, 0], [16, 16], [32, 0], [48, 16]])
assert len(np.unique(F.episodes(t))) == 3
assert choose([(5000, .1), (30000, .3)])[0] == 30000 and choose([(5000, .1), (10000, .2), (15000, .39), (30000, .6)])[0] == 10000
assert choose([(30000, .1)])[0] is None and choose([(5000, .5), (30000, .6)])[0] is None
print("features / selection ok")
