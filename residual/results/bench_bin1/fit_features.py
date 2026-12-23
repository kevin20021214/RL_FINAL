"""Fit and freeze the attention-pool query of bin1_features on rollouts of the chosen base (run_bin1.py base --set probe --record).
Same form and same targets as T1's probe: from one softmax-weighted token (960), a linear read-out of the object's position and of object - gripper.
Split by episode 70 / 10 / 20 (fit / early stopping / held-out R2). usage (residual/): scripts/env_vla.sh python results/bench_bin1/fit_features.py <base out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from bin1_common import OBJECTS
from bin1_features import META, PATH, D, pool, sha
from bin1_stages import PRIV


def episodes(t):
    """t [T, N] episode step per decision -> episode id [T, N]; a new episode starts when t does not grow."""
    new = np.ones_like(t, bool)
    new[1:] = t[1:] <= t[:-1]
    return np.cumsum(new, 0) * t.shape[1] + np.arange(t.shape[1])


def r2(pred, y, ref):
    return 1 - ((pred - y) ** 2).sum(0) / ((y - ref) ** 2).sum(0)


def ridge(x, y, xt, lam=10.0):
    m, s, ym = x.mean(0), x.std(0) + 1e-6, y.mean(0)
    a = (x - m) / s
    w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y - ym))
    return ((xt - m) / s) @ w + ym


def fit(feat, y, split, steps=4000, seed=0):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = torch.from_numpy(feat[:, D:].reshape(len(feat), 32, D).astype(np.float32))
    tr, va = np.nonzero(split == 0)[0], np.nonzero(split == 1)[0]
    flat = tok[tr].reshape(-1, D)
    mu, sd = flat.mean(0).to(dev), (flat.std(0) + 1e-6).to(dev)
    ym, ys = y[tr].mean(0), y[tr].std(0) + 1e-6
    Y = torch.from_numpy(((y - ym) / ys).astype(np.float32)).to(dev)
    q, lin = torch.zeros(D, device=dev, requires_grad=True), torch.nn.Linear(D, y.shape[1]).to(dev)
    opt = torch.optim.AdamW([{"params": [q], "lr": 2e-2, "weight_decay": 0.0}, {"params": lin.parameters(), "lr": 1e-3, "weight_decay": 1e-2}])

    def out(i):
        z = (tok[i].to(dev) - mu) / sd
        w = torch.softmax(z @ q / D ** 0.5, 1)
        return lin((w[..., None] * z).sum(1))

    best, bad = (1e9, None, 0), 0
    g = np.random.default_rng(seed)
    for s in range(steps):
        i = g.choice(tr, 256)
        loss = ((out(i) - Y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 100 == 99:
            with torch.no_grad():
                v = float(np.mean([float(((out(b) - Y[b]) ** 2).mean()) for b in np.array_split(va, max(1, len(va) // 512))]))
            if v < best[0] - 1e-4:
                best, bad = (v, q.detach().cpu().numpy().copy(), s + 1), 0
            else:
                bad += 1
                if bad >= 10:
                    break
    return np.stack([best[1], mu.cpu().numpy(), sd.cpu().numpy()]).astype(np.float32), best


def evaluate(params, feat, y, split):
    tr, te = split < 2, split == 2
    att, mean = pool(feat.astype(np.float32), *params), feat[:, :D].astype(np.float32)
    ref = y[tr].mean(0)
    return {n: r2(ridge(x[tr].astype(np.float64), y[tr], x[te].astype(np.float64)), y[te], ref) for n, x in (("attention_pool", att), ("mean_pool", mean))}


def load(d):
    z = np.load(Path(d) / "features.npz")
    ep = episodes(z["t"]).reshape(-1)
    feat, priv = z["feat"].reshape(len(ep), -1), z["priv"].reshape(len(ep), -1)
    y = np.concatenate([priv[:, PRIV["obj_pos"]], priv[:, PRIV["cup_minus_ee"]]], 1).astype(np.float64)
    ids = np.unique(ep)
    u = np.random.default_rng(0).permutation(len(ids)) / len(ids)
    split = np.digitize(u, [0.7, 0.8])[np.searchsorted(ids, ep)]
    return feat, y, split, len(ids)


def main(d):
    assert not PATH.exists(), f"{PATH} is already frozen"
    feat, y, split, n_ep = load(d)
    params, best = fit(feat, y, split)
    r = evaluate(params, feat, y, split)
    group = lambda v: {"object_pos_xy": float(v[:2].mean()), "object_minus_ee": float(v[3:].mean()), "per_dim": v.round(3).tolist()}  # noqa: E731
    np.save(PATH, params)
    st = json.loads((Path(d) / "status.json").read_text())
    META.write_text(json.dumps({"sha256": sha(), "base_model_sha256": st["model_sha256"], "decisions": len(feat), "episodes": n_ep, "best_step": best[2],
                                "held_out_r2": {k: group(v) for k, v in r.items()}, "objects": OBJECTS}, indent=1) + "\n")
    print(META.read_text())


if __name__ == "__main__":
    main(sys.argv[1])
