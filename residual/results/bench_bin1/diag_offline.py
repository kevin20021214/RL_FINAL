"""Offline diagnosis: why the residual RL learns on T1 but not on SO-101 bin1 (no GPU, reads existing run files only).

1. config diff: T1 RONLY-R0_s1 (study6, same trainer on meow2) vs bin1 progressive_s1 (+-0.20)
2. learning signal per 100k env steps: training episodes, successes, decisions / episode, grasp rate
3. actor behaviour at the final checkpoint, from eval/actions_<steps>.npz: size, saturation, how much of the
   residual is one constant offset (state independent), residual size before / after the grasp, per-object directions
4. critic ranking: does delta = Q(s,r) - Q(s,0) from the final gate evaluations predict success / grasp (AUC)

Run: CUDA_VISIBLE_DEVICES= scripts/env_sim.sh python results/bench_bin1/diag_offline.py
Writes results/bench_bin1/diag_offline.json and figs_diag/*.png.
"""
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
B = HERE.parents[1] / "runs/bench_bin1"
T1 = Path("/tmp2/b11902073/RL_FINAL/residual/runs/study6/ronly")
OUT = HERE / "figs_diag"
W, SCALE = 32, 1.5

RUNS = {  # label -> (run dir, residual bound rad, final checkpoint step or None if stopped early)
    "T1 RONLY s1 (±0.20)": (T1 / "RONLY-R0_s1", 0.20),
    "T1 RONLY s2 (±0.20)": (T1 / "RONLY-R0_s2", 0.20),
    "bin1 progressive ±0.20": (B / "train/progressive_s1", 0.20),
    "bin1 QADV ±0.20": (B / "train/critic-value-target-floor_s1", 0.20),
    "bin1 progressive ±0.05": (B / "train_a005/progressive_s1", 0.05),
    "bin1 QADV ±0.05": (B / "train_a005/critic-value-target-floor_s1", 0.05),
    "bin1 LCB ±0.05": (B / "train_a005/critic-lcb-target-floor_s1", 0.05),
}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        o.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {p + k: v})
    return o


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort").astype(float) + 1
    for v in np.unique(s):  # average ranks for ties
        m = s == v
        r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def config_diff():
    a = flat(yaml.safe_load((T1 / "RONLY-R0_s1/config.yaml").read_text()))
    b = flat(yaml.safe_load((B / "train/progressive_s1/config.yaml").read_text()))
    same = sorted(k for k in set(a) & set(b) if a[k] == b[k] and k.startswith(("dsrl.", "network.")))
    diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)
            and not k.startswith(("code", "args.", "sys_", "git_", "kit"))}
    return {"same_dsrl_network": {k: a[k] for k in same}, "diff": diff}


def learning_signal(run):
    eps = [e for e in jl(run / "logs/episodes.jsonl") if e["outcome"] != "interrupted"]
    per = {}
    for e in eps:
        k = min(e["env_steps_at_end"] // 100000, 9)
        p = per.setdefault(k, {"n": 0, "succ": 0, "grasp": 0, "dec": 0, "len": 0})
        p["n"] += 1
        p["succ"] += e["outcome"] == "strict"
        p["grasp"] += e["first_entry_steps"][1] >= 0
        p["dec"] += e["n_decisions"]
        p["len"] += e["length"]
    ev = jl(run / "logs/eval.jsonl")
    tr = jl(run / "logs/train.jsonl")
    return {"per100k": {k * 100: {"episodes": p["n"], "successes": p["succ"], "success_rate": p["succ"] / p["n"],
                                  "grasp_rate": p["grasp"] / p["n"], "decisions_per_episode": p["dec"] / p["n"],
                                  "steps_per_episode": p["len"] / p["n"]} for k, p in sorted(per.items())},
            "eval": [[e["env_steps"], e["success_strict"], e["stage_reach_rate"][1]] for e in ev],
            "q_mean_first_last": [tr[0]["q_mean"], tr[-1]["q_mean"]] if tr else None}


def stage_at(stages, t):
    s = 0
    for t0, k in stages:
        if t0 <= t:
            s = k
    return s


def batch_and_time(z, eps):
    """Batch number and true episode step of every recorded evaluation chunk. z["t"] is environment 0's step counter, which
    restarts when that environment succeeds early, so it must not be used as the time of the batch. The evaluation loop
    runs a batch until its longest episode ends: ceil(max length / 16) chunks (asserted against the record)."""
    conds = [int(c) for c in z["cond"]]
    batch, time_ = [], []
    for b in range(0, len(conds), 16):
        n = int(np.ceil(max(eps[c]["length"] for c in conds[b:b + 16]) / 16))
        assert z["t"][len(batch)] == 0, "a batch must start at step 0"
        batch += [b // 16] * n
        time_ += [16 * k for k in range(n)]
    assert len(batch) == len(z["t"]), (len(batch), len(z["t"]))
    return np.array(batch), np.array(time_)


def decisions(evdir, step, alpha):
    """Valid evaluation decisions at one checkpoint: residual r (rad), stage at the decision, episode info."""
    z = np.load(evdir / f"actions_{step:08d}.npz")
    eps = {e["cond"]: e for e in json.loads((evdir / f"eval_{step:08d}.json").read_text())["episodes"]}
    conds = z["cond"]
    batch, time_ = batch_and_time(z, eps)
    rows = []
    for i, (t, b) in enumerate(zip(time_, batch)):
        for j in range(z["a"].shape[1]):
            c = 16 * b + j
            if c >= len(conds):
                continue
            e = eps[int(conds[c])]
            if t >= e["length"]:
                continue
            prop = alpha * z["a"][i, j, W:].astype(np.float64) / SCALE
            d = z["exec"][i, j, :, :5].astype(np.float64) - z["raw"][i, j, :, :5]
            on = not np.allclose(d, 0, atol=2e-6)  # a gate can leave the proposal off: then exec == raw
            assert np.allclose(d, prop[None] if on else 0, atol=2e-6), "exec - raw is neither alpha * r nor 0"
            r = prop if on else np.zeros(5)  # the executed residual
            assert np.abs(r).max() <= alpha + 1e-9
            rows.append((r, stage_at(e["stages"], int(t)), e.get("object", "cup"), e["outcome"] == "strict", on))
    return rows


def actor_behaviour(label):
    run, alpha = RUNS[label]
    steps = sorted(int(p.stem.split("_")[1]) for p in (run / "eval").glob("actions_*.npz"))
    step = steps[-1]
    rows = decisions(run / "eval", step, alpha)
    R = np.array([r for r, *_ in rows])
    st = np.array([s for _, s, *_ in rows])
    on = np.array([x[4] for x in rows])
    mean = R.mean(0)
    const_share = float((mean ** 2).sum() / (R ** 2).sum(1).mean())  # 1 = the same residual everywhere
    out = {"step": step, "n_decisions": len(R), "mean_rad": mean.round(4).tolist(),
           "rms_norm_rad": float(np.sqrt((R ** 2).sum(1).mean())), "norm_max_rad": alpha * np.sqrt(5),
           "saturated_share": float((np.abs(R) > 0.9 * alpha).mean()), "constant_share": const_share,
           "norm_pre_grasp": float(np.linalg.norm(R[st < 1], axis=1).mean()) if (st < 1).any() else None,
           "norm_post_grasp": float(np.linalg.norm(R[st >= 1], axis=1).mean()) if (st >= 1).any() else None,
           "share_pre_grasp_decisions": float((st < 1).mean()), "on_share_eval": float(on.mean())}
    objs = sorted({x[2] for x in rows})
    if len(objs) > 1:
        mo = np.array([R[[x[2] == o for x in rows]].mean(0) for o in objs])
        u = mo / np.linalg.norm(mo, axis=1, keepdims=True)
        cs = u @ u.T
        out["per_object_mean_cos"] = float(cs[np.triu_indices(len(objs), 1)].mean())  # 1 = all objects pushed the same way
    return out


def critic_ranking(gate):
    """delta from the final gate evaluations (own gate and residual always on), vs episode success / grasp."""
    out = {}
    for mode in ("own", "always"):
        d = B / f"final_a005/{gate}_s1/{mode}/eval"
        p = list(d.glob("critic_gate_*.npz")) if d.exists() else []
        if not p:
            continue
        g = np.load(p[0])
        z = np.load(next(d.glob("actions_*.npz")))
        eps = {e["cond"]: e for e in json.loads(next(d.glob("eval_*.json")).read_text())["episodes"]}
        batch, time_ = batch_and_time(z, eps)
        dec = {"succ": [], "fail": [], "g": [], "ng": []}
        per_ep = {}
        for i, (t, b) in enumerate(zip(time_, batch)):
            for j in range(g["q_adv"].shape[1]):
                c = 16 * b + j
                if c >= len(z["cond"]):
                    continue
                e = eps[int(z["cond"][c])]
                if t >= e["length"]:
                    continue
                q = float(g["q_adv"][i, j])
                per_ep.setdefault(int(z["cond"][c]), []).append(q)
                dec["succ" if e["outcome"] == "strict" else "fail"].append(q)
                if stage_at(e["stages"], int(t)) < 1:  # before the grasp: does delta predict that the grasp happens
                    dec["g" if e["first_entry_steps"][1] >= 0 else "ng"].append(q)
        ep_s = [np.mean(v) for c, v in per_ep.items() if eps[c]["outcome"] == "strict"]
        ep_f = [np.mean(v) for c, v in per_ep.items() if eps[c]["outcome"] != "strict"]
        out[mode] = {"auc_decision_success": auc(dec["succ"], dec["fail"]), "auc_episode_success": auc(ep_s, ep_f),
                     "auc_pregrasp_decision_grasp": auc(dec["g"], dec["ng"]),
                     "share_delta_pos": float(np.mean(np.array(dec["succ"] + dec["fail"]) > 0)),
                     "n_success_episodes": len(ep_s), "n_episodes": len(per_ep)}
    return out


def figures(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    col = {"T1 RONLY s1 (±0.20)": "#7f7f7f", "T1 RONLY s2 (±0.20)": "#b0b0b0", "bin1 progressive ±0.20": "#9ec5f4",
           "bin1 QADV ±0.20": "#f8b48a", "bin1 progressive ±0.05": "#257de0", "bin1 QADV ±0.05": "#f47230",
           "bin1 LCB ±0.05": "#00b894"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "legend.frameon": False, "figure.dpi": 150, "lines.linewidth": 2})
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for lab, s in res["learning"].items():
        ks = sorted(s["per100k"], key=int)
        x = [int(k) * 1e3 + 5e4 for k in ks]
        axs[0].plot(x, [100 * s["per100k"][k]["success_rate"] for k in ks], color=col[lab], marker="o", markersize=3, label=lab)
        axs[1].plot(x, [100 * s["per100k"][k]["grasp_rate"] for k in ks], color=col[lab], marker="o", markersize=3)
        axs[2].plot([e[0] for e in s["eval"]], [100 * e[1] for e in s["eval"]], color=col[lab], marker="o", markersize=3)
    for p, t, y in ((axs[0], "Training episodes that succeed", "Per 100k env steps (%)"),
                    (axs[1], "Training episodes that grasp", "Per 100k env steps (%)"),
                    (axs[2], "Evaluation success (own eval set)", "Strict success (%)")):
        p.set(title=t, ylabel=y, xlabel="Environment steps", xlim=(0, 1.02e6), ylim=(0, 100))
        p.set_xticks([0, 2.5e5, 5e5, 7.5e5, 1e6])
        p.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
        p.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(OUT / "d1_learning_signal.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    res = {"config": config_diff(), "learning": {}, "actor": {}, "critic_ranking": {}}
    for lab, (run, _) in RUNS.items():
        assert (run / "logs/episodes.jsonl").exists(), run
        res["learning"][lab] = learning_signal(run)
        res["actor"][lab] = actor_behaviour(lab)
    for g in ("critic-value-target-floor", "critic-lcb-target-floor"):
        res["critic_ranking"][g] = critic_ranking(g)
    # self-checks against numbers already reported
    p = res["learning"]["bin1 progressive ±0.05"]["per100k"]
    assert [p[k]["successes"] for k in (0, 100, 900)] == [26, 16, 4], [p[k]["successes"] for k in (0, 100, 900)]
    ev = [round(100 * e[1], 1) for e in res["learning"]["T1 RONLY s1 (±0.20)"]["eval"]]
    assert ev[:4] == [14.2, 0.0, 21.7, 43.3], ev[:4]
    (HERE / "diag_offline.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    figures(res)
    print(json.dumps({k: res[k] for k in ("actor", "critic_ranking")}, indent=1, default=float, ensure_ascii=False))
    for lab, s in res["learning"].items():
        print(lab, {k: (v["episodes"], v["successes"], round(v["grasp_rate"], 2), round(v["decisions_per_episode"], 1))
                    for k, v in s["per100k"].items()})
