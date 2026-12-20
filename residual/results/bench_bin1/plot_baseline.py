"""Figures and numbers of baseline_report.md (interim: what is finished so far). Reads runs/bench_bin1 only; starts no simulator.
usage (residual/): scripts/env_sim.sh python results/bench_bin1/plot_baseline.py   -> results/bench_bin1/figs_baseline/*.png, numbers printed as JSON
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "runs/bench_bin1"
OUT = HERE / "figs_baseline"
ARMS = ("progressive", "critic-value-target-floor", "critic-lcb-target-floor")
NAME = {"progressive": "Progressive (always on)", "critic-value-target-floor": "QADV-floor", "critic-lcb-target-floor": "DCP-LCB (β = 0.5)"}
COLOR = dict(zip(ARMS, ("#257de0", "#f47230", "#00b894")))  # the same arm colours as report.py
MAIN, SECOND = "#257de0", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STAGES = ("Approach", "Grasp", "Lift", "Above bin", "In bin (strict)")
RUNS = {"0.20": "train", "0.05": "train_a005"}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def collect():
    st = lambda p: json.loads((R / p / "status.json").read_text())  # noqa: E731
    test, dev, probe = st("base/test"), st("base/dev_030000"), st("base/probe")
    # lerobot logs every 100 steps and rounds the step above 1,000 ("step:1K"), so the step is taken from the line's position
    bc = [(100 * (i + 1), float(m[1])) for i, m in enumerate(re.finditer(r"step:\S+ smpl:\S+ ep:\S+ epch:\S+ loss:([\d.]+)", (R / "logs/bc.log").read_text()))]
    assert len(bc) == 300, len(bc)
    pb = st("probe_bound")["results"]
    runs = {}
    for b, d in RUNS.items():
        for a in ARMS:
            run = R / d / f"{a}_s1"
            if not run.exists():
                continue
            ev, m5, ep = jl(run / "logs/eval.jsonl"), jl(run / "logs/m5_train.jsonl"), jl(run / "logs/episodes.jsonl")
            s = json.loads((run / "status.json").read_text())
            runs[(b, a)] = {"steps": [e["env_steps"] for e in ev], "succ": [e["success_strict"] for e in ev], "grasp": [e["stage_reach_rate"][1] for e in ev],
                            "on_steps": [x["env_steps"] for x in m5], "on": [x["res_on"] for x in m5],
                            "train": [(x["env_steps_at_end"], x["outcome"] == "strict") for x in ep], "stopped": s.get("stopped"),
                            "mismatch": sum(e["termination_mismatch"] for e in ev),
                            "adv_pos": [x.get("q_adv_positive", np.nan) for x in m5], "q_adv": [x.get("q_adv", np.nan) for x in m5], "q_unc": [x.get("q_unc", np.nan) for x in m5],
                            "phi": [(x["env_steps"], x["n_episodes"], x["n_reached"][1]) for x in jl(run / "logs/phi_window.jsonl")]}
    return test, dev, probe, bc, pb, runs


def style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                         "legend.frameon": False, "figure.dpi": 150, "lines.linewidth": 2})


def figures(test, dev, probe, bc, pb, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    OUT.mkdir(exist_ok=True)

    # 1 BC training loss
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    s, l = np.array(bc).T
    k = 10
    ax.plot(s, l, color=MAIN, alpha=0.25, linewidth=1)
    ax.plot(s[k - 1:], np.convolve(l, np.ones(k) / k, "valid"), color=MAIN)
    ax.set(xlabel="BC step (batch 64)", ylabel="Training loss", xlim=(0, 30000), ylim=(0, 0.55))
    ax.grid(axis="x", visible=False)
    ax.annotate(f"{l[-1]:.3f} at 30k", (s[-1], l[-1]), xytext=(-6, 12), textcoords="offset points", ha="right", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_bc_loss.png", facecolor="white")
    plt.close(fig)

    # 2 base: stage reach and per-object success on the test set
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    reach = test["summary"]["stage_reach_rate"]
    a1.bar(range(5), [100 * x for x in reach], color=MAIN, width=0.6)
    for i, x in enumerate(reach):
        a1.text(i, 100 * x + 1.5, f"{100 * x:.0f}%", ha="center", color=TEXT, fontsize=9)
    a1.set(xticks=range(5), ylim=(0, 108), ylabel="Episodes reaching the stage (%)", title="Stage reach, test (n = 256)")
    a1.set_xticklabels(STAGES, rotation=20, ha="right")
    a1.grid(axis="x", visible=False)
    po = sorted(test["per_object"].items(), key=lambda kv: kv[1])
    a2.barh(range(len(po)), [100 * v for _, v in po], color=MAIN, height=0.6)
    a2.axvline(100 * test["summary"]["success_strict"], color=TEXT2, linestyle="--", linewidth=1)
    a2.text(100 * test["summary"]["success_strict"] + 1, len(po) - 0.4, f"overall {100 * test['summary']['success_strict']:.1f}%", color=TEXT2, fontsize=9)
    for i, (_, v) in enumerate(po):
        a2.text(100 * v + 1, i, f"{round(16 * v)}/16", va="center", color=TEXT2, fontsize=8)
    a2.set(yticks=range(len(po)), xlim=(0, 80), xlabel="Strict success (%)", title="Per object, test (16 placements each)")
    a2.set_yticklabels([o for o, _ in po], fontsize=9)
    a2.grid(axis="y", visible=False)
    a2.grid(axis="x", visible=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_base_test.png", facecolor="white")
    plt.close(fig)

    # 3 residual-bound probe
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bs = sorted(pb, key=float)
    x = [float(b) for b in bs]
    succ, grasp = [pb[b]["success_strict"] for b in bs], [pb[b]["stage_reach_rate"][1] for b in bs]
    ci = np.array([pb[b]["wilson_ci"] for b in bs])
    ax.fill_between(x, 100 * ci[:, 0], 100 * ci[:, 1], color=MAIN, alpha=0.12, linewidth=0)
    ax.plot(x, [100 * v for v in grasp], color=SECOND, marker="o", markersize=6)
    ax.plot(x, [100 * v for v in succ], color=MAIN, marker="o", markersize=6)
    ax.text(0.075, 100 * (grasp[1] + grasp[2]) / 2 + 3, "Grasped", color=TEXT2, ha="left")
    ax.text(0.155, 100 * (succ[2] + succ[3]) / 2 + 8, "Strict success", color=MAIN, ha="left")
    for xi, v in zip(x, succ):
        ax.annotate(f"{100 * v:.1f}%", (xi, 100 * v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set(xticks=x, xlim=(-0.01, 0.21), ylim=(0, 50), xlabel="Random residual bound b (rad), joints 0-4, every 16-step chunk",
           ylabel="Episodes (%)", title="Frozen base + uniform random residual (curve set, n = 64)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_bound_probe.png", facecolor="white")
    plt.close(fig)

    # 4 RL evaluation curves and 5 gate on-rate, one panel per bound
    base0 = np.mean([r["succ"][0] for r in runs.values()])
    for fname, key, xkey, ylab, ylim in (("fig4_rl_curves.png", "succ", "steps", "Strict success, curve set (%)", (0, 45)),
                                         ("fig5_gate_on.png", "on", "on_steps", "Residual on, training chunks (%)", (0, 105))):
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
        for p, b in zip(axs, RUNS):
            if key == "succ":
                p.axhline(100 * base0, color=TEXT2, linestyle="--", linewidth=1)
                p.text(1.0e6, 100 * base0 + 1, f"base {100 * base0:.0f}% (mean at step 0)", ha="right", color=TEXT2, fontsize=8)
            else:
                p.axvline(1e5, color=TEXT2, linestyle=":", linewidth=1)
                p.text(1.05e5, 3, "handoff ends (100k)", color=TEXT2, fontsize=8)
            for a in (*ARMS[1:], ARMS[0]):  # progressive last: it lies on the 0 line under the others
                r = runs.get((b, a))
                if not r or not r[xkey]:
                    continue
                xs = np.array(r[xkey]) / 1e3
                ys = 100 * np.array(r[key])
                p.plot(xs * 1e3, ys, color=COLOR[a], marker="o" if key == "succ" else None, markersize=4, label=NAME[a])
                last = r["steps"][-1]
                if last < 990000:  # end marker: x = stopped early, open circle = still running
                    run_ = r["stopped"] is None
                    p.plot([xs[-1] * 1e3], [ys[-1]], linestyle="none", marker="o" if run_ else "X", markersize=9, markerfacecolor="white" if run_ else COLOR[a],
                           markeredgecolor=COLOR[a], markeredgewidth=2, zorder=5)
                if key == "on":
                    tail = "" if last > 990000 else " (running)" if r["stopped"] is None else f" (stopped at {last // 1000}k)"
                    p.annotate(f"{ys[-1]:.0f}%{tail}", (xs[-1] * 1e3, ys[-1]), xytext=(9, 0), textcoords="offset points", fontsize=8, color=TEXT2,
                               va="center")
            p.set(title=f"Residual bound ±{b} rad", xlim=(0, 1.12e6), ylim=ylim, xlabel="Environment steps")
            p.set_xticks([0, 2.5e5, 5e5, 7.5e5, 1e6])
            p.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
            p.grid(axis="x", visible=False)
        axs[0].set_ylabel(ylab)
        h, lab = [], []
        for p in axs:
            for hh, ll in zip(*p.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
        fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(OUT / fname, facecolor="white")
        plt.close(fig)

    # 6 why the gates do not lift success (±0.05): critic's view vs what happens
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    t = [a for a in ARMS if ("0.05", a) in runs]
    for a in t:
        r = runs[("0.05", a)]
        on = np.array(r["on_steps"])
        axs[0].plot(on, 100 * np.array(r["adv_pos"]), color=COLOR[a], label=NAME[a])
        axs[1].plot(on, r["q_adv"], color=COLOR[a], label=NAME[a])
        axs[1].plot(on, r["q_unc"], color=COLOR[a], linestyle="--", linewidth=1.5)
        ph = np.array(r["phi"], dtype=float)
        if len(ph):
            axs[2].plot(ph[:, 0], 100 * ph[:, 2] / ph[:, 1], color=COLOR[a], marker="o", markersize=3, label=NAME[a])
    g = 100 * test["summary"]["stage_reach_rate"][1]
    axs[2].axhline(g, color=TEXT2, linestyle="--", linewidth=1)
    axs[2].text(1.0e6, g + 1.5, f"base, test {g:.0f}%", ha="right", color=TEXT2, fontsize=8)
    axs[1].text(0.98, 0.95, "solid: mean δ = Q(s,r) − Q(s,0)\ndashed: ensemble spread σ", transform=axs[1].transAxes, ha="right", va="top", fontsize=8,
                color=TEXT2)
    for p, ttl, yl, ylim in ((axs[0], "Critic says the residual helps", "Training chunks with mean δ > 0 (%)", (0, 100)),
                             (axs[1], "Estimated gain vs critic uncertainty", "Q units", (-0.005, 0.03)),
                             (axs[2], "Episodes that grasp the object", "Training episodes, last 50k steps (%)", (0, 60))):
        p.axvline(1e5, color=GRID, linestyle=":", linewidth=1)
        p.axhline(0, color=TEXT2, linewidth=0.8)
        p.set(title=ttl, ylabel=yl, xlim=(0, 1.05e6), xlabel="Environment steps")
        p.set_ylim(*ylim)
        p.set_xticks([0, 2.5e5, 5e5, 7.5e5, 1e6])
        p.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
        p.grid(axis="x", visible=False)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(t), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Residual bound ±0.05 rad, seed 1", x=0.01, ha="left", fontsize=10, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "fig6_gate_diagnosis.png", facecolor="white")
    plt.close(fig)


def numbers(test, dev, probe, bc, pb, runs):
    out = {"test": test["summary"], "dev": dev["summary"], "probe": probe["summary"]["success_strict"], "bc_last_loss": bc[-1], "runs": {}}
    for (b, a), r in runs.items():
        tr = r["train"]
        per = {}
        for s, ok in tr:
            k = min(s // 100000, 9) * 100
            per.setdefault(k, [0, 0])
            per[k][0] += 1
            per[k][1] += ok
        on_after = [o for s, o in zip(r["on_steps"], r["on"]) if s > 100000]
        out["runs"][f"{b} {a}"] = {"last_step": r["steps"][-1], "stopped": r["stopped"], "step0": r["succ"][0], "last": r["succ"][-1],
                                   "after100k": [min(r["succ"][2:], default=None), max(r["succ"][2:], default=None)],
                                   "mean_after100k": float(np.mean(r["succ"][2:])) if len(r["succ"]) > 2 else None,
                                   "train_per100k": per, "on_after100k": [float(np.mean(on_after)), min(on_after), max(on_after)] if on_after else None,
                                   "mismatch": r["mismatch"], "evals": list(zip(r["steps"], r["succ"]))}
    return out


if __name__ == "__main__":
    d = collect()
    figures(*d)
    print(json.dumps(numbers(*d), indent=1, default=float))
