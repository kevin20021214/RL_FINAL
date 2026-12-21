"""Figure for why_no_learning.md (2026-12-21): the evaluation-only probes E1-E4 (no training).
Reads runs/bench_bin1/{probe_t1,probe_bound,probe_pre_grasp,probe_post_grasp,probe_const,probe_t1_const,probe_t1_vec}/status.json and the per-episode
eval json files; writes figs_diag/d2_probes.png and probes.json.
    python3 results/bench_bin1/plot_probes.py
"""
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "runs/bench_bin1"
OUT = HERE / "figs_diag"
C_T1, C_BIN, C_BASE, INK, GRID = "#2a78b5", "#d1603d", "#8a8a8a", "#333333", "#e6e6e6"


def res(d):
    return json.loads((R / d / "status.json").read_text())["results"]


def per_episode(d, tag):
    f = sorted(glob.glob(str(R / d / tag / "eval/*.json")))[0]
    return {e["cond"]: e["outcome"] == "strict" for e in json.loads(Path(f).read_text())["episodes"]}


def main():
    t1, b1 = res("probe_t1"), res("probe_bound")
    pre, post, const = res("probe_pre_grasp"), res("probe_post_grasp"), res("probe_const")
    bounds = [0.0, 0.05, 0.1, 0.2]
    s_t1 = [t1[f"b{b:.3f}"]["success_strict"] for b in bounds]
    s_b1 = [b1[f"{b:.3f}"]["success_strict"] for b in bounds]  # the older probe_bound run keys bounds without the "b"
    base_rep = [const[f"b0.000_all_const_r{r}"]["success_strict"] for r in range(6)]
    const_rep = [const[f"b0.050_all_const_r{r}"]["success_strict"] for r in range(6)]
    B = {r: per_episode("probe_const", f"b0.000_all_const_r{r}") for r in range(6)}
    C = {r: per_episode("probe_const", f"b0.050_all_const_r{r}") for r in range(6)}
    conds = sorted(B[0])
    nb = [sum(B[r][c] for r in range(6)) for c in conds]
    nc = [sum(C[r][c] for r in range(6)) for c in conds]
    summary = {
        "E1_random_all_stages": {"bounds": bounds, "T1_120": s_t1, "bin1_64": s_b1},
        "E2_bin1_stage_mask": {k: v["success_strict"] for k, v in {**pre, **post}.items()},
        "E3_bin1_const": {"base_repeats": base_rep, "const_draws": const_rep,
                          "placements_any_success_base": sum(x > 0 for x in nb),
                          "placements_any_success_const": sum(x > 0 for x in nc),
                          "placements_const_beats_base": sum(c > b for b, c in zip(nb, nc)),
                          "base_count_histogram": {k: nb.count(k) for k in range(7)}},
    }
    (HERE / "probes.json").write_text(json.dumps(summary, indent=1) + "\n")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))

    a = ax[0]  # E1: success relative to each base
    for s, c, lab in ((s_t1, C_T1, "T1 (120 dev placements)"), (s_b1, C_BIN, "SO-101 bin1 (64 curve placements)")):
        rel = [x / s[0] for x in s]
        a.plot(bounds, rel, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=lab)
        a.annotate(f"{s[-1]*100:.1f}%", (bounds[-1], rel[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                   color=INK, fontsize=8)
    a.set_xlabel("random residual bound b (rad), every chunk, all stages")
    a.set_ylabel("strict success / base success")
    a.set_ylim(0, 1.15)
    a.set_title("E1  random residual: both tasks degrade", color=INK, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower left")

    a = ax[1]  # E2: bin1 stage mask
    labels = ["base", "pre-grasp\n±0.05", "post-grasp\n±0.05", "pre-grasp\n±0.10", "post-grasp\n±0.10"]
    vals = [s_b1[0], pre["b0.050_pre_grasp_random_r0"]["success_strict"], post["b0.050_post_grasp_random_r0"]["success_strict"],
            pre["b0.100_pre_grasp_random_r0"]["success_strict"], post["b0.100_post_grasp_random_r0"]["success_strict"]]
    cols = [C_BASE, C_BIN, C_BIN, C_BIN, C_BIN]
    a.bar(range(5), [v * 100 for v in vals], color=cols, width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v * 100 + 0.8, f"{v*100:.1f}", ha="center", fontsize=8, color=INK)
    a.set_xticks(range(5), labels, fontsize=8)
    a.set_ylabel("strict success (%)")
    a.set_ylim(0, 32)
    a.set_title("E2  bin1: the damage is before the grasp", color=INK, loc="left")

    a = ax[2]  # E3 + E4: one fixed offset per episode, bin1 vs T1
    import numpy as np

    t1c, t1v = res("probe_t1_const"), res("probe_t1_vec")
    pick = lambda d, key: [v["success_strict"] for k, v in d.items() if key in k]  # noqa: E731
    groups = ((0, base_rep, C_BASE), (1, const_rep, C_BIN), (2.4, pick(t1c, "b0.000"), C_BASE), (3.4, pick(t1c, "b0.050"), C_T1),
              (4.4, pick(t1v, "_vec_"), C_T1))
    for x, ys, c in groups:
        a.scatter(x + np.linspace(-0.18, 0.18, len(ys)), [y * 100 for y in ys], s=36, color=c, edgecolor="white", lw=1, zorder=3)
        a.hlines(np.mean(ys) * 100, x - 0.3, x + 0.3, color=INK, lw=1.5, zorder=4)
        a.text(x + 0.33, np.mean(ys) * 100, f"{np.mean(ys)*100:.1f}", va="center", fontsize=8, color=INK)
    a.set_xticks([g[0] for g in groups], ["bin1\nbase", "bin1\nrandom\n±0.05", "T1\nbase", "T1\nrandom\n±0.05", "T1\nlearned\nmean"],
                 fontsize=8)
    a.set_xlim(-0.5, 5.1)
    a.set_ylim(-1, 32)
    a.set_ylabel("strict success (%)")
    a.set_title("E3/E4  one fixed offset per episode", color=INK, loc="left")
    summary["E4_T1_fixed_offset"] = {"base": groups[2][1], "random_const_0.05": groups[3][1], "s1_learned_mean": groups[4][1]}
    (HERE / "probes.json").write_text(json.dumps(summary, indent=1) + "\n")
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "d2_probes.png", dpi=150)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
