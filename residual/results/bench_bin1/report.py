"""Tables (English, tables.md) and figures (figs/) of bench_bin1 from whatever seeds are finished in all three arms. The report's text is written by hand.
usage (residual/): scripts/env_sim.sh python results/bench_bin1/report.py   (matplotlib is in the simulator venv; no simulator is started)
"""
import json

import numpy as np

import summary as S
from bin1_common import HERE, OBJECTS

NAME = {"progressive": "Progressive (always on)", "critic-value-target-floor": "QADV-floor", "critic-lcb-target-floor": "DCP-LCB (β = 0.5)"}
COLOR = dict(zip(S.ARMS, ("#257de0", "#f47230", "#00b894")))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
pct = lambda v: f"{100 * v:.1f}"  # noqa: E731


def spread(v):
    return f"{pct(np.mean(v))} ± {pct(np.std(v, ddof=1))}" if len(v) > 1 else pct(v[0])


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)]) + "\n"


def collect():
    seeds = [s for s in range(1, 6) if all(_complete(a, s) for a in S.ARMS)]
    D = {a: {s: {**S.final(a, s), "curve": S.curve(S.R / f"{S.TRAIN}/{a}_s{s}"), "train": S.train_gate(S.R / f"{S.TRAIN}/{a}_s{s}")} for s in seeds} for a in S.ARMS}
    return S.base(), D, seeds


def _complete(a, s):
    f = S.R / f"{S.FINAL}/{a}_s{s}/status.json"
    return f.exists() and json.loads(f.read_text())["stopped"] == "complete"


def tables(base, D, seeds):
    out = [f"Seeds: {', '.join(map(str, seeds))}. Test set: 256 placements per seed. Values are %, mean ± SD over seeds.\n"]
    rows = [["Base SmolVLA (no residual)", pct(base["success"]), "–", "–", "–", "–", "–"]]
    for a in S.ARMS:
        d = D[a]
        own, alw = [d[s]["own"]["success"] for s in seeds], [d[s]["always"]["success"] for s in seeds]
        rows.append([NAME[a], spread(own), f"{100 * (np.mean(own) - base['success']):+.1f}", "same" if a == "progressive" else spread(alw),
                     spread([d[s]["curve"][2] for s in seeds]), spread([d[s]["train"]["on"] for s in seeds]), spread([d[s]["own"]["on"] for s in seeds])])
    out.append(table(["Method", "Test success, own gate", "vs base (pp)", "Test success, residual always on", "Curve AUC (0–1M)", "Training on-rate (after 100k)",
                      "Test on-rate"], rows))
    out.append("Paired difference to Progressive, same seed (pp, test success with each run's own gate)\n")
    rows = []
    for a in S.ARMS[1:]:
        x = [D[a][s]["own"]["success"] - D["progressive"][s]["own"]["success"] for s in seeds]
        rows.append([NAME[a], *(f"{100 * v:+.1f}" for v in x), f"{100 * np.mean(x):+.1f}", f"{100 * np.std(x, ddof=1):.1f}" if len(x) > 1 else "–"])
    out.append(table(["Method", *(f"Seed {s}" for s in seeds), "Mean", "SD"], rows))
    out.append(f"Test success by object (own gate; 16 placements per object and seed, {len(seeds)} seed(s); the base has 16 per object)\n")
    out.append(table(["Object", "Base", *(NAME[a] for a in S.ARMS)], [[o, pct(base["per_object"][o]), *(pct(np.mean([D[a][s]["own"]["per_object"][o] for s in seeds]))
                                                                                                       for a in S.ARMS)] for o in OBJECTS]))
    return "\n".join(out)


def figures(base, D, seeds, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
                         "legend.frameon": False, "figure.dpi": 150})
    out.mkdir(exist_ok=True)
    # 1 learning curves, one panel per arm, so seeds do not pile up
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for p, a in zip(ax, S.ARMS):
        Y = []
        for s in seeds:
            x, y, _ = D[a][s]["curve"]
            Y.append(100 * y)
            if len(seeds) > 1:
                p.plot(x / 1e6, 100 * y, color=COLOR[a], lw=0.8, alpha=0.35)
        p.plot(x / 1e6, np.mean(Y, 0), color=COLOR[a], lw=2)
        p.axvline(0.1, color=TEXT2, lw=0.8, ls=":")
        p.set(title=NAME[a], xlabel="Environment steps (M)", ylim=(0, 100), xlim=(0, 1))
        p.title.set_size(10)
    ax[0].set_ylabel("Success (%)")
    ax[0].text(0.115, 96, "gate hand-off / full residual", fontsize=7.5, color=TEXT2, va="top")
    fig.tight_layout()
    fig.savefig(out / "fig1_curves.png", facecolor="white")
    plt.close(fig)
    # 2 final test success
    fig, p = plt.subplots(figsize=(7.2, 2.9))
    labels = []
    items = [("Base SmolVLA", [base["success"]], "#9c9c9c")]
    for a in S.ARMS:
        items.append((NAME[a], [D[a][s]["own"]["success"] for s in seeds], COLOR[a]))
        if a != "progressive":
            items.append((f"{NAME[a]}, residual always on", [D[a][s]["always"]["success"] for s in seeds], COLOR[a]))
    for i, (lab, v, c) in enumerate(items):
        m = 100 * np.mean(v)
        p.barh(i, m, height=0.62, color=c, alpha=0.45 if "always on" in lab and "Progressive" not in lab else 1)
        if len(v) > 1:
            p.plot(100 * np.array(v), [i] * len(v), "o", ms=4, color="white", mec=TEXT, mew=0.8, ls="none")
        p.text(max(100 * np.max(v), m) + 1.5, i, f"{m:.1f}", va="center", color=TEXT, fontsize=9)
        labels.append(lab)
    p.set(yticks=range(len(items)), yticklabels=labels, xlabel="Test success (%)" + ("; circles: single seeds" if len(seeds) > 1 else ""), xlim=(0, 105))
    p.invert_yaxis()
    p.grid(axis="y", visible=False)
    p.grid(axis="x", visible=True, color=GRID)
    fig.tight_layout()
    fig.savefig(out / "fig2_test.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    b, D, seeds = collect()
    assert seeds, "no seed is finished in all three arms"
    (HERE / f"tables{S.TAG}.md").write_text(tables(b, D, seeds))
    figures(b, D, seeds, HERE / f"figs{S.TAG}")
    print((HERE / f"tables{S.TAG}.md").read_text())
