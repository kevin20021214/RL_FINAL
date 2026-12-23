"""Success rates of the gate tests (CPU).  usage (residual/): python3 results/bench_gate/analyze_gate.py DIR
DIR/gate/new_s*, known_s*: run_gate.py folders of the models. SmolVLA alone: DIR/base_test (the new object) and runs/bench_bin1/base/test (the 16 known objects).
Counted: the placements that every model has with every gate. +-: standard deviation over the models. Intervals: 95 % t interval over the models."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]


def episodes(folder):
    (f,) = Path(folder).glob("eval/eval_*.json")
    return {e["cond"]: e for e in json.loads(f.read_text())["episodes"]}


def load(folder, group):
    """{gate: {model: ({placement: success}, share of open decisions)}}; open: before the lift, while the episode ran."""
    ep, on = {}, {}
    for f in sorted(folder.glob(f"gate/{group}_s*/*/eval/gate.npz")):
        d = f.parents[1]
        gate, seed = d.name.split("_")[0], json.loads((d.parent / "status.json").read_text())["seed"]
        e, z = episodes(d), np.load(f)
        order = list(e)
        ran = np.array([[16 * m < e[order[16 * b + i]]["length"] for i in range(16)] for b, m in zip(z["batch"], z["m"])]) & (z["stage"] <= 1)
        ep.setdefault(gate, {}).setdefault(seed, {}).update({c: x["outcome"] == "strict" for c, x in e.items()})
        on.setdefault(gate, []).append(z["on"][ran])
    return ep, {g: np.concatenate(v).mean() for g, v in on.items()}


def table(title, n, S):
    """S: {name: successes [models]} out of n placements."""
    print(f"\n### {title}: {n} placements\n\n| | success | per model |\n| :--- | ---: | :--- |")
    for k, x in S.items():
        print(f"| {k} | {100 * x.mean() / n:.1f} ± {100 * x.std(ddof=1) / n:.1f} % | {', '.join(map(str, x))} |")
    names = list(S)
    for i, y in enumerate(names):
        for x in names[i + 1:]:
            d = 100 * (S[x] - S[y]) / n
            h = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
            print(f"- {x} - {y}: {d.mean():+.1f} points [{d.mean() - h:+.1f}, {d.mean() + h:+.1f}], same sign {max((d > 0).sum(), (d < 0).sum())}/{len(d)}")


def main(folder):
    total, N = {}, 0
    for group, title, base in (("new", "the object RL was trained on", folder / "base_test"), ("known", "16 other objects", ROOT / "runs/bench_bin1/base/test")):
        ep, on = load(folder, group)
        seeds = sorted(set.intersection(*(set(s) for s in ep.values())))
        ids = sorted(set.intersection(*(set(s[k]) for s in ep.values() for k in seeds)))
        alone = episodes(base)
        S = {"SmolVLA alone": np.full(len(seeds), sum(alone[i]["outcome"] == "strict" for i in ids)),
             **{g: np.array([sum(ep[g][k][i] for i in ids) for k in seeds]) for g in ("always", "lcb05", "mean") if g in ep}}
        table(title, len(ids), S)
        print("- gate open: " + ", ".join(f"{g} {100 * v:.0f} %" for g, v in on.items() if g != "always"))
        N += len(ids)
        total = {k: total.get(k, 0) + v for k, v in S.items()}
    table("both groups", N, total)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
