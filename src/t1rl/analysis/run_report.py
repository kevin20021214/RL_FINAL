"""Summarise a training run, or several eval-only runs, from the files it wrote. CPU only, no Isaac Lab.

    PYTHONPATH=src python -m t1rl.analysis.run_report runs/r0_s0
    PYTHONPATH=src python -m t1rl.analysis.run_report --best-of runs/expr/s*     # expressivity check

Reads what loop/train.py writes (run_config.json, eval_*.json, episodes.jsonl, train.jsonl). It also reads
the study's run folders (eval/eval_*.json, logs/episodes.jsonl, logs/train.jsonl, logs/system.jsonl).
Prints:
  1. strict success and grasp rate per cup-distance bin at every evaluation (the proposal's 5 bins);
  2. where the latest evaluation fails: for each widened dim, the conditions below / inside / above the
     demo range, with strict success, grasp rate and the furthest stage reached;
  3. training episodes per bin and window: how many, and how many strict successes. RL learns only
     where it gets success data;
  4. SAC health and timing from train.jsonl (and the study's system.jsonl);
  5. warnings for runs that are unlikely to learn or that waste time.
--best-of: for each condition, did any run succeed or grasp. Use it with agents/random_noise.py.
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import statistics

from t1rl.analysis.stats import wilson
from t1rl.app import ROOT
from t1rl.data.conditions import NARROW, TABLE_Z, WALL_SIZE_Z

CUP_BINS = (0.79, 0.85, 0.89, 0.91, 0.93, 0.95)  # the proposal's bins; 0.91 and up = farther than every demo
FAR_FROM = 3  # bins 3 and 4
DIMS = ("cup_x", "wall_height", "cup_clearance", "wall_y")
STAGE_NAMES = ("none", "grasped", "lifted", "over wall", "in tray", "strict")


# ---------- loading ----------
def _jsonl(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def _first(run_dir, *names):
    for n in names:
        p = os.path.join(run_dir, n)
        if os.path.exists(p):
            return p
    return os.path.join(run_dir, names[0])


def load_run(run_dir):
    evals = []
    for p in sorted(glob.glob(os.path.join(run_dir, "eval_*.json")) + glob.glob(os.path.join(run_dir, "eval", "eval_*.json"))):
        d = json.load(open(p))
        evals.append((int(d["summary"]["env_steps"]), d))
    evals.sort(key=lambda x: x[0])
    cfg = {}
    p = os.path.join(run_dir, "run_config.json")
    if os.path.exists(p):
        cfg = json.load(open(p)).get("config_values", {})
    return {"evals": evals, "cfg": cfg,
            "episodes": _jsonl(_first(run_dir, "episodes.jsonl", "logs/episodes.jsonl")),
            "train": _jsonl(_first(run_dir, "train.jsonl", "logs/train.jsonl")),
            "system": _jsonl(os.path.join(run_dir, "logs", "system.jsonl"))}


def load_conditions(path):
    return {c["id"]: c for c in json.load(open(path))["conditions"]}


# ---------- per-episode facts ----------
def dims_of_initial(ic):
    """episodes.jsonl initial_condition (env-local cup / wall positions) -> the 4 widened dims
    (inverse of data/conditions.py:state_arrays: wall centre z = TABLE_Z + h - WALL_SIZE_Z / 2)."""
    cup, wall = ic["cup_pos"], ic["wall_pos"]
    return {"cup_x": cup[0], "wall_y": wall[1], "wall_height": wall[2] - TABLE_Z + 0.5 * WALL_SIZE_Z,
            "cup_clearance": cup[1] - wall[1]}


def cup_bin(x):
    return min(max(bisect.bisect_right(CUP_BINS, x) - 1, 0), len(CUP_BINS) - 2)


def bin_label(b):
    return f"{CUP_BINS[b]:.2f}-{CUP_BINS[b + 1]:.2f}"


def grasped(ep):
    return ep["first_entry_steps"][1] >= 0


def furthest_stage(ep):
    if ep["outcome"] == "strict":
        return 5
    return max(j for j, t in enumerate(ep["first_entry_steps"]) if t >= 0)


def demo_side(dim, x):
    lo, hi = NARROW[dim]
    return "below" if x < lo else ("above" if x > hi else "inside")


# ---------- tables ----------
def eval_by_bin(evals, conds):
    """[(env_steps, [(n, strict, grasped) per bin])]"""
    out = []
    for step, d in evals:
        cells = [[0, 0, 0] for _ in range(len(CUP_BINS) - 1)]
        for e in d["episodes"]:
            c = cells[cup_bin(conds[e["cond"]]["cup_x"])]
            c[0] += 1
            c[1] += e["outcome"] == "strict"
            c[2] += grasped(e)
        out.append((step, [tuple(c) for c in cells]))
    return out


def failure_breakdown(d, conds):
    """{dim: {side: (n, strict, grasped, Counter of furthest stage)}} for one evaluation."""
    out = {}
    for dim in DIMS:
        sides = {}
        for e in d["episodes"]:
            s = sides.setdefault(demo_side(dim, conds[e["cond"]][dim]), [0, 0, 0, [0] * 6])
            s[0] += 1
            s[1] += e["outcome"] == "strict"
            s[2] += grasped(e)
            s[3][furthest_stage(e)] += 1
        out[dim] = sides
    return out


def train_by_bin(episodes, window):
    """{window_end: [(episodes, strict) per bin]} for finished training episodes (interrupted ones excluded)."""
    out = {}
    for e in episodes:
        if e["outcome"] == "interrupted":
            continue
        w = (e["env_steps_at_end"] + window - 1) // window * window
        cells = out.setdefault(w, [[0, 0] for _ in range(len(CUP_BINS) - 1)])
        c = cells[cup_bin(dims_of_initial(e["initial_condition"])["cup_x"])]
        c[0] += 1
        c[1] += e["outcome"] == "strict"
    return dict(sorted(out.items()))


def _median(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return statistics.median(v) if v else None


def train_health(train, system):
    h = {}
    if train:
        h["alpha_first"], h["alpha_last"] = train[0].get("alpha"), train[-1].get("alpha")
        h["entropy_first"], h["entropy_last"] = train[0].get("entropy"), train[-1].get("entropy")
        h["q_mean_last"] = train[-1].get("q_mean")
        for k in ("update_ms", "wait_ms", "decision_ms", "prefix_ms_warmup"):
            h[k] = _median(train, k)
        h["wall_s"] = train[-1].get("wall_s")
    if system:  # the study's system.jsonl
        for k in ("vla_latency_ms", "update_ms_per_decision", "update_share", "steps_per_s", "train_steps_per_s"):
            h["system_" + k] = _median(system, k)
    return h


def _successes(d):
    s = d["summary"]
    return s.get("successes", round(s["success_strict"] * s["n"])), s["n"]  # the study's summary has no "successes"


def warnings(run, h):
    out = []
    eps = [e for e in run["episodes"] if e["outcome"] != "interrupted"]
    if eps:
        last = max(e["env_steps_at_end"] for e in eps)
        recent = [e for e in eps if e["env_steps_at_end"] > last - 300_000]
        far = [e for e in recent if cup_bin(dims_of_initial(e["initial_condition"])["cup_x"]) >= FAR_FROM]
        if last >= 300_000 and far and not any(e["outcome"] == "strict" for e in far):
            out.append(f"far cups (cup_x >= {CUP_BINS[FAR_FROM]}): {len(far)} training episodes in the last 300k steps, "
                       "0 strict successes. With no success data RL cannot learn there; check the action space "
                       "first (agents/random_noise.py, --best-of).")
    if h.get("alpha_last") is not None and h["alpha_last"] < 1e-6:
        out.append(f"alpha ended at {h['alpha_last']:.1e}: the entropy term is effectively off, exploration comes "
                   "only from the actor's own std (configs/sac.yaml alpha_min, --agent sac_noise6).")
    if h.get("wait_ms") is not None and h.get("update_ms") is not None and h["wait_ms"] < 2.0:
        pre = f", SmolVLA prefix during warm-up {h['prefix_ms_warmup']:.0f} ms" if h.get("prefix_ms_warmup") else ""
        out.append(f"the SAC update ({h['update_ms']:.0f} ms per decision{pre}) is longer than the prefix it runs "
                   "beside, so it adds to every decision (fewer critic updates per row or a faster update).")
    evals = run["evals"]
    if evals and h.get("wall_s"):
        ev_s = sum(d["summary"].get("wall_s", 0) for _, d in evals)
        if ev_s > 0.3 * h["wall_s"]:
            out.append(f"evaluation took {ev_s / 3600:.1f} h of {h['wall_s'] / 3600:.1f} h ({100 * ev_s / h['wall_s']:.0f}%); "
                       "evaluate less often during training (configs/study2_fast.yaml).")
    if len(evals) >= 2:
        (s0, d0), (s1, d1) = evals[0], evals[-1]
        (k0, n0), (k1, n1) = _successes(d0), _successes(d1)
        lo0, hi0 = wilson(k0, n0)
        if lo0 <= k1 / n1 <= hi0:
            out.append(f"the last evaluation ({k1}/{n1} at {s1}) is inside the 95% interval of the first ({k0}/{n0}): "
                       "not distinguishable from evaluation noise.")
    return out


def best_of(run_dirs, conds):
    """Per condition: tries, any strict success, any grasp, over every eval file of every run."""
    per = {}
    for rd in run_dirs:
        for _, d in load_run(rd)["evals"]:
            for e in d["episodes"]:
                p = per.setdefault(e["cond"], [0, False, False])
                p[0] += 1
                p[1] |= e["outcome"] == "strict"
                p[2] |= grasped(e)
    cells = [[0, 0, 0, 0] for _ in range(len(CUP_BINS) - 1)]  # conditions, tries, any strict, any grasp
    for cid, (tries, s, g) in per.items():
        c = cells[cup_bin(conds[cid]["cup_x"])]
        c[0] += 1
        c[1] += tries
        c[2] += s
        c[3] += g
    return per, cells


# ---------- printing ----------
def _pct(k, n):
    return f"{100 * k / n:3.0f}%" if n else "  - "


def report(run_dir, cond_path=None, window=100_000):
    run = load_run(run_dir)
    cond_path = cond_path or os.path.join(ROOT, run["cfg"].get("eval_conditions", "eval_conditions/E_wide.json"))
    conds = load_conditions(cond_path)
    lines = [f"# {run_dir}", f"conditions: {os.path.relpath(cond_path, ROOT)}", ""]
    labels = [bin_label(b) for b in range(len(CUP_BINS) - 1)]
    if run["evals"]:
        lines += ["## Evaluation: strict success / grasp by cup_x bin (n per bin in the header)"]
        table = eval_by_bin(run["evals"], conds)
        lines.append("env_steps  " + "  ".join(f"{lab} (n={n})" for lab, (n, _, _) in zip(labels, table[0][1])) + "   total")
        for step, cells in table:
            tot = sum(c[1] for c in cells), sum(c[0] for c in cells)
            lines.append(f"{step:>9}  " + "  ".join(f"{_pct(s, n)} / {_pct(g, n)}".ljust(len(lab) + 7)
                                                  for lab, (n, s, g) in zip(labels, cells)) + f"   {tot[0]}/{tot[1]}")
        step, d = run["evals"][-1]
        lines += ["", f"## Where the evaluation at {step} fails (demo range = study's narrow distribution)",
                  "dim            side    n   strict  grasp   furthest stage of the episodes: " + ", ".join(STAGE_NAMES)]
        for dim, sides in failure_breakdown(d, conds).items():
            for side in ("below", "inside", "above"):
                if side in sides:
                    n, s, g, st = sides[side]
                    lines.append(f"{dim:<14} {side:<6} {n:>3}   {_pct(s, n)}    {_pct(g, n)}    {st}")
    tb = train_by_bin(run["episodes"], window)
    if tb:
        lines += ["", f"## Training episodes per {window // 1000}k-step window: episodes / strict successes by cup_x bin",
                  "window_end  " + "  ".join(labels)]
        for w, cells in tb.items():
            lines.append(f"{w:>10}  " + "  ".join(f"{n:>4} / {s:<4}".ljust(len(lab)) for lab, (n, s) in zip(labels, cells)))
    h = train_health(run["train"], run["system"])
    if h:
        lines += ["", "## SAC health and timing (medians for the timings)"]
        lines += [f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}" for k, v in h.items() if v is not None]
    w = warnings(run, h)
    lines += ["", "## Warnings"] + ([f"- {x}" for x in w] if w else ["- none"])
    return "\n".join(lines)


def report_best_of(run_dirs, cond_path):
    conds = load_conditions(cond_path)
    per, cells = best_of(run_dirs, conds)
    lines = [f"# Best of {len(run_dirs)} runs ({sum(p[0] for p in per.values())} episodes on {len(per)} conditions)",
             "cup_x bin     conditions  tries  any strict  any grasp"]
    for b, (n, tries, s, g) in enumerate(cells):
        lines.append(f"{bin_label(b)}   {n:>10}  {tries:>5}  {s:>5} ({_pct(s, n)})  {g:>4} ({_pct(g, n)})")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folder(s)")
    p.add_argument("--conditions", help="condition file (default: the run's eval_conditions, else E_wide)")
    p.add_argument("--window", type=int, default=100_000, help="training window in env steps")
    p.add_argument("--best-of", action="store_true", help="aggregate several eval-only runs per condition")
    a = p.parse_args()
    if a.best_of:
        print(report_best_of(a.runs, a.conditions or os.path.join(ROOT, "eval_conditions", "E_wide.json")))
    else:
        for r in a.runs:
            print(report(r, a.conditions, a.window), "\n")


if __name__ == "__main__":
    main()
