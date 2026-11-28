"""Preregistered CPU statistics. Rates are fractions; steps remain env steps.

Bootstrap unit: training seed, then evaluation condition within that seed. The
same sampled condition columns are used across times and arms, preserving the
paired design. An episode column is NEVER counted as a training seed.
"""
import numpy as np


def iqm(values):
    """Integral of the empirical quantile function between .25 and .75.

    Fractional boundary weights retain exactly the middle half even for 3 or 5
    seeds; rounding the number of trimmed seeds would change that definition.
    """
    x = np.sort(np.asarray(values, dtype=float).reshape(-1))
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("IQM requires nonempty finite values")
    n = len(x)
    weights = np.maximum(0, np.minimum(np.arange(1, n + 1), .75 * n)
                         - np.maximum(np.arange(n), .25 * n))
    return float(np.dot(x, weights) / (.5 * n))


def curve_metrics(points, rates, total, thresholds=(.647, .747)):
    p, y = np.asarray(points), np.asarray(rates, dtype=float)
    if p.ndim != 1 or y.shape != p.shape or len(p) < 3:
        raise ValueError("one complete curve with at least three evaluations required")
    if (not np.isfinite(y).all() or not np.isfinite(p).all()
            or not np.equal(p, p.astype(int)).all() or not np.all(np.diff(p) > 0)
            or (y < 0).any() or (y > 1).any() or p[0] != 0 or p[-1] != total):
        raise ValueError("invalid/incomplete curve")
    if not np.all(np.diff(p) == p[1] - p[0]):
        raise ValueError("missing/unequally spaced scheduled evaluations")
    smooth = np.convolve(y, np.ones(3) / 3, mode="valid")
    out = {"auc": float(y.mean())}  # evaluation-point mean, not trapezoids
    for fraction, name in ((.5, "success_50"), (1., "success_100")):
        loc = np.flatnonzero(p == total * fraction)
        if len(loc) != 1 or loc[0] < 2:
            raise ValueError("fixed-budget point and its two predecessors required")
        out[name] = float(smooth[loc[0] - 2])
    for i, threshold in enumerate(thresholds, 1):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be a probability")
        reached = np.flatnonzero(smooth > threshold)  # preregistration: 超過
        out[f"tau{i}"] = {"steps": int(p[reached[0] + 2]) if len(reached) else int(total),
                           "censored": not bool(len(reached)), "threshold": threshold}
    return out


def _metric(points, matrix, total, metric, thresholds):
    value = curve_metrics(points, matrix.mean(axis=1), total, thresholds)[metric]
    return value["steps"] if isinstance(value, dict) else value


def paired_bootstrap(arms, points, total, metric="auc", thresholds=(.647, .747),
                     samples=10000, random_seed=0):
    """arms[name][seed] = binary array (eval_point, condition_id).

    Callers must align condition IDs into identical columns before calling.
    Refuse missing seeds instead of silently taking an intersection. Output
    records seed IDs, per-seed metrics/censor flags, IQM, paired mean differences,
    and percentile 95% intervals. Repeats need their own explicitly paired
    condition columns; the M12 executor must record process/repeat IDs.
    """
    names = list(arms)
    if len(names) < 1 or samples < 100:
        raise ValueError("nonempty arms and at least 100 resamples required")
    seeds = sorted(arms[names[0]])
    if len(seeds) < 2 or any(sorted(arms[name]) != seeds for name in names):
        raise ValueError("at least two identically paired training seeds required")
    data = {name: {s: np.asarray(arms[name][s], dtype=float) for s in seeds} for name in names}
    for s in seeds:
        shape = data[names[0]][s].shape
        if len(shape) != 2 or shape[0] != len(points) or shape[1] < 1:
            raise ValueError("expected evaluation points x conditions")
        for name in names:
            x = data[name][s]
            if x.shape != shape or not np.isfinite(x).all() or not np.isin(x, [0, 1]).all():
                raise ValueError("binary outcomes and paired condition columns required")
    metrics = {name: {s: curve_metrics(points, data[name][s].mean(1), total, thresholds)
                      for s in seeds} for name in names}
    values = {name: np.array([_metric(points, data[name][s], total, metric, thresholds)
                             for s in seeds]) for name in names}
    rng = np.random.default_rng(random_seed)
    draws = {name: np.empty(samples) for name in names}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    diffs = {(a, b): np.empty(samples) for a, b in pairs}
    for i in range(samples):
        selected = rng.choice(seeds, len(seeds), replace=True)
        per_arm = {name: [] for name in names}
        for s in selected:
            columns = rng.integers(data[names[0]][s].shape[1], size=data[names[0]][s].shape[1])
            for name in names:
                per_arm[name].append(_metric(points, data[name][s][:, columns], total, metric, thresholds))
        for name in names:
            draws[name][i] = iqm(per_arm[name])
        for a, b in pairs:
            diffs[a, b][i] = np.mean(np.array(per_arm[a]) - np.array(per_arm[b]))
    interval = lambda x: [float(z) for z in np.quantile(x, [.025, .975])]
    return {
        "metric": metric, "seed_ids": seeds, "n_training_seeds": len(seeds),
        "bootstrap_samples": samples, "random_seed": random_seed,
        "unit": "paired training seed, then paired condition across all evaluation points",
        "arms": {name: {"per_seed": {str(s): metrics[name][s][metric] for s in seeds},
                        "iqm": iqm(values[name]), "ci95": interval(draws[name])} for name in names},
        "paired_differences": [{"left": a, "right": b,
                                "per_seed": dict(zip(map(str, seeds), (values[a] - values[b]).tolist())),
                                "mean": float(np.mean(values[a] - values[b])),
                                "ci95": interval(diffs[a, b])} for a, b in pairs],
    }


def comparison_status(metric, left, right, left_ci=None, right_ci=None):
    """Only preregistered practical thresholds; no p values or extra stopping."""
    if not np.isfinite([left, right]).all():
        raise ValueError("finite estimates required")
    gap = abs(left - right)
    if metric in ("success_50", "success_100"):
        inconclusive = gap < .05 - 1e-12
    elif metric == "auc":
        if left_ci is None or right_ci is None:
            raise ValueError("AUC needs both arm bootstrap intervals")
        for ci in (left_ci, right_ci):
            if len(ci) != 2 or not np.isfinite(ci).all() or ci[0] > ci[1]:
                raise ValueError("invalid confidence interval")
        overlap = max(left_ci[0], right_ci[0]) <= min(left_ci[1], right_ci[1])
        inconclusive = overlap or gap < .02 - 1e-12
    elif metric in ("tau1", "tau2"):
        inconclusive = gap < 100000
    else:
        raise ValueError("unknown metric")
    return "inconclusive" if inconclusive else "passes_preregistered_rule"


def final_bootstrap(arms, samples=10000, random_seed=0):
    """M12 final data: arms[name][seed] has explicit repeat/condition IDs.

    Each record contains repeat_ids, condition_ids and binary outcomes with shape
    (repeat, condition). Keep the two process repetitions distinct for the noise
    estimate; bootstrap training seeds, then condition IDs jointly across arms
    and repetitions. The two repetitions never become two training seeds.
    """
    names = list(arms)
    if not names or samples < 100:
        raise ValueError("nonempty arms and at least 100 resamples required")
    seeds = sorted(arms[names[0]])
    if len(seeds) < 2 or any(sorted(arms[name]) != seeds for name in names):
        raise ValueError("identically paired training seeds required")
    data = {name: {} for name in names}
    for seed in seeds:
        first = arms[names[0]][seed]
        ids, repeats = first["condition_ids"], first["repeat_ids"]
        if len(ids) != len(set(ids)) or not ids or len(repeats) != 2 or len(set(repeats)) != 2:
            raise ValueError("unique condition IDs and two distinct process repeat IDs required")
        for name in names:
            record = arms[name][seed]
            x = np.asarray(record["outcomes"], dtype=float)
            if record["condition_ids"] != ids or record["repeat_ids"] != repeats:
                raise ValueError("repeat and condition IDs must align across arms")
            if x.shape != (2, len(ids)) or not np.isin(x, [0, 1]).all():
                raise ValueError("two repetitions of binary condition outcomes required")
            data[name][seed] = x
    values = {name: np.array([data[name][seed].mean() for seed in seeds]) for name in names}
    draws = {name: np.empty(samples) for name in names}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    diffs = {pair: np.empty(samples) for pair in pairs}
    rng = np.random.default_rng(random_seed)
    for i in range(samples):
        per_arm = {name: [] for name in names}
        for seed in rng.choice(seeds, len(seeds), replace=True):
            columns = rng.integers(data[names[0]][seed].shape[1], size=data[names[0]][seed].shape[1])
            for name in names:
                per_arm[name].append(float(data[name][seed][:, columns].mean()))
        for name in names:
            draws[name][i] = iqm(per_arm[name])
        for a, b in pairs:
            diffs[a, b][i] = np.mean(np.asarray(per_arm[a]) - np.asarray(per_arm[b]))
    ci = lambda x: [float(v) for v in np.quantile(x, [.025, .975])]
    return {"metric": "final_T_wide", "seed_ids": seeds, "n_training_seeds": len(seeds),
            "bootstrap_samples": samples, "random_seed": random_seed,
            "unit": "paired training seed, then condition; process repetitions retained as repetitions",
            "arms": {name: {"per_seed": dict(zip(map(str, seeds), values[name].tolist())),
                            "iqm": iqm(values[name]), "ci95": ci(draws[name]),
                            "repeat_success_rates": {str(s): data[name][s].mean(1).tolist() for s in seeds},
                            "repeat_differences": {str(s): float(np.diff(data[name][s].mean(1))[0]) for s in seeds}}
                     for name in names},
            "paired_differences": [{"left": a, "right": b,
                                     "per_seed": dict(zip(map(str, seeds), (values[a] - values[b]).tolist())),
                                     "mean": float(np.mean(values[a] - values[b])), "ci95": ci(diffs[a, b])}
                                    for a, b in pairs]}


def paired_interaction(scores, expected_seeds):
    """(R2-R0)_residual - (R2-R0)_DSRL on an explicitly chosen seed set.

    scores[method][arm][seed] are metric scalars already computed per seed.
    Preserve individual seed differences for the later M13 bootstrap/CI report.
    An extra DSRL seed is not discarded silently: the caller must state the
    expected paired subset, normally seeds 0,1,2 for this registered matrix.
    """
    seeds = list(expected_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("explicit unique paired seed subset required")
    values = {}
    for seed in seeds:
        raw = [scores[m][a][seed] for m in ("residual", "dsrl") for a in ("R2", "R0")]
        if not np.isfinite(raw).all():
            raise ValueError("finite paired scores required")
        values[str(seed)] = float((raw[0] - raw[1]) - (raw[2] - raw[3]))
    return {"seed_ids": seeds, "per_seed": values, "mean": float(np.mean(list(values.values()))),
            "confidence_interval": "use interaction_bootstrap with episode data; scalar-only input has no episode uncertainty"}


def interaction_bootstrap(methods, expected_seeds, metric="auc", samples=10000, random_seed=0):
    """Hierarchical paired interaction, allowing different method training budgets.

    methods[method] = {points, total, thresholds, arms: {R0: {seed: matrix},
    R2: {seed: matrix}}}. Matrices use the same aligned condition-ID columns.
    Explicit expected_seeds fixes the paired subset before examining results.
    """
    seeds = list(expected_seeds)
    if len(seeds) < 2 or len(seeds) != len(set(seeds)) or samples < 100:
        raise ValueError("at least two unique paired seeds and 100 resamples required")
    arrays, scores = {}, {}
    width = None
    for method in ("dsrl", "residual"):
        design = methods[method]
        arrays[method], scores[method] = {}, {}
        for arm in ("R0", "R2"):
            arrays[method][arm], scores[method][arm] = {}, {}
            for seed in seeds:
                x = np.asarray(design["arms"][arm][seed], dtype=float)
                if x.ndim != 2 or x.shape[0] != len(design["points"]) or not x.shape[1] or not np.isin(x, [0, 1]).all():
                    raise ValueError("complete binary episode curves required")
                if width is not None and x.shape[1] != width:
                    raise ValueError("paired condition columns required")
                width = x.shape[1]
                arrays[method][arm][seed] = x
                scores[method][arm][seed] = _metric(design["points"], x, design["total"], metric, design["thresholds"])
    estimate = paired_interaction(scores, seeds)
    rng, draws = np.random.default_rng(random_seed), np.empty(samples)
    for i in range(samples):
        paired = []
        for seed in rng.choice(seeds, len(seeds), replace=True):
            columns = rng.integers(width, size=width)
            gains = {}
            for method in ("dsrl", "residual"):
                design = methods[method]
                result = {arm: _metric(design["points"], arrays[method][arm][seed][:, columns],
                                        design["total"], metric, design["thresholds"]) for arm in ("R0", "R2")}
                gains[method] = result["R2"] - result["R0"]
            paired.append(gains["residual"] - gains["dsrl"])
        draws[i] = np.mean(paired)
    estimate.pop("confidence_interval")
    return {**estimate, "metric": metric, "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "bootstrap_samples": samples, "random_seed": random_seed,
            "unit": "paired training seed, then paired condition across both methods and arms"}
