"""Study 6 Module 6B pure-CPU analysis:
  1. Single-dataset 5x2 one-way random-effects ANOVA decomposition (MS_between, MS_within, sigma2_seed, sigma2_eval, ICC)
     for D_s1..5@300k (always_on, lcb05, and paired diff lcb05 - always_on; all 240, inner 72, outer 168).
  2. Episode-level flip rate, re-evaluation correlation rho, and 1 - rho noise scale across all replicate pairs
     (D_s1..5 r1 vs r2, A_s1 3 pairs, B600_s1 3 pairs, det_true A_s1 & D_s4 r1 vs r2).
  3. enable_enhanced_determinism=True vs False comparison (flip rate, wall-time ratio, smoke mean drift, D_s4 CRN SD).
  4. Exact stationary 2-state Markov gate target estimation for all 10 checkpoints (D_s1..5 from r1+r2; C_s1..5 from c_once)
     written to results/study6/probe_det/markov_targets_s6.json, with strict mathematical invariant assertions.

Installs s6_guard.install() unconditionally at module load (ZERO whitelist).

Usage (repo root):
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $PY \
      results/study6/probe_det/analyze_s6b.py [--run_root runs/study6/probe_det]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from itertools import combinations  # noqa: E402

import numpy as np  # noqa: E402

PROBE_REL = "results/study5/critic_probe_v2/f5b_probe_n240.json"
PROBE_SHA_PINNED = "bba209fbf81a543c26a2bb8b3df4848545257e14044df3c3ad2fd3b5e99dfafd"
N_ENV = 16
CHUNK_STEPS = 16
ALPHA_RES = 0.20
MARKOV_SEED_TAG = 6040
RHO_MIN_ACTIVE = 0.05
RHO_MAX_CLIP = 0.95
TEST3_DRIFT_ALERT_TOL = 0.08


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------- Pure Mathematical Primitives (Tested in test_s6b.py) ----------------

def oneway_random_effects_anova(mat) -> dict:
    """Balanced one-way random-effects ANOVA on shape [S>=2, K>=2] (S seeds x K replicates)."""
    X = np.asarray(mat, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(f"ANOVA requires 2D array with S>=2, K>=2; got {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("ANOVA received non-finite values")
    S, K = X.shape
    grand = float(X.mean())
    seed_means = X.mean(axis=1)
    ss_between = float(K * np.sum((seed_means - grand) ** 2))
    ss_within = float(np.sum((X - seed_means[:, None]) ** 2))
    ms_between = ss_between / (S - 1)
    ms_within = ss_within / (S * (K - 1))
    sigma2_eval = ms_within
    sigma2_seed_raw = (ms_between - ms_within) / K
    sigma2_seed = max(0.0, sigma2_seed_raw)
    denom = sigma2_seed + sigma2_eval
    icc = (sigma2_seed / denom) if denom > 0.0 else 0.0
    return {
        "n_seeds": int(S),
        "n_reps": int(K),
        "grand_mean": grand,
        "seed_means": seed_means.tolist(),
        "df_between": int(S - 1),
        "df_within": int(S * (K - 1)),
        "ms_between": float(ms_between),
        "ms_within": float(ms_within),
        "sigma2_seed": float(sigma2_seed),
        "sigma2_seed_unclipped": float(sigma2_seed_raw),
        "sigma2_eval": float(sigma2_eval),
        "sd_seed": float(math.sqrt(sigma2_seed)),
        "sd_eval": float(math.sqrt(sigma2_eval)),
        "icc": float(icc),
    }


def pair_flip_and_corr(y1, y2) -> dict:
    """Episode-level binary outcome concordance, flip rate, Pearson/phi rho, and 1 - rho noise scale."""
    a = np.asarray(y1, dtype=np.float64)
    b = np.asarray(y2, dtype=np.float64)
    assert a.ndim == 1 and a.shape == b.shape and len(a) > 0
    n = len(a)
    k1, k2 = int(a.sum()), int(b.sum())
    n_same = int(np.sum(a == b))
    n_flip = int(n - n_same)
    sa, sb = float(a.std(ddof=0)), float(b.std(ddof=0))
    if sa > 0.0 and sb > 0.0:
        rho = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    else:
        rho = 1.0 if n_flip == 0 else 0.0
    return {
        "n": int(n),
        "k1": k1,
        "k2": k2,
        "rate1": k1 / n,
        "rate2": k2 / n,
        "rate_diff": (k2 - k1) / n,
        "n_same": n_same,
        "same_rate": n_same / n,
        "n_flip": n_flip,
        "flip_rate": n_flip / n,
        "rho": rho,
        "one_minus_rho": 1.0 - rho,
    }


def extract_active_sequences(episodes: list, dec_log: list, n_env: int = N_ENV) -> list[list[int]]:
    """Reconstruct ordered per-episode binary gate sequences (strictly 16 * m < episode_length)."""
    by_batch = {}
    for row in dec_log:
        b = int(row["batch"])
        by_batch.setdefault(b, []).append((int(row["m"]), row["on"]))
    for b in by_batch:
        by_batch[b].sort(key=lambda x: x[0])

    seqs = []
    for idx, ep in enumerate(episodes):
        bi, slot = divmod(idx, n_env)
        L = int(ep["length"])
        seq = []
        for m, on_vec in by_batch.get(bi, ()):
            if CHUNK_STEPS * m < L:
                seq.append(1 if bool(on_vec[slot]) else 0)
        seqs.append(seq)
    return seqs


def estimate_markov_target(ep_dec_pairs: list[tuple[list, list]], inner_ids: set[int] | None = None,
                           outer_ids: set[int] | None = None) -> dict:
    """Estimate exact stationary 2-state Markov parameters matching marginal p_on and lag-1 correlation rho."""
    on_k = dec_n = 0
    in_on = in_n = out_on = out_n = 0
    n11 = n10 = n01 = n00 = 0

    for episodes, dec_log in ep_dec_pairs:
        seqs = extract_active_sequences(episodes, dec_log)
        for ep, seq in zip(episodes, seqs):
            cid = int(ep["cond"])
            s_on = sum(seq)
            s_n = len(seq)
            on_k += s_on
            dec_n += s_n
            if inner_ids is not None and cid in inner_ids:
                in_on += s_on
                in_n += s_n
            elif outer_ids is not None and cid in outer_ids:
                out_on += s_on
                out_n += s_n
            for prev, nxt in zip(seq, seq[1:]):
                if prev == 1 and nxt == 1:
                    n11 += 1
                elif prev == 1 and nxt == 0:
                    n10 += 1
                elif prev == 0 and nxt == 1:
                    n01 += 1
                else:
                    n00 += 1

    if dec_n == 0:
        raise ValueError("Zero active decisions found when estimating Markov target")
    p_on = on_k / dec_n
    n1x = n11 + n10
    n0x = n01 + n00
    p11_raw = (n11 / n1x) if n1x > 0 else None
    p01_raw = (n01 / n0x) if n0x > 0 else None

    if p11_raw is None or p01_raw is None or p_on <= 0.0 or p_on >= 1.0:
        rho_raw = 0.0
        rho = 0.0
    else:
        rho_raw = p11_raw - p01_raw
        if abs(rho_raw) < RHO_MIN_ACTIVE:
            rho = 0.0
        else:
            rho = float(np.clip(rho_raw, 0.0, RHO_MAX_CLIP))

    p_init = float(p_on)
    p11_star = float(p_on + rho * (1.0 - p_on))
    p01_star = float(p_on * (1.0 - rho))

    # Strict mathematical invariant checks (< 1e-12)
    assert 0.0 <= p_init <= 1.0 and 0.0 <= p11_star <= 1.0 and 0.0 <= p01_star <= 1.0
    assert abs(p_on * p11_star + (1.0 - p_on) * p01_star - p_on) < 1e-12, "stationary marginal invariant violated"
    assert abs((p11_star - p01_star) - rho) < 1e-12, "lag-1 autocorrelation invariant violated"

    mean_on_run = (1.0 / (1.0 - p11_star)) if p11_star < 1.0 else None
    mean_off_run = (1.0 / p01_star) if p01_star > 0.0 else None

    return {
        "on_k": int(on_k),
        "dec_n": int(dec_n),
        "p_on": float(p_on),
        "p_on_inner": (in_on / in_n) if in_n > 0 else None,
        "p_on_outer": (out_on / out_n) if out_n > 0 else None,
        "n_pairs": int(n11 + n10 + n01 + n00),
        "transitions": {"n11": int(n11), "n10": int(n10), "n01": int(n01), "n00": int(n00)},
        "P11_raw": None if p11_raw is None else float(p11_raw),
        "P01_raw": None if p01_raw is None else float(p01_raw),
        "rho_raw": float(rho_raw),
        "rho": float(rho),
        "p_init": p_init,
        "P11_star": p11_star,
        "P01_star": p01_star,
        "mean_on_run": None if mean_on_run is None else float(mean_on_run),
        "mean_off_run": None if mean_off_run is None else float(mean_off_run),
        "alpha_fixed_scale": float(p_on * ALPHA_RES),
    }


def sample_markov_sequence(seed: int, cond_id: int, n_steps: int, p_init: float, p11_star: float, p01_star: float) -> np.ndarray:
    """Independent deterministic RNG stream [seed, cond_id, 6040] for exact stationary 2-state Markov gate."""
    rng = np.random.default_rng([int(seed), int(cond_id), MARKOV_SEED_TAG])
    u = rng.random(int(n_steps))
    seq = np.zeros(int(n_steps), dtype=bool)
    if n_steps == 0:
        return seq
    seq[0] = bool(u[0] < p_init)
    for m in range(1, n_steps):
        p = p11_star if seq[m - 1] else p01_star
        seq[m] = bool(u[m] < p)
    return seq


# ---------------- End-to-End 25-Shard Loader & Analyzer ----------------

def _load_shard_status(shard_dir: Path, expect_det: bool, expect_csha: str) -> dict:
    st_p = shard_dir / "status.json"
    assert st_p.is_file(), f"Missing status.json: {st_p}"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    assert st.get("stopped") == "complete", f"{shard_dir}: stopped={st.get('stopped')!r}"
    assert int(st.get("termination_mismatch", -1)) == 0, f"{shard_dir}: mismatch={st.get('termination_mismatch')}"
    assert bool(st.get("enable_enhanced_determinism")) is bool(expect_det), f"{shard_dir}: det flag mismatch"
    assert (st.get("conds") or {}).get("sha256") == expect_csha, f"{shard_dir}: conds sha256 mismatch"
    return st


def _load_eval_outcomes(eval_json: Path, expected_ids: list[int]) -> tuple[list[dict], np.ndarray]:
    doc = json.loads(eval_json.read_text(encoding="utf-8"))
    eps = doc["episodes"]
    assert [int(e["cond"]) for e in eps] == expected_ids, f"{eval_json}: cond id order mismatch"
    y = np.array([1 if e["outcome"] == "strict" else 0 for e in eps], dtype=np.int32)
    return eps, y


def analyze(run_root: Path, probe_path: Path, out_json: Path, targets_out: Path,
            expected_probe_sha: str | None = PROBE_SHA_PINNED) -> tuple[dict, dict]:
    probe_sha = sha256_file(probe_path)
    if expected_probe_sha is not None:
        assert probe_sha == expected_probe_sha, f"Probe sha mismatch: {probe_sha} != {expected_probe_sha}"
    pdoc = json.loads(probe_path.read_text(encoding="utf-8"))
    conds = pdoc["conditions"]
    ids = [int(c["id"]) for c in conds]
    inner_mask = np.array([c["zone"] == "inner" for c in conds], dtype=bool)
    outer_mask = np.array([c["zone"] == "outer" for c in conds], dtype=bool)
    inner_ids = {int(c["id"]) for c in conds if c["zone"] == "inner"}
    outer_ids = {int(c["id"]) for c in conds if c["zone"] == "outer"}

    # 1. D_s1..5 x k=2 (enhanced_det=False)
    d_rates = {
        mode: {z: np.zeros((5, 2), dtype=np.float64) for z in ("all", "inner", "outer")}
        for mode in ("always_on", "lcb05", "diff")
    }
    d_flips = {"always_on": [], "lcb05": []}
    d_walls = []
    markov_targets = {}
    d_s4_false = {}

    for si, s in enumerate(range(1, 6)):
        ep_dec_lcb = []
        ys = {"always_on": [], "lcb05": []}
        for ri, rep in enumerate((1, 2)):
            sd = run_root / f"d_rep/D_s{s}_r{rep}"
            st = _load_shard_status(sd, False, probe_sha)
            d_walls.append(float(st["wall_s"]))
            for mode, mdir in (("always_on", "stoch_always_on"), ("lcb05", "stoch_lcb05")):
                eps, y = _load_eval_outcomes(sd / mdir / "eval/eval_00300032.json", ids)
                ys[mode].append(y)
                d_rates[mode]["all"][si, ri] = float(y.mean())
                d_rates[mode]["inner"][si, ri] = float(y[inner_mask].mean())
                d_rates[mode]["outer"][si, ri] = float(y[outer_mask].mean())
                if mode == "lcb05":
                    dl = json.loads((sd / mdir / "dec_log.json").read_text(encoding="utf-8"))
                    ep_dec_lcb.append((eps, dl))
            for z in ("all", "inner", "outer"):
                d_rates["diff"][z][si, ri] = d_rates["lcb05"][z][si, ri] - d_rates["always_on"][z][si, ri]
        for mode in ("always_on", "lcb05"):
            d_flips[mode].append({"seed": s, **pair_flip_and_corr(ys[mode][0], ys[mode][1])})
        if s == 4:
            d_s4_false = {"ys": ys, "diffs": [float((ys["lcb05"][r] - ys["always_on"][r]).mean()) for r in (0, 1)]}
        markov_targets[f"D_s{s}"] = {
            "arm": "D",
            "seed": s,
            "source_reps": 2,
            **estimate_markov_target(ep_dec_lcb, inner_ids, outer_ids),
        }

    anova = {
        mode: {z: oneway_random_effects_anova(d_rates[mode][z]) for z in ("all", "inner", "outer")}
        for mode in ("always_on", "lcb05", "diff")
    }

    # 2. C_s1..5 x k=1 (enhanced_det=False) -> Markov targets
    c_summary = {}
    for s in range(1, 6):
        sd = run_root / f"c_once/C_s{s}"
        _load_shard_status(sd, False, probe_sha)
        eps, y = _load_eval_outcomes(sd / "stoch_lcb05/eval/eval_00300032.json", ids)
        dl = json.loads((sd / "stoch_lcb05/dec_log.json").read_text(encoding="utf-8"))
        mt = estimate_markov_target([(eps, dl)], inner_ids, outer_ids)
        markov_targets[f"C_s{s}"] = {"arm": "C", "seed": s, "source_reps": 1, **mt}
        c_summary[f"C_s{s}"] = {"k": int(y.sum()), "n": int(len(y)), "rate": float(y.mean()), "p_on": mt["p_on"], "rho": mt["rho"]}

    # 3. Part I det replicates: A_s1 & B600_s1 x k=3 (enhanced_det=False)
    p1_rep = {}
    a_s1_false = None
    for arm in ("A", "B600"):
        ys, walls = [], []
        for rep in (1, 2, 3):
            sd = run_root / f"part1_rep/{arm}_s1_r{rep}"
            st = _load_shard_status(sd, False, probe_sha)
            walls.append(float(st["wall_s"]))
            _, y = _load_eval_outcomes(sd / "p600k/eval/eval_00600064.json", ids)
            ys.append(y)
        pairs = [{"pair": f"r{i+1}_r{j+1}", **pair_flip_and_corr(ys[i], ys[j])} for i, j in combinations(range(3), 2)]
        rates = [float(y.mean()) for y in ys]
        p1_rep[f"{arm}_s1"] = {
            "rates": rates,
            "mean_rate": float(np.mean(rates)),
            "sd_eval": float(np.std(rates, ddof=1)),
            "mean_wall_s": float(np.mean(walls)),
            "pairs": pairs,
            "mean_flip_rate": float(np.mean([p["flip_rate"] for p in pairs])),
            "mean_rho": float(np.mean([p["rho"] for p in pairs])),
            "mean_one_minus_rho": float(np.mean([p["one_minus_rho"] for p in pairs])),
        }
        if arm == "A":
            a_s1_false = p1_rep["A_s1"]

    # 4. Enhanced determinism = True smoke: A_s1 x k=2 & D_s4 x k=2
    a_true_ys, a_true_walls = [], []
    for rep in (1, 2):
        sd = run_root / f"det_true/A_s1_r{rep}"
        st = _load_shard_status(sd, True, probe_sha)
        a_true_walls.append(float(st["wall_s"]))
        _, y = _load_eval_outcomes(sd / "p600k/eval/eval_00600064.json", ids)
        a_true_ys.append(y)
    a_true_pair = pair_flip_and_corr(a_true_ys[0], a_true_ys[1])
    a_true_rates = [float(y.mean()) for y in a_true_ys]

    d4_true_ys = {"always_on": [], "lcb05": []}
    d4_true_walls = []
    for rep in (1, 2):
        sd = run_root / f"det_true/D_s4_r{rep}"
        st = _load_shard_status(sd, True, probe_sha)
        d4_true_walls.append(float(st["wall_s"]))
        for mode, mdir in (("always_on", "stoch_always_on"), ("lcb05", "stoch_lcb05")):
            _, y = _load_eval_outcomes(sd / mdir / "eval/eval_00300032.json", ids)
            d4_true_ys[mode].append(y)
    d4_true_diffs = [float((d4_true_ys["lcb05"][r] - d4_true_ys["always_on"][r]).mean()) for r in (0, 1)]
    d4_false_sd = float(np.std(d_s4_false["diffs"], ddof=1))
    d4_true_sd = float(np.std(d4_true_diffs, ddof=1))

    det_true_cmp = {
        "caveat": "Smoke-level comparison only (detectable mean drift >= ~5 pp); formal test3 stays enable_enhanced_determinism=False.",
        "A_s1": {
            "true_rates": a_true_rates,
            "true_mean_rate": float(np.mean(a_true_rates)),
            "false_mean_rate": a_s1_false["mean_rate"],
            "mean_drift_true_minus_false": float(np.mean(a_true_rates) - a_s1_false["mean_rate"]),
            "true_pair": a_true_pair,
            "false_mean_flip_rate": a_s1_false["mean_flip_rate"],
            "wall_ratio_true_over_false": float(np.mean(a_true_walls) / a_s1_false["mean_wall_s"]),
        },
        "D_s4": {
            "always_on_true_pair": pair_flip_and_corr(d4_true_ys["always_on"][0], d4_true_ys["always_on"][1]),
            "lcb05_true_pair": pair_flip_and_corr(d4_true_ys["lcb05"][0], d4_true_ys["lcb05"][1]),
            "always_on_false_pair": d_flips["always_on"][3],
            "lcb05_false_pair": d_flips["lcb05"][3],
            "paired_diff_true": d4_true_diffs,
            "paired_diff_false": d_s4_false["diffs"],
            "paired_diff_sd_true": d4_true_sd,
            "paired_diff_sd_false": d4_false_sd,
            "mean_wall_s_true": float(np.mean(d4_true_walls)),
            "mean_wall_s_false_all_D": float(np.mean(d_walls)),
        },
    }

    # Aggregate 1 - rho noise summary across checkpoints (never mixing raw pp directly)
    all_one_minus_rho = (
        [x["one_minus_rho"] for x in d_flips["always_on"]]
        + [x["one_minus_rho"] for x in d_flips["lcb05"]]
        + [p1_rep["A_s1"]["mean_one_minus_rho"], p1_rep["B600_s1"]["mean_one_minus_rho"]]
    )

    targets_doc = {
        "what": "Study 6 frozen stationary 2-state Markov gate & fixed-scale targets estimated on f5b_probe_n240 (0 test3 touch)",
        "probe_path": str(probe_path.relative_to(ROOT)) if probe_path.is_relative_to(ROOT) else str(probe_path),
        "probe_sha256": probe_sha,
        "markov_rng_tag": MARKOV_SEED_TAG,
        "alpha_res_base": ALPHA_RES,
        "rho_min_active": RHO_MIN_ACTIVE,
        "rho_max_clip": RHO_MAX_CLIP,
        "test3_drift_alert_tol": TEST3_DRIFT_ALERT_TOL,
        "targets": markov_targets,
    }
    analysis_doc = {
        "what": "Study 6 Module 6B (probe_det) PhysX variance decomposition (5x2 ANOVA ICC), 1-rho scale, det=True smoke, and Markov calibration",
        "probe_sha256": probe_sha,
        "d_anova_5x2": anova,
        "d_replicates_flips": d_flips,
        "c_once_summary": c_summary,
        "part1_replicates_false": p1_rep,
        "cross_ckpt_one_minus_rho_summary": {
            "values": all_one_minus_rho,
            "mean": float(np.mean(all_one_minus_rho)),
            "min": float(np.min(all_one_minus_rho)),
            "max": float(np.max(all_one_minus_rho)),
        },
        "enhanced_determinism_true_vs_false": det_true_cmp,
    }

    targets_out.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    targets_out.write_text(json.dumps(targets_doc, indent=2) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(analysis_doc, indent=2) + "\n", encoding="utf-8")
    print(f"analyze_s6b ok: targets={targets_out} (sha256={sha256_file(targets_out)[:12]}), analysis={out_json}")
    return analysis_doc, targets_doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 Module 6B pure-CPU analyzer.")
    ap.add_argument("--run_root", default="runs/study6/probe_det")
    ap.add_argument("--probe", default=PROBE_REL)
    ap.add_argument("--out", default="runs/study6/probe_det/analysis_s6b.json")
    ap.add_argument("--targets_out", default="results/study6/probe_det/markov_targets_s6.json")
    a = ap.parse_args(argv)
    probe_p = Path(a.probe) if Path(a.probe).is_absolute() else (ROOT / a.probe)
    rr = Path(a.run_root) if Path(a.run_root).is_absolute() else (ROOT / a.run_root)
    out_p = Path(a.out) if Path(a.out).is_absolute() else (ROOT / a.out)
    tgt_p = Path(a.targets_out) if Path(a.targets_out).is_absolute() else (ROOT / a.targets_out)
    analyze(rr, probe_p, out_p, tgt_p)


if __name__ == "__main__":
    main()
