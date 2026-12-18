"""Study 5 module 2a_v2: the pure part (CPU, no Isaac). Ruling reviews/S5_2a_selfcheck_ruling_20261206.md sections 2A-2C;
design draft DESIGN_2a_v2.md. Mid-episode restore is dropped (self-check stop, commit bf5931a0): every episode runs in the
unmodified F5B env from its own reset. results/study5/critic_probe/cp_core.py (committed, unchanged) is imported for the
pins, a_matrix's batch layout, passes / grid / loso_cv, the returns and the metrics.
  2A calib    t* ~ U{0..36} and the coin Z from per-episode fixed streams (t_star, coin); b_soft; the A_hat estimators;
              the four integrity checks; Q calibration, the calibration slope (stratified bootstrap 10,000, per seed, LOSO),
              binned calibration, the descriptive 12-rule single-decision U_vs_always_on (ratio and HT versions)
  2B grid     the 7 frozen arms' pass logic (arm_pass), per (condition, seed) actor streams, per-arm summaries, the
              pre-registered selection rule (select_rule), the probe-set pin check (probe_conds)
  2C verdict  the four locked criteria (verdict_2c), with the 240-condition cluster bootstrap of criterion 2
usage (repo root, CPU): CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <lerobot_so101 python> \
    results/study5/critic_probe_v2/cp2_core.py check_pins | check_calib | select | check_probe | analyze
"""
import hashlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study5/common"))
import s5_guard  # noqa: E402

if __name__ == "__main__":
    s5_guard.install()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
import cp_core as C  # noqa: E402  (committed module 2a v1 code, unchanged)
from f5b_env import CELLS, cell_of  # noqa: E402  (pure python; cp_core put gate1b_v3 on sys.path)

OUT = ROOT / "runs/study5/critic_probe_v2"
D_REL = "results/study5/critic_probe_v2"
SEEDS = C.SEEDS
N_DEC = 37                       # decision indices 0..36 of a 592-step episode
EP_PER_SEED = 1200               # 3 D seeds x 1,200 = 3,600 episodes
CALIB_ENV_SEED = {1: 5211, 2: 5212, 3: 5213}
GRID_ENV_SEED, CONFIRM_ENV_SEED = 5221, 5222
T_SEED, Z_SEED, GRID_SEED, CALIB_GEN_SEED = 2026120611, 2026120612, 2026120613, 2026120615
BOOT, BOOT_SEED = 10000, 2026120614
P_MIN, REL_TOL = 0.01, 0.05      # integrity checks 1 and 2
MIN_PASS = 0.25
C2_Q, C2_MIN_DIFF, C3_Q = 0.05, 0.03, 0.025
ARMS = ("always_on", "off", "D_mean", "D_lcb05", "D_lcb10", "D_vote8", "W_mean")
FILTER_ARMS = ARMS[2:]           # the fixed tie-break order of the selection rule
MODES = ("stoch", "det")
PROBE = f"{D_REL}/f5b_probe_n240.json"
PROBE_SHA_FILE = f"{D_REL}/f5b_probe_frozen_sha256.json"   # the freeze's {basename: sha256}
PROBE_PIN = f"{D_REL}/probe_pin.json"                       # {"sha256": <64 hex>}, written by the conductor after the freeze
TEST_OUTPUT = HERE / "test_cp2_output.txt"


# ---------------- 2A: streams and estimators ----------------
def t_star(seed, ep):
    """target decision index of episode ep (start order) of seed: uniform on {0..36}, drawn before the episode from a
    stream that sees nothing of the trajectory."""
    return int(np.random.default_rng([T_SEED, seed, ep]).integers(N_DEC))


def coin(seed, ep):
    """fair coin Z of episode ep: 1 = execute a_r, 0 = execute 0 (decision t* only); its own independent stream."""
    return int(np.random.default_rng([Z_SEED, seed, ep]).integers(2))


def q_triplet(critic, feat, low, priv, stage, a_r, actor):
    """(Q(s, a_r), Q(s, 0), Q(s, det_mean)) [10, N] from exactly cp_core.a_matrix's batch (so q - q0 == its A bitwise)."""
    N = len(a_r)
    f = feat.to(torch.bfloat16).float()
    low_c = torch.cat([low, priv, F.one_hot(stage.long(), C.N_STAGES).float()], 1)
    with torch.no_grad():
        det = C.det_mean(actor, feat, low)
        return critic(f.repeat(3, 1), low_c.repeat(3, 1), torch.cat([a_r, torch.zeros_like(a_r), det])).split(N, 1)


def b_soft(q_ar, q0):
    """control-variate baseline 0.5 (Q_mean(s, a_r) + Q_mean(s, 0)): pre-coin information only."""
    return 0.5 * (float(np.mean(q_ar)) + float(np.mean(q0)))


def a_hats(z, g_soft, g_hard, success, b):
    """(A_hat_soft, A_hat_hard, A_hat_succ), the ruling's formulas: sign = 2 (2Z - 1); E[sign (Y - c) | s, a_r] =
    E[Y | Z=1] - E[Y | Z=0] for any c fixed before the coin, so all three are unbiased; c = b (soft / hard), 0.5 b (succ)."""
    s = 2 * (2 * z - 1)
    return s * (g_soft - b), s * (g_hard - b), s * (success - 0.5 * b)


# ---------------- 2A: integrity checks ----------------
def binom_two_sided_p(k, n):
    """exact two-sided binomial test, p = 0.5 (sum of the pmf values <= pmf(k), as scipy.stats.binomtest)."""
    if n == 0:
        return 1.0
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(n + 1)]
    ref = lp[k] + 1e-7  # log(1 + 1e-7): scipy's relative tolerance on pmf(k)
    return min(1.0, sum(math.exp(v) for v in lp if v <= ref))


def chi2_sf_even(x, df):
    """upper tail of chi-square with an even df: exp(-x/2) sum_{i < df/2} (x/2)^i / i!."""
    assert df % 2 == 0
    h = x / 2
    return min(1.0, math.exp(-h) * sum(h ** i / math.factorial(i) for i in range(df // 2)))


REQUIRED = ("Z", "G_soft", "G_hard", "success", "b_soft", "A_D", "A_W", "QD_ar", "QD_0")


def integrity(rows, statuses, test_text, n_seed=EP_PER_SEED):
    """the four hard checks of ruling 2A on the calib rows of all seeds. -> {"items", "values", "pass"}."""
    reached = [r for r in rows if r["reached"]]
    z = [r["Z"] for r in reached]
    p_z = binom_two_sided_p(sum(z), len(z))
    cnt = np.bincount([r["tstar"] for r in rows], minlength=N_DEC) if rows else np.zeros(N_DEC)
    e = len(rows) / N_DEC if rows else 1.0
    chi2 = float(((cnt - e) ** 2 / e).sum())
    p_t = chi2_sf_even(chi2, N_DEC - 1)
    frac = len(reached) / len(rows) if rows else 0.0
    want = float(np.mean([r["T_ep"] for r in rows])) / N_DEC if rows else 1.0
    rel = abs(frac - want) / want
    keys = sorted((r["seed"], r["ep"]) for r in rows)
    exact = keys == [(s, e) for s in SEEDS for e in range(n_seed)]
    finite = all(np.isfinite(np.asarray(r[k], float)).all() for r in reached for k in REQUIRED)
    items = {"1_z_balance": p_z > P_MIN, "2_tstar_uniform": p_t > P_MIN, "2_reach_rate": rel <= REL_TOL,
             "3_timeout_test": bool(re.search(r"^timeout ok", test_text, re.M)) and "TESTS PASSED" in test_text,
             "4_rows_exact": exact and finite and len(statuses) == len(SEEDS) and all(s == "complete" for s in statuses)}
    return {"items": items, "pass": all(items.values()),
            "values": {"n_rows": len(rows), "n_reached": len(reached), "z_ones": sum(z), "p_z": p_z, "chi2_tstar": chi2,
                       "p_tstar": p_t, "reach_frac": frac, "mean_T_over_37": want, "reach_rel_diff": rel}}


# ---------------- 2A: calibration ----------------
def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    v = ((x - x.mean()) ** 2).sum()
    return float(((x - x.mean()) * (y - y.mean())).sum() / v) if v > 0 else float("nan")


def boot(fn, strata, b=BOOT, seed=BOOT_SEED, q=(0.025, 0.975)):
    """stratified bootstrap (resample rows within each stratum) of fn(index array) -> (point, [quantiles])."""
    strata = np.asarray(strata)
    groups = [np.nonzero(strata == s)[0] for s in sorted(set(strata.tolist()))]
    rng = np.random.default_rng(seed)
    vals = np.array([fn(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(b)])
    vals = vals[np.isfinite(vals)]
    allidx = np.concatenate(groups)
    return float(fn(allidx)), [float(np.quantile(vals, qq)) if len(vals) else float("nan") for qq in q]


def slope_block(x, y, seed_of, b=BOOT):
    """pooled slope + 0.95 interval (q 0.025 / 0.975), per seed, and LOSO (each pair of seeds, the third left out)."""
    x, y, seed_of = np.asarray(x, float), np.asarray(y, float), np.asarray(seed_of)
    f = lambda i: slope(x[i], y[i])  # noqa: E731
    pt, ci = boot(f, seed_of, b)
    out = {"slope": pt, "ci95": ci, "n": len(x), "per_seed": {}, "loso": []}
    for s in sorted(set(seed_of.tolist())):
        m = np.nonzero(seed_of == s)[0]
        p, c = boot(lambda i: f(m[i]), np.zeros(len(m)), b)
        out["per_seed"][f"D_s{s}"] = {"slope": p, "ci95": c, "n": len(m)}
        keep = np.nonzero(seed_of != s)[0]
        p, c = boot(lambda i: f(keep[i]), seed_of[keep], b)
        out["loso"].append({"held_out": f"D_s{s}", "slope": p, "ci95": c, "n": len(keep), "held_out_slope": f(m)})
    return out


def mean_ci(y, strata, b=BOOT):
    y = np.asarray(y, float)
    if not len(y):
        return {"n": 0, "mean": None, "ci95": None}
    p, c = boot(lambda i: float(y[i].mean()), strata, b)
    return {"n": len(y), "mean": p, "ci95": c}


def calib_metrics(R, n_episodes, b=BOOT):
    """R: the reached rows (dicts of 2A). -> Q calibration, slopes, bins, the 12-rule table."""
    seed = np.array([r["seed"] for r in R])
    zone = np.array([r["zone"] for r in R])
    z = np.array([r["Z"] for r in R])
    hs = np.array([a_hats(r["Z"], r["G_soft"], r["G_hard"], r["success"], r["b_soft"]) for r in R])
    gs = np.array([r["G_soft"] for r in R])
    q_exec = np.array([np.mean(r["QD_ar"]) if r["Z"] else np.mean(r["QD_0"]) for r in R])
    AD, AW = np.array([r["A_D"] for r in R]), np.array([r["A_W"] for r in R])

    def qcal(m):
        return {"n": int(m.sum()), "pearson": C.wpearson(q_exec[m], gs[m]), "spearman": C.spearman(q_exec[m], gs[m]),
                "bias_mean": float((q_exec[m] - gs[m]).mean()), "rmse": float(np.sqrt(((q_exec[m] - gs[m]) ** 2).mean()))}
    out = {"n_reached": len(R), "z_ones": int(z.sum()),
           "q_calibration": {"all": qcal(np.ones(len(R), bool)), **{zz: qcal(zone == zz) for zz in ("inner", "outer")}}}
    for name, A in (("D", AD), ("W", AW)):
        am = A.mean(1)
        out[f"slope_{name}"] = {t: slope_block(am, hs[:, j], seed, b) for j, t in enumerate(("soft", "hard", "succ"))}
        qs = np.quantile(am, [0.25, 0.5, 0.75])
        quart = np.searchsorted(qs, am, side="right")
        bins = {"A_mean<=0": am <= 0, "A_mean>0": am > 0, **{f"quartile{i}": quart == i for i in range(4)},
                "inner": zone == "inner", "outer": zone == "outer"}
        out[f"bins_{name}"] = {k: {t: mean_ci(hs[m, j], seed[m], b) for j, t in enumerate(("soft", "hard", "succ"))}
                               for k, m in bins.items()}
    rows = C.grid({"D": AD, "W": AW}, hs[:, 0], hs[:, 2], np.ones(len(R)))
    for row in rows:  # HT version: per-episode sum over decisions = 37 x mean over ALL episodes of reached (pass - 1) A_hat
        p = C.passes({"D": AD, "W": AW}[row["critic"]], row["rule"])
        row["U_vs_always_on_HT_per_episode"] = float(N_DEC * ((p - 1) * hs[:, 0]).sum() / n_episodes)
    out["rules12"] = {"label": "descriptive", "rows": rows,
                      "loso": C.loso_cv({"D": AD, "W": AW}, hs[:, 0], hs[:, 2], np.ones(len(R)), [f"D_s{s}" for s in seed])}
    return out


# ---------------- 2B: arms, streams, summaries, selection ----------------
def arm_pass(AD, AW):
    """AD / AW [N, 10] (A_i of the D@300k and W@50k critics on the sampled or deterministic a_r) -> {arm: bool [N]}."""
    n = len(AD)
    return {"always_on": np.ones(n, bool), "off": np.zeros(n, bool), "D_mean": C.passes(AD, "mean"),
            "D_lcb05": C.passes(AD, "lcb_0.5"), "D_lcb10": C.passes(AD, "lcb_1.0"), "D_vote8": C.passes(AD, "vote8"),
            "W_mean": C.passes(AW, "mean")}


def grid_generators(cond_ids, seed, n_env=16):
    """one CPU generator per env for a batch: the stream of (condition, seed) (the same in every arm and mode, so arms are
    paired); envs without a condition get their own dummy stream."""
    ids = list(cond_ids) + [f"pad{j}" for j in range(len(cond_ids), n_env)]
    sd = lambda c: int.from_bytes(hashlib.sha256(f"{GRID_SEED}:{c}:{seed}".encode()).digest()[:8], "little") >> 1  # noqa: E731
    return [torch.Generator().manual_seed(sd(c)) for c in ids]


def arm_summary(episodes, dec_log, alpha, n_env=16):
    """one evaluation (mode, arm, seed): episodes = the frozen evaluate's records (condition order); dec_log = one entry per
    decision {"batch", "m", "on", "pass" {arm: list}, "logp" list | None}, lists over the batch's conditions. A decision is
    counted iff the episode was still running at it (16 m < length). G_hard = gamma^(L-1) + gamma^L on strict success;
    G_soft adds the -alpha log pi of the decisions after the first (stochastic mode)."""
    per = []
    for j, e in enumerate(episodes):
        bi, jj = divmod(j, n_env)
        L, succ = e["length"], e["outcome"] == "strict"
        decs = [d for d in dec_log if d["batch"] == bi and 16 * d["m"] < L]
        ent = [(16 * d["m"], d["logp"][jj]) for d in decs if d["m"] >= 1 and d["logp"] is not None]
        hard, soft = C.rollout_return(succ, L, ent, alpha)
        per.append({"cond": e["cond"], "outcome": e["outcome"], "length": L, "success": int(succ), "G_hard": hard, "G_soft": soft,
                    "on_k": sum(bool(d["on"][jj]) for d in decs), "dec_n": len(decs),
                    "pass_k": {a: sum(bool(d["pass"][a][jj]) for d in decs) for a in ARMS}})
    n = sum(p["dec_n"] for p in per)
    return {"per_cond": per, "k": sum(p["success"] for p in per), "n": len(per), "on_k": sum(p["on_k"] for p in per),
            "dec_n": n, "g_soft_mean": float(np.mean([p["G_soft"] for p in per])),
            "g_hard_mean": float(np.mean([p["G_hard"] for p in per]))}


def pooled(summ, mode, arm):
    """{k, n, on_k, dec_n, g_soft_mean, g_hard_mean} over the seeds of summ[(mode, arm, seed)]."""
    xs = [v for (m, a, _), v in summ.items() if (m, a) == (mode, arm)]
    w = [x["n"] for x in xs]
    return {"k": sum(x["k"] for x in xs), "n": sum(w), "on_k": sum(x["on_k"] for x in xs), "dec_n": sum(x["dec_n"] for x in xs),
            "g_soft_mean": float(np.average([x["g_soft_mean"] for x in xs], weights=w)),
            "g_hard_mean": float(np.average([x["g_hard_mean"] for x in xs], weights=w))}


def select_rule(summ):
    """the pre-registered rule (ruling 2B): among the stoch filter arms with pooled pass share on_k / dec_n >= 0.25, the
    highest pooled strict k/360; ties -> higher mean G_soft, then FILTER_ARMS order. None eligible -> D_mean, flagged.
    Also the descriptive det extra arm: the det filter arm with the highest pooled k among those above det always_on
    (ties: mean G_hard, then order), or None."""
    P = {a: pooled(summ, "stoch", a) for a in FILTER_ARMS}
    ok = [a for a in FILTER_ARMS if P[a]["dec_n"] and P[a]["on_k"] / P[a]["dec_n"] >= MIN_PASS]
    if ok:
        cand = sorted(ok, key=lambda a: (-P[a]["k"], -P[a]["g_soft_mean"], FILTER_ARMS.index(a)))[0]
    else:
        cand = "D_mean"
    out = {"candidate": cand, "no_eligible_rule": not ok, "eligible": ok, "stoch": P,
           "stoch_anchor": {a: pooled(summ, "stoch", a) for a in ("always_on", "off")}}
    if any(m == "det" for m, _, _ in summ):
        Pd = {a: pooled(summ, "det", a) for a in ARMS}
        above = [a for a in FILTER_ARMS if Pd[a]["k"] > Pd["always_on"]["k"]]
        out["det"] = Pd
        out["det_extra"] = sorted(above, key=lambda a: (-Pd[a]["k"], -Pd[a]["g_hard_mean"], FILTER_ARMS.index(a)))[0] if above else None
    return out


def probe_conds(root=ROOT):
    """-> (conditions, path, sha256) of f5b_probe_n240; refused unless probe_pin.json is exactly {"sha256": <64 hex>}, the
    live file's sha256 equals it and the freeze's sha file entry, the file is 0o444, 240 conditions in id order, cell /
    zone = cup_x's, 24 per cell, 72 inner + 168 outer."""
    pin = Path(root, PROBE_PIN)
    assert pin.is_file(), f"{PROBE_PIN}: missing (written by the conductor after the freeze)"
    d = json.loads(pin.read_text())
    assert isinstance(d, dict) and set(d) == {"sha256"} and isinstance(d["sha256"], str) and \
        re.fullmatch(r"[0-9a-f]{64}", d["sha256"]), f"{PROBE_PIN}: malformed (want exactly {{\"sha256\": <64 hex>}})"
    p = Path(root, PROBE)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o444, f"{PROBE}: not read-only (0o444)"
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    assert h == d["sha256"], f"{PROBE}: sha256 differs from {PROBE_PIN}"
    assert json.loads(Path(root, PROBE_SHA_FILE).read_text()).get(Path(PROBE).name) == h, f"{PROBE_SHA_FILE}: entry differs"
    conds = json.loads(raw)["conditions"]
    ids = [c["id"] for c in conds]
    assert len(conds) == 240 and all(a < b for a, b in zip(ids, ids[1:])), f"{PROBE}: not 240 conditions in id order"
    bad = [c["id"] for c in conds if c["cell"] != cell_of(c["cup_x"]) or c["zone"] != CELLS[c["cell"]][3]]
    assert not bad, f"{PROBE}: cell / zone differs from cup_x for ids {bad}"
    cell, z = [c["cell"] for c in conds], [c["zone"] for c in conds]
    assert all(cell.count(i) == 24 for i in range(10)) and z.count("inner") == 72 and z.count("outer") == 168, \
        f"{PROBE}: not 24 per cell, 72 inner + 168 outer"
    return conds, PROBE, h


# ---------------- 2C ----------------
def cluster_diff(cand, base, b=BOOT, seed=BOOT_SEED, q=C2_Q):
    """cand / base [n_cond, n_seed] strict success (0 / 1), paired by condition and seed -> (point difference, one-sided
    lower bound at q) from resampling conditions (clusters) with replacement."""
    d = (np.asarray(cand, float) - np.asarray(base, float)).mean(1)
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(b)])
    return float(d.mean()), float(np.quantile(bs, q))


def _ok(x, test):
    return x is not None and np.isfinite(x) and test(x)


def verdict_2c(integrity_pass, runs_clean, c2_point, c2_lower, c3_pooled_lower, c3_loso_lowers, rules12_rows):
    """the four locked criteria; an undefined number (None / NaN, e.g. an interval that cannot be computed) fails its item.
    rules12_rows: the calib 12-rule table (criterion 4 = some eligible rule, pass_w >= 0.25, has U_vs_always_on > 0)."""
    items = {"1_integrity": bool(integrity_pass) and bool(runs_clean),
             "2_policy": _ok(c2_lower, lambda v: v > 0) and _ok(c2_point, lambda v: v >= C2_MIN_DIFF),
             "3_mechanism": _ok(c3_pooled_lower, lambda v: v > 0) and len(c3_loso_lowers) == len(SEEDS)
             and all(_ok(v, lambda x: x > 0) for v in c3_loso_lowers),
             "4_not_all_nonpositive": any(r["pass_w"] >= MIN_PASS and r["U_vs_always_on"] > 0 for r in rules12_rows)}
    return {"items": items, "train_D_v2": all(items.values()),
            "values": {"c2_point": c2_point, "c2_lower_q05": c2_lower, "c3_pooled_lower_q025": c3_pooled_lower,
                       "c3_loso_lower_q025": c3_loso_lowers}}


# ---------------- CPU steps of the driver ----------------
def load_calib():
    rows, statuses = [], []
    for s in SEEDS:
        d = OUT / f"calib_s{s}"
        statuses.append(json.loads((d / "status.json").read_text()).get("stopped") if (d / "status.json").exists() else None)
        if (d / "episodes.jsonl").exists():
            rows += [json.loads(x) for x in (d / "episodes.jsonl").read_text().splitlines()]
    return rows, statuses


def cmd_check_calib():
    rows, statuses = load_calib()
    res = integrity(rows, statuses, TEST_OUTPUT.read_text() if TEST_OUTPUT.exists() else "")
    out = OUT / "integrity.json"
    assert not out.exists(), f"{out} exists"
    out.write_text(json.dumps(res, indent=1))
    print("integrity", json.dumps(res["items"]))
    return res["pass"]


def load_runs(job):
    summ, clean = {}, True
    for p in sorted((OUT / job).glob("*_D_s*/arm_summary.json")):
        mode, rest = p.parent.name.split("_", 1)
        arm, seed = rest.rsplit("_D_s", 1)
        x = json.loads(p.read_text())
        summ[(mode, arm, int(seed))] = x
        clean &= x["termination_mismatch"] == 0 and x["n"] == x["n_conds"]
    st = json.loads((OUT / job / "status.json").read_text()) if (OUT / job / "status.json").exists() else {}
    return summ, clean and st.get("stopped") == "complete"


def cmd_select():
    summ, clean = load_runs("grid")
    assert clean and len(summ) == len(MODES) * len(ARMS) * len(SEEDS), "grid: missing, unclean or incomplete evaluations"
    out = OUT / "select/selection.json"
    assert not out.exists(), f"{out} exists"
    sel = select_rule(summ)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sel, indent=1))
    print("candidate", sel["candidate"], "no_eligible_rule", sel["no_eligible_rule"], "det_extra", sel.get("det_extra"))


def study4_agree(per_cond, seed, root=ROOT):
    """det always_on vs study 4's D@300k dev evaluation (runs/study4/gate2/D_s<k>/eval/eval_00300032.json): equal outcomes."""
    s4 = json.loads(Path(root, f"runs/study4/gate2/D_s{seed}/eval/eval_00300032.json").read_text())["episodes"]
    assert [e["cond"] for e in s4] == [p["cond"] for p in per_cond]
    return {"k": sum(a["outcome"] == b["outcome"] for a, b in zip(per_cond, s4)), "n": len(s4)}


def cmd_analyze():
    rows, statuses = load_calib()
    integ = integrity(rows, statuses, TEST_OUTPUT.read_text() if TEST_OUTPUT.exists() else "")
    R = [r for r in rows if r["reached"]]
    cal = calib_metrics(R, len(rows), BOOT)
    grid, g_clean = load_runs("grid")
    sel = select_rule(grid)
    assert sel == json.loads((OUT / "select/selection.json").read_text()), "selection.json differs from a recomputation"
    conf, c_clean = load_runs("confirm")
    cand = sel["candidate"]
    mat = lambda arm: np.array([[p["success"] for p in conf[("stoch", arm, s)]["per_cond"]] for s in SEEDS]).T  # noqa: E731
    c2_point, c2_lower = cluster_diff(mat(cand), mat("always_on"), BOOT)
    crit = "W" if cand.startswith("W") else "D"
    sb = cal[f"slope_{crit}"]["soft"]
    v = verdict_2c(integ["pass"], g_clean and c_clean, c2_point, c2_lower, sb["ci95"][0], [f["ci95"][0] for f in sb["loso"]],
                   cal["rules12"]["rows"])
    res = {"integrity": integ, "calib": cal, "selection": sel,
           "grid_det_always_on_vs_study4": {f"D_s{s}": study4_agree(grid[("det", "always_on", s)]["per_cond"], s) for s in SEEDS},
           "confirm": {"candidate": cand, "critic": crit,
                       "pooled": {f"{m}:{a}": pooled(conf, m, a) for m, a, _ in conf},
                       "candidate_minus_always_on": {"point": c2_point, "lower_q05": c2_lower},
                       "candidate_minus_off": dict(zip(("point", "lower_q05"), cluster_diff(mat(cand), mat("off"), BOOT)))},
           "verdict_2c": v, "label": "A_W is a frozen predictor of the D advantage on D behaviour, not a calibration of W's own Q"}
    out = OUT / "analysis/analysis_v2.json"
    assert not out.exists(), f"{out} exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print("verdict_2c", json.dumps(v["items"]), "train_D_v2", v["train_D_v2"])


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["check_pins"]:
        assert json.loads(C.PINS.read_text()) == C.make_pins(), "ckpt_pins.json differs from the model files"
        print("pins ok")
    elif cmd == ["check_calib"]:
        sys.exit(0 if cmd_check_calib() else 3)
    elif cmd == ["select"]:
        cmd_select()
    elif cmd == ["check_probe"]:
        print("probe ok", probe_conds()[2])
    elif cmd == ["analyze"]:
        cmd_analyze()
    else:
        sys.exit("usage: cp2_core.py check_pins | check_calib | select | check_probe | analyze")
