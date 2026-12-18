"""Study 5 module 2a (critic calibration by paired rollouts + offline filter comparison): the pure part, CPU only, no Isaac.
The user's authorisation reviews/S5_request_20261205.md (transcript line 22103) section 二, phase 1, item 3. Design draft:
results/study5/critic_probe/DESIGN_2a.md. The GPU side is cp_sim.py; this file holds every rule the GPU side and the
analysis share, so the CPU tests (test_cp.py) cover them:
  pins          sha256 of the 9 study 4 model files used (W@50,176 / D@300,032 / S1@300,032, seeds 1-3), cross-checked
                against the committed manifest (ckpt/commits) and study 4's status.json records -> ckpt_pins.json
  a_matrix      A_i = Q_i(s, a_r) - Q_i(s, 0) exactly as dsrl_g2.Stage2Filter._train_gate (same batch layout, bf16 feat)
  sample_with_eps   the frozen sac.Actor sample with an externally given eps (per-env CRN streams)
  returns       the critic's own target: R0, Phi = 0, gamma 0.999 per env step, success = gamma^(n-1) + gamma^n,
                soft = + sum over later decisions gamma^(n_m) * (-alpha log pi)
  select        zone x |A_mean| quartile strata, equal allocation, at most EP_CAP states per episode
  stats         paired A_true, SE, split half, weighted Pearson / sign agreement / AUROC
  filters       the 6 rules x 2 critics grid and the pre-registered choice of ONE rule (D_v2)
  selfcheck     per-instance restore metrics and the pre-registered tolerances
usage (repo root, CPU): CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <lerobot_so101 python> \
    results/study5/critic_probe/cp_core.py pins | check | select | analyze
"""
import hashlib
import json
import math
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

sys.path.insert(0, str(ROOT / "results/study4/gate1b_v3"))
from f5b_env import INNER_MAX, OUTER_MIN  # noqa: E402  (pure python)

# ---- fixed facts of the probed runs (verified in the code; DESIGN_2a.md section 2) ----
GAMMA, CH, SCALE, ALPHA_RES, R_DIM, N_CRIT, N_STAGES = 0.999, 16, 1.5, 0.20, 5, 10, 5
N_ENV, K = 16, 8  # one state per batch: envs 0-7 execute a_r (rollout k = env), envs 8-15 execute 0 (k = env - 8)
STEP = {"W": 50176, "D": 300032, "S1": 300032}
SEEDS = (1, 2, 3)
CKPTS = [f"{a}_s{k}" for a in ("W", "D", "S1") for k in SEEDS]
OUT = ROOT / "runs/study5/critic_probe"
PINS = HERE / "ckpt_pins.json"
# ---- pre-registered design numbers (DESIGN_2a.md sections 3-8) ----
COLLECT_CHUNKS = 160            # decisions per env per checkpoint in the collection job (2,560 rows)
N_BINS, EP_CAP = 4, 2           # |A_mean| quartiles per checkpoint x zone; states per episode at most
PER_CELL = {"D": 8, "W": 3}     # states per (zone, bin) cell: D 64 per seed, W 24 per seed
SELECT_SEED, CRN_SEED = 2026120501, 2026120502
P_FORCE_D, P_WARM_W = 0.10, 0.5  # the training-time behaviour of D (forced coin) and W (episode coin)
LCB_K = (0.25, 0.5, 1.0, 2.0)
VOTE_MIN = 8
MIN_PASS = 0.25                 # a rule must pass at least this weighted share of decisions to be eligible
BOOT, BOOT_SEED = 2000, 2026120503
SELFCHECK = {"warmup_decisions": 4, "rounds": 12, "spacing": 2, "horizon": 3, "rerenders": 3, "min_contact_instances": 8}
TOL = {"exact_max": 1e-5,       # non-contact priv fields and low, right after the restore vs the snapshot
       "parallel_q": 1e-4, "parallel_cup": 1e-4,   # one state in all 16 envs, same targets, chunk 1 (CRN across envs)
       "repeat_q": 1e-4, "repeat_cup": 1e-4,       # replay B vs replay A, chunk 1
       "fid_cup_p95": 2e-3, "fid_cup_max": 1e-2, "fid_q_p95": 1e-2,  # restore vs original, chunk 1 (m, rad)
       "fid_stage_frac": 0.95,                     # stage at chunk end equal
       "jump_cupv_max": 0.02, "jump_qd_p95": 0.2,  # first physics step after the restore vs original (m/s, rad/s)
       "raw_p95": 0.02}                            # VLA raw targets (first 16, rad) after restore + rerenders vs original
# critic_priv fields a restore writes exactly (contact forces are recomputed by PhysX; stages.PRIV layout)
PRIV_NONFORCE = [(0, 28), (36, 38)]  # cup pose / vel, wall, tray, ee, jaw, cup - ee | gripper joint, cup_up_cos


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def zone_of(x):
    return "inner" if x <= INNER_MAX else "outer" if x >= OUTER_MIN else "bridge"


# ---------------- pins ----------------
def _commit(ck, steps):
    man = [json.loads(p.read_text()) for p in sorted(Path(ck, "commits").glob("*.json"))]
    hit = [m for m in man if m["env_steps"] == steps]
    assert len(hit) == 1, f"{ck}: {len(hit)} committed manifests at {steps}"
    return hit[0]


def make_pins(root=ROOT):
    """{name: {path, step, generation, sha256, manifest_sha256_match, study4_record}} of the 9 model files; refused on any
    mismatch. study4_record: the gate-2 status.json field that recorded the same hash (W: D_s<k> fork, S1: D_s<k> stage1;
    D@300k: only the committed manifest, written at save time; see DESIGN_2a.md section 2)."""
    out = {}
    for name in CKPTS:
        arm, k = name.split("_s")
        ck = Path(root, "runs/study4/gate2", name, "ckpt")
        m = _commit(ck, STEP[arm])
        p = ck / f"step_{STEP[arm]:08d}.pt"
        h = sha256(p)
        assert h == m["model"]["sha256"] == sha256(ck / m["model"]["path"]), f"{p}: sha256 differs from its manifest"
        st = json.loads(Path(root, f"runs/study4/gate2/D_s{k}/status.json").read_text())
        rec = {"W": ("runs/study4/gate2/D_s%s/status.json:fork.model_sha256" % k, st["fork"]["model_sha256"]),
               "S1": ("runs/study4/gate2/D_s%s/status.json:stage1.model_sha256" % k, st["stage1"]["model_sha256"]),
               "D": (str(Path("runs/study4/gate2", name, "ckpt/commits", m["generation"] + ".json")), m["model"]["sha256"])}[arm]
        assert rec[1] == h, f"{name}: {rec[0]} differs"
        out[name] = {"path": str(p.relative_to(root)), "step": STEP[arm], "generation": m["generation"], "sha256": h,
                     "study4_record": rec[0]}
    return out


def verified_bytes(name, pins, root=ROOT):
    """the model file's bytes after the pinned-sha256 and committed-manifest checks (read once)."""
    e = pins[name]
    raw = Path(root, e["path"]).read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    assert h == e["sha256"], f"{e['path']}: sha256 {h} is not the pinned {e['sha256']}"
    assert _commit(Path(root, e["path"]).parent, e["step"])["model"]["sha256"] == h, f"{e['path']}: no committed manifest"
    return raw


# ---------------- state dicts ----------------
def flat(tree, pre=""):
    """nested dict of tensors -> {"a/b/c": tensor}; empty dicts vanish."""
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}/"))
        else:
            out[pre + k] = v
    return out


def unflat(d):
    out = {}
    for k, v in d.items():
        node = out
        *path, leaf = k.split("/")
        for p in path:
            node = node.setdefault(p, {})
        node[leaf] = v
    return out


def priv_nonforce_maxdiff(a, b):
    """max |a - b| over the restorable critic_priv fields, per row."""
    return torch.stack([(a[:, i:j] - b[:, i:j]).abs().amax(1) for i, j in PRIV_NONFORCE]).amax(0)


# ---------------- critic and actor ----------------
def a_matrix(critic, feat, low, priv, stage, a_r, actor=None):
    """(A [10, N], A_det [10, N]): A = Q(s, a_r) - Q(s, 0), A_det = Q(s, det_mean) - Q(s, 0); the batch built exactly as
    dsrl_g2.Stage2Filter._train_gate (feat through bf16, low + priv + stage one-hot, rows [a_r | 0 | det_mean]).
    actor None: the det_mean rows are a_r (so the batch layout, and thus the numerics, stay the same)."""
    N = len(a_r)
    f = feat.to(torch.bfloat16).float()
    low_c = torch.cat([low, priv, F.one_hot(stage.long(), N_STAGES).float()], 1)
    with torch.no_grad():
        det = a_r if actor is None else det_mean(actor, feat, low)
        q, q0, qm = critic(f.repeat(3, 1), low_c.repeat(3, 1), torch.cat([a_r, torch.zeros_like(a_r), det])).split(N, 1)
    return q - q0, qm - q0


def det_mean(actor, feat, low):
    """= dsrl_g2.det_mean."""
    mu, _ = actor.head(actor.body(torch.cat([actor.proj(feat), low], -1))).chunk(2, -1)
    return actor.scale * torch.tanh(mu)


def sample_with_eps(actor, feat, low, eps):
    """sac.Actor.forward(deterministic=False) with eps given instead of drawn: (scale * tanh(mu + std eps), log pi)."""
    mu, log_std = actor.head(actor.body(torch.cat([actor.proj(feat), low], -1))).chunk(2, -1)
    log_std = log_std.clamp(-5.0, 2.0)
    a = torch.tanh(mu + log_std.exp() * eps)
    logp = (-0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1) \
        - torch.log(actor.scale * (1 - a.pow(2)) + 1e-6).sum(-1)
    return actor.scale * a, logp


def crn_generators(sid, n_env=N_ENV, k=K):
    """one CPU generator per env; env j and env j + k (the two branches of rollout j % k) get the same seed."""
    seed = lambda kk: int.from_bytes(hashlib.sha256(f"{CRN_SEED}:{sid}:{kk}".encode()).digest()[:8], "little") >> 1  # noqa: E731
    return [torch.Generator().manual_seed(seed(j % k)) for j in range(n_env)]


def draw_eps(gens, dim=R_DIM):
    """one draw per env per decision (also for finished envs, so the m-th draw is the same in both branches)."""
    return torch.stack([torch.randn(dim, generator=g) for g in gens])


# ---------------- returns ----------------
def rollout_return(success, n, ent, alpha, gamma=GAMMA):
    """(hard, soft) discounted return from the fork decision, in the critic's units (R0, Phi = 0, lambda 1):
    success at the n-th env step after the fork (1-based) -> gamma^(n-1) [r = 1 at that step] + gamma^n [lambda gamma^k
    terminal]; fall / timeout -> 0. ent = [(n_m, logp_m)] of the decisions after the fork (n_m env steps before decision
    m): soft adds gamma^(n_m) * (-alpha logp_m), the -alpha log pi of the TD target's soft_next."""
    hard = (gamma ** (n - 1) + gamma ** n) if success else 0.0
    return hard, hard + sum(gamma ** nm * (-alpha * lp) for nm, lp in ent)


def paired_stats(g_ar, g_zero):
    g_ar, g_zero = np.asarray(g_ar, float), np.asarray(g_zero, float)
    d, k = g_ar - g_zero, len(g_ar)
    return {"a_true": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(k)),
            "se_unpaired": float(math.sqrt(g_ar.var(ddof=1) / k + g_zero.var(ddof=1) / k)),
            "half1": float(d[:k // 2].mean()), "half2": float(d[k // 2:].mean())}


# ---------------- selection ----------------
def bins_of(a_mean, zone, n_bins=N_BINS):
    """|A_mean| quantile bin (0 .. n_bins-1) within each zone; -1 for the bridge."""
    a, z = np.abs(np.asarray(a_mean, float)), np.asarray(zone)
    out = np.full(len(a), -1)
    for zz in ("inner", "outer"):
        m = z == zz
        if m.any():
            edges = np.quantile(a[m], np.arange(1, n_bins) / n_bins)
            out[m] = np.searchsorted(edges, a[m], side="right")
    return out


def select(a_mean, zone, episode, per_cell, seed, n_bins=N_BINS, ep_cap=EP_CAP):
    """-> (rows, cells, population): stratified sample of one checkpoint's decisions. Cells (zone, bin) are filled round
    robin, one state per cell per round, rows in a seeded random order, an episode contributing at most ep_cap states.
    population[cell] = eligible rows in the cell (the inverse-probability weights' numerator)."""
    zone, episode = np.asarray(zone), np.asarray(episode)
    b = bins_of(a_mean, zone, n_bins)
    rng = np.random.default_rng(seed)
    cells = [(z, i) for z in ("inner", "outer") for i in range(n_bins)]
    queue = {c: list(rng.permutation(np.nonzero((zone == c[0]) & (b == c[1]))[0])) for c in cells}
    pop = {f"{z}:{i}": len(queue[(z, i)]) for z, i in cells}
    used, rows, got = {}, [], {c: 0 for c in cells}
    while True:
        moved = False
        for c in cells:
            if got[c] >= per_cell:
                continue
            while queue[c]:
                r = int(queue[c].pop(0))
                if used.get(int(episode[r]), 0) < ep_cap:
                    used[int(episode[r])] = used.get(int(episode[r]), 0) + 1
                    rows.append(r)
                    got[c] += 1
                    moved = True
                    break
        if not moved:
            break
    return rows, [f"{zone[r]}:{b[r]}" for r in rows], pop


def weights(cells, pop):
    """inverse-probability weights of one checkpoint's sample, summing to 1."""
    n = {c: cells.count(c) for c in set(cells)}
    w = np.array([pop[c] / n[c] for c in cells], float)
    return w / w.sum()


# ---------------- metrics ----------------
def wpearson(x, y, w=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    vx, vy = (w * (x - mx) ** 2).sum(), (w * (y - my) ** 2).sum()
    return float((w * (x - mx) * (y - my)).sum() / math.sqrt(vx * vy)) if vx > 0 and vy > 0 else None


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)  # noqa: E731  (ties: order)
    return wpearson(rank(np.asarray(x)), rank(np.asarray(y)))


def wauroc(score, label, w=None):
    """weighted P(score of a positive > score of a negative), ties 1/2; None without both classes."""
    s, lab = np.asarray(score, float), np.asarray(label, bool)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    p, n = np.nonzero(lab)[0], np.nonzero(~lab)[0]
    if not len(p) or not len(n):
        return None
    gt = (s[p][:, None] > s[n][None, :]) + 0.5 * (s[p][:, None] == s[n][None, :])
    ww = w[p][:, None] * w[n][None, :]
    return float((gt * ww).sum() / ww.sum())


def sign_agree(x, y, w=None):
    """weighted share of sign(x) == sign(y) among rows with y != 0 and x != 0; (k, n, share)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    m = (y != 0) & (x != 0)
    agree = np.sign(x[m]) == np.sign(y[m])
    return {"k": int(agree.sum()), "n": int(m.sum()),
            "weighted": float((w[m] * agree).sum() / w[m].sum()) if m.any() else None}


def calib(a_mean, a_true, w, se=None):
    out = {"n": len(a_mean), "pearson_w": wpearson(a_mean, a_true, w), "pearson": wpearson(a_mean, a_true),
           "spearman": spearman(a_mean, a_true), "sign": sign_agree(a_mean, a_true, w),
           "auroc_w": wauroc(a_mean, np.asarray(a_true) > 0, w), "auroc": wauroc(a_mean, np.asarray(a_true) > 0)}
    if se is not None:
        conf = np.abs(a_true) > 2 * np.asarray(se)
        out["sign_confident"] = sign_agree(np.asarray(a_mean)[conf], np.asarray(a_true)[conf], np.asarray(w)[conf])
    return out


def split_half(h1, h2):
    r = wpearson(h1, h2)
    return {"r": r, "spearman_brown": None if r is None else 2 * r / (1 + r)}


# ---------------- filters ----------------
RULES = ["mean"] + [f"lcb_{k}" for k in LCB_K] + [f"vote{VOTE_MIN}"]


def passes(A, rule):
    """A [n, 10] -> bool [n]: does the rule execute the residual (training decisions; the 10 % forced coin is outside)."""
    A = np.asarray(A, float)
    m, s = A.mean(1), A.std(1, ddof=1)
    if rule == "mean":
        return m > 0
    if rule.startswith("lcb_"):
        return m - float(rule[4:]) * s > 0
    assert rule == f"vote{VOTE_MIN}", rule
    return (A > 0).sum(1) >= VOTE_MIN


def grid(A_src, a_true, a_succ, w):
    """A_src {"D": A [n, 10], "W": A [n, 10]} on the same D states -> one row per (critic, rule). U = weighted mean of
    pass * A_true (the critic's soft units; = the gain over never executing, and U - E[A_true] the gain over always)."""
    a_true, a_succ, w = np.asarray(a_true, float), np.asarray(a_succ, float), np.asarray(w, float) / np.sum(w)
    e_on, e_on_succ = float((w * a_true).sum()), float((w * a_succ).sum())  # the "residual always on" policy
    rows = []
    for src in ("D", "W"):
        for rule in RULES:
            p = passes(A_src[src], rule)
            pos = a_true > 0
            rows.append({"critic": src, "rule": rule, "pass_w": float((w * p).sum()), "pass_k": int(p.sum()), "n": len(p),
                         "U": float((w * p * a_true).sum()), "U_succ": float((w * p * a_succ).sum()),
                         "U_vs_always_on": float((w * p * a_true).sum()) - e_on,
                         "U_succ_vs_always_on": float((w * p * a_succ).sum()) - e_on_succ,
                         "precision_w": float((w * p * pos).sum() / (w * p).sum()) if p.any() else None,
                         "recall_w": float((w * p * pos).sum() / (w * pos).sum()) if pos.any() else None})
    return rows


def choose(rows, min_pass=MIN_PASS):
    """the pre-registered choice: the largest U among rules passing >= min_pass (weighted); ties -> first in grid order
    (D before W, RULES order). None eligible -> the baseline (D, mean) = study 4's D rule."""
    ok = [r for r in rows if r["pass_w"] >= min_pass]
    if not ok:
        return next(r for r in rows if (r["critic"], r["rule"]) == ("D", "mean"))
    best = max(r["U"] for r in ok)
    return next(r for r in ok if r["U"] == best)


def boot_diff(A_src, a_true, w, strata, pick, base=("D", "mean"), b=BOOT, seed=BOOT_SEED):
    """95 % percentile interval of U(pick) - U(base), resampling states within strata (checkpoint x cell);
    base "always_on" = the residual on at every decision (U - E_w[A_true])."""
    a_true, w, strata = np.asarray(a_true, float), np.asarray(w, float), np.asarray(strata)
    pp = passes(A_src[pick[0]], pick[1])
    pb = np.ones(len(a_true), bool) if base == "always_on" else passes(A_src[base[0]], base[1])
    rng = np.random.default_rng(seed)
    groups = [np.nonzero(strata == s)[0] for s in sorted(set(strata))]
    d = []
    for _ in range(b):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        ww = w[i] / w[i].sum()
        d.append(float((ww * (pp[i].astype(float) - pb[i]) * a_true[i]).sum()))
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


NEG_RULE = ("pre-registered (reviewer round 1): if every eligible rule (pass_w >= MIN_PASS) has U_vs_always_on <= 0, the "
            "offline conclusion is 'no filter rule above always-on' and phase 2 does not send a negative-gain filter to training")
SELECTION_NOTE = ("the chosen rule's in-sample U is the maximum over 12 rules on the same states: an exploratory estimate "
                  "(winner's curse); loso_cv gives the held-out-seed estimate")


def loso_cv(A_src, a_true, a_succ, w, ck, min_pass=MIN_PASS):
    """leave one D seed out: choose a rule on the other seeds (choose(), same criterion and fallback), score it on the
    held-out seed only. -> {"folds": [...], "mean": {...}}."""
    a_true, a_succ, w, ck = np.asarray(a_true, float), np.asarray(a_succ, float), np.asarray(w, float), np.asarray(ck)
    folds = []
    for h in sorted(set(ck.tolist())):
        tr, te = ck != h, ck == h
        pick = choose(grid({s: A[tr] for s, A in A_src.items()}, a_true[tr], a_succ[tr], w[tr]), min_pass)
        row = next(r for r in grid({s: A[te] for s, A in A_src.items()}, a_true[te], a_succ[te], w[te])
                   if (r["critic"], r["rule"]) == (pick["critic"], pick["rule"]))
        folds.append({"held_out": h, "critic": pick["critic"], "rule": pick["rule"], "train_U": pick["U"],
                      "held_out_pass_w": row["pass_w"], "held_out_U": row["U"], "held_out_E_always_on": row["U"] - row["U_vs_always_on"],
                      "held_out_U_vs_always_on": row["U_vs_always_on"], "held_out_U_succ_vs_always_on": row["U_succ_vs_always_on"]})
    keys = [k for k in folds[0] if k.startswith("held_out_")]
    return {"folds": folds, "mean": {k: float(np.mean([f[k] for f in folds])) for k in keys}}


def filter_summary(A_src, a_true, a_succ, w, strata, ck, min_pass=MIN_PASS):
    """-> (grid rows, D_v2 block) for the D states: the pre-registered choice, its comparison with always-on, the
    negative-result rule, the bootstrap intervals and the leave-one-seed-out check."""
    rows = grid(A_src, a_true, a_succ, w)
    pick = choose(rows, min_pass)
    key = (pick["critic"], pick["rule"])
    e_on = pick["U"] - pick["U_vs_always_on"]
    beats = any(r["pass_w"] >= min_pass and r["U_vs_always_on"] > 0 for r in rows)
    return rows, {**pick, "E_always_on": e_on, "E_always_on_succ": pick["U_succ"] - pick["U_succ_vs_always_on"],
                  "beats_always_on": beats,
                  "offline_conclusion": "a filter rule above always-on exists" if beats else "no filter rule above always-on",
                  "negative_result_rule": NEG_RULE,
                  "ci95_U_minus_baseline": boot_diff(A_src, a_true, w, strata, key),
                  "ci95_U_minus_always_on": boot_diff(A_src, a_true, w, strata, key, base="always_on"),
                  "selection_note": SELECTION_NOTE, "loso_cv": loso_cv(A_src, a_true, a_succ, w, ck, min_pass)}


# ---------------- self-check ----------------
def traj_diff(ta, tb, end_a, end_b):
    """per-env restore metrics over one chunk. ta / tb {"q" [T, N, 6], "qd", "cup" [T, N, 7], "cupv" [T, N, 3], "stage"
    [T, N]}; end_* [N] = 1-based termination step in the chunk (0 = none). Steps from the first termination on (in
    either run) are masked (the env auto-resets). -> {q, cup: max |diff| over valid steps; cupv1, qd1: step-1 diff;
    stage_equal (no termination: stage at the last step; else both ended at the same step); end_equal}."""
    T, N = ta["q"].shape[:2]
    first = np.where((end_a > 0) | (end_b > 0), np.minimum(np.where(end_a > 0, end_a, T + 1), np.where(end_b > 0, end_b, T + 1)), T + 1)
    valid = np.arange(1, T + 1)[:, None] < first[None, :]  # [T, N]
    mx = lambda k: np.where(valid, np.abs(ta[k] - tb[k]).reshape(T, N, -1).max(-1), 0.0).max(0)  # noqa: E731
    step1 = lambda k: np.where(valid[0], np.abs(ta[k][0] - tb[k][0]).reshape(N, -1).max(-1), 0.0)  # noqa: E731
    end_eq = end_a == end_b
    stage_eq = np.where(end_a + end_b == 0, ta["stage"][-1] == tb["stage"][-1], end_eq)
    return {"q": mx("q"), "cup": mx("cup"), "cupv1": step1("cupv"), "qd1": step1("qd"), "stage_equal": stage_eq,
            "end_equal": end_eq}


def spread(tr, end, mask):
    """one state and the same targets in every env of mask: max |x - x of the mask's first env| over the valid steps."""
    n = int(np.sum(mask))
    sub = {k: v[:, mask] for k, v in tr.items()}
    d = traj_diff(sub, {k: np.repeat(v[:, :1], n, 1) for k, v in sub.items()}, end[mask], np.repeat(end[mask][:1], n))
    return {"q": float(d["q"].max()), "cup": float(d["cup"].max()), "end_equal": bool(d["end_equal"].all())}


def selfcheck_verdict(m, tol=TOL, min_contact=SELFCHECK["min_contact_instances"]):
    """m: arrays over instances -> {"items": {name: bool}, "values": {...}, "pass": bool} (every item must hold)."""
    p95 = lambda v: float(np.quantile(np.asarray(v, float), 0.95))  # noqa: E731
    mx = lambda v: float(np.max(v))  # noqa: E731
    val = {"exact_max": mx(m["exact"]), "parallel_q": mx(m["par_q"]), "parallel_cup": mx(m["par_cup"]),
           "repeat_q": mx(m["rep_q"]), "repeat_cup": mx(m["rep_cup"]), "fid_cup_p95": p95(m["fid_cup"]),
           "fid_cup_max": mx(m["fid_cup"]), "fid_q_p95": p95(m["fid_q"]),
           "fid_stage_frac": float(np.mean(m["fid_stage_equal"])), "jump_cupv_max": mx(m["jump_cupv"]),
           "jump_qd_p95": p95(m["jump_qd"]), "raw_p95": p95(m["raw"]),
           "contact_instances": int(np.sum(np.asarray(m["stage0"]) >= 1)), "instances": len(m["fid_cup"])}
    items = {k: (val[k] >= tol[k]) if k == "fid_stage_frac" else (val[k] <= tol[k]) for k in tol}
    items["fid_end_all"] = bool(np.all(m["fid_end_equal"]))
    items["contact_coverage"] = val["contact_instances"] >= min_contact
    return {"items": items, "values": val, "tol": tol, "pass": all(items.values())}


# ---------------- eval-time diagnostic ----------------
def pair_table(std, gate):
    """per-condition outcomes of the two evaluation arms -> counts (strict = success)."""
    s, g = np.asarray(std) == "strict", np.asarray(gate) == "strict"
    return {"both": int((s & g).sum()), "std_only": int((s & ~g).sum()), "gate_only": int((~s & g).sum()),
            "neither": int((~s & ~g).sum()), "n": len(s), "outcome_changed": int((np.asarray(std) != np.asarray(gate)).sum())}


# ---------------- CPU steps of the driver ----------------
def load_states(ck):
    return torch.load(OUT / "collect" / f"states_{ck}.pt", map_location="cpu", weights_only=False)


def cmd_select():
    """selected.json from the collection files: per checkpoint the stratified sample, weights, CRN order (round robin
    over checkpoints so a partial paired job covers every seed)."""
    out = OUT / "select" / "selected.json"
    assert not out.exists(), f"{out} exists"
    per = {}
    for i, ck in enumerate(f"{a}_s{k}" for a in ("D", "W") for k in SEEDS):
        s = load_states(ck)
        am = s["A"].mean(1).numpy()
        rows, cells, pop = select(am, s["zone"], s["ep_uid"].numpy(), PER_CELL[ck[0]], [SELECT_SEED, i])
        w = weights(cells, pop)
        per[ck] = [{"sid": f"{ck}:{r}", "ck": ck, "row": r, "cell": c, "zone": c.split(":")[0], "a_mean": float(am[r]),
                    "weight": float(wi)} for r, c, wi in zip(rows, cells, w)]
        per[ck + "#pop"] = pop
    order = []
    lists = [per[c] for c in per if "#" not in c]
    for j in range(max(map(len, lists))):
        order += [x[j] for x in lists if j < len(x)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"states": order, "population": {k[:-4]: v for k, v in per.items() if "#" in k}}, indent=1))
    print(f"selected {len(order)} states -> {out}")


def cmd_analyze():
    sel = json.loads((OUT / "select/selected.json").read_text())
    pr = {r["sid"]: r for r in map(json.loads, (OUT / "paired/paired.jsonl").read_text().splitlines())}
    states = {ck: load_states(ck) for ck in {x["ck"] for x in sel["states"]}}
    rec = []
    for x in sel["states"]:
        if x["sid"] not in pr:
            continue
        p, s = pr[x["sid"]], states[x["ck"]]
        st = paired_stats(p["g_soft"][:K], p["g_soft"][K:])
        hard = paired_stats(p["g_hard"][:K], p["g_hard"][K:])
        succ = paired_stats(p["success"][:K], p["success"][K:])
        rec.append({**x, **st, "a_true_hard": hard["a_true"], "a_succ": succ["a_true"], "A": s["A"][x["row"]].numpy(),
                    "tied": len(set(p["g_hard"])) == 1,  # all 16 rollouts the same outcome and step: only entropy terms differ
                    "AW": s["AW"][x["row"]].numpy() if "AW" in s else None, "spread": p["spread"], "exact": p["exact"]})
    res = {"n_states": len(rec), "n_selected": len(sel["states"])}
    for fam in ("D", "W"):
        R = [r for r in rec if r["ck"][0] == fam]
        if not R:
            continue
        nck = len({r["ck"] for r in R})
        w = np.array([r["weight"] for r in R]) / nck
        am, at = np.array([r["a_mean"] for r in R]), np.array([r["a_true"] for r in R])
        se = np.array([r["se"] for r in R])
        f = {"noise": {"se_median": float(np.median(se)), "se_p90": float(np.quantile(se, 0.9)),
                       "crn_gain_median": float(np.median([r["se_unpaired"] / r["se"] for r in R if r["se"] > 0] or [np.nan])),
                       "split_half": split_half([r["half1"] for r in R], [r["half2"] for r in R]),
                       "confident_k": int((np.abs(at) > 2 * se).sum()), "n": len(R)},
             "soft": calib(am, at, w, se), "hard": calib(am, [r["a_true_hard"] for r in R], w),
             "tied_k": int(sum(r["tied"] for r in R)),
             "soft_untied": calib(am[u], at[u], w[u], se[u]) if (u := ~np.array([r["tied"] for r in R])).sum() > 2 else None,
             "success": calib(am, [r["a_succ"] for r in R], w),
             "by_zone": {z: calib(am[m], at[m], w[m], se[m]) for z in ("inner", "outer")
                         for m in [np.array([r["zone"] == z for r in R])] if m.sum() > 2},
             "by_ckpt": {ck: calib(am[m], at[m], w[m], se[m]) for ck in sorted({r["ck"] for r in R})
                         for m in [np.array([r["ck"] == ck for r in R])]},
             "max_spread": float(max(v for r in R for k, v in r["spread"].items() if k != "end_equal")),
             "spread_end_unequal_k": sum(not r["spread"]["end_equal"] for r in R), "max_exact": float(max(r["exact"] for r in R))}
        if fam == "D":
            A_src = {"D": np.stack([r["A"] for r in R]), "W": np.stack([r["AW"] for r in R])}
            f["warmup_critic_on_D_states"] = calib(A_src["W"].mean(1), at, w, se)
            f["filter_grid"], f["D_v2"] = filter_summary(A_src, at, [r["a_succ"] for r in R], w,
                                                         [f"{r['ck']}:{r['cell']}" for r in R], [r["ck"] for r in R])
        res[fam] = f
    ev = OUT / "evaldiag/evaldiag.json"
    res["evaldiag"] = json.loads(ev.read_text()) if ev.exists() else None
    (OUT / "analysis").mkdir(exist_ok=True)
    out = OUT / "analysis/analysis.json"
    assert not out.exists(), f"{out} exists"
    out.write_text(json.dumps(res, indent=1, allow_nan=False, default=float))
    print(f"analysis -> {out}")


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["pins"]:
        assert not PINS.exists(), f"{PINS} exists"
        PINS.write_text(json.dumps(make_pins(), indent=1) + "\n")
        print(f"pins -> {PINS}")
    elif cmd == ["check"]:
        assert json.loads(PINS.read_text()) == make_pins(), f"{PINS} differs from the model files / study 4 records"
        print("pins ok")
    elif cmd == ["select"]:
        cmd_select()
    elif cmd == ["analyze"]:
        cmd_analyze()
    else:
        sys.exit("usage: cp_core.py pins | check | select | analyze")
