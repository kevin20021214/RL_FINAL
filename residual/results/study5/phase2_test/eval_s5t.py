"""Study 5 Phase 2B: blind evaluation runner for Part I (40 jobs) and Part II (5 jobs, D_s1..5@300k).

Pins ckpt_inventory_s5t.json sha256, DESIGN_s5t.md sha256, f5b_test2_n240.json sha256, and SO-101 URDF sha256.
s5_guard discipline:
  - Installs s5_guard.install() unconditionally at module load (zero whitelist).
  - --smoke / --conds dev / --selftest NEVER touch f5b_test2_n240.json (and --smoke --conds test2 raises ValueError).
  - ONLY under --conds test2 (not --smoke), after verifying reviews/S5_phase2b_review_20261207.md exists,
    DESIGN_s5t.md sha256 matches pinned value, runs/study5/phase2_test/overlap_check.json has pass == true,
    and f5b_test2_n240.json is non-symlink realpath + 0o444, calls s5_guard.install(allow=[test2_real])
    and verifies content sha256 == 9dbfd887... NEVER allows Study 4 f5b_test_n240.json.

Part I (--part 1 --job <ARM>_s<k>):
  - 40 jobs: S1, B, C, D, A, E, B600, Dlcb05 x s1..5 (NO Eent185, NO W50k, NO p300k_r2/r3).
  - Reuses frozen DSRL.evaluate (wrapped by EvalRngGuard), twin actor double-load check, Stage-2 0 critic calls,
    S1 includes sft0 (env_seed=1..5) + p200k/p250k/p300k.
Part II (--part 2 --job D_s<k>):
  - 5 jobs: terminal D_s1..5@300k, reusing frozen cp2_sim.py physics framework + 3-frame warm render + EnvTap +
    identical per-(condition, seed) stoch RNG stream (cp2_core.grid_generators).
  - Runs 5 modes in order: stoch:always_on, stoch:D_lcb05 (A_mean - 0.5*A_std > 0, ddof=1, 10 critics),
    det:always_on, det:D_lcb05, det:oracle_inner_off (cup_x <= INNER_MAX -> on=False i.e. r=0; outer -> on=True).

Never prints or writes any success rate to stdout or status.json (hashes, episode counts, termination_mismatch, wall_s only).
Shutdown uses M.shutdown(sim, env, client, code) so errors reliably exit non-zero (rc=1) instead of Isaac sys.exit(0).

Usage (repo root):
  CPU selftest:
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python3 results/study5/phase2_test/eval_s5t.py --selftest
  Dev smoke (16 conditions from f5b_dev_n120.json):
    scripts/env_sim.sh python results/study5/phase2_test/eval_s5t.py --part 1 --job S1_s1 --conds dev --smoke --kit cache/kit_smoke
  Formal blind shard (via run_s5t.sh + run_gpu_s5.py):
    scripts/env_sim.sh python results/study5/phase2_test/eval_s5t.py --part 1 --job A_s1 --conds test2 --kit cache/kit_s5t_p1_A_s1
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study5/common"))
import s5_guard  # noqa: E402

s5_guard.install()

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import stat  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

INVENTORY_REL = "results/study5/phase2_test/ckpt_inventory_s5t.json"
INVENTORY_SHA_PINNED = "1ff57b884f2f9941af505c0c5e589d5f390a9f1a2a6740237437a945ed19da8c"
TEST2_REL = "results/study5/conds/f5b_test2_n240.json"
TEST2_SHA_PINNED = "9dbfd8874d6156e70dc122c510b68238526b4ccefd97d78d5f06811bb2f490e2"
DEV_REL = "results/study4/conds/f5b_dev_n120.json"
DEV_SHA_PINNED = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
DESIGN_REL = "results/study5/phase2_test/DESIGN_s5t.md"
DESIGN_SHA_PINNED = "356d3e8983566513df35c9056cfee694bf5c19b4dfd6b6f927134b1cab3147a7"
REVIEW_REL = "reviews/S5_phase2b_review_20261207.md"
OVERLAP_REL = "runs/study5/phase2_test/overlap_check.json"

URDF_CANDIDATES = (
    *([os.environ["SO101_URDF"]] if os.environ.get("SO101_URDF") else []),  # RL_FINAL copy: SO-101 URDF path from $SO101_URDF
)
URDF_SHA_PINNED = "3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c"

INNER_MAX = 0.89
N_ENV = 16
SMOKE_N = 16
PART2_MODES = (
    ("stoch", "always_on", "stoch_always_on"),
    ("stoch", "D_lcb05", "stoch_D_lcb05"),
    ("det", "always_on", "det_always_on"),
    ("det", "D_lcb05", "det_D_lcb05"),
    ("det", "oracle_inner_off", "det_oracle_inner_off"),
)
CODE_TO_HASH = (
    INVENTORY_REL,
    DESIGN_REL,
    "results/study5/phase2_test/eval_s5t.py",
    "results/study5/phase2_test/overlap_s5t.py",
    "results/study5/common/s5_guard.py",
    "results/study5/common/run_gpu_s5.py",
    "results/study5/critic_probe_v2/cp2_core.py",
    "results/study5/critic_probe_v2/cp2_sim.py",
    "results/study5/phase2_train/dsrl_s5p2.py",
    "results/study4/gate2/dsrl_g2.py",
    "src/t1rl/rl/dsrl.py",
    "src/t1rl/rl/sac.py",
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------- Pure-CPU URDF, Gate & Inventory Logic (Tested in --selftest) ----------------

def _resolve_verified_urdf() -> tuple[str, str]:
    """Locate SO-101 URDF without modifying frozen ik3.py; hard-assert exact SOURCES_MANIFEST sha256."""
    for cand in URDF_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            got = sha256_file(p)
            assert got == URDF_SHA_PINNED, f"URDF sha256 mismatch at {p}: {got} != {URDF_SHA_PINNED}"
            return str(p), got
    raise FileNotFoundError(f"Verified SO-101 URDF not found in candidates: {URDF_CANDIDATES}")


def lcb05_pass(a_mat) -> np.ndarray:
    """Evaluate absolute threshold A_mean - 0.5 * A_std > 0 (ddof=1) on [N, K>=2] critic advantages."""
    A = np.asarray(a_mat, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] < 2:
        raise ValueError(f"lcb05_pass requires 2D array with >=2 critics, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("lcb05_pass received non-finite advantage values")
    mean = A.mean(axis=1)
    std = A.std(axis=1, ddof=1)
    return (mean - 0.5 * std) > 0.0


def oracle_inner_off_mask(cup_x_arr) -> np.ndarray:
    """Privileged spatial gate: cup_x <= INNER_MAX -> False (force r = 0); cup_x > INNER_MAX -> True."""
    x = np.asarray(cup_x_arr, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("oracle_inner_off_mask received non-finite cup_x")
    return x > INNER_MAX


def load_and_verify_inventory(root: Path = ROOT) -> tuple[dict, str]:
    inv_p = root / INVENTORY_REL
    assert inv_p.is_file(), f"Missing inventory: {inv_p}"
    inv_sha = sha256_file(inv_p)
    assert inv_sha == INVENTORY_SHA_PINNED, (
        f"ckpt_inventory_s5t.json sha256 mismatch: {inv_sha} != {INVENTORY_SHA_PINNED}"
    )
    inv = json.loads(inv_p.read_text(encoding="utf-8"))
    assert len(inv["part1_jobs"]) == 40, f"expected 40 part1 jobs, got {len(inv['part1_jobs'])}"
    assert len(inv["part2_jobs"]) == 5, f"expected 5 part2 jobs, got {len(inv['part2_jobs'])}"
    assert len(inv["stage1_refs"]) == 5, f"expected 5 stage1 refs, got {len(inv['stage1_refs'])}"
    blob = json.dumps(inv["part1_jobs"]) + json.dumps(inv["part2_jobs"])
    for forbidden in ("Eent185", "W50k", "p300k_r2", "p300k_r3"):
        assert forbidden not in blob, f"Forbidden token {forbidden!r} found in inventory"
    assert all(j["arm"] != "W" for j in inv["part1_jobs"]), "W found in part1_jobs"
    return inv, inv_sha


def load_conditions(conds_mode: str, smoke: bool, root: Path = ROOT) -> tuple[list, str, str]:
    """Load dev or test2 conditions with strict s5_guard / review-gate / overlap-gate enforcement."""
    if smoke and conds_mode == "test2":
        raise ValueError("REFUSED: --smoke is strictly forbidden with --conds test2")

    if conds_mode == "dev":
        p = root / DEV_REL
        raw = p.read_bytes()
        h = sha256_bytes(raw)
        assert h == DEV_SHA_PINNED, f"{DEV_REL}: sha256 mismatch {h} != {DEV_SHA_PINNED}"
        conds = json.loads(raw)["conditions"]
        if smoke:
            conds = conds[:SMOKE_N]
        return conds, DEV_REL, h

    if conds_mode == "test2":
        rev_p = root / REVIEW_REL
        if not rev_p.is_file() or rev_p.stat().st_size == 0:
            raise RuntimeError(f"REFUSED: missing or empty review gate {rev_p}")
        des_sha = sha256_file(root / DESIGN_REL)
        if des_sha != DESIGN_SHA_PINNED:
            raise RuntimeError(f"REFUSED: DESIGN_s5t.md sha mismatch ({des_sha} != {DESIGN_SHA_PINNED})")
        ov_p = root / OVERLAP_REL
        if not ov_p.is_file():
            raise RuntimeError(f"REFUSED: missing {ov_p} (run overlap_s5t.py --open_test2 first)")
        ov = json.loads(ov_p.read_text(encoding="utf-8"))
        if ov.get("pass") is not True:
            raise RuntimeError(f"REFUSED: overlap_check.json pass={ov.get('pass')!r} stop_reasons={ov.get('stop_reasons')}")
        if (ov.get("files_sha256") or {}).get(TEST2_REL) != TEST2_SHA_PINNED:
            raise RuntimeError("REFUSED: overlap_check.json test2 sha256 mismatch")

        t2_p = root / TEST2_REL
        if t2_p.is_symlink():
            raise RuntimeError(f"REFUSED: {t2_p} must not be a symlink")
        test2_real = os.path.realpath(t2_p)
        expected_real = os.path.realpath(os.path.join(str(root), TEST2_REL))
        if test2_real != expected_real or not os.path.isfile(test2_real):
            raise RuntimeError(f"REFUSED: test2 realpath mismatch ({test2_real} != {expected_real})")
        mode = stat.S_IMODE(os.stat(test2_real).st_mode)
        if mode != 0o444:
            raise RuntimeError(f"REFUSED: {test2_real} mode is {oct(mode)}, expected 0o444")

        # Single-path whitelist for f5b_test2_n240.json ONLY (NEVER Study 4 f5b_test_n240.json)
        s5_guard.install(allow=[test2_real])

        raw = Path(test2_real).read_bytes()
        h = sha256_bytes(raw)
        if h != TEST2_SHA_PINNED:
            raise RuntimeError(f"REFUSED: f5b_test2_n240.json sha256 mismatch ({h} != {TEST2_SHA_PINNED})")
        conds = json.loads(raw)["conditions"]
        ids = [int(c["id"]) for c in conds]
        assert len(conds) == 240 and all(a < b for a, b in zip(ids, ids[1:])), "test2: not 240 ascending ids"
        cells = [int(c["cell"]) for c in conds]
        zones = [c["zone"] for c in conds]
        assert all(cells.count(i) == 24 for i in range(10)), "test2: not 24 per cell 0..9"
        assert zones.count("inner") == 72 and zones.count("outer") == 168, "test2: not 72 inner + 168 outer"
        return conds, TEST2_REL, h

    raise ValueError(f"Unknown conds_mode: {conds_mode!r}")


# ---------------- GPU Helpers (Imported Lazily After Isaac Launch) ----------------

def _actor_probe_output(actor):
    import torch
    from t1rl.rl import dsrl as DS

    g = torch.Generator().manual_seed(60)
    dev = next(actor.parameters()).device
    feat = torch.randn(16, DS.FEAT_DIM, generator=g).to(dev)
    low = torch.randn(16, DS.LOW_DIM, generator=g).to(dev)
    with torch.no_grad():
        return actor(feat, low, deterministic=True)[0]


def _load_actor_verified(runner, pristine, fresh_c, ckpt_entry, root=ROOT):
    """Load sft0 or a verified .pt checkpoint into runner.sac.actor with twin double-load assertion."""
    import torch

    a = runner.sac.actor
    if ckpt_entry["tag"] == "sft0":
        a.load_state_dict(pristine.state_dict(), strict=True)
        head, n = a.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and not _actor_probe_output(a).any(), (
            "sft0: actor mean is not zero"
        )
        runner.c = dict(fresh_c)
        return

    pt_path = root / ckpt_entry["ckpt_rel"]
    raw = pt_path.read_bytes()
    assert sha256_bytes(raw) == ckpt_entry["ckpt_sha256"], f"{pt_path}: sha256 changed before load"
    st = torch.load(io.BytesIO(raw), map_location=runner.dev, weights_only=False)
    assert st["counters"]["env_steps"] == ckpt_entry["env_steps"], (
        f"{pt_path}: env_steps {st['counters']['env_steps']} != {ckpt_entry['env_steps']}"
    )
    assert st["counters"]["n_actor"] > 0, f"{pt_path}: n_actor == 0"
    a.load_state_dict(st["actor"], strict=True)

    twin = copy.deepcopy(pristine)
    st2 = torch.load(io.BytesIO(raw), map_location=runner.dev, weights_only=False)
    twin.load_state_dict(st2["actor"], strict=True)
    out1 = _actor_probe_output(a)
    out2 = _actor_probe_output(twin)
    zero = _actor_probe_output(pristine)
    assert not zero.any(), "pristine actor output is not zero"
    assert torch.equal(out1, out2), f"{pt_path}: twin actor load mismatch"
    assert out1.any(), f"{pt_path}: loaded actor output equals zero"
    runner.c = dict(st["counters"])


def _warm_render_3(runner):
    """3-frame warm render before first evaluation batch (identical to cp2_sim.py)."""
    obs, _ = runner.env.reset()
    runner._reset_all(obs)
    for _ in range(3):
        runner.rerender = True
        runner._observe()


def _bind_verified_urdf(status: dict):
    """Resolve and bind verified SO-101 URDF into frozen ik3 module without modifying ik3.py on disk."""
    sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))
    import ik3

    urdf_path, urdf_sha = _resolve_verified_urdf()
    ik3.URDF = urdf_path
    status["urdf_resolved_path"] = urdf_path
    status["urdf_sha256"] = urdf_sha


def run_part1(job: dict, conds: list, cpath: str, csha: str, out: Path, kit_rel: str, inv_sha: str, smoke: bool):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate2"))
    sys.path.insert(0, str(ROOT / "results/study5/phase2_train"))
    import run_s4g2 as G2R

    S3, V1, M = G2R.S3, G2R.V1, G2R.M

    S3.verify_sft()
    for ck in job["checkpoints"]:
        if ck["ckpt_rel"] is not None:
            p = ROOT / ck["ckpt_rel"]
            assert sha256_file(p) == ck["ckpt_sha256"], f"Pre-launch sha mismatch: {p}"
    if job["stage1"] is not None:
        s1_p = ROOT / job["stage1"]["ckpt_rel"]
        assert sha256_file(s1_p) == job["stage1"]["ckpt_sha256"], f"Pre-launch stage1 sha mismatch: {s1_p}"

    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {
        "part": 1,
        "job_id": job["job_id"],
        "arm": job["arm"],
        "seed": job["seed"],
        "env_seed": job["env_seed"],
        "smoke": smoke,
        "conds": {"path": cpath, "sha256": csha, "n": len(conds)},
        "inventory_sha256": inv_sha,
        "code_sha256": {c: sha256_file(ROOT / c) for c in CODE_TO_HASH},
        "python": platform.python_version(),
        "sys_executable": sys.executable,
        "start": time.time(),
        "stopped": None,
        "evaluations": [],
    }
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")  # noqa: E731
    put()

    sim = env = client = None
    code = 1
    try:
        M.KIT_ROOT = str(ROOT / kit_rel)
        sim = M.launch()
        import s3_guards as SG
        from f5b_env import make_env_f5b
        import dsrl_g2 as G2
        import dsrl_s5p2 as S5P2
        from t1rl.rl.vla_client import VLAClient

        _bind_verified_urdf(status)
        put()

        env = make_env_f5b(N_ENV, job["env_seed"])
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert not status["enable_enhanced_determinism"]

        arm = job["arm"]
        stage1 = None
        if job["stage1"] is not None:
            s1_run = ROOT / Path(job["stage1"]["ckpt_rel"]).parents[1]
            stage1 = G2.FrozenStage1(s1_run, 300032, env.device)
            assert stage1.source["model_sha256"] == job["stage1"]["ckpt_sha256"], "stage1 loaded sha mismatch"

        base_cls = {
            "S1": G2.D.DSRL,
            "A": G2.dsrl_m6.DSRLM6,
            "E": G2.RO.DSRLRonly,
            "B": G2.Stage2Prog,
            "B600": G2.Stage2Prog,
            "C": G2.Stage2NoFilter,
            "D": G2.Stage2Filter,
            "Dlcb05": S5P2.Stage2FilterLCB05,
        }[arm]
        kw = {"variant": "RES_a020"} if arm == "A" else ({"stage1": stage1} if stage1 is not None else {})
        cls = V1.guarded(base_cls, SG, rec)

        client = VLAClient(str(ROOT / S3.SFT), str(out / "logs/vla_server.log"))
        runner = cls(env, client, "R0", job["seed"], str(out / "runner"), device=env.device, **kw)
        _warm_render_3(runner)
        pristine = copy.deepcopy(runner.sac.actor)
        fresh_c = dict(runner.c)
        is_stage2 = stage1 is not None

        for ck in job["checkpoints"]:
            _load_actor_verified(runner, pristine, fresh_c, ck, root=ROOT)
            step = int(runner.c["env_steps"])
            tag = ck["tag"]
            ev_dir = out / tag
            for sub in ("eval", "logs"):
                (ev_dir / sub).mkdir(parents=True, exist_ok=False)
            runner.run_dir = str(ev_dir)

            n_calls0 = len(rec["evaluate_calls"])
            cc0 = int(getattr(runner, "critic_calls", 0))
            t0 = time.time()
            summ = runner.evaluate(conds, tag)
            wall = time.time() - t0
            cc_delta = int(getattr(runner, "critic_calls", 0)) - cc0

            ev_file = ev_dir / "eval" / f"eval_{step:08d}.json"
            doc = json.loads(ev_file.read_text(encoding="utf-8"))
            eps = doc["episodes"]
            assert [int(x["cond"]) for x in eps] == [int(c["id"]) for c in conds], f"{ev_file}: cond order mismatch"
            assert summ["n"] == len(conds) == doc["summary"]["n"], f"{ev_file}: episode count mismatch"
            assert summ["termination_mismatch"] == 0, f"{ev_file}: termination_mismatch={summ['termination_mismatch']}"

            calls = rec["evaluate_calls"][n_calls0:]
            assert len(calls) == 1 and calls[0]["gen_state_equal"] is True, f"EvalRngGuard failed: {calls}"
            if is_stage2:
                assert cc_delta == 0, f"{job['job_id']} {tag}: Stage-2 eval_critic_calls={cc_delta} != 0"
                assert stage1.verify(), "stage1 file changed during evaluation"

            log_file = ev_dir / "logs" / "eval.jsonl"
            status["evaluations"].append({
                "tag": tag,
                "nominal_step": ck["nominal_step"],
                "env_steps": step,
                "ckpt_rel": ck["ckpt_rel"],
                "ckpt_sha256": ck["ckpt_sha256"],
                "n": int(summ["n"]),
                "termination_mismatch": int(summ["termination_mismatch"]),
                "gen_state_equal": True,
                "eval_critic_calls": cc_delta,
                "wall_s": round(wall, 1),
                "files": {
                    str(ev_file.relative_to(out)): sha256_file(ev_file),
                    str(log_file.relative_to(out)): sha256_file(log_file),
                },
            })
            put()
            print(f"[eval_s5t P1] {job['job_id']} {tag}: n={summ['n']} mismatch={summ['termination_mismatch']} wall={wall:.1f}s", flush=True)

        status["stopped"] = "complete"
        status["wall_s"] = round(time.time() - status["start"], 1)
        code = 0
    except BaseException:
        status["stopped"] = "error"
        status["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


def run_part2(job: dict, conds: list, cpath: str, csha: str, out: Path, kit_rel: str, inv_sha: str, smoke: bool):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate2"))
    sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
    sys.path.insert(0, str(ROOT / "results/study5/critic_probe_v2"))
    import cp2_core as K2
    import cp_core as C
    import run_s4g2 as G2R

    S3, M = G2R.S3, G2R.M
    S3.verify_sft()

    ck = job["checkpoint"]
    pt_path = ROOT / ck["ckpt_rel"]
    assert sha256_file(pt_path) == ck["ckpt_sha256"], f"Pre-launch D ckpt sha mismatch: {pt_path}"
    s1_p = ROOT / job["stage1"]["ckpt_rel"]
    assert sha256_file(s1_p) == job["stage1"]["ckpt_sha256"], f"Pre-launch S1 ckpt sha mismatch: {s1_p}"

    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    status = {
        "part": 2,
        "job_id": job["job_id"],
        "arm": "D",
        "seed": job["seed"],
        "env_seed": job["env_seed"],
        "smoke": smoke,
        "conds": {"path": cpath, "sha256": csha, "n": len(conds)},
        "inventory_sha256": inv_sha,
        "ckpt_rel": ck["ckpt_rel"],
        "ckpt_sha256": ck["ckpt_sha256"],
        "stage1_ckpt_rel": job["stage1"]["ckpt_rel"],
        "stage1_ckpt_sha256": job["stage1"]["ckpt_sha256"],
        "code_sha256": {c: sha256_file(ROOT / c) for c in CODE_TO_HASH},
        "python": platform.python_version(),
        "sys_executable": sys.executable,
        "start": time.time(),
        "stopped": None,
        "modes": [],
    }
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")  # noqa: E731
    put()

    sim = env = client = None
    code = 1
    try:
        M.KIT_ROOT = str(ROOT / kit_rel)
        sim = M.launch()
        import torch
        import dsrl_g2 as G2
        from f5b_env import make_env_f5b
        from t1rl.rl.vla_client import VLAClient

        _bind_verified_urdf(status)
        put()

        class EnvTapS5T:
            """Identical to cp2_sim.EnvTap: tracks batch index & resets paired per-(condition, seed) stoch RNG streams."""

            def __init__(self, inner_env, runner):
                self.__dict__.update(env=inner_env, runner=runner)

            def reset_to(self, state, ids, **kw):
                r = self.runner
                r.batch += 1
                r.m = 0
                batch_conds = r.cur_conds[N_ENV * r.batch: N_ENV * r.batch + len(ids)]
                ids_c = [c["id"] for c in batch_conds]
                assert len(ids_c) == len(ids), "Part II batch/condition bookkeeping mismatch"
                r.batch_cup_x = np.array([float(c["cup_x"]) for c in batch_conds] + [0.0] * (r.N - len(batch_conds)), dtype=np.float64)
                r.gens = K2.grid_generators(ids_c, r.k_seed, r.N)
                return self.env.reset_to(state, ids, **kw)

            def __getattr__(self, k):
                return getattr(self.env, k)

        class Part2GateRunner(G2.Stage2):
            """Matches cp2_sim.Probe2 physics/action pipeline for Part II 5-mode gate evaluation."""

            def _act(self, img, q, low, deterministic, during=None):
                assert deterministic, "Part2GateRunner._act serves frozen evaluate only"
                D, S, dev = G2.D, G2.D.S, self.dev
                self.client.send(img, q, phase=S.PREFIX)
                _, _, feats = self.client.wait()
                feat = torch.from_numpy(D.features_v1(feats)).to(dev)
                with torch.no_grad():
                    if self.amode == "stoch":
                        a_r, logp = C.sample_with_eps(self.sac.actor, feat, low, C.draw_eps(self.gens).to(dev))
                    else:
                        a_r, logp = C.det_mean(self.sac.actor, feat, low), None
                w = self.stage1.w(feat, low)
                sent = w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
                want = self.check1.w(feat, low)[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
                assert sent.tobytes() == want.tobytes(), "w sent differs from independently rebuilt Stage 1 actor"
                self.client.send(None, None, sent, phase=S.DENOISE, n=len(w))
                raw, _, _ = self.client.wait()

                b = len(self.cur_conds[N_ENV * self.batch: N_ENV * self.batch + self.N])
                if self.gate_rule == "always_on":
                    on = np.ones(self.N, dtype=bool)
                    a_mean = a_std = lcb = None
                elif self.gate_rule == "D_lcb05":
                    stage = self.term.machine.stage.to(dev)
                    AD, _ = C.a_matrix(self.sac.critic, feat, low, self.priv, stage, a_r, self.sac.actor)
                    ad_np = AD.T.cpu().numpy()
                    on = lcb05_pass(ad_np)
                    assert np.array_equal(on, C.passes(ad_np, "lcb_0.5")), "lcb05 parity mismatch vs cp_core.passes"
                    a_mean = ad_np.mean(axis=1)[:b].tolist()
                    a_std = ad_np.std(axis=1, ddof=1)[:b].tolist()
                    lcb = (ad_np.mean(axis=1) - 0.5 * ad_np.std(axis=1, ddof=1))[:b].tolist()
                elif self.gate_rule == "oracle_inner_off":
                    if self.m == 0:
                        priv_cx = self.priv[:b, D.PRIV["cup_pos"].start].cpu().numpy()
                        assert np.allclose(priv_cx, self.batch_cup_x[:b], atol=1e-3), (
                            f"oracle cup_x mismatch: priv={priv_cx} vs cond={self.batch_cup_x[:b]}"
                        )
                    on = oracle_inner_off_mask(self.batch_cup_x)
                    a_mean = a_std = lcb = None
                else:
                    raise ValueError(f"Unknown gate_rule: {self.gate_rule!r}")

                ex = G2.X.apply_res(raw, a_r.cpu().numpy().astype(np.float64) / C.SCALE, C.ALPHA_RES, on, C.CH)
                if self.gate_rule == "oracle_inner_off":
                    inner_idx = np.where(~on[:b])[0]
                    if len(inner_idx) > 0:
                        assert np.array_equal(ex[inner_idx, :C.CH], raw[inner_idx, :C.CH]), (
                            "oracle_inner_off failed to force r=0 on inner condition"
                        )

                self.dec_log.append({
                    "batch": self.batch,
                    "m": self.m,
                    "gate_rule": self.gate_rule,
                    "ddof": 1 if self.gate_rule == "D_lcb05" else None,
                    "on": on[:b].tolist(),
                    "logp": None if logp is None else logp[:b].cpu().tolist(),
                    "a_mean_D": a_mean,
                    "a_std_D": a_std,
                    "lcb05": lcb,
                })
                self.m += 1
                if self._ev is not None:
                    self._ev.append({
                        "t": int(self.env.episode_length_buf[0]),
                        "a": torch.cat([w, a_r], 1).cpu().numpy().astype(np.float32),
                        "raw": np.array(raw[:, :C.CH], np.float32, copy=True),
                        "exec": np.array(ex[:, :C.CH], np.float32, copy=True),
                    })
                return feat, a_r, torch.from_numpy(ex).to(dev)

        env = make_env_f5b(N_ENV, job["env_seed"])
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert not status["enable_enhanced_determinism"]

        s1_run = ROOT / Path(job["stage1"]["ckpt_rel"]).parents[1]
        stage1 = G2.FrozenStage1(s1_run, 300032, env.device)
        assert stage1.source["model_sha256"] == job["stage1"]["ckpt_sha256"]

        client = VLAClient(str(ROOT / S3.SFT), str(out / "logs/vla_server.log"))
        runner = Part2GateRunner(env, client, "R0", job["seed"], str(out / "runner"), device=env.device, stage1=stage1)
        pristine = copy.deepcopy(runner.sac.actor)

        raw_d = pt_path.read_bytes()
        assert sha256_bytes(raw_d) == ck["ckpt_sha256"]
        st_d = torch.load(io.BytesIO(raw_d), map_location=runner.dev, weights_only=False)
        assert st_d["counters"]["env_steps"] == ck["env_steps"]
        runner.sac.actor.load_state_dict(st_d["actor"], strict=True)
        runner.sac.critic.load_state_dict(st_d["critic"], strict=True)
        runner.sac.critic.eval().requires_grad_(False)
        runner.sac.actor.eval().requires_grad_(False)
        if "log_alpha" in st_d:
            runner.sac.log_alpha.data.copy_(st_d["log_alpha"].to(runner.dev))
        runner.c = dict(st_d["counters"])

        twin = copy.deepcopy(pristine)
        twin.load_state_dict(torch.load(io.BytesIO(raw_d), map_location=runner.dev, weights_only=False)["actor"], strict=True)
        assert torch.equal(_actor_probe_output(runner.sac.actor), _actor_probe_output(twin))
        assert _actor_probe_output(runner.sac.actor).any()

        _warm_render_3(runner)
        runner.env = EnvTapS5T(runner.env, runner)

        step = int(runner.c["env_steps"])
        for amode, gate_rule, mode_dir in PART2_MODES:
            d = out / mode_dir
            for sub in ("eval", "logs"):
                (d / sub).mkdir(parents=True, exist_ok=False)
            runner.run_dir = str(d)
            runner.amode = amode
            runner.gate_rule = gate_rule
            runner.k_seed = int(job["seed"])
            runner.cur_conds = conds
            runner.dec_log = []
            runner.batch = -1

            t0 = time.time()
            summ = G2.X.DSRLX.evaluate(runner, conds, f"{amode}_{gate_rule}")
            wall = time.time() - t0

            ev_file = d / "eval" / f"eval_{step:08d}.json"
            doc = json.loads(ev_file.read_text(encoding="utf-8"))
            eps = doc["episodes"]
            assert [int(x["cond"]) for x in eps] == [int(c["id"]) for c in conds], f"{ev_file}: cond order mismatch"
            assert summ["n"] == len(conds) == doc["summary"]["n"]
            assert summ["termination_mismatch"] == 0, f"{ev_file}: mismatch={summ['termination_mismatch']}"

            dec_file = d / "dec_log.json"
            dec_file.write_text(json.dumps(runner.dec_log), encoding="utf-8")
            log_file = d / "logs" / "eval.jsonl"

            on_k = dec_n = 0
            for j_idx, ep in enumerate(eps):
                bi, jj = divmod(j_idx, N_ENV)
                L = int(ep["length"])
                for dl in runner.dec_log:
                    if dl["batch"] == bi and 16 * dl["m"] < L:
                        dec_n += 1
                        on_k += int(bool(dl["on"][jj]))

            mode_rec = {
                "mode_key": f"{amode}:{gate_rule}",
                "mode_dir": mode_dir,
                "amode": amode,
                "gate_rule": gate_rule,
                "ddof": 1 if gate_rule == "D_lcb05" else None,
                "n": int(summ["n"]),
                "termination_mismatch": int(summ["termination_mismatch"]),
                "on_k": int(on_k),
                "dec_n": int(dec_n),
                "wall_s": round(wall, 1),
                "files": {
                    str(ev_file.relative_to(out)): sha256_file(ev_file),
                    str(log_file.relative_to(out)): sha256_file(log_file),
                    str(dec_file.relative_to(out)): sha256_file(dec_file),
                },
            }
            (d / "mode_meta.json").write_text(json.dumps(mode_rec, indent=2) + "\n", encoding="utf-8")
            mode_rec["files"][str((d / "mode_meta.json").relative_to(out))] = sha256_file(d / "mode_meta.json")
            status["modes"].append(mode_rec)
            put()
            print(f"[eval_s5t P2] {job['job_id']} {amode}:{gate_rule}: n={summ['n']} mismatch={summ['termination_mismatch']} on={on_k}/{dec_n} wall={wall:.1f}s", flush=True)

        assert stage1.verify(), "stage1 file changed during Part II evaluation"
        status["stopped"] = "complete"
        status["wall_s"] = round(time.time() - status["start"], 1)
        code = 0
    except BaseException:
        status["stopped"] = "error"
        status["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


def run_selftest():
    """Pure-CPU selftest (zero GPU, zero test2 touch): inventory pin, verified URDF + ik3.TCP(), oracle, lcb05, guard."""
    inv, inv_sha = load_and_verify_inventory(ROOT)
    assert inv_sha == INVENTORY_SHA_PINNED

    # 1. Verified URDF resolution + frozen ik3.TCP() instantiation without modifying ik3.py
    urdf_path, urdf_sha = _resolve_verified_urdf()
    assert urdf_sha == URDF_SHA_PINNED
    sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))
    import ik3
    ik3.URDF = urdf_path
    tcp = ik3.TCP()
    xyz = tcp(np.zeros((2, 6), dtype=np.float64))
    assert xyz.shape == (2, 3) and np.all(np.isfinite(xyz))

    # 2. oracle_inner_off_mask unit test
    cx = np.array([0.83, 0.87, 0.89, 0.890001, 0.91, 1.05])
    mask = oracle_inner_off_mask(cx)
    assert np.array_equal(mask, np.array([False, False, False, True, True, True])), f"bad oracle mask: {mask}"

    # 3. lcb05_pass ddof=1 exact test + parity vs cp_core.passes
    rng = np.random.default_rng(20261207)
    A = rng.normal(0.05, 0.15, size=(128, 10))
    got = lcb05_pass(A)
    manual = (A.mean(axis=1) - 0.5 * A.std(axis=1, ddof=1)) > 0.0
    assert np.array_equal(got, manual)
    edge_pos = np.array([[0.0] * 8 + [1.02, 1.02]]) + 0.002
    assert (edge_pos.mean() - 0.5 * edge_pos.std(ddof=0)) > 0.0
    assert not bool(lcb05_pass(edge_pos)[0]), "lcb05_pass did not use ddof=1!"
    try:
        sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
        import cp_core as C
        assert np.array_equal(got, C.passes(A, "lcb_0.5")), "parity mismatch with cp_core.passes"
        assert np.array_equal(lcb05_pass(edge_pos), C.passes(edge_pos, "lcb_0.5"))
        cp_note = "cp_core.passes parity verified"
    except ImportError:
        cp_note = "cp_core skipped (no torch in sandbox python)"

    # 4. --smoke + test2 refusal
    refused = False
    try:
        load_conditions("test2", smoke=True, root=ROOT)
    except ValueError:
        refused = True
    assert refused, "load_conditions('test2', smoke=True) was not refused!"

    # 5. s5_guard blocks forbidden files
    for rel in (TEST2_REL, "results/study4/conds/f5b_test_n240.json", "results/study4/s4test/ckpt_inventory.json"):
        blk = False
        try:
            s5_guard.check(ROOT / rel)
        except PermissionError:
            blk = True
        assert blk, f"s5_guard failed to block {rel}"

    print(f"eval_s5t selftest ok (inv={inv_sha[:12]}, urdf={urdf_sha[:12]}@{urdf_path}, {cp_note})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 5 Phase 2B Part I / Part II evaluation runner.")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU selftest (no GPU, no test2).")
    ap.add_argument("--part", type=int, choices=(1, 2))
    ap.add_argument("--job", help="Part I job_id (e.g. A_s1) or Part II seed job (D_s1..D_s5).")
    ap.add_argument("--conds", choices=("dev", "test2"), default="dev")
    ap.add_argument("--smoke", action="store_true", help="Dev smoke on first 16 conditions of f5b_dev_n120 (REFUSES test2).")
    ap.add_argument("--out", help="Output shard directory (default runs/study5/phase2_test[_smoke]/part{1,2}/<job>).")
    ap.add_argument("--kit", help="Fresh Kit directory path relative to repo root.")
    args = ap.parse_args(argv)

    if args.selftest:
        run_selftest()
        return

    if args.part is None or not args.job or not args.kit:
        ap.error("--part, --job, and --kit are required unless --selftest is given")

    inv, inv_sha = load_and_verify_inventory(ROOT)
    conds, cpath, csha = load_conditions(args.conds, args.smoke, root=ROOT)

    base_out = "runs/study5/phase2_test_smoke" if args.smoke else "runs/study5/phase2_test"
    if args.part == 1:
        matches = [j for j in inv["part1_jobs"] if j["job_id"] == args.job]
        if len(matches) != 1:
            raise ValueError(f"Unknown Part I job {args.job!r}")
        job = matches[0]
        out_dir = ROOT / (args.out if args.out else f"{base_out}/part1/{job['job_id']}")
        run_part1(job, conds, cpath, csha, out_dir, args.kit, inv_sha, args.smoke)
    else:
        matches = [j for j in inv["part2_jobs"] if j["job_id"] in (args.job, f"{args.job}_p300k_gate")]
        if len(matches) != 1:
            raise ValueError(f"Unknown Part II job {args.job!r} (expected D_s1..D_s5)")
        job = matches[0]
        short_name = f"D_s{job['seed']}"
        out_dir = ROOT / (args.out if args.out else f"{base_out}/part2/{short_name}")
        run_part2(job, conds, cpath, csha, out_dir, args.kit, inv_sha, args.smoke)


if __name__ == "__main__":
    main()
