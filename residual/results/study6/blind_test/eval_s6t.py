"""Study 6 Phase 2 (`blind_test`): single-open blind evaluation runner for 30 shards (34,800 episodes on f5b_test3_n240).

s6_guard discipline:
  - Installs s6_guard.install() unconditionally at module load (ZERO whitelist).
  - --smoke / --conds dev / --selftest NEVER touch test/test2/test3 (--smoke --conds test3 raises ValueError).
  - ONLY under formal --conds test3 (not --smoke), after verifying ALL pin constants are locked (not None),
    reviews/S6_blind_open_review_20261208.md exists, DESIGN_s6.md / ckpt_inventory_s6t.json / markov_targets_s6.json
    match pinned SHA-256, overlap_check_s6.json pass==true, and f5b_test3_n240.json is non-symlink + 0o444,
    calls s6_guard.install(allow=[test3_real]) ONLY (NEVER Study 4 f5b_test_n240 or Study 5 f5b_test2_n240).

Physical fidelity:
  - Unmodified make_env_f5b -> hard-asserts enable_enhanced_determinism is False on every shard.
  - Verified SO-101 URDF bound via urdf_s6.bind_verified_urdf(status) (3a65d2d3...).
  - Exits via M.shutdown(sim, env, client, code) inside finally.

Three parts (30 shards total):
  - Part 6A (20 shards, det, EvalRngGuard + twin actor double-load check):
      A900_s1..5 (6 ckpts: p500k..p600k, p800k..p900k), B600_s1..5 (6 ckpts: p200k..p300k, p500k..p600k),
      A_s1..5 (4 tags: sft0 [pure zero-head DSRLM6 = exact frozen sft_locked, w=0, r=0] + p500k..p600k),
      B_s1..5 (3 ckpts: p200k..p300k).
  - Part 6C (5 shards: D_s1..5@300k, 4 stoch modes):
      stoch_always_on, stoch_lcb05, stoch_markov_matched ([seed, cond_id, 6040]), stoch_fixed_scale_matched (alpha=p_on*0.20).
  - Part 6D (5 shards: CD_s1..5, shared frozen S1_s<k>@300k, 6 stoch modes):
      C_s<k>@300k (4 modes: always_on, lcb05, markov_matched, fixed_scale_matched) + Dlcb05_s<k>@300k (2 modes: always_on, lcb05).

NEVER prints or writes any success rate to stdout or status.json.

Usage (repo root):
  CPU selftest:
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $PY \
        results/study6/blind_test/eval_s6t.py --selftest
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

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
import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/probe_det"))
from analyze_s6b import ALPHA_RES, MARKOV_SEED_TAG, sample_markov_sequence  # noqa: E402

INVENTORY_REL = "results/study6/blind_test/ckpt_inventory_s6t.json"
MARKOV_TARGETS_REL = "results/study6/probe_det/markov_targets_s6.json"
TEST3_REL = "results/study6/conds/f5b_test3_n240.json"
DEV_REL = "results/study4/conds/f5b_dev_n120.json"
DEV_SHA_PINNED = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
DESIGN_REL = "results/study6/DESIGN_s6.md"
REVIEW_REL = "reviews/S6_blind_open_review_20261208.md"
OVERLAP_REL = "runs/study6/blind_test/overlap_check_s6.json"

# PENDING_LOCK_AFTER_STAGE1: populated and committed BEFORE single-open test3 gate
INVENTORY_SHA_PINNED: str | None = None
TEST3_SHA_PINNED: str | None = None
MARKOV_TARGETS_SHA_PINNED: str | None = None
DESIGN_SHA_PINNED: str | None = None

N_ENV = 16
SMOKE_N = 16
MAX_MARKOV_STEPS = 45

PART6C_MODES = (
    ("always_on", "stoch_always_on"),
    ("lcb05", "stoch_lcb05"),
    ("markov_matched", "stoch_markov_matched"),
    ("fixed_scale_matched", "stoch_fixed_scale_matched"),
)
PART6D_C_MODES = (
    ("always_on", "C_stoch_always_on"),
    ("lcb05", "C_stoch_lcb05"),
    ("markov_matched", "C_stoch_markov_matched"),
    ("fixed_scale_matched", "C_stoch_fixed_scale_matched"),
)
PART6D_DLCB_MODES = (
    ("always_on", "Dlcb05_stoch_always_on"),
    ("lcb05", "Dlcb05_stoch_lcb05"),
)

CODE_TO_HASH = (
    DESIGN_REL,
    "results/study6/blind_test/eval_s6t.py",
    "results/study6/blind_test/overlap_s6t.py",
    "results/study6/common/s6_guard.py",
    "results/study6/common/urdf_s6.py",
    "results/study6/common/run_gpu_s6.py",
    "results/study6/probe_det/analyze_s6b.py",
    "results/study5/critic_probe_v2/cp2_core.py",
    "results/study5/phase2_train/dsrl_s5p2.py",
    "results/study4/gate2/dsrl_g2.py",
    "src/t1rl/rl/dsrl.py",
    "src/t1rl/rl/sac.py",
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return urdf_s6.sha256_file(path)


def lcb05_pass(a_mat) -> np.ndarray:
    A = np.asarray(a_mat, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] < 2:
        raise ValueError(f"lcb05_pass requires 2D array with >=2 critics, got {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("lcb05_pass received non-finite advantage values")
    return (A.mean(axis=1) - 0.5 * A.std(axis=1, ddof=1)) > 0.0


def fixed_scale_alpha(target: dict) -> float:
    """Compute alpha = p_on * 0.20 and assert parity with frozen target['alpha_fixed_scale']."""
    p_on = float(target["p_on"])
    alpha = p_on * ALPHA_RES
    assert 0.0 <= p_on <= 1.0 and abs(alpha - float(target["alpha_fixed_scale"])) < 1e-12
    return alpha


def build_batch_markov_matrix(ids_c: list[int], seed: int, target: dict, n_env: int = N_ENV,
                              n_steps: int = MAX_MARKOV_STEPS) -> np.ndarray:
    """Build deterministic [n_env, n_steps] boolean Markov gate matrix using independent RNG [seed, cond_id, 6040]."""
    p_init = float(target["p_init"])
    p11 = float(target["P11_star"])
    p01 = float(target["P01_star"])
    assert abs(p_init * p11 + (1.0 - p_init) * p01 - p_init) < 1e-12, "Markov target violates stationary marginal"
    mat = np.zeros((n_env, n_steps), dtype=bool)
    for slot, cid in enumerate(ids_c):
        mat[slot] = sample_markov_sequence(seed, int(cid), n_steps, p_init, p11, p01)
    return mat


def _require_pins_locked():
    missing = [
        name for name, val in (
            ("INVENTORY_SHA_PINNED", INVENTORY_SHA_PINNED),
            ("TEST3_SHA_PINNED", TEST3_SHA_PINNED),
            ("MARKOV_TARGETS_SHA_PINNED", MARKOV_TARGETS_SHA_PINNED),
            ("DESIGN_SHA_PINNED", DESIGN_SHA_PINNED),
        )
        if val is None
    ]
    if missing:
        raise RuntimeError(f"REFUSED: pin constants not locked yet ({', '.join(missing)})")


def load_and_verify_inventory(root: Path = ROOT, require_pin: bool = True) -> tuple[dict, str]:
    inv_p = root / INVENTORY_REL
    assert inv_p.is_file(), f"Missing inventory: {inv_p}"
    inv_sha = sha256_file(inv_p)
    if require_pin:
        _require_pins_locked()
        assert inv_sha == INVENTORY_SHA_PINNED, f"Inventory sha mismatch: {inv_sha} != {INVENTORY_SHA_PINNED}"
    inv = json.loads(inv_p.read_text(encoding="utf-8"))
    assert len(inv["part6a_jobs"]) == 20 and len(inv["part6c_jobs"]) == 5 and len(inv["part6d_jobs"]) == 5
    return inv, inv_sha


def load_conditions(conds_mode: str, smoke: bool, root: Path = ROOT) -> tuple[list, str, str]:
    if smoke and conds_mode == "test3":
        raise ValueError("REFUSED: --smoke is strictly forbidden with --conds test3")

    if conds_mode == "dev":
        raw = (root / DEV_REL).read_bytes()
        h = sha256_bytes(raw)
        assert h == DEV_SHA_PINNED, f"{DEV_REL}: sha256 mismatch"
        conds = json.loads(raw)["conditions"]
        return (conds[:SMOKE_N] if smoke else conds), DEV_REL, h

    if conds_mode == "test3":
        _require_pins_locked()
        rev_p = root / REVIEW_REL
        if not rev_p.is_file() or rev_p.stat().st_size == 0:
            raise RuntimeError(f"REFUSED: missing or empty review gate {rev_p}")
        des_sha = sha256_file(root / DESIGN_REL)
        if des_sha != DESIGN_SHA_PINNED:
            raise RuntimeError(f"REFUSED: DESIGN_s6.md sha mismatch ({des_sha} != {DESIGN_SHA_PINNED})")
        mk_sha = sha256_file(root / MARKOV_TARGETS_REL)
        if mk_sha != MARKOV_TARGETS_SHA_PINNED:
            raise RuntimeError(f"REFUSED: markov_targets_s6.json sha mismatch ({mk_sha} != {MARKOV_TARGETS_SHA_PINNED})")

        ov_p = root / OVERLAP_REL
        if not ov_p.is_file():
            raise RuntimeError(f"REFUSED: missing {ov_p} (run overlap_s6t.py --open_test3 first)")
        ov = json.loads(ov_p.read_text(encoding="utf-8"))
        if ov.get("pass") is not True or ov.get("zero_overlap") is not True:
            raise RuntimeError(f"REFUSED: overlap_check_s6.json not passing ({ov.get('stop_reasons')})")
        if (ov.get("files_sha256") or {}).get(TEST3_REL) != TEST3_SHA_PINNED:
            raise RuntimeError("REFUSED: overlap_check_s6.json test3 sha mismatch")

        t3_p = root / TEST3_REL
        if t3_p.is_symlink():
            raise RuntimeError(f"REFUSED: {t3_p} must not be a symlink")
        test3_real = os.path.realpath(t3_p)
        if test3_real != os.path.realpath(str(root / TEST3_REL)) or not os.path.isfile(test3_real):
            raise RuntimeError(f"REFUSED: test3 realpath mismatch ({test3_real})")
        mode = stat.S_IMODE(os.stat(test3_real).st_mode)
        if mode != 0o444:
            raise RuntimeError(f"REFUSED: {test3_real} mode is {oct(mode)}, expected 0o444")

        # Single-path whitelist for f5b_test3_n240.json ONLY (NEVER Study 4 test or Study 5 test2)
        s6_guard.install(allow=[test3_real])

        raw = Path(test3_real).read_bytes()
        h = sha256_bytes(raw)
        if h != TEST3_SHA_PINNED:
            raise RuntimeError(f"REFUSED: f5b_test3_n240.json sha256 mismatch ({h} != {TEST3_SHA_PINNED})")
        conds = json.loads(raw)["conditions"]
        ids = [int(c["id"]) for c in conds]
        assert len(conds) == 240 and all(a < b for a, b in zip(ids, ids[1:])), "test3: not 240 ascending ids"
        cells = [int(c["cell"]) for c in conds]
        zones = [c["zone"] for c in conds]
        assert all(cells.count(i) == 24 for i in range(10)), "test3: not 24 per cell 0..9"
        assert zones.count("inner") == 72 and zones.count("outer") == 168, "test3: not 72 inner + 168 outer"
        return conds, TEST3_REL, h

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
    import torch

    a = runner.sac.actor
    if ckpt_entry["tag"] == "sft0":
        a.load_state_dict(pristine.state_dict(), strict=True)
        head, n = a.head, runner.buf.w.shape[1]
        assert not head.weight.any() and not head.bias[:n].any() and not _actor_probe_output(a).any(), \
            "sft0: actor mean is not exact zero"
        runner.c = dict(fresh_c)
        return

    pt_path = root / ckpt_entry["ckpt_rel"]
    raw = pt_path.read_bytes()
    assert sha256_bytes(raw) == ckpt_entry["ckpt_sha256"], f"{pt_path}: sha256 changed before load"
    st = torch.load(io.BytesIO(raw), map_location=runner.dev, weights_only=False)
    assert st["counters"]["env_steps"] == ckpt_entry["env_steps"] and st["counters"]["n_actor"] > 0
    a.load_state_dict(st["actor"], strict=True)

    twin = copy.deepcopy(pristine)
    twin.load_state_dict(torch.load(io.BytesIO(raw), map_location=runner.dev, weights_only=False)["actor"], strict=True)
    out1, out2 = _actor_probe_output(a), _actor_probe_output(twin)
    assert not _actor_probe_output(pristine).any()
    assert torch.equal(out1, out2) and out1.any(), f"{pt_path}: twin actor double-load check failed"
    runner.c = dict(st["counters"])


def _warm_render_3(runner):
    obs, _ = runner.env.reset()
    runner._reset_all(obs)
    for _ in range(3):
        runner.rerender = True
        runner._observe()


def run_part6a(job: dict, conds: list, cpath: str, csha: str, out: Path, kit_rel: str, inv_sha: str, smoke: bool):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate2"))
    import run_s4g2 as G2R

    S3, V1, M = G2R.S3, G2R.V1, G2R.M
    S3.verify_sft()
    for ck in job["checkpoints"]:
        if ck["ckpt_rel"] is not None:
            assert sha256_file(ROOT / ck["ckpt_rel"]) == ck["ckpt_sha256"]
    if job["stage1"] is not None:
        assert sha256_file(ROOT / job["stage1"]["ckpt_rel"]) == job["stage1"]["ckpt_sha256"]

    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {
        "part": "6a",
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
        from t1rl.rl.vla_client import VLAClient

        urdf_s6.bind_verified_urdf(status)
        put()

        env = make_env_f5b(N_ENV, job["env_seed"])
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert status["enable_enhanced_determinism"] is False

        stage1 = None
        if job["stage1"] is not None:
            s1_run = ROOT / Path(job["stage1"]["ckpt_rel"]).parents[1]
            stage1 = G2.FrozenStage1(s1_run, 300032, env.device)
            assert stage1.source["model_sha256"] == job["stage1"]["ckpt_sha256"]

        arm = job["arm"]
        base_cls = {"A900": G2.dsrl_m6.DSRLM6, "A": G2.dsrl_m6.DSRLM6, "B600": G2.Stage2Prog, "B": G2.Stage2Prog}[arm]
        kw = {"variant": "RES_a020"} if arm in ("A900", "A") else {"stage1": stage1}
        cls = V1.guarded(base_cls, SG, rec)

        client = VLAClient(str(ROOT / S3.SFT), str(out / "logs/vla_server.log"))
        runner = cls(env, client, "R0", job["seed"], str(out / "runner"), device=env.device, **kw)
        _warm_render_3(runner)
        pristine = copy.deepcopy(runner.sac.actor)
        fresh_c = dict(runner.c)
        is_stage2 = stage1 is not None

        tot_mm = 0
        for ck in job["checkpoints"]:
            if ck["tag"] == "sft0":
                assert not is_stage2 and arm == "A", "sft0 must run ONLY inside stage-1-free A shard (exact sft_locked)"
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
            assert [int(x["cond"]) for x in doc["episodes"]] == [int(c["id"]) for c in conds]
            assert summ["n"] == len(conds) == doc["summary"]["n"]
            assert summ["termination_mismatch"] == 0
            tot_mm += int(summ["termination_mismatch"])

            calls = rec["evaluate_calls"][n_calls0:]
            assert len(calls) == 1 and calls[0]["gen_state_equal"] is True
            if is_stage2:
                assert cc_delta == 0 and stage1.verify()
            if tag == "sft0":
                act_file = ev_dir / "eval" / f"actions_{step:08d}.npz"
                assert act_file.is_file(), f"sft0 missing {act_file}"
                npz = np.load(act_file)
                assert np.all(npz["a"] == 0.0) and np.array_equal(npz["exec"], npz["raw"]), \
                    "sft0 actions_00000000.npz failed exact zero-noise zero-residual check"

            log_file = ev_dir / "logs" / "eval.jsonl"
            status["evaluations"].append({
                "tag": tag,
                "window": ck.get("window"),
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
            print(f"[eval_s6t 6A] {job['job_id']} {tag}: n={summ['n']} mismatch={summ['termination_mismatch']} wall={wall:.1f}s", flush=True)

        status["termination_mismatch"] = tot_mm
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


def _run_stoch_models_shared_base(part_tag: str, job_id: str, seed: int, env_seed: int, stage1_ref: dict,
                                  model_specs: list[dict], conds: list, cpath: str, csha: str, out: Path,
                                  kit_rel: str, inv_sha: str, smoke: bool):
    """Shared engine for Part 6C (D: 4 modes) and Part 6D (C: 4 modes + Dlcb05: 2 modes) on one frozen S1_s<k>@300k."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate2"))
    sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
    sys.path.insert(0, str(ROOT / "results/study5/critic_probe_v2"))
    import cp2_core as K2
    import cp_core as C
    import run_s4g2 as G2R

    S3, M = G2R.S3, G2R.M
    S3.verify_sft()
    assert sha256_file(ROOT / stage1_ref["ckpt_rel"]) == stage1_ref["ckpt_sha256"]
    for ms in model_specs:
        assert sha256_file(ROOT / ms["checkpoint"]["ckpt_rel"]) == ms["checkpoint"]["ckpt_sha256"]

    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    status = {
        "part": part_tag,
        "job_id": job_id,
        "seed": seed,
        "env_seed": env_seed,
        "smoke": smoke,
        "conds": {"path": cpath, "sha256": csha, "n": len(conds)},
        "inventory_sha256": inv_sha,
        "stage1_ckpt_rel": stage1_ref["ckpt_rel"],
        "stage1_ckpt_sha256": stage1_ref["ckpt_sha256"],
        "models": [{"arm": ms["arm"], "ckpt_rel": ms["checkpoint"]["ckpt_rel"], "ckpt_sha256": ms["checkpoint"]["ckpt_sha256"]}
                   for ms in model_specs],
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

        urdf_s6.bind_verified_urdf(status)
        put()

        class EnvTapS6T:
            def __init__(self, inner_env, runner):
                self.__dict__.update(env=inner_env, runner=runner)

            def reset_to(self, state, ids, **kw):
                r = self.runner
                r.batch += 1
                r.m = 0
                batch_conds = r.cur_conds[N_ENV * r.batch: N_ENV * r.batch + len(ids)]
                ids_c = [c["id"] for c in batch_conds]
                assert len(ids_c) == len(ids), "batch/condition bookkeeping mismatch"
                r.gens = K2.grid_generators(ids_c, r.k_seed, r.N)
                if r.gate_rule == "markov_matched":
                    r.batch_markov = build_batch_markov_matrix(ids_c, r.k_seed, r.markov_target, r.N, MAX_MARKOV_STEPS)
                else:
                    r.batch_markov = None
                return self.env.reset_to(state, ids, **kw)

            def __getattr__(self, k):
                return getattr(self.env, k)

        class GateRunnerS6T(G2.Stage2):
            def _act(self, img, q, low, deterministic, during=None):
                assert deterministic, "GateRunnerS6T._act serves frozen evaluate only"
                D, S, dev = G2.D, G2.D.S, self.dev
                self.client.send(img, q, phase=S.PREFIX)
                _, _, feats = self.client.wait()
                feat = torch.from_numpy(D.features_v1(feats)).to(dev)
                with torch.no_grad():
                    a_r, logp = C.sample_with_eps(self.sac.actor, feat, low, C.draw_eps(self.gens).to(dev))
                w = self.stage1.w(feat, low)
                sent = w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
                want = self.check1.w(feat, low)[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
                assert sent.tobytes() == want.tobytes(), "w sent differs from independently rebuilt Stage 1 actor"
                self.client.send(None, None, sent, phase=S.DENOISE, n=len(w))
                raw, _, _ = self.client.wait()

                b = len(self.cur_conds[N_ENV * self.batch: N_ENV * self.batch + self.N])
                alpha_use = C.ALPHA_RES
                a_mean = a_std = lcb = None
                if self.gate_rule == "always_on":
                    on = np.ones(self.N, dtype=bool)
                elif self.gate_rule == "lcb05":
                    stage = self.term.machine.stage.to(dev)
                    AD, _ = C.a_matrix(self.sac.critic, feat, low, self.priv, stage, a_r, self.sac.actor)
                    ad_np = AD.T.cpu().numpy()
                    on = lcb05_pass(ad_np)
                    assert np.array_equal(on, C.passes(ad_np, "lcb_0.5")), "lcb05 parity mismatch vs cp_core.passes"
                    a_mean = ad_np.mean(axis=1)[:b].tolist()
                    a_std = ad_np.std(axis=1, ddof=1)[:b].tolist()
                    lcb = (ad_np.mean(axis=1) - 0.5 * ad_np.std(axis=1, ddof=1))[:b].tolist()
                elif self.gate_rule == "markov_matched":
                    assert self.m < self.batch_markov.shape[1], f"decision m={self.m} exceeded MAX_MARKOV_STEPS"
                    on = self.batch_markov[:, self.m].copy()
                elif self.gate_rule == "fixed_scale_matched":
                    on = np.ones(self.N, dtype=bool)
                    alpha_use = float(self.fixed_alpha)
                else:
                    raise ValueError(f"Unknown gate_rule: {self.gate_rule!r}")

                ex = G2.X.apply_res(raw, a_r.cpu().numpy().astype(np.float64) / C.SCALE, alpha_use, on, C.CH)
                self.dec_log.append({
                    "batch": self.batch,
                    "m": self.m,
                    "gate_rule": self.gate_rule,
                    "alpha_used": float(alpha_use),
                    "ddof": 1 if self.gate_rule == "lcb05" else None,
                    "on": on[:b].tolist(),
                    "logp": logp[:b].cpu().tolist(),
                    "a_mean": a_mean,
                    "a_std": a_std,
                    "lcb05": lcb,
                })
                self.m += 1
                if self._ev is not None:  # frozen DSRLX.evaluate saves these as actions_*.npz (same as study 5 eval_s5t)
                    self._ev.append({
                        "t": int(self.env.episode_length_buf[0]),
                        "a": torch.cat([w, a_r], 1).cpu().numpy().astype(np.float32),
                        "raw": np.array(raw[:, :C.CH], np.float32, copy=True),
                        "exec": np.array(ex[:, :C.CH], np.float32, copy=True),
                    })
                return feat, a_r, torch.from_numpy(ex).to(dev)

        env = make_env_f5b(N_ENV, env_seed)
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert status["enable_enhanced_determinism"] is False

        s1_run = ROOT / Path(stage1_ref["ckpt_rel"]).parents[1]
        stage1 = G2.FrozenStage1(s1_run, 300032, env.device)
        assert stage1.source["model_sha256"] == stage1_ref["ckpt_sha256"]

        client = VLAClient(str(ROOT / S3.SFT), str(out / "logs/vla_server.log"))
        runner = GateRunnerS6T(env, client, "R0", seed, str(out / "runner"), device=env.device, stage1=stage1)
        pristine = copy.deepcopy(runner.sac.actor)

        _warm_render_3(runner)
        runner.env = EnvTapS6T(runner.env, runner)

        tot_mm = 0
        prev_probe = None
        for ms in model_specs:
            ck = ms["checkpoint"]
            pt_path = ROOT / ck["ckpt_rel"]
            raw_m = pt_path.read_bytes()
            assert sha256_bytes(raw_m) == ck["ckpt_sha256"]
            st_m = torch.load(io.BytesIO(raw_m), map_location=runner.dev, weights_only=False)
            assert st_m["counters"]["env_steps"] == ck["env_steps"]
            runner.sac.actor.load_state_dict(st_m["actor"], strict=True)
            runner.sac.critic.load_state_dict(st_m["critic"], strict=True)
            runner.sac.critic.eval().requires_grad_(False)
            runner.sac.actor.eval().requires_grad_(False)
            if "log_alpha" in st_m:
                runner.sac.log_alpha.data.copy_(st_m["log_alpha"].to(runner.dev))
            runner.c = dict(st_m["counters"])

            twin = copy.deepcopy(pristine)
            twin.load_state_dict(torch.load(io.BytesIO(raw_m), map_location=runner.dev, weights_only=False)["actor"], strict=True)
            cur_probe = _actor_probe_output(runner.sac.actor)
            assert torch.equal(cur_probe, _actor_probe_output(twin)) and cur_probe.any()
            if prev_probe is not None:
                assert not torch.equal(cur_probe, prev_probe), f"{ms['arm']} actor identical to previous model!"
            prev_probe = cur_probe.clone()

            step = int(runner.c["env_steps"])
            mk_t = ms.get("markov_target")
            for gate_rule, mode_dir in ms["modes"]:
                d = out / mode_dir
                for sub in ("eval", "logs"):
                    (d / sub).mkdir(parents=True, exist_ok=False)
                runner.run_dir = str(d)
                runner.gate_rule = gate_rule
                runner.k_seed = int(seed)
                runner.cur_conds = conds
                runner.markov_target = mk_t if gate_rule == "markov_matched" else None
                runner.fixed_alpha = fixed_scale_alpha(mk_t) if gate_rule == "fixed_scale_matched" else C.ALPHA_RES
                runner.dec_log = []
                runner.batch = -1

                t0 = time.time()
                summ = G2.X.DSRLX.evaluate(runner, conds, mode_dir)
                wall = time.time() - t0

                ev_file = d / "eval" / f"eval_{step:08d}.json"
                doc = json.loads(ev_file.read_text(encoding="utf-8"))
                eps = doc["episodes"]
                assert [int(x["cond"]) for x in eps] == [int(c["id"]) for c in conds]
                assert summ["n"] == len(conds) == doc["summary"]["n"]
                assert summ["termination_mismatch"] == 0
                tot_mm += int(summ["termination_mismatch"])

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
                    "arm": ms["arm"],
                    "mode_dir": mode_dir,
                    "gate_rule": gate_rule,
                    "alpha_used": float(runner.fixed_alpha),
                    "markov_target_key": ms.get("markov_target_key") if gate_rule in ("markov_matched", "fixed_scale_matched") else None,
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
                print(f"[eval_s6t {part_tag}] {job_id} {mode_dir}: n={summ['n']} mismatch=0 on={on_k}/{dec_n} alpha={runner.fixed_alpha:.4f} wall={wall:.1f}s", flush=True)

        assert stage1.verify(), "stage1 file changed during evaluation"
        status["termination_mismatch"] = tot_mm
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
    # 1. Verified URDF + frozen ik3.TCP()
    urdf_path, urdf_sha = urdf_s6.bind_verified_urdf()
    assert urdf_sha == urdf_s6.URDF_SHA_PINNED
    sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))
    import ik3

    xyz = ik3.TCP()(np.zeros((2, 6), dtype=np.float64))
    assert xyz.shape == (2, 3) and np.all(np.isfinite(xyz))

    # 2. lcb05_pass + fixed_scale_alpha + Markov batch matrix independence & invariants
    rng = np.random.default_rng(20261208)
    A = rng.normal(0.05, 0.15, size=(64, 10))
    assert np.array_equal(lcb05_pass(A), (A.mean(axis=1) - 0.5 * A.std(axis=1, ddof=1)) > 0.0)
    tgt = {"p_on": 0.40, "p_init": 0.40, "P11_star": 0.40 + 0.6 * 0.60, "P01_star": 0.40 * 0.4, "alpha_fixed_scale": 0.08}
    assert abs(fixed_scale_alpha(tgt) - 0.08) < 1e-12
    m1 = build_batch_markov_matrix(list(range(16)), seed=2, target=tgt)
    m2 = build_batch_markov_matrix(list(range(16)), seed=2, target=tgt)
    assert m1.shape == (16, MAX_MARKOV_STEPS) and np.array_equal(m1, m2)

    # 3. --smoke + test3 refusal
    for fn, exc in (
        (lambda: load_conditions("test3", smoke=True, root=ROOT), ValueError),
        (lambda: load_conditions("test3", smoke=False, root=ROOT), RuntimeError),  # pins not locked yet OR missing gate
    ):
        caught = False
        try:
            fn()
        except exc:
            caught = True
        assert caught

    # 4. s6_guard blocks all 3 test sets
    for bad in (
        "results/study4/conds/f5b_test_n240.json",
        "results/study5/conds/f5b_test2_n240.json",
        TEST3_REL,
    ):
        blk = False
        try:
            s6_guard.check(ROOT / bad)
        except PermissionError:
            blk = True
        assert blk, f"s6_guard failed to block {bad}"

    print(f"eval_s6t selftest ok (urdf={urdf_sha[:12]}@{urdf_path}, pins_locked={TEST3_SHA_PINNED is not None})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 Phase 2 blind evaluation runner (Parts 6A / 6C / 6D).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--part", choices=("6a", "6c", "6d"))
    ap.add_argument("--job", help="Shard job_id: Part 6A (A900_s1..5, B600_s1..5, A_s1..5, B_s1..5), 6C (D_s1..5), 6D (CD_s1..5).")
    ap.add_argument("--conds", choices=("dev", "test3"), default="dev")
    ap.add_argument("--smoke", action="store_true", help="Dev smoke on first 16 conditions of f5b_dev_n120 (REFUSES test3).")
    ap.add_argument("--out", help="Custom output shard dir relative to repo root.")
    ap.add_argument("--kit", help="Fresh Kit directory relative to repo root.")
    args = ap.parse_args(argv)

    if args.selftest:
        run_selftest()
        return
    if not args.part or not args.job or not args.kit:
        ap.error("--part, --job, and --kit are required unless --selftest is given")

    inv, inv_sha = load_and_verify_inventory(ROOT, require_pin=(args.conds == "test3"))
    conds, cpath, csha = load_conditions(args.conds, args.smoke, root=ROOT)
    base_out = "runs/study6/blind_test_smoke" if args.smoke else "runs/study6/blind_test"

    if args.part == "6a":
        matches = [j for j in inv["part6a_jobs"] if j["job_id"] == args.job]
        if len(matches) != 1:
            raise ValueError(f"Unknown Part 6A job {args.job!r}")
        job = matches[0]
        out_dir = ROOT / (args.out or f"{base_out}/part6a/{job['job_id']}")
        run_part6a(job, conds, cpath, csha, out_dir, args.kit, inv_sha, args.smoke)
    elif args.part == "6c":
        matches = [j for j in inv["part6c_jobs"] if j["job_id"] == args.job]
        if len(matches) != 1:
            raise ValueError(f"Unknown Part 6C job {args.job!r}")
        job = matches[0]
        out_dir = ROOT / (args.out or f"{base_out}/part6c/{job['job_id']}")
        specs = [{
            "arm": "D",
            "checkpoint": job["checkpoint"],
            "markov_target_key": job["markov_target_key"],
            "markov_target": job["markov_target"],
            "modes": PART6C_MODES,
        }]
        _run_stoch_models_shared_base("6c", job["job_id"], job["seed"], job["env_seed"], job["stage1"],
                                      specs, conds, cpath, csha, out_dir, args.kit, inv_sha, args.smoke)
    else:
        matches = [j for j in inv["part6d_jobs"] if j["job_id"] == args.job]
        if len(matches) != 1:
            raise ValueError(f"Unknown Part 6D job {args.job!r}")
        job = matches[0]
        out_dir = ROOT / (args.out or f"{base_out}/part6d/{job['job_id']}")
        specs = [
            {
                "arm": "C",
                "checkpoint": job["C_checkpoint"],
                "markov_target_key": job["C_markov_target_key"],
                "markov_target": job["C_markov_target"],
                "modes": PART6D_C_MODES,
            },
            {
                "arm": "Dlcb05",
                "checkpoint": job["Dlcb05_checkpoint"],
                "markov_target_key": None,
                "markov_target": None,
                "modes": PART6D_DLCB_MODES,
            },
        ]
        _run_stoch_models_shared_base("6d", job["job_id"], job["seed"], job["env_seed"], job["stage1"],
                                      specs, conds, cpath, csha, out_dir, args.kit, inv_sha, args.smoke)


if __name__ == "__main__":
    main()
