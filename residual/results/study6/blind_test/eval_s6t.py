"""Evaluation functions of the cup experiments (one Isaac process per call); the programs eval_s6f*, eval_s6g, eval_s6h_test,
eval_s6j, eval_s6ro, eval_s6rc and eval_s6rq import them.
  run_part6a : deterministic actor, one or more checkpoints of one seed (EvalRngGuard + twin actor double-load check);
               tag sft0 = the base model (exact zero head: w = 0, r = 0)
  _run_stoch_models_shared_base : stochastic actor on a frozen stage 1, several gate modes on the same conditions
               always_on, lcb05 (mean - 0.5 std > 0 over 10 critics, ddof = 1), markov_matched ([seed, cond_id, 6040]),
               fixed_scale_matched (alpha = p_on * 0.20)
make_env_f5b is used unmodified: enable_enhanced_determinism must be False. The SO-101 URDF is checked by urdf_s6
(sha256 3a65d2d3...). The process ends through M.shutdown(sim, env, client, code) inside finally.
Success rates go to the result files only, not to stdout or status.json.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))

import copy  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/probe_det"))
from analyze_s6b import ALPHA_RES, MARKOV_SEED_TAG, sample_markov_sequence  # noqa: E402

DEV_REL = "results/study4/conds/f5b_dev_n120.json"
DEV_SHA_PINNED = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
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
    "results/study6/blind_test/eval_s6t.py",
    "results/study6/common/urdf_s6.py",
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


def load_dev(root: Path = ROOT) -> tuple[list, str, str]:
    raw = (root / DEV_REL).read_bytes()
    h = sha256_bytes(raw)
    assert h == DEV_SHA_PINNED, f"{DEV_REL}: sha256 mismatch"
    return json.loads(raw)["conditions"], DEV_REL, h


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
