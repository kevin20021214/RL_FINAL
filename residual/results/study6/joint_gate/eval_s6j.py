"""Study 6 joint-model evaluation gate (DESIGN_joint_gate_20261211.md): one Isaac process = one shard (model k, block, repeat r)
running two modes on the same checkpoint, conditions and seeds: always_on, then lcb05. Run only via run_s6j_gate.sh.

Model: A900_s<k> @ step_00900096 (dsrl_m6.DSRLM6, variant RES_a020, actor output a = [w (32), a_r (5)], scale 1.5),
sha256 pinned in eval_s6f.CKPT (= DESIGN section 3), re-hashed before loading actor and critic.
Path: = eval_s6t.run_part6a (guarded runner, warm render, twin actor double-load check, frozen DSRLX.evaluate writing
eval_*.json + actions_*.npz) with JointGateM6._act in place of the frozen DSRLX._act:
  - the RES_a020 branch of DSRLX._act (dsrl_x.py lines 87-123), copied;
  - block det: the actor's deterministic output (as the frozen evaluation); block stoch: cp_core.sample_with_eps with a fixed
    37-dim eps stream, one draw per env per decision (finished envs too), per-env torch generators seeded by
    SeedSequence([k, r, 6111, condition id]) at each batch reset, so both modes get the same stream;
  - mode lcb05: A_i = Q_i(s, [w, a_r]) - Q_i(s, [w, 0]) over the 10 critics, critic input exactly as the frozen
    DSRL._batch builds it (dsrl.py lines 188-190; see critic_q), residual applied iff mean - 0.5 std(ddof 1) > 0
    (parity asserted against cp_core.passes(A, "lcb_0.5")); not passed -> apply_res on=False (chunk = the VLA's, w unchanged).
env_seed: det r=1 k, det r=2 100 + k; stoch 1000 r + k. Conditions: the fixed-wall test file at 180 mm (sha256 pinned), or with
--smoke the first 16 items of calib_dev_h160.json.
Output runs/study6/joint_gate/<block>/A900_s<k>_r<r>/ (smoke: runs/study6/joint_gate_smoke/...): status.json and per mode
<mode>/eval/eval_00900096.json, actions_00900096.npz, <mode>/dec_log.json, <mode>/mode_meta.json.

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py <name> -- scripts/env_sim.sh python \
      results/study6/joint_gate/eval_s6j.py --model 1 --block det --rep 1 --kit cache/kit_s6j_det_A900_s1_r1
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
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import urdf_s6  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/fixed_wall"))
import eval_s6f as EF  # noqa: E402
import make_test_s6f as MT  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/blind_test"))
import eval_s6t as T  # noqa: E402

MM, SMOKE_MM = 180, 160
TEST_SHA = "bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a"
OUT_REL, SMOKE_REL = "runs/study6/joint_gate", "runs/study6/joint_gate_smoke"
MODES = ("always_on", "lcb05")
BLOCKS = {"det": (1, 2), "stoch": (1, 2, 3)}
MODELS = (1, 2, 3, 4, 5)
W_DIM, A_DIM, N_STAGES, EPS_TAG = 32, 37, 5, 6111
OWN_CODE = ("results/study6/joint_gate/DESIGN_joint_gate_20261211.md", "results/study6/joint_gate/eval_s6j.py",
            "results/study6/fixed_wall/eval_s6f.py", "results/study6/fixed_wall/make_test_s6f.py",
            "results/study3/m5/dsrl_x.py", "results/study3/m6/dsrl_m6.py", "results/study5/critic_probe/cp_core.py",
            "src/t1rl/rl/buffer.py")


def env_seed(block: str, k: int, r: int) -> int:
    assert k in MODELS and r in BLOCKS[block]
    return (k if r == 1 else 100 + k) if block == "det" else 1000 * r + k


def ckpt(k: int) -> dict:
    tag, nom, steps, rel, sha = EF.CKPT[("A900", k)]
    return {"tag": tag, "nominal_step": nom, "env_steps": steps, "ckpt_rel": rel, "ckpt_sha256": sha}


def plan() -> list:
    """The 25 shards in driver order (DESIGN section 5): det models 1..5 x r 1..2, then stoch models 1..5 x r 1..3."""
    return [(b, k, r) for b in BLOCKS for k in MODELS for r in BLOCKS[b]]


def eps_generators(cond_ids: list, k: int, r: int, n_env: int = T.N_ENV) -> list:
    """One CPU generator per env for a batch, seeded by (k, r, 6111, condition id); slots without a condition get id 10**6 + j."""
    import torch

    ids = [int(c) for c in cond_ids] + [10 ** 6 + j for j in range(len(cond_ids), n_env)]
    return [torch.Generator().manual_seed(int(np.random.SeedSequence([k, r, EPS_TAG, c]).generate_state(1, np.uint64)[0]) >> 1)
            for c in ids]


def critic_q(critic, feat, low, priv, stage, a):
    """(Q(s, a), Q(s, a0)) [10, N], a0 = a with a_r = 0 (w kept). The critic input is the frozen DSRL._batch one
    (src/t1rl/rl/dsrl.py:188-190): feat stored bf16 in the buffer (buffer.py:16) and read back .float(), low_c = [low, priv,
    one_hot(stage, 5)], act = the actor's output in its scaled units, as stored by DSRLX._act (dsrl_x.py:110-114, a_r = 0
    for a decision without the residual)."""
    import torch
    import torch.nn.functional as F

    n = len(a)
    a0 = a.clone()
    a0[:, W_DIM:] = 0.0
    f = feat.to(torch.bfloat16).float()
    low_c = torch.cat([low, priv, F.one_hot(stage.long(), N_STAGES).float()], 1)
    with torch.no_grad():
        q, q0 = critic(f.repeat(2, 1), low_c.repeat(2, 1), torch.cat([a, a0])).split(n, 1)
    return q, q0


def gate_cls(M6, C):
    """DSRLM6 with the evaluation gate; M6 = the dsrl_m6 module, C = cp_core (both imported after the Isaac launch)."""
    import torch

    X = M6.X
    D = X.D

    class JointGateM6(M6.DSRLM6):
        def _act(self, img, q, low, deterministic, during=None):
            assert deterministic and during is None and self.variant == "RES_a020", "JointGateM6._act serves evaluate only"
            S, v, scale = D.S, self.v, self.sac.actor.scale
            self.client.send(img, q, phase=S.PREFIX)
            _, lat1, feats = self.client.wait()
            feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
            with torch.no_grad():
                if self.block == "det":
                    a, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=True)
                    logp = None
                else:
                    a, logp = C.sample_with_eps(self.sac.actor, feat, low, C.draw_eps(self.gens, A_DIM).to(self.dev))
            w = a[:, :W_DIM]
            self.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
            raw, lat2, _ = self.client.wait()
            self._sys["vla_ms"] += lat1 + lat2
            self._sys["vla_n"] += 1
            an = a.cpu().numpy()
            r = an[:, W_DIM:].astype(np.float64) / scale
            stage = self.term.machine.stage.clone()
            b = len(self.cur_conds[T.N_ENV * self.batch: T.N_ENV * self.batch + self.N])
            rec = {"batch": self.batch, "m": self.m, "mode": self.mode, "stage": stage[:b].tolist(),
                   "logp": None if logp is None else logp[:b].cpu().tolist()}
            if self.mode == "always_on":
                on = np.ones(len(r), bool)
            else:
                assert self.mode == "lcb05", self.mode
                qa, q0 = critic_q(self.sac.critic, feat, low, self.priv, stage.to(self.dev), a)
                A = (qa - q0).T.cpu().numpy().astype(np.float64)
                on = T.lcb05_pass(A)
                assert np.array_equal(on, C.passes(A, "lcb_0.5")), "lcb05 parity mismatch vs cp_core.passes"
                m_, s_ = A.mean(1), A.std(1, ddof=1)
                rec.update(a_mean=m_[:b].tolist(), a_std=s_[:b].tolist(), lcb05=(m_ - 0.5 * s_)[:b].tolist())
            ex = X.apply_res(raw, r, v["alpha"], on, D.CH)
            rec["on"] = on[:b].tolist()
            self.dec_log.append(rec)
            self.m += 1
            if self._ev is not None:  # frozen DSRLX.evaluate saves these as actions_*.npz
                self._ev.append({"t": int(self.env.episode_length_buf[0]), "a": an.astype(np.float32),
                                 "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                                 "exec": np.array(ex[:, :D.CH], np.float32, copy=True)})
            return feat, a, torch.from_numpy(ex).to(self.dev)

    return JointGateM6


class EnvTap:
    """Counts batches for dec_log and (block stoch) sets the batch's eps generators at each reset_to (as eval_s6t's EnvTapS6T)."""

    def __init__(self, inner_env, runner):
        self.__dict__.update(env=inner_env, runner=runner)

    def reset_to(self, state, ids, **kw):
        r = self.runner
        r.batch += 1
        r.m = 0
        ids_c = [c["id"] for c in r.cur_conds[T.N_ENV * r.batch: T.N_ENV * r.batch + len(ids)]]
        assert len(ids_c) == len(ids), "batch/condition bookkeeping mismatch"
        r.gens = eps_generators(ids_c, r.k_seed, r.rep, r.N) if r.block == "stoch" else None
        return self.env.reset_to(state, ids, **kw)

    def __getattr__(self, k):
        return getattr(self.env, k)


def gate_counts(dec_log: list, eps: list, n_env: int = T.N_ENV) -> tuple[int, int]:
    """(on_k, dec_n) over decisions taken while the episode was running (16 m < length), as eval_s6t."""
    on_k = dec_n = 0
    for j, ep in enumerate(eps):
        bi, jj = divmod(j, n_env)
        for dl in dec_log:
            if dl["batch"] == bi and 16 * dl["m"] < int(ep["length"]):
                dec_n += 1
                on_k += int(bool(dl["on"][jj]))
    return on_k, dec_n


def run(k: int, block: str, rep: int, conds: list, cpath: str, csha: str, out: Path, kit_rel: str, smoke: bool):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate2"))
    sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
    import run_s4g2 as G2R

    S3, V1, M = G2R.S3, G2R.V1, G2R.M
    S3.verify_sft()
    ck = ckpt(k)
    assert T.sha256_file(ROOT / ck["ckpt_rel"]) == ck["ckpt_sha256"], f"{ck['ckpt_rel']}: sha256 != pin"
    es = env_seed(block, k, rep)
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {"what": "S6 joint-model evaluation gate (DESIGN_joint_gate_20261211.md)", "model": f"A900_s{k}",
              "block": block, "rep": rep, "env_seed": es, "eps_seed": [k, rep, EPS_TAG] if block == "stoch" else None,
              "smoke": smoke, "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "checkpoint": ck,
              "code_sha256": {c: T.sha256_file(ROOT / c) for c in T.CODE_TO_HASH + OWN_CODE},
              "python": platform.python_version(), "sys_executable": sys.executable, "start": time.time(),
              "stopped": None, "modes": []}
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")  # noqa: E731
    put()

    sim = env = client = None
    code = 1
    try:
        M.KIT_ROOT = str(ROOT / kit_rel)
        sim = M.launch()
        import torch
        import cp_core as C
        import dsrl_g2 as G2
        import s3_guards as SG
        from f5b_env import make_env_f5b
        from t1rl.rl.vla_client import VLAClient

        urdf_s6.bind_verified_urdf(status)
        put()
        env = make_env_f5b(T.N_ENV, es)
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert status["enable_enhanced_determinism"] is False

        cls = V1.guarded(gate_cls(G2.dsrl_m6, C), SG, rec)
        client = VLAClient(str(ROOT / S3.SFT), str(out / "logs/vla_server.log"))
        runner = cls(env, client, "R0", k, str(out / "runner"), device=env.device, variant="RES_a020")
        assert runner.sac.actor.scale == C.SCALE and runner.v["alpha"] == C.ALPHA_RES and runner.buf.w.shape[1] == A_DIM
        T._warm_render_3(runner)
        pristine = copy.deepcopy(runner.sac.actor)
        T._load_actor_verified(runner, pristine, dict(runner.c), ck, root=ROOT)
        raw_m = (ROOT / ck["ckpt_rel"]).read_bytes()
        assert T.sha256_bytes(raw_m) == ck["ckpt_sha256"]
        st = torch.load(io.BytesIO(raw_m), map_location=runner.dev, weights_only=False)
        runner.sac.critic.load_state_dict(st["critic"], strict=True)
        runner.sac.critic.eval().requires_grad_(False)
        assert all(torch.equal(p, st["critic"][n]) for n, p in runner.sac.critic.state_dict().items())
        step = int(runner.c["env_steps"])
        assert step == ck["env_steps"]
        runner.env = EnvTap(runner.env, runner)
        runner.block, runner.k_seed, runner.rep, runner.cur_conds = block, k, rep, conds

        tot_mm = 0
        for mode in MODES:
            d = out / mode
            for sub in ("eval", "logs"):
                (d / sub).mkdir(parents=True, exist_ok=False)
            runner.run_dir, runner.mode, runner.dec_log, runner.batch = str(d), mode, [], -1
            n0 = len(rec["evaluate_calls"])
            t0 = time.time()
            summ = runner.evaluate(conds, mode)
            wall = time.time() - t0
            calls = rec["evaluate_calls"][n0:]
            assert len(calls) == 1 and calls[0]["gen_state_equal"] is True

            ev_file, act_file = d / "eval" / f"eval_{step:08d}.json", d / "eval" / f"actions_{step:08d}.npz"
            eps = json.loads(ev_file.read_text(encoding="utf-8"))["episodes"]
            assert [int(x["cond"]) for x in eps] == [int(c["id"]) for c in conds]
            assert summ["n"] == len(conds) and act_file.is_file()
            tot_mm += int(summ["termination_mismatch"])
            dec_file = d / "dec_log.json"
            dec_file.write_text(json.dumps(runner.dec_log), encoding="utf-8")
            on_k, dec_n = gate_counts(runner.dec_log, eps)
            assert mode == "lcb05" or on_k == dec_n
            log_file = d / "logs" / "eval.jsonl"
            mode_rec = {"mode_dir": mode, "gate_rule": mode, "n": int(summ["n"]),
                        "termination_mismatch": int(summ["termination_mismatch"]), "on_k": on_k, "dec_n": dec_n,
                        "gen_state_equal": True, "wall_s": round(wall, 1),
                        "files": {str(p.relative_to(out)): T.sha256_file(p) for p in (ev_file, act_file, log_file, dec_file)}}
            (d / "mode_meta.json").write_text(json.dumps(mode_rec, indent=2) + "\n", encoding="utf-8")
            mode_rec["files"][str((d / "mode_meta.json").relative_to(out))] = T.sha256_file(d / "mode_meta.json")
            status["modes"].append(mode_rec)
            put()
            print(f"[eval_s6j] A900_s{k} {block} r{rep} {mode}: n={summ['n']} mismatch={summ['termination_mismatch']} "
                  f"on={on_k}/{dec_n} wall={wall:.1f}s", flush=True)

        assert T.sha256_file(ROOT / ck["ckpt_rel"]) == ck["ckpt_sha256"], "checkpoint changed during evaluation"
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


def load_conds(smoke: bool) -> tuple[list, str, str]:
    if smoke:
        conds, cpath, csha = EF.load_calib(SMOKE_MM)
        return conds[:T.SMOKE_N], cpath, csha
    conds, cpath, csha = MT.load_test(MM)
    assert csha == TEST_SHA, f"{cpath}: sha256 {csha} != {TEST_SHA}"
    return conds, cpath, csha


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 joint-model evaluation gate: one shard (model, block, repeat).")
    ap.add_argument("--model", type=int, choices=MODELS, required=True)
    ap.add_argument("--block", choices=tuple(BLOCKS), required=True)
    ap.add_argument("--rep", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the test file)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    env_seed(a.block, a.model, a.rep)  # refuses det r=3
    conds, cpath, csha = load_conds(a.smoke)
    out = ROOT / (SMOKE_REL if a.smoke else OUT_REL) / a.block / f"A900_s{a.model}_r{a.rep}"
    print(f"[eval_s6j] model=A900_s{a.model} block={a.block} rep={a.rep} env_seed={env_seed(a.block, a.model, a.rep)} "
          f"conds={cpath} sha256={csha} n={len(conds)} out={out}", flush=True)
    run(a.model, a.block, a.rep, conds, cpath, csha, out, a.kit, a.smoke)


if __name__ == "__main__":
    main()
