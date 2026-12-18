"""Study 6 gate redesign (DESIGN_gate_redesign_20261211.md): one Isaac process = one shard (model k) running five gate modes
on the same checkpoint, conditions and seeds, in this order: off, rand42, ucb05, avg3, lift_open. Run only via the driver.

Same path as eval_s6j (frozen DSRLX.evaluate, guarded runner, warm render, twin actor double-load check, strict critic load),
deterministic actor only, env_seed = k (= joint-gate det r=1). In every mode A_i = Q_i(s, [w, a_r]) - Q_i(s, [w, 0]) over the
10 critics (eval_s6j.critic_q) is computed and logged; the residual is applied iff decide(mode, ...) (see there).
Conditions: the fixed-wall test file at 180 mm (sha256 pinned), or with --smoke the first 16 items of calib_dev_h160.json.
Output runs/study6/gate_redesign/test/A900_s<k>/ (smoke: runs/study6/gate_redesign_smoke/A900_s1/): status.json and per mode
<mode>/eval/eval_00900096.json, actions_00900096.npz, <mode>/dec_log.json, <mode>/mode_meta.json.

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- scripts/env_sim.sh python \
      results/study6/gate_redesign/eval_s6g.py --model 1 --kit cache/kit_s6g_A900_s1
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

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
import eval_s6j as J  # noqa: E402

T = J.T
OUT_REL, SMOKE_REL = "runs/study6/gate_redesign/test", "runs/study6/gate_redesign_smoke"
MODES = ("off", "rand42", "ucb05", "avg3", "lift_open")
P_RAND, RAND_TAG = 0.42, 7211
OWN_CODE = ("results/study6/gate_redesign/DESIGN_gate_redesign_20261211.md", "results/study6/gate_redesign/eval_s6g.py",
            "results/study6/joint_gate/eval_s6j.py") + J.OWN_CODE


def decide(mode: str, A: np.ndarray, stage: np.ndarray, hist: list, u: np.ndarray | None) -> np.ndarray:
    """Gate per env. A [N, 10] critic advantages, stage [N] task stage at the decision, hist = a_mean arrays [N] of the previous
    decisions of this batch (oldest first), u [N] uniform draws (rand42 only)."""
    A = np.asarray(A, np.float64)
    m = A.mean(1)
    if mode == "off":
        return np.zeros(len(A), bool)
    if mode == "rand42":
        return np.asarray(u) < P_RAND
    if mode == "ucb05":
        return m + 0.5 * A.std(1, ddof=1) >= 0
    if mode == "avg3":
        return np.mean([*hist[-2:], m], 0) > 0
    assert mode == "lift_open", mode
    return T.lcb05_pass(A) | np.isin(np.asarray(stage), (1, 2))


def rand_generators(cond_ids: list, k: int, n_env: int = T.N_ENV) -> list:
    """One numpy generator per env for a batch, seeded by (k, 1, 7211, condition id); slots without a condition: 10**6 + j."""
    ids = [int(c) for c in cond_ids] + [10 ** 6 + j for j in range(len(cond_ids), n_env)]
    return [np.random.default_rng(np.random.SeedSequence([k, 1, RAND_TAG, c])) for c in ids]


def gate_cls(M6, C):
    """DSRLM6 with the five gates; M6 = the dsrl_m6 module, C = cp_core (both imported after the Isaac launch)."""
    import torch

    X = M6.X
    D = X.D

    class RedesignGateM6(M6.DSRLM6):
        def _act(self, img, q, low, deterministic, during=None):
            assert deterministic and during is None and self.variant == "RES_a020", "RedesignGateM6._act serves evaluate only"
            S, v, scale = D.S, self.v, self.sac.actor.scale
            self.client.send(img, q, phase=S.PREFIX)
            _, lat1, feats = self.client.wait()
            feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
            with torch.no_grad():
                a, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=True)
            w = a[:, :J.W_DIM]
            self.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
            raw, lat2, _ = self.client.wait()
            self._sys["vla_ms"] += lat1 + lat2
            self._sys["vla_n"] += 1
            an = a.cpu().numpy()
            r = an[:, J.W_DIM:].astype(np.float64) / scale
            stage = self.term.machine.stage.clone()
            b = len(self.cur_conds[T.N_ENV * self.batch: T.N_ENV * self.batch + self.N])
            qa, q0 = J.critic_q(self.sac.critic, feat, low, self.priv, stage.to(self.dev), a)
            A = (qa - q0).T.cpu().numpy().astype(np.float64)
            assert np.array_equal(T.lcb05_pass(A), C.passes(A, "lcb_0.5")), "lcb05 parity mismatch vs cp_core.passes"
            m_, s_ = A.mean(1), A.std(1, ddof=1)
            u = np.array([g.random() for g in self.rgens]) if self.mode == "rand42" else None  # one draw per env, finished too
            on = decide(self.mode, A, stage.cpu().numpy(), self.hist, u)
            self.hist.append(m_)
            ex = X.apply_res(raw, r, v["alpha"], on, D.CH)
            self.dec_log.append({"batch": self.batch, "m": self.m, "mode": self.mode, "stage": stage[:b].tolist(),
                                 "a_mean": m_[:b].tolist(), "a_std": s_[:b].tolist(), "lcb05": (m_ - 0.5 * s_)[:b].tolist(),
                                 "on": on[:b].tolist()})
            self.m += 1
            if self._ev is not None:  # frozen DSRLX.evaluate saves these as actions_*.npz
                self._ev.append({"t": int(self.env.episode_length_buf[0]), "a": an.astype(np.float32),
                                 "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                                 "exec": np.array(ex[:, :D.CH], np.float32, copy=True)})
            return feat, a, torch.from_numpy(ex).to(self.dev)

    return RedesignGateM6


class EnvTap(J.EnvTap):
    """eval_s6j's EnvTap (batch counter, m = 0) plus, at each batch reset, fresh rand42 generators and an empty avg3 history."""

    def reset_to(self, state, ids, **kw):
        out = super().reset_to(state, ids, **kw)
        r = self.runner
        r.rgens = rand_generators([c["id"] for c in r.cur_conds[T.N_ENV * r.batch: T.N_ENV * r.batch + len(ids)]], r.k_seed, r.N)
        r.hist = []
        return out


def run(k: int, conds: list, cpath: str, csha: str, out: Path, kit_rel: str, smoke: bool):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "results/study4/gate2"))
    sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
    import run_s4g2 as G2R

    S3, V1, M = G2R.S3, G2R.V1, G2R.M
    S3.verify_sft()
    ck = J.ckpt(k)
    assert T.sha256_file(ROOT / ck["ckpt_rel"]) == ck["ckpt_sha256"], f"{ck['ckpt_rel']}: sha256 != pin"
    es = J.env_seed("det", k, 1)
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    rec = {"class": None, "base": None, "mro": None, "mro_ok": None, "evaluate_calls": [], "save_rng": []}
    status = {"what": "S6 gate redesign (DESIGN_gate_redesign_20261211.md)", "model": f"A900_s{k}", "block": "det", "rep": 1,
              "env_seed": es, "rand_seed": [k, 1, RAND_TAG], "smoke": smoke, "conds": {"path": cpath, "sha256": csha, "n": len(conds)},
              "checkpoint": ck, "code_sha256": {c: T.sha256_file(ROOT / c) for c in T.CODE_TO_HASH + OWN_CODE},
              "python": platform.python_version(), "numpy": np.__version__, "sys_executable": sys.executable,
              "start": time.time(), "stopped": None, "modes": []}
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
        assert runner.sac.actor.scale == C.SCALE and runner.v["alpha"] == C.ALPHA_RES and runner.buf.w.shape[1] == J.A_DIM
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
        runner.block, runner.k_seed, runner.rep, runner.cur_conds = "det", k, 1, conds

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
            on_k, dec_n = J.gate_counts(runner.dec_log, eps)
            assert mode != "off" or on_k == 0
            log_file = d / "logs" / "eval.jsonl"
            mode_rec = {"mode_dir": mode, "gate_rule": mode, "n": int(summ["n"]),
                        "termination_mismatch": int(summ["termination_mismatch"]), "on_k": on_k, "dec_n": dec_n,
                        "gen_state_equal": True, "wall_s": round(wall, 1),
                        "files": {str(p.relative_to(out)): T.sha256_file(p) for p in (ev_file, act_file, log_file, dec_file)}}
            (d / "mode_meta.json").write_text(json.dumps(mode_rec, indent=2) + "\n", encoding="utf-8")
            mode_rec["files"][str((d / "mode_meta.json").relative_to(out))] = T.sha256_file(d / "mode_meta.json")
            status["modes"].append(mode_rec)
            put()
            print(f"[eval_s6g] A900_s{k} {mode}: n={summ['n']} mismatch={summ['termination_mismatch']} "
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 gate redesign: one shard (model k), five gate modes.")
    ap.add_argument("--model", type=int, choices=J.MODELS, required=True)
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the test file)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    conds, cpath, csha = J.load_conds(a.smoke)
    out = ROOT / (SMOKE_REL if a.smoke else OUT_REL) / f"A900_s{a.model}"
    print(f"[eval_s6g] model=A900_s{a.model} env_seed={J.env_seed('det', a.model, 1)} conds={cpath} sha256={csha} "
          f"n={len(conds)} out={out}", flush=True)
    run(a.model, conds, cpath, csha, out, a.kit, a.smoke)


if __name__ == "__main__":
    main()
