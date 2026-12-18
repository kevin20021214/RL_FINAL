"""Study 5 module 2a_v2: one GPU job (Isaac process), inference only, no training, no mid-episode reset_to. Ruling
reviews/S5_2a_selfcheck_ruling_20261206.md sections 2A / 2B; DESIGN_2a_v2.md.
  --job calib --seed k  D_s<k>@300,032 in the UNMODIFIED make_env_f5b (env seed 5210 + k, enable_enhanced_determinism False
                        as configured), 1,200 counted episodes (start order; envs keep running until every counted one ended).
                        Every decision follows the critic's TD-target policy: the D actor sampled (sac.gen seeded), residual
                        always on, w = frozen S1 w*(s). At decision t* (cp2_core.t_star, drawn per episode before it starts) the
                        coin Z (cp2_core.coin) picks a_r (1) or 0 (0) for that one chunk; Q_D(s, a_r), Q_D(s, 0), A_D, A_W
                        (W_s<k>@50,176's critic on the same (s, a_r)) and b_soft are recorded before the coin. One probe per
                        episode; an episode that ends before t* is kept (reached False). -> episodes.jsonl, probes.pt
  --job grid            f5b_dev_n120 x D_s1-3 x 7 arms x {stoch, det}, through the frozen evaluate (dsrl_x.DSRLX.evaluate ->
                        t1rl.rl.dsrl.DSRL.evaluate) with this file's _act: stoch = the actor sampled with the (condition, seed)
                        stream (cp2_core.grid_generators, the same in every arm), det = the deterministic mean; the arm's rule
                        gates the residual (no forced coin). -> <mode>_<arm>_D_s<k>/{eval, dec_log.json, arm_summary.json}
  --job confirm         f5b_probe_n240 (cp2_core.probe_conds: probe_pin.json + freeze sha + 0o444) x D_s1-3, stoch arms
                        always_on, off, the selected candidate (select/selection.json); det always_on + det_extra if selected
Models: ckpt_pins.json (module 2a v1, committed) verified before every load (cp_sim.load_run / cp_core.verified_bytes).
cp_sim.py and cp_core.py (committed, unchanged) are imported: decide, run_chunk, execute, load_run, a_matrix, passes.
usage (repo root, via run_cp2.sh): <lerobot_so101 python> results/study5/common/run_gpu_s5.py s5cp2_<job> -- \
    scripts/env_sim.sh python results/study5/critic_probe_v2/cp2_sim.py --job <job> [--seed k] --kit cache/kit_s5_cp2_<job>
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
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study5/critic_probe"))
sys.path.insert(0, str(HERE))
import cp2_core as K  # noqa: E402
import cp_sim as CS  # noqa: E402  (committed: decide, run_chunk, execute, load_run; imports run_s4g2)

C, G2R = K.C, CS.G2R
S3, M = G2R.S3, G2R.M
CODE = [f"{K.D_REL}/cp2_sim.py", f"{K.D_REL}/cp2_core.py", "results/study5/critic_probe/cp_sim.py",
        "results/study5/critic_probe/cp_core.py", "results/study5/critic_probe/ckpt_pins.json", "results/study5/common/s5_guard.py",
        "results/study4/gate2/dsrl_g2.py", "results/study4/gate2/run_s4g2.py", "src/t1rl/rl/dsrl.py", "src/t1rl/rl/sac.py",
        "src/t1rl/rl/reward.py", "results/study3/m5/dsrl_x.py", "results/study4/gate1b_v3/f5b_env.py"]


class EnvTap:
    """the env as the frozen evaluate sees it; reset_to (one call per condition batch) also tells the runner which
    conditions the batch holds, so the stoch streams are per (condition, seed)."""

    def __init__(self, env, runner):
        self.__dict__.update(env=env, runner=runner)

    def reset_to(self, state, ids, **kw):
        r = self.runner
        r.batch += 1
        r.m = 0
        ids_c = [c["id"] for c in r.cur_conds[16 * r.batch: 16 * r.batch + len(ids)]]
        assert len(ids_c) == len(ids), "batch / condition bookkeeping"
        r.gens = K.grid_generators(ids_c, r.k_seed, r.N)
        return self.env.reset_to(state, ids, **kw)

    def __getattr__(self, k):
        return getattr(self.env, k)


def probe_class(G2):
    class Probe2(G2.Stage2):
        """the gate-2 runner with the grid's decision (_act) for the frozen evaluate: stoch / det actor, the arm's gate."""

        def _act(self, img, q, low, deterministic, during=None):
            assert deterministic, "Probe2._act serves the frozen evaluate only"
            D, S, dev = G2.D, G2.D.S, self.dev
            self.client.send(img, q, phase=S.PREFIX)
            _, lat1, feats = self.client.wait()
            feat = torch.from_numpy(D.features_v1(feats)).to(dev)
            with torch.no_grad():
                if self.amode == "stoch":
                    a_r, logp = C.sample_with_eps(self.sac.actor, feat, low, C.draw_eps(self.gens).to(dev))
                else:
                    a_r, logp = C.det_mean(self.sac.actor, feat, low), None
            w = self.stage1.w(feat, low)
            sent = w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
            want = self.check1.w(feat, low)[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy()
            assert sent.tobytes() == want.tobytes(), "w sent differs from the independently rebuilt Stage 1 actor"
            self.client.send(None, None, sent, phase=S.DENOISE, n=len(w))
            raw, lat2, _ = self.client.wait()
            stage = self.term.machine.stage.to(dev)
            AD, _ = C.a_matrix(self.sac.critic, feat, low, self.priv, stage, a_r, self.sac.actor)
            AW, _ = C.a_matrix(self.cw, feat, low, self.priv, stage, a_r, self.sac.actor)
            ps = K.arm_pass(AD.T.cpu().numpy(), AW.T.cpu().numpy())
            on = ps[self.gate_arm]
            ex = G2.X.apply_res(raw, a_r.cpu().numpy().astype(np.float64) / C.SCALE, C.ALPHA_RES, on, C.CH)
            b = len(self.cur_conds[16 * self.batch: 16 * self.batch + self.N])
            self.dec_log.append({"batch": self.batch, "m": self.m, "on": on[:b].tolist(),
                                 "pass": {a: v[:b].tolist() for a, v in ps.items()},
                                 "logp": None if logp is None else logp[:b].cpu().tolist(),
                                 "a_mean_D": AD.mean(0)[:b].cpu().tolist(), "a_mean_W": AW.mean(0)[:b].cpu().tolist()})
            self.m += 1
            if self._ev is not None:
                self._ev.append({"t": int(self.env.episode_length_buf[0]), "a": torch.cat([w, a_r], 1).cpu().numpy().astype(np.float32),
                                 "raw": np.array(raw[:, :C.CH], np.float32, copy=True), "exec": np.array(ex[:, :C.CH], np.float32, copy=True)})
            return feat, a_r, torch.from_numpy(ex).to(dev)
    return Probe2


def w_critic(r, pins, k):
    cw = copy.deepcopy(r.sac.target)
    assert not cw._forward_pre_hooks and not cw._forward_hooks, "w_critic must not carry hooks"
    cw.load_state_dict(torch.load(io.BytesIO(C.verified_bytes(f"W_s{k}", pins)), map_location=r.dev, weights_only=False)["critic"],
                       strict=True)
    return cw.eval().requires_grad_(False)


# ---------------- 2A ----------------
def job_calib(r, pins, s1, out, k):
    CS.load_run(r, f"D_s{k}", pins, s1)
    cw, alpha, N = w_critic(r, pins, k), float(r.sac.alpha), r.N
    r.sac.gen.manual_seed(K.CALIB_GEN_SEED + k)
    obs, _ = r.env.reset()
    r._reset_all(obs)
    cupx = lambda i: float(r.priv[i, r.D.PRIV["cup_pos"].start])  # noqa: E731  (the episode's initial cup_x)
    ep, nxt = list(range(N)), N
    dec, ts, cx, pr = [0] * N, [K.t_star(k, e) for e in range(N)], [cupx(i) for i in range(N)], [None] * N
    done, tens, t0 = {}, [], time.time()
    path = out / "episodes.jsonl"
    while len(done) < K.EP_PER_SEED:
        stage = r.term.machine.stage.to(r.dev)
        priv = r.priv.clone()
        d = CS.decide(r, lambda f, low: r.sac.actor(f, low, generator=r.sac.gen))
        q, q0, _ = K.q_triplet(r.sac.critic, d["feat"], d["low"], priv, stage, d["a"], r.sac.actor)
        qw, qw0, _ = K.q_triplet(cw, d["feat"], d["low"], priv, stage, d["a"], r.sac.actor)
        a_exec = d["a"].clone()
        for i in range(N):
            if pr[i] is not None:  # a decision after the probe: its -alpha log pi enters the soft return
                pr[i]["ent"].append((pr[i]["n"], float(d["logp"][i])))
            elif ep[i] < K.EP_PER_SEED and dec[i] == ts[i]:
                qa, qz = q[:, i].cpu().numpy(), q0[:, i].cpu().numpy()
                b = K.b_soft(qa, qz)  # before the coin
                z = K.coin(k, ep[i])
                pr[i] = {"Z": z, "n": 0, "ent": [], "b_soft": b, "QD_ar": qa.tolist(), "QD_0": qz.tolist(),
                         "A_D": (qa - qz).tolist(), "A_W": (qw[:, i] - qw0[:, i]).cpu().numpy().tolist(),
                         "a_r": d["a"][i].cpu().tolist(), "stage": int(stage[i]), "row": len(tens)}
                tens.append({"feat": d["feat"][i].cpu(), "low": d["low"][i].cpu(), "priv": priv[i].cpu(), "stage": stage[i].cpu()})
                if z == 0:
                    a_exec[i] = 0.0
        end, why, _, _ = CS.run_chunk(r, CS.execute(r, d["raw"], a_exec, np.ones(N, bool)))
        for i in range(N):
            dec[i] += 1
            if pr[i] is not None:
                pr[i]["n"] += int(end[i]) if end[i] else C.CH
            if not end[i]:
                continue
            if ep[i] < K.EP_PER_SEED:
                row = {"seed": k, "ep": ep[i], "env": i, "tstar": ts[i], "T_ep": dec[i], "reached": pr[i] is not None,
                       "reason": int(why[i]), "cup_x": cx[i], "zone": C.zone_of(cx[i])}
                if pr[i] is not None:
                    hard, soft = C.rollout_return(why[i] == 1, pr[i]["n"], pr[i]["ent"], alpha)
                    row.update({kk: v for kk, v in pr[i].items() if kk != "ent"}, n_ent=len(pr[i]["ent"]), G_soft=soft,
                               G_hard=hard, success=int(why[i] == 1))
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                done[ep[i]] = True
            ep[i], nxt = nxt, nxt + 1
            dec[i], ts[i], cx[i], pr[i] = 0, K.t_star(k, nxt - 1), cupx(i), None
    torch.save({k2: torch.stack([t[k2] for t in tens]) for k2 in ("feat", "low", "priv", "stage")} if tens else {}, out / "probes.pt")
    return {"episodes": len(done), "started": nxt, "alpha": alpha, "wall_s": round(time.time() - t0, 1)}


# ---------------- 2B ----------------
def run_arm(r, G2, conds, mode, arm, k, alpha, root):
    d = root / f"{mode}_{arm}_D_s{k}"
    for sub in ("eval", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=False)
    r.run_dir, r.amode, r.gate_arm, r.k_seed, r.cur_conds, r.dec_log, r.batch = str(d), mode, arm, k, conds, [], -1  # amode / gate_arm: DSRL owns .mode / .arm
    t0 = time.time()
    summ = G2.X.DSRLX.evaluate(r, conds, f"{mode}_{arm}")
    e = json.loads((d / "eval" / f"eval_{r.c['env_steps']:08d}.json").read_text())["episodes"]
    assert [x["cond"] for x in e] == [c["id"] for c in conds], "episodes are not the conditions in order"
    (d / "dec_log.json").write_text(json.dumps(r.dec_log))
    s = K.arm_summary(e, r.dec_log, alpha)
    s.update(termination_mismatch=summ["termination_mismatch"], n_conds=len(conds), mode=mode, arm=arm, seed=k,
             wall_s=round(time.time() - t0, 1))
    (d / "arm_summary.json").write_text(json.dumps(s))
    print(f"[cp2] {d.name}: {s['n']} episodes, mismatch {s['termination_mismatch']}", flush=True)


def job_eval(r, pins, s1, out, G2, conds, plan):
    """plan: [(mode, arm)] run for every seed, seed-major (one model load per seed)."""
    obs, _ = r.env.reset()
    r._reset_all(obs)
    for _ in range(3):  # render history before the first batch (study 4: a process's first batch differs)
        r.rerender = True
        r._observe()
    r.env = EnvTap(r.env, r)
    for k in K.SEEDS:
        CS.load_run(r, f"D_s{k}", pins, s1)
        r.cw = w_critic(r, pins, k)
        for mode, arm in plan:
            run_arm(r, G2, conds, mode, arm, k, float(r.sac.alpha), out)
    return {"evaluations": len(plan) * len(K.SEEDS)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, choices=("calib", "grid", "confirm"))
    p.add_argument("--seed", type=int, choices=K.SEEDS)
    p.add_argument("--kit", required=True)
    args = p.parse_args(argv)
    name = f"calib_s{args.seed}" if args.job == "calib" else args.job
    assert (args.seed is not None) == (args.job == "calib"), "--seed is for calib only"
    assert args.kit == f"cache/kit_s5_cp2_{name}", f"--kit must be cache/kit_s5_cp2_{name}"
    out = K.OUT / name
    out.mkdir(parents=True, exist_ok=False)
    pins = json.loads(C.PINS.read_text())
    env_seed = K.CALIB_ENV_SEED[args.seed] if args.job == "calib" else {"grid": K.GRID_ENV_SEED, "confirm": K.CONFIRM_ENV_SEED}[args.job]
    status = {"job": name, "start": time.time(), "stopped": None, "env_seed": env_seed,
              "code_sha256": {c: C.sha256(ROOT / c) for c in CODE}, "python": platform.python_version(), "sys_executable": sys.executable}
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    sim = env = client = None
    code = 1
    try:
        S3.verify_sft()
        assert pins == C.make_pins(), "ckpt_pins.json differs from the files and study 4's records"
        if args.job == "grid":
            conds, cpath, csha = G2R.eval_conds(False)
        elif args.job == "confirm":
            conds, cpath, csha = K.probe_conds()
            sel = json.loads((K.OUT / "select/selection.json").read_text())
            status["selection"] = {"candidate": sel["candidate"], "det_extra": sel.get("det_extra")}
        if args.job != "calib":
            status["conds"] = {"path": cpath, "sha256": csha, "n": len(conds)}
        put()
        M.KIT_ROOT = str(ROOT / args.kit)
        sim = M.launch()
        import dsrl_g2 as G2
        from f5b_env import make_env_f5b
        from t1rl.rl.vla_client import VLAClient

        env = make_env_f5b(C.N_ENV, env_seed)  # unmodified: no cfg change beyond make_env_f5b's own
        status["enable_enhanced_determinism"] = bool(env.cfg.sim.physx.enable_enhanced_determinism)
        assert not status["enable_enhanced_determinism"]
        s1 = {}
        for k in K.SEEDS:
            pair = [G2.FrozenStage1(ROOT / f"runs/study4/gate2/S1_s{k}", C.STEP["S1"], env.device) for _ in range(2)]
            assert all(x.source["model_sha256"] == pins[f"S1_s{k}"]["sha256"] for x in pair), f"S1_s{k}: not the pinned file"
            s1[k] = pair
        (out / "logs").mkdir()
        client = VLAClient(str(ROOT / S3.SFT), str(out / "logs/vla_server.log"))
        r = probe_class(G2)(env, client, "R0", 1, str(out / "runner"), device=env.device, stage1=s1[1][0])
        r.D, r.S, r.X = G2.D, G2.D.S, G2.X
        assert r.sac.actor.scale == C.SCALE and G2.V["alpha"] == C.ALPHA_RES and r.gamma == C.GAMMA == r.sac.gamma
        assert r.arm["name"] == "R0" and r.arm["phi"] == "zero" and r.mode == "offset" and r.sac.E == C.N_CRIT
        status["ready_s"] = round(time.time() - status["start"], 1)
        put()
        if args.job == "calib":
            status["result"] = job_calib(r, pins, s1, out, args.seed)
        elif args.job == "grid":
            status["result"] = job_eval(r, pins, s1, out, G2, conds, [(m, a) for m in K.MODES for a in K.ARMS])
        else:
            plan = [("stoch", a) for a in ("always_on", "off", sel["candidate"])]
            plan += [("det", a) for a in ("always_on", sel["det_extra"])] if sel.get("det_extra") else []
            status["result"] = job_eval(r, pins, s1, out, G2, conds, plan)
        status["ckpt_unchanged"] = pins == C.make_pins()
        status["stage1_unchanged"] = all(x.verify() for pr in s1.values() for x in pr)
        assert status["ckpt_unchanged"] and status["stage1_unchanged"], "a model file changed during the job"
        status.update(stopped="complete", result_pass=True)
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        status["stopped"] = "error"
        traceback.print_exc()
    finally:
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
