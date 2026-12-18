"""Study 5 module 2a: one GPU job (Isaac process), inference only, no training, no checkpoint written. DESIGN_2a.md;
the user's authorisation reviews/S5_request_20261205.md section 二, phase 1, item 3 (transcript line 22103).
  --job selfcheck   D_s1@300k behaviour; SELFCHECK rounds: snapshot 16 envs at a decision, run HORIZON chunks (original),
                    restore twice and replay the recorded targets open loop (A, B), one state into all 16 envs (parallel);
                    images / features / VLA raw after restore + rerenders vs the original -> selfcheck.json (pass / fail
                    against cp_core.TOL; the driver stops on fail)
  --job collect     per checkpoint (D_s1-3 @300,032, W_s1-3 @50,176) COLLECT_CHUNKS decisions of the run's own training
                    behaviour (D: sampled a_r, forced 10 % or A_mean > 0; W: one coin per episode) from F5B training resets
                    (make_env_f5b, env seed 5201, never a condition file); every decision row: full snapshot, inputs, a_r,
                    VLA raw (first 16), A of the run's critic (D: also W_s<k>'s critic) -> collect/states_<ckpt>.pt
  --job paired      for every state of select/selected.json: restore it into all 16 envs; envs 0-7 execute stored raw +
                    0.2 a_r / 1.5, envs 8-15 stored raw; then every env follows the critic's TD-target policy (the
                    checkpoint's SAC actor sampled with CRN eps, residual always on, w = frozen Stage 1 w*(s)) until its
                    episode ends -> paired/paired.jsonl (one row per state)
  --job evaldiag    D_s1-3 @300,032 on f5b_dev_n120 (study 4's dev set), arm std (the frozen evaluate, residual always on,
                    0 critic calls) and arm gate (residual on iff A_mean(s, det a_r) > 0, a privileged-state upper bound)
                    -> evaldiag/evaldiag.json
Every model file: sha256 = ckpt_pins.json and its committed manifest before torch.load (cp_core.verified_bytes); every
Stage 1 actor: FrozenStage1 (study 4's reader) and its model sha256 = the pin. Nothing under src/, configs/, results/study3/,
results/study4/ changes: dsrl_g2.Stage2 is subclassed, run_s4g2 (eval_conds, S3.verify_sft / SFT, M.launch / shutdown) imported.
usage (repo root, via run_cp.sh): <lerobot_so101 python> results/study5/common/run_gpu_s5.py s5cp_<job> -- \
    scripts/env_sim.sh python results/study5/critic_probe/cp_sim.py --job <job> --kit cache/kit_s5_cp_<job>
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

sys.path.insert(0, str(ROOT / "results/study4/gate2"))
sys.path.insert(0, str(HERE))
import cp_core as C  # noqa: E402
import run_s4g2 as G2R  # noqa: E402  (unchanged: eval_conds, S3, M)

S3, M = G2R.S3, G2R.M
JOBS = ("selfcheck", "collect", "paired", "evaldiag")
ENV_SEED = {"selfcheck": 5200, "collect": 5201, "paired": 5202, "evaldiag": 5203}
CODE = ["results/study5/critic_probe/cp_sim.py", "results/study5/critic_probe/cp_core.py",
        "results/study5/critic_probe/ckpt_pins.json", "results/study5/common/s5_guard.py",
        "results/study4/gate2/dsrl_g2.py", "results/study4/gate2/run_s4g2.py", "src/t1rl/rl/dsrl.py", "src/t1rl/rl/sac.py",
        "src/t1rl/rl/reward.py", "results/study3/m5/dsrl_x.py", "results/study4/gate1b_v3/f5b_env.py"]


# ---------------- runner pieces (built after the Isaac app is up) ----------------
def probe_class(G2):
    class Probe(G2.Stage2):
        """Stage2 (the gate-2 runner: same SAC shapes, inputs, w*(s) noise, apply_res) whose deterministic gate can be the
        critic's (evaldiag arm gate); training-time _act / _train_gate are never called."""
        eval_gate = False

        def _gate(self, a_r, r, feat, low, deterministic):
            if deterministic and self.eval_gate:
                A, _ = C.a_matrix(self.sac.critic, feat, low, self.priv, self.term.machine.stage.to(self.dev), a_r)
                on = (A.mean(0) > 0).cpu().numpy()
                self.gate_log.append({"t": int(self.env.episode_length_buf[0]), "on": on.tolist()})
                return on, {"eps": 1.0}
            return super()._gate(a_r, r, feat, low, deterministic)
    return Probe


def snapshot(r):
    """every restorable piece of the 16 envs' state at a decision boundary, as CPU tensors keyed by flat names."""
    m, rob = r.term.machine, r.robot
    st = C.flat(r.env.scene.get_state(is_relative=True))
    st.update({f"machine/state/{k}": v for k, v in m.state.items()})
    st.update({f"machine/count/{k}": v for k, v in m.count.items()})
    st.update({f"machine/{k}": getattr(m, k) for k in ("hold", "t", "stage", "first_entry", "success", "fall")})
    st.update({"env/ep_len": r.env.episode_length_buf, "robot/pos_target": rob.data.joint_pos_target,
               "robot/vel_target": rob.data.joint_vel_target, "robot/effort_target": rob.data.joint_effort_target,
               "runner/priv": r.priv, "runner/last_target": r.last_target})
    return {k: v.detach().clone().cpu() for k, v in st.items()}


def restore(r, snap, rows):
    """snapshot rows -> envs 0 .. len(rows)-1. env.reset_to writes robot / cup / wall / tray (pose and velocity) and runs
    the reset managers (the stage machine reset is then overwritten); it also sets the joint velocity target to the
    restored velocity (scene.reset_to), so all three joint targets are written back from the snapshot. -> max |diff| of the
    non-contact critic_priv fields and of low, recomputed after the restore, vs the snapshot."""
    import t1rl.envs.t1_mdp as TM

    env, dev = r.env, r.dev
    pick = {k: v[rows].to(dev) for k, v in snap.items()}
    idx = torch.arange(len(rows), device=dev)
    env.reset_to(C.unflat({k: v for k, v in pick.items() if k.split("/")[0] in ("articulation", "rigid_object")}), idx,
                 is_relative=True)
    env.episode_length_buf[idx] = pick["env/ep_len"]
    m = r.term.machine
    for k in m.state:
        m.state[k][idx] = pick[f"machine/state/{k}"]
    for k in m.count:
        m.count[k][idx] = pick[f"machine/count/{k}"]
    for k in ("hold", "t", "stage", "first_entry", "success", "fall"):
        getattr(m, k)[idx] = pick[f"machine/{k}"]
    r.robot.set_joint_position_target(pick["robot/pos_target"], env_ids=idx)
    r.robot.set_joint_velocity_target(pick["robot/vel_target"], env_ids=idx)
    r.robot.set_joint_effort_target(pick["robot/effort_target"], env_ids=idx)
    env.scene.write_data_to_sim()
    r.priv[idx] = pick["runner/priv"]
    r.last_target[idx] = pick["runner/last_target"]
    r.hold_target[idx] = r.robot.data.joint_pos[idx]
    r.rerender = True
    now = TM.critic_priv(env)[idx]
    q, qd = r.robot.data.joint_pos[idx], r.robot.data.joint_vel[idx]
    want_q = pick["articulation/robot/joint_position"]
    low_d = torch.cat([(q - want_q).abs(), (qd - pick["articulation/robot/joint_velocity"]).abs()], 1).amax(1)
    return torch.maximum(C.priv_nonforce_maxdiff(now, pick["runner/priv"]), low_d).cpu().numpy()


def phys(r):
    cup, o = r.env.scene["cup"].data, r.env.scene.env_origins
    return {"q": r.robot.data.joint_pos.cpu().numpy().copy(), "qd": r.robot.data.joint_vel.cpu().numpy().copy(),
            "cup": torch.cat([cup.root_pos_w - o, cup.root_quat_w], 1).cpu().numpy(), "cupv": cup.root_lin_vel_w.cpu().numpy().copy(),
            "stage": r.term.last_stage.cpu().numpy().copy()}


def run_chunk(r, ex=None, acts=None, done=None, traj=False):
    """CH env steps as DSRL.train_chunk executes them: targets ex[:, j], an env that terminates holds its reset joint
    position for the rest of the chunk (acts given: those exact targets, open loop). -> (end [N] 1-based step of the first
    termination or 0, reason [N], targets applied [CH, N, 6], trajectory {k: [CH, N, ...]} or None)."""
    N, dev = r.N, r.dev
    hold = np.zeros(N, bool) if done is None else done.copy()
    end, why, applied, T = np.zeros(N, int), np.zeros(N, int), [], []
    for j in range(C.CH):
        if acts is not None:
            act = acts[j].to(dev).clone()
        else:
            act = torch.from_numpy(np.ascontiguousarray(ex[:, j])).to(dev)
            if hold.any():
                h = torch.as_tensor(hold, device=dev)
                act[h] = r.hold_target[h]
        applied.append(act.clone())
        _, reason_t = r._step(act)
        reason = reason_t.cpu().numpy()
        if traj:
            T.append(phys(r))
        new = (reason > 0) & ~hold & (end == 0)
        end[new], why[new] = j + 1, reason[new]
        for i in np.nonzero(reason > 0)[0]:
            hold[i], r.rerender = True, True
            r.hold_target[i] = r.robot.data.joint_pos[i]
    traj_out = {k: np.stack([t[k] for t in T]) for k in T[0]} if traj else None
    return end, why, torch.stack(applied), traj_out


def decide(r, sampler):
    """one decision: render -> VLA features -> sampler(feat, low) = (a_r, logp) -> w*(s) -> VLA raw chunk."""
    D, S = r.D, r.S
    img, q, low, *_ = r._observe()
    r.client.send(img, q, phase=S.PREFIX)
    _, _, feats = r.client.wait()
    feat = torch.from_numpy(D.features_v1(feats)).to(r.dev)
    with torch.no_grad():
        a, logp = sampler(feat, low)
    w = r.stage1.w(feat, low)
    r.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
    raw, _, _ = r.client.wait()
    return {"img": img, "q": q, "low": low, "feat": feat, "a": a, "logp": logp, "w": w, "raw": raw}


def raw_with(r, img, q, w):
    """VLA features and raw chunk for given images and a given w (the self-check's image / feature comparison)."""
    D, S = r.D, r.S
    r.client.send(img, q, phase=S.PREFIX)
    _, _, feats = r.client.wait()
    r.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
    raw, _, _ = r.client.wait()
    return torch.from_numpy(D.features_v1(feats)), raw


def execute(r, raw, a_r, on):
    return r.X.apply_res(raw, a_r.cpu().numpy().astype(np.float64) / C.SCALE, C.ALPHA_RES, on, C.CH)


class Behaviour:
    """the training-time behaviour of the loaded run (D: Stage2Filter's gate; W: Stage2Warmup's episode coin)."""

    def __init__(self, r, fam, k, critic_w=None):
        self.r, self.fam, self.cw = r, fam, critic_w
        self.rng = np.random.default_rng([520, {"D": 90, "W": 50}[fam], k])
        self.coin = self.rng.random(r.N) < C.P_WARM_W

    def step(self, keep=False):
        """one decision + chunk -> the decision record (CPU) and the chunk's termination info."""
        r = self.r
        stage = r.term.machine.stage.to(r.dev)
        d = decide(r, lambda f, low: r.sac.actor(f, low, generator=r.sac.gen))
        A, Ad = C.a_matrix(r.sac.critic, d["feat"], d["low"], r.priv, stage, d["a"], r.sac.actor)
        forced = self.rng.random(r.N) < C.P_FORCE_D if self.fam == "D" else np.zeros(r.N, bool)
        on = (forced | (A.mean(0) > 0).cpu().numpy()) if self.fam == "D" else self.coin.copy()
        with torch.no_grad():
            a_det = C.det_mean(r.sac.actor, d["feat"], d["low"]).cpu()
        rec = {"feat": d["feat"].cpu(), "low": d["low"].cpu(), "stage": stage.cpu(), "a_r": d["a"].cpu(), "a_det": a_det, "w": d["w"].cpu(),
               "raw16": torch.from_numpy(np.array(d["raw"][:, :C.CH], np.float32)), "A": A.T.cpu(), "A_det": Ad.T.cpu(),
               "on": torch.from_numpy(on), "forced": torch.from_numpy(forced)}
        if self.cw is not None:
            AW, AWd = C.a_matrix(self.cw, d["feat"], d["low"], r.priv, stage, d["a"], r.sac.actor)
            rec.update(AW=AW.T.cpu(), AW_det=AWd.T.cpu())
        end, why, applied, traj = run_chunk(r, execute(r, d["raw"], d["a"], on), traj=keep)
        for i in np.nonzero(end)[0]:
            self.coin[i] = self.rng.random() < C.P_WARM_W
        return rec, d, end, why, applied, traj


def load_run(r, name, pins, s1):
    """the checkpoint's actor / critic / target / log_alpha into r (strict) and its Stage 1 actor; -> the state dict."""
    st = torch.load(io.BytesIO(C.verified_bytes(name, pins)), map_location=r.dev, weights_only=False)
    assert st["counters"]["env_steps"] == pins[name]["step"], name
    for k in ("actor", "critic", "target"):
        getattr(r.sac, k).load_state_dict(st[k], strict=True)
    with torch.no_grad():
        r.sac.log_alpha.copy_(st["log_alpha"])
    r.c = dict(st["counters"])
    r.stage1, r.check1 = s1[int(name[-1])]
    return st


# ---------------- jobs ----------------
def job_selfcheck(r, pins, s1, out):
    load_run(r, "D_s1", pins, s1)
    P = C.SELFCHECK
    obs, _ = r.env.reset()
    r._reset_all(obs)
    b = Behaviour(r, "D", 1)
    for _ in range(P["warmup_decisions"]):
        b.step()
    m = {k: [] for k in ("exact", "par_q", "par_cup", "rep_q", "rep_cup", "fid_q", "fid_cup", "fid_stage_equal",
                         "fid_end_equal", "jump_cupv", "jump_qd", "raw", "feat_rel", "img_mad", "stage0")}
    later = []
    for rd in range(P["rounds"]):
        for _ in range(P["spacing"]):
            b.step()
        snap = snapshot(r)
        m["stage0"] += snap["machine/stage"].tolist()
        orig = [b.step(keep=True) for _ in range(P["horizon"])]
        d0 = orig[0][1]
        snap_end = snapshot(r)
        reps = []
        for _ in range(2):
            restore(r, snap, np.roll(np.arange(r.N), 8))  # another scene first, so the render history is not this state's
            r._observe()
            ex = restore(r, snap, np.arange(r.N))
            img, q, low, *_ = r._observe()  # rerender: P["rerenders"] (= the frozen _observe's 3) renders
            feat, raw = raw_with(r, img, q, d0["w"])
            runs = [run_chunk(r, acts=o[4], traj=True) for o in orig]
            reps.append({"exact": ex, "img": img, "feat": feat, "raw": raw, "low": low, "runs": runs})
        A, B = reps
        f1 = C.traj_diff(orig[0][5], A["runs"][0][3], orig[0][2], A["runs"][0][0])
        rp = C.traj_diff(B["runs"][0][3], A["runs"][0][3], B["runs"][0][0], A["runs"][0][0])
        m["exact"] += list(np.maximum(A["exact"], (A["low"] - d0["low"]).abs().amax(1).cpu().numpy()))
        m["fid_q"] += f1["q"].tolist()
        m["fid_cup"] += f1["cup"].tolist()
        m["fid_stage_equal"] += f1["stage_equal"].tolist()
        m["fid_end_equal"] += f1["end_equal"].tolist()
        m["jump_cupv"] += f1["cupv1"].tolist()
        m["jump_qd"] += f1["qd1"].tolist()
        m["rep_q"] += rp["q"].tolist()
        m["rep_cup"] += rp["cup"].tolist()
        m["raw"] += np.abs(A["raw"][:, :C.CH] - d0["raw"][:, :C.CH]).reshape(r.N, -1).max(1).tolist()
        f0 = d0["feat"].cpu()
        m["feat_rel"] += ((A["feat"] - f0).norm(dim=1) / f0.norm(dim=1)).tolist()
        m["img_mad"] += np.abs(A["img"].astype(np.int16) - d0["img"]).reshape(r.N, -1).mean(1).tolist()
        ended = np.zeros(r.N, bool)  # report only: chunks 2.. of the open-loop replay, envs ended earlier left out (None)
        chunks = []
        for h in range(P["horizon"]):
            if h:
                dh = C.traj_diff(orig[h][5], A["runs"][h][3], orig[h][2], A["runs"][h][0])
                chunks.append({k: [None if ended[i] else float(v[i]) for i in range(r.N)] for k, v in dh.items()})
            ended |= (orig[h][2] > 0) | (A["runs"][h][0] > 0)
        later.append({"round": rd, "chunks": chunks})
        for e in sorted({0, int(np.argmax(snap["machine/stage"].numpy()))}):  # env 0 and the env with the highest stage
            restore(r, snap, [e] * r.N)
            end, _, _, tr = run_chunk(r, acts=orig[0][4][:, [e] * r.N], traj=True)
            sp = C.spread(tr, end, np.ones(r.N, bool))
            m["par_q"].append(sp["q"])
            m["par_cup"].append(sp["cup"])
        restore(r, snap_end, np.arange(r.N))  # continue the behaviour from the original's end state
        print(f"[cp selfcheck] round {rd} done", flush=True)
    v = C.selfcheck_verdict(m)
    res = {**v, "per_instance": {k: [float(x) for x in vals] for k, vals in m.items()}, "later_chunks_report_only": later}
    (out / "selfcheck.json").write_text(json.dumps(res, indent=1))
    return v["pass"]


def job_collect(r, pins, s1, out):
    summ = {}
    for name in [f"{a}_s{k}" for a in ("D", "W") for k in C.SEEDS]:
        fam, k = name[0], int(name[-1])
        load_run(r, name, pins, s1)
        cw = None
        if fam == "D":
            cw = copy.deepcopy(r.sac.critic)
            cw.load_state_dict(torch.load(io.BytesIO(C.verified_bytes(f"W_s{k}", pins)), map_location=r.dev,
                                          weights_only=False)["critic"], strict=True)
        r.sac.gen.manual_seed(C.SELECT_SEED + 10 * k + (fam == "W"))
        obs, _ = r.env.reset()
        r._reset_all(obs)
        b = Behaviour(r, fam, k, cw)
        ep = np.arange(r.N)
        cup_x = r.priv[:, r.D.PRIV["cup_pos"].start].cpu().numpy().copy()
        nxt, rows, t0 = r.N, [], time.time()
        for c in range(C.COLLECT_CHUNKS):
            snap = snapshot(r)
            meta = {"ep_uid": torch.from_numpy(ep.copy()), "cup_x": torch.from_numpy(cup_x.copy()),
                    "t": snap["env/ep_len"].clone(), "env_id": torch.arange(r.N), "chunk": torch.full((r.N,), c)}
            rec, _, end, why, _, _ = b.step()
            rec.update(meta, reason=torch.from_numpy(why), end=torch.from_numpy(end))
            rows.append({**snap, **rec})
            for i in np.nonzero(end)[0]:
                ep[i], nxt = nxt, nxt + 1
                cup_x[i] = float(r.priv[i, r.D.PRIV["cup_pos"].start])
        S = {k: torch.cat([x[k] for x in rows]) for k in rows[0]}
        S["zone"] = [C.zone_of(float(x)) for x in S["cup_x"]]
        S["ckpt"], S["pin_sha256"] = name, pins[name]["sha256"]
        torch.save(S, out / f"states_{name}.pt")
        summ[name] = {"rows": len(S["zone"]), "episodes": int(nxt), "wall_s": round(time.time() - t0, 1),
                      "zones": {z: S["zone"].count(z) for z in ("inner", "bridge", "outer")},
                      "executed": int(S["on"].sum()), "a_mean_pos": int((S["A"].mean(1) > 0).sum())}
        print(f"[cp collect] {name}: {summ[name]}", flush=True)
    (out / "collect.json").write_text(json.dumps(summ, indent=1))
    return True


def job_paired(r, pins, s1, out):
    sel = json.loads((C.OUT / "select/selected.json").read_text())["states"]
    cache, cur, path = {}, None, out / "paired.jsonl"
    branch = np.arange(r.N) < C.K
    for x in sel:
        t0 = time.time()
        if x["ck"] != cur:
            load_run(r, x["ck"], pins, s1)
            cur = x["ck"]
        if x["ck"] not in cache:
            cache[x["ck"]] = C.load_states(x["ck"])
            assert cache[x["ck"]]["pin_sha256"] == pins[x["ck"]]["sha256"]
        S = cache[x["ck"]]
        snap = {k: v for k, v in S.items() if isinstance(v, torch.Tensor) and v.shape[:1] == (len(S["zone"]),)}
        exact = restore(r, snap, [x["row"]] * r.N)
        a_r = S["a_r"][x["row"]].to(r.dev).expand(r.N, -1).clone()
        a_r[~torch.from_numpy(branch).to(r.dev)] = 0.0
        raw = np.repeat(S["raw16"][x["row"]].numpy()[None], r.N, 0)
        end, why, _, tr = run_chunk(r, execute(r, raw, a_r, np.ones(r.N, bool)), traj=True)
        sa, sz = C.spread(tr, end, branch), C.spread(tr, end, ~branch)  # the K envs of a branch: one state, same targets
        spread = {"ar_q": sa["q"], "ar_cup": sa["cup"], "zero_q": sz["q"], "zero_cup": sz["cup"],
                  "end_equal": sa["end_equal"] and sz["end_equal"]}
        gens, n_dec, ent = C.crn_generators(x["sid"]), 1, [[] for _ in range(r.N)]
        done = end > 0
        steps = np.where(done, end, C.CH)
        while not done.all():
            eps = C.draw_eps(gens).to(r.dev)
            d = decide(r, lambda f, low: C.sample_with_eps(r.sac.actor, f, low, eps))
            for i in np.nonzero(~done)[0]:
                ent[i].append((int(steps[i]), float(d["logp"][i])))
            e2, w2, _, _ = run_chunk(r, execute(r, d["raw"], d["a"], np.ones(r.N, bool)), done=done)
            new = (e2 > 0) & ~done
            end[new], why[new] = steps[new] + e2[new], w2[new]
            steps[~done & ~new] += C.CH
            done |= new
            n_dec += 1
        alpha = float(r.sac.alpha)
        g = [C.rollout_return(why[i] == 1, end[i], ent[i], alpha) for i in range(r.N)]
        row = {"sid": x["sid"], "ck": x["ck"], "row": x["row"], "success": (why == 1).astype(int).tolist(), "reason": why.tolist(),
               "n": end.tolist(), "g_hard": [h for h, _ in g], "g_soft": [s for _, s in g], "alpha": alpha, "decisions": n_dec,
               "ent": ent, "spread": spread, "exact": float(exact.max()), "wall_s": round(time.time() - t0, 2)}
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
    return True


def job_evaldiag(r, pins, s1, out, G2):
    conds, cpath, csha = G2R.eval_conds(False)
    obs, _ = r.env.reset()
    r._reset_all(obs)
    for _ in range(3):  # render history before the first evaluation batch (study 4: the first batch of a process differs)
        r.rerender = True
        r._observe()
    res = {"conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "label": "privileged-state upper bound", "seeds": {}}
    for k in C.SEEDS:
        name = f"D_s{k}"
        load_run(r, name, pins, s1)
        ev = {}
        for arm in ("std", "gate"):
            d = out / f"{name}_{arm}"
            for sub in ("eval", "logs"):
                (d / sub).mkdir(parents=True, exist_ok=False)
            r.run_dir, r.eval_gate, r.gate_log, calls = str(d), arm == "gate", [], r.critic_calls
            summ = (G2.Stage2.evaluate if arm == "std" else G2.X.DSRLX.evaluate)(r, conds, f"s5cp_{arm}")
            e = json.loads((d / "eval" / f"eval_{r.c['env_steps']:08d}.json").read_text())
            ev[arm] = {"outcomes": [x["outcome"] for x in e["episodes"]], "lengths": [x["length"] for x in e["episodes"]],
                       "critic_calls": r.critic_calls - calls, "termination_mismatch": summ["termination_mismatch"]}
            if arm == "gate":
                (d / "gate_log.json").write_text(json.dumps(r.gate_log))
                ev[arm]["gated_off_decisions"] = int(sum(len(g["on"]) - sum(g["on"]) for g in r.gate_log))
                ev[arm]["decisions"] = int(sum(len(g["on"]) for g in r.gate_log))
        s4 = json.loads((ROOT / f"runs/study4/gate2/{name}/eval/eval_{pins[name]['step']:08d}.json").read_text())["episodes"]
        res["seeds"][name] = {"pair": C.pair_table(ev["std"]["outcomes"], ev["gate"]["outcomes"]),
                              "zone_pair": {z: C.pair_table([o for o, c in zip(ev["std"]["outcomes"], conds) if c["zone"] == z],
                                                            [o for o, c in zip(ev["gate"]["outcomes"], conds) if c["zone"] == z])
                                            for z in ("inner", "outer")},
                              "std_equals_study4_outcome": int(sum(a == b["outcome"] for a, b in zip(ev["std"]["outcomes"], s4))),
                              "arms": ev}
    r.eval_gate = False
    (out / "evaldiag.json").write_text(json.dumps(res, indent=1))
    return True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, choices=JOBS)
    p.add_argument("--kit", required=True)
    args = p.parse_args(argv)
    assert args.kit == f"cache/kit_s5_cp_{args.job}", f"--kit must be cache/kit_s5_cp_{args.job}"
    out = C.OUT / args.job
    out.mkdir(parents=True, exist_ok=False)
    pins = json.loads(C.PINS.read_text())
    status = {"job": args.job, "start": time.time(), "stopped": None, "env_seed": ENV_SEED[args.job],
              "code_sha256": {c: C.sha256(ROOT / c) for c in CODE}, "python": platform.python_version(),
              "sys_executable": sys.executable}
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    sim = env = client = None
    code = 1
    try:
        S3.verify_sft()
        assert pins == C.make_pins(), "ckpt_pins.json differs from the files and study 4's records"
        M.KIT_ROOT = str(ROOT / args.kit)
        sim = M.launch()
        import dsrl_g2 as G2
        from f5b_env import make_env_f5b
        from t1rl.rl.vla_client import VLAClient

        env = make_env_f5b(C.N_ENV, ENV_SEED[args.job])
        s1 = {}
        for k in C.SEEDS:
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
        fn = {"selfcheck": job_selfcheck, "collect": job_collect, "paired": job_paired}.get(args.job)
        ok = fn(r, pins, s1, out) if fn else job_evaldiag(r, pins, s1, out, G2)
        status["ckpt_unchanged"] = pins == C.make_pins()
        status["stage1_unchanged"] = all(x.verify() for pr in s1.values() for x in pr)
        assert status["ckpt_unchanged"] and status["stage1_unchanged"], "a model file changed during the job"
        status.update(stopped="complete", result_pass=bool(ok))
        code = 0 if ok else 3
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
