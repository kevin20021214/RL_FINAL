"""Connects bench_bin1 to the unmodified When-gate trainer (dsrl.py, dsrl_x.py, dsrl_ronly.py, dsrl_critic_gate.py, sac.py, buffer.py).

install(D) replaces T1-specific module globals of t1rl.rl.dsrl: the environment, episode length, control rate, stage machine, state layout,
pooled VLA feature and the evaluation loop. The SAC, the replay buffer, the gate, the residual and the training loop are untouched.
evaluate() is dsrl.DSRL.evaluate with two differences: the time limit comes from the stage machine (the benchmark extends it while a success is
being confirmed) instead of a fixed step count, and "legacy" is the benchmark's instantaneous success (in the bin and released, no 5 s hold).
"""
import json
import os
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch

import bin1_features
from bin1_common import HERE, HZ, T_EP, TASK
from bin1_stages import PRIV, PRIV_DIM, Bin1Cfg, Bin1Machine


def Bin1VLAClient(ckpt, log_path, task=TASK, start_timeout=900):
    """t1rl.rl.vla_client.VLAClient with the server module swapped (same pattern as screen_m1.steps_client)."""
    from t1rl.app import ROOT, heartbeat
    from t1rl.rl.vla_client import VLAClient
    from t1rl.vla import shm as S

    c = VLAClient.__new__(VLAClient)
    c.ch = S.Channel(create=True)
    cmd = [os.path.join(ROOT, "scripts", "env_vla.sh"), "python", "-u", str(HERE / "bin1_vla_server.py"), "--shm", c.ch.name,
           "--ckpt", str(ckpt), "--client_pid", str(os.getpid()), "--task", task]
    c.log = open(log_path, "a")
    c.proc = subprocess.Popen(cmd, stdout=c.log, stderr=subprocess.STDOUT, cwd=ROOT)
    t0 = time.time()
    while c.ch.hdr[S.STATUS] != S.READY:
        if c.proc.poll() is not None:
            raise RuntimeError(f"VLA server exited with {c.proc.returncode}; see {log_path}")
        if time.time() - t0 > start_timeout:
            c.close()
            raise TimeoutError("VLA server did not become ready")
        heartbeat("waiting for VLA server")
        time.sleep(1)
    return c


def evaluate(self, conds, tag):
    D = evaluate.D
    t0, N, dev = time.time(), self.N, self.dev
    for i in range(N):
        if self.ep[i]["t"] > 0:
            self._end_episode(i, 0)
    recs, mismatch = [], []
    assert len(conds) % N == 0
    for s0 in range(0, len(conds), N):
        batch = conds[s0: s0 + N]
        obs, _ = self.env.reset_to(batch, torch.arange(N, device=dev), is_relative=True)
        self.priv, self.rerender = obs["critic_priv"].clone(), True
        self.last_target = self.robot.data.joint_pos.clone()
        m = Bin1Machine(N, self.stage_cfg)
        rec = [{"cond": c["id"], "object": c["object"], "pose": c["pose"], "outcome": "timeout", "length": T_EP, "legacy": False,
                "stages": [[0, 0]], "env_outcome": None, "bin_moved": False} for c in batch]
        done = np.zeros(N, bool)
        for t in range(T_EP):
            if t % D.CH == 0:
                D.budget_boundary(self.run_dir)
                img, q, low, *_ = self._observe()
                _, _, chunk = self._act(img, q, low, deterministic=True)
            obs, r_env = self._step(chunk[:, t % D.CH])
            info = m.step(self.term.last_priv.cpu())
            r_loop = D.outcome(m.success, m.fall, m.timeout).numpy()
            r_env, ok, st, moved = r_env.cpu().numpy(), m.ok.numpy(), m.stage.numpy(), info["moved"].numpy()
            for i in np.nonzero(~done)[0]:
                r = rec[i]
                r["legacy"], r["bin_moved"] = r["legacy"] or bool(ok[i]), r["bin_moved"] or bool(moved[i])
                if st[i] != r["stages"][-1][1]:
                    r["stages"].append([t + 1, int(st[i])])
                if r_env[i] or r_loop[i]:
                    r.update(outcome=D.OUTCOMES[r_loop[i]], length=t + 1, env_outcome=D.OUTCOMES[r_env[i]])
                    done[i] = True
                    if r_env[i] != r_loop[i]:
                        mismatch.append({"cond": r["cond"], "t": t + 1, "env": D.OUTCOMES[r_env[i]], "loop": D.OUTCOMES[r_loop[i]]})
            D.heartbeat(f"eval {tag} batch {s0} t {t}")
            if done.all():
                break
        recs += rec
    for r in recs:
        r["first_entry_steps"], r["drop_count"] = D.stage_stats(r["stages"])
        r["shaped_return"] = self._shaped_return(r["stages"], r["outcome"] == "strict", r["length"], 0, 0.0)
    n, k = len(recs), sum(r["outcome"] == "strict" for r in recs)
    summ = {"env_steps": self.c["env_steps"], "eval_point": tag, "checkpoint": f"step_{self.c['env_steps']:08d}",
            "success_strict": k / n, "wilson_ci": list(D.wilson(k, n)), "success_legacy": sum(r["legacy"] for r in recs) / n,
            "legacy_metric": "in the bin and released at any step (no 5 s hold)",
            "drop_rate": sum(r["outcome"] == "fall" for r in recs) / n, "bin_moved_rate": sum(r["bin_moved"] for r in recs) / n,
            "stage_reach_rate": [sum(r["first_entry_steps"][j] >= 0 for r in recs) / n for j in range(D.N_STAGES)],
            "mean_length": float(np.mean([r["length"] for r in recs])),
            "mean_shaped_return": float(np.mean([r["shaped_return"] for r in recs])),
            "per_condition_outcome": [r["outcome"] for r in recs], "termination_mismatch": len(mismatch), "n": n, "wall_s": time.time() - t0}
    self.log("eval", summ)
    with open(os.path.join(self.run_dir, "eval", f"eval_{self.c['env_steps']:08d}.json"), "w") as f:
        json.dump({"summary": summ, "mismatch": mismatch, "episodes": recs}, f)
    obs, _ = self.env.reset()
    self._reset_all(obs)
    return summ


def install(D):
    import bin1_env

    assert PRIV_DIM == D.PRIV_DIM and D.CH == 16 and D.CHUNK == 50
    D.T_EP, D.HZ = T_EP, HZ
    D.PRIV, D.StageMachine, D.StageCfg = PRIV, Bin1Machine, Bin1Cfg
    load = D.load_cfgs
    D.load_cfgs = lambda arm: (*load(arm)[:2], None)  # sac.yaml and the arm are T1's; env.yaml (third) is not used here
    D.envcfg = SimpleNamespace(load_env_yaml=D.envcfg.load_env_yaml, stage_cfg_from_yaml=lambda y: {})
    D.features_v1 = bin1_features.features
    D.make_env = bin1_env.make_env
    evaluate.D = D
    D.DSRL.evaluate = evaluate
