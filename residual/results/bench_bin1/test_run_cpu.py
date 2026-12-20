"""End-to-end test of run_bin1.py on the CPU: a toy environment and a toy VLA client, but the real trainer, gate, SAC, replay buffer, checkpoints,
evaluation loop, conditions and features. Covers base (with recording) -> fit input -> smoke for the three arms -> train, STOP, resume, finish -> eval.
  CUDA_VISIBLE_DEVICES= scripts/env_sim.sh python results/bench_bin1/test_run_cpu.py <empty folder>
"""
import json
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "study3/m1_screen"), str(HERE.parent / "study3/ronly")]
W = Path(sys.argv[1]).resolve()
for m in ("carb", "omni", "omni.usd", "omni.kit", "omni.kit.app"):
    sys.modules.setdefault(m, MagicMock())
cfgmod = types.ModuleType("t1rl.envs.t1_env_cfg")
cfgmod.load_env_yaml, cfgmod.stage_cfg_from_yaml, cfgmod._LEGACY_SUCCESS_PARAMS = lambda *a, **k: {}, lambda y: {}, {}
import t1rl.envs  # noqa: E402

sys.modules["t1rl.envs.t1_env_cfg"] = t1rl.envs.t1_env_cfg = cfgmod
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.max_memory_allocated = lambda *a, **k: 0

import bin1_conds  # noqa: E402
import bin1_features  # noqa: E402
from bin1_common import N_ENV  # noqa: E402
from bin1_stages import PRIV, PRIV_DIM, Bin1Machine  # noqa: E402

PX = {}


class ToyEnv:
    """The object enters the bin at a random step when the policy's joint 0 target is above a threshold that differs by object."""

    def __init__(self, seed):
        self.num_envs, self.device, self.layout_rng = N_ENV, "cpu", random.Random(seed)
        self.q = torch.zeros(N_ENV, 6)
        robot = SimpleNamespace(data=SimpleNamespace(joint_pos=self.q, joint_vel=torch.zeros(N_ENV, 6)))
        cam = SimpleNamespace(data=SimpleNamespace(output={"rgb": torch.zeros(N_ENV, 8, 8, 3, dtype=torch.uint8)}))
        self.scene = {"robot": robot, "wrist_camera": cam, "table_camera": cam}
        self.sim = SimpleNamespace(render=lambda: None)
        self.term = SimpleNamespace(machine=Bin1Machine(N_ENV))
        self.out = {k: torch.zeros(N_ENV, dtype=torch.bool) for k in ("strict_success", "cup_fell", "time_out")}
        self.termination_manager = SimpleNamespace(get_term=self.out.__getitem__, get_term_cfg=lambda k: SimpleNamespace(func=self.term))
        self.episode_length_buf = torch.zeros(N_ENV, dtype=torch.long)
        self.enter, self.layout = torch.zeros(N_ENV), [None] * N_ENV
        self.actions = []

    def priv(self):
        p = torch.zeros(N_ENV, PRIV_DIM)
        inside = self.episode_length_buf >= self.enter
        for i, c in enumerate(self.layout):
            p[i, PRIV["obj_pos"]] = torch.tensor(c["obj_pos"])
            p[i, PRIV["bin_pos"]] = torch.tensor(c["bin_pos"])
        p[:, PRIV["obj_in_bin"]] = torch.where(inside[:, None], 0.0, 0.5)
        p[:, PRIV["robot_force"]] = torch.where(inside, 0.0, 1.0)[:, None]
        return p

    def _reset(self, ids, conds=None):
        for j, i in enumerate(ids):
            self.layout[i] = conds[j] if conds else bin1_conds.sample(i, self.layout_rng)
            self.enter[i] = self.layout_rng.choice([300, 600, 5000])
        self.episode_length_buf[ids] = 0
        self.q[ids] = 0
        self.term.machine.reset(ids)

    def obs(self):
        p = self.priv()
        return {"critic_priv": p, "metrics": (p[:, PRIV["robot_force"]] == 0).float()}

    def reset(self):
        self._reset(list(range(N_ENV)))
        return self.obs(), {}

    def reset_to(self, conds, ids, is_relative=True):
        assert [c["env"] for c in conds] == list(range(N_ENV))
        self._reset(ids.tolist(), conds)
        return self.obs(), {}

    def step(self, a):
        assert a.shape == (N_ENV, 6) and torch.isfinite(a).all()
        self.q[:] = a
        self.episode_length_buf += 1
        t = self.term
        t.last_priv = self.priv()
        m = t.machine
        m.step(t.last_priv)
        t.last_stage, t.last_new, t.last_ok = m.stage.clone(), m.first_entry == m.t[:, None], m.ok.clone()
        for k, v in (("strict_success", m.success), ("cup_fell", m.fall), ("time_out", m.timeout)):
            self.out[k][:] = v
        ids = torch.nonzero(m.success | m.fall | m.timeout).flatten().tolist()
        if ids:
            self._reset(ids)
        return self.obs(), None, None, None, {}


class ToyClient:
    def __init__(self, *a):
        self.rng, self.last = np.random.default_rng(0), None

    def send(self, img, q, noise=None, want_features=False, phase=None, n=None):
        self.last = (phase, noise)

    def wait(self):
        from t1rl.vla import shm as S

        if self.last[0] == S.PREFIX:
            return None, 1.0, self.rng.normal(0, 1, (N_ENV, 33 * 960)).astype(np.float32)
        assert not self.last[1].any(), "the VLA noise must be zero"
        return self.rng.normal(0, 0.3, (N_ENV, 50, 6)).astype(np.float32), 1.0, None

    def close(self):
        pass


import run_bin1 as B  # noqa: E402


def start(self, ckpt, log, seed):
    import bin1_patch
    import dsrl_critic_gate
    import dsrl_ronly

    self.R, self.G, self.D = dsrl_ronly, dsrl_critic_gate, dsrl_ronly.D
    if "real" not in PX:
        PX["real"] = self.D.load_cfgs
    self.D.load_cfgs, self.D.heartbeat = PX["real"], lambda *a: None
    fake = types.ModuleType("bin1_env")
    fake.make_env, fake.SETTLED = (lambda n, s: ToyEnv(s)), {"x": 1}
    sys.modules["bin1_env"] = fake
    bin1_patch.install(self.D)
    self.env, self.client = ToyEnv(seed), ToyClient()
    PX["session"] = self
    if PX.get("stop_at"):  # drop the STOP file while the run is going, as run_queue.py does
        e, n, at = self.env, [0], PX.pop("stop_at")
        step = e.step

        def spy(a):
            n[0] += 1
            if n[0] == at[0]:
                (at[1] / "STOP").touch()
            return step(a)

        e.step = spy
    if d := PX.pop("touch", None):
        for log_name in ("episodes", "train"):
            (d / f"{log_name}.jsonl").touch()
    self.status["ready_s"] = 0.0
    self.put()


B.Session.start = start


def call(*argv):
    sys.argv = ["run_bin1.py", *map(str, argv)]
    try:
        B.main()
    except SystemExit as e:
        assert not e.code, (argv, (PX["session"].status.get("error")))
    return PX["session"].status


def main():
    ck = W / "ckpt/000100/pretrained_model"
    ck.mkdir(parents=True)
    (ck / "model.safetensors").write_bytes(b"x")
    B.HERE = W  # base.json is read here; the modules keep their own folder
    bin1_features.PATH, bin1_features.META = W / "q.npy", W / "q.json"
    full = bin1_conds.load
    bin1_conds.load = lambda s: full(s)[:32 if s == "test" else 16]  # fewer placements: faster
    s = call("base", "--ckpt", ck, "--set", "dev", "--out", W / "base", "--record")
    assert s["stopped"] == "complete" and s["exec_minus_vla_max"] == 0 and s["summary"]["termination_mismatch"] == 0, s
    import fit_features

    feat, y, split, n_ep = fit_features.load(W / "base")
    assert len(feat) == len(y) == len(split) and n_ep >= 16 and feat.shape[1] == 33 * 960, (feat.shape, n_ep)
    np.save(bin1_features.PATH, np.stack([np.random.default_rng(0).normal(size=960), np.zeros(960), np.ones(960)]).astype(np.float32))
    bin1_features.META.write_text(json.dumps({"sha256": bin1_features.sha()}))
    bin1_features._p, bin1_features.ALLOW_UNFITTED = None, False
    (W / "base.json").write_text(json.dumps({"checkpoint": str(ck), "model_sha256": B.sha(ck / "model.safetensors")}))
    print("base ok: dev", s["summary"]["success_strict"], flush=True)

    for g in B.ARMS:
        s = call("train", "--gate", g, "--seed", 1, "--smoke", "--run_dir", W / f"{g}_s1_smoke")
        rec = [json.loads(x) for x in (W / f"{g}_s1_smoke/logs/m5_train.jsonl").read_text().splitlines()]
        assert s["stopped"] == "complete" and s["nonfinite"] == 0 and s["termination_mismatch"] == 0 and s["counters"]["n_critic"] > 0, s
        assert rec[0]["res_on"] < 0.35 and max(r["w_abs_max"] for r in rec) == 0  # step 0: nearly all off (progressive)
        if g != "progressive":
            late = [r for r in rec if r["env_steps"] >= B.SMOKE["handoff"]]
            assert all(r["gate_handoff_active"] for r in late) and late and not any(r["gate_handoff_active"] for r in rec if r["env_steps"] < B.SMOKE["handoff"])
            z = np.load(next((W / f"{g}_s1_smoke/eval").glob("critic_gate_*.npz")))
            assert not z["coverage_sample"].any() and (z["on"] == z["confident_on"]).all() and not z["executed_action"][~z["on"]].any()
            print("smoke", g, "eval on-rate", round(float(z["on"].mean()), 3), "beta", float(z["beta"]), flush=True)
    # Short run: 1,024-step periods are shorter than an episode, so give the logs the trainer reads at an evaluation; fewer and earlier updates.
    B.EVERY = 1024
    real = PX["real"]

    def quick(arm):
        sac, *rest = real(arm)
        return ({**sac, "dsrl": {**sac["dsrl"], "warmup_decisions": 64, "critic_updates_per_datum": 1}}, *rest)

    PX["real"] = quick
    g, run = "critic-lcb-target-floor", W / "critic-lcb-target-floor_s2"
    import run_ronly

    run_ronly.GATES[g]["handoff_steps"] = 1024
    args = ("train", "--gate", g, "--seed", 2, "--total", 3072, "--run_dir", run)
    PX["stop_at"] = (900 + 100 + 900 + 40, run)  # inside an evaluation or just after one
    PX["touch"] = run / "logs"
    s = call(*args)
    assert s["stopped"] == "paused" and 0 < s["counters"]["env_steps"] < 3072, s
    n0 = s["counters"]["env_steps"]
    s = call(*args, "--resume")
    ev = s["eval_points"]
    assert s["stopped"] == "complete" and s["resume_from"] == n0 and ev == sorted(set(ev)) == [0, 1024, 2048, 3072] and s["nonfinite"] == 0, (s, n0)
    print("train: paused at", n0, "resumed, evaluations", ev, "wall", s["train_wall_s"], flush=True)
    s = call("eval", "--run_dir", run, "--out", W / "final")
    import summary

    on = {k: summary.eval_gate(W / "final" / k, s["step"]) for k in s["gates"]}
    assert list(s["gates"]) == ["always", "own"] and on["always"] == 1 and s["gates"]["own"]["beta"] == 0.5, (s["gates"], on)
    x, _, auc = summary.curve(run)
    print("final ok: gates", on, "curve points", x.tolist(), "auc", round(auc, 3))
    s = call("eval", "--run_dir", run, "--out", W / "final")  # started again: finished gates are kept
    assert s["stopped"] == "complete"
    import go_nogo

    ok = {"progressive": (0, 0)}
    good = go_nogo.verdict(.3, .41, {"a": {"on": .6, "confident": .5}}, ok)
    bad = go_nogo.verdict(.3, .39, {"a": {"on": .3, "confident": .01}}, {"progressive": (1, 0)})
    assert all(r[1] for r in good) and not any(r[1] for r in bad)
    print("ALL OK")


main()
