"""CPU checks, no simulator: scripts/env_sim.sh python results/bench_bin1/test_bin1_cpu.py
1 units = the benchmark's SO101JointMapper; round trip. 2 Bin1Machine = the benchmark's task_time_out / benchmark_failure /
task_success on 4,000 random episodes (benchmark functions run unmodified on a mock env). 3 sets: no shared placement, on-table."""
import random
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch

from bin1_common import BENCH_PKG, CONFIRM_STEPS, HZ, N_ENV, POLICY_STEPS, T_EP

sys.path.insert(0, str(BENCH_PKG))
for m in ("carb", "omni", "omni.usd", "omni.kit", "omni.kit.app", "msgpack", "msgpack_numpy", "zmq"):
    sys.modules.setdefault(m, MagicMock())
stub = ModuleType("so101_bench")  # skip the package __init__ (registers tasks, needs the app)
stub.__path__ = [str(BENCH_PKG / "so101_bench")]
sys.modules["so101_bench"] = stub
import bin1_conds  # noqa: E402
import bin1_units as U  # noqa: E402
from bin1_stages import PRIV, PRIV_DIM, Bin1Cfg, Bin1Machine  # noqa: E402


def test_units():
    from so101_bench.utils.groot import SO101JointMapper

    m, rng = SO101JointMapper("cpu"), np.random.default_rng(0)
    a = np.c_[rng.uniform(-110, 110, (20000, 5)), rng.uniform(-10, 110, 20000)].astype(np.float32)
    q = rng.uniform(-3.2, 3.2, (20000, 6)).astype(np.float32)
    d1 = np.abs(U.lerobot_to_sim(a) - m.lerobot_positions_to_sim_radians(torch.from_numpy(a)).numpy()).max()
    d2 = np.abs(U.sim_to_lerobot(q) - m.sim_radians_to_lerobot_positions(torch.from_numpy(q)).numpy()).max()
    inside = np.c_[rng.uniform(-96, 96, (20000, 5)), rng.uniform(1, 99, 20000)].astype(np.float32)
    back = np.abs(U.sim_to_lerobot(U.lerobot_to_sim(inside)) - inside).max(0)
    print("units: |rad diff|", d1, "|lerobot diff|", d2, "round trip", back)
    assert d1 < 1e-5 and d2 < 1e-3 and back.max() < 1e-3


def test_rules(batches=8, n=500):
    import so101_bench.mdp.terminations as bt
    from so101_bench.benchmark import TASK_BIN

    bt._update_grasp_attempts = lambda *a, **k: None
    bt.benchmark_postmortem_failure_diagnostics = lambda *a, **k: []
    half, outcomes, lengths = torch.tensor(Bin1Cfg().bin_half), np.zeros(5, int), []
    for b in range(batches):
        g = torch.Generator().manual_seed(b)
        U_ = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
        ident = torch.tensor([0.0, 0.0, 0.0, 1.0] if bt.math_utils.quat_apply(
            torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.tensor([[1.0, 0.0, 0.0]]))[0, 0] > 0.5 else [1.0, 0.0, 0.0, 0.0]).repeat(n, 1)
        bin_ = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(n, 3), root_quat_w=ident))
        obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(n, 3)))
        sensor = SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w=torch.zeros(n, 1, 7, 3), force_matrix_w=torch.zeros(n, 1, 7, 3)))

        class Scene(dict):
            sensors = {"object_1_robot_contact": sensor}

        env = SimpleNamespace(
            num_envs=n, device="cpu", step_dt=(1 / 240) * 8, cfg=SimpleNamespace(sim=SimpleNamespace(dt=1 / 240), decimation=8), scene=Scene(object_1=obj, plastic_bin=bin_), common_step_counter=0,
            episode_length_buf=torch.zeros(n, dtype=torch.long), _so101_task_family=[TASK_BIN] * n,
            _so101_active_object_mask=torch.ones(n, 1, dtype=torch.bool), _so101_target_object_ids=torch.zeros(n, dtype=torch.long),
            _so101_initial_object_pos_w=torch.zeros(n, 1, 3), _so101_initial_bin_pos_w=torch.zeros(n, 3),
            _so101_failure_object_pos_w=torch.zeros(n, 1, 3), _so101_failure_bin_pos_w=torch.zeros(n, 3),
            _so101_failure_baseline_recorded=torch.zeros(n, dtype=torch.bool), _so101_grasp_attempt_counts=torch.zeros(n, 1, dtype=torch.long),
            _so101_bin_footprint_half_extents=half.repeat(n, 1), _so101_bin_footprint_center_offsets=torch.zeros(n, 2))
        mach = Bin1Machine(n)
        # inside / touched / moved flags switch at random times; the switch rate differs per episode so long holds occur, many of
        # them near the time limit
        rate = 10 ** (-1.2 - 2.3 * U_(n))
        late = U_(n) < 0.5
        start = torch.where(late, (POLICY_STEPS - 160 + 170 * U_(n)).long(), (POLICY_STEPS * U_(n)).long())
        ins, touch, moved = torch.zeros(n, dtype=torch.bool), U_(n) < 0.3, torch.zeros(n, dtype=torch.bool)
        never = U_(n) < 0.2
        done, env_o, m_o, env_t, m_t = torch.zeros(n, dtype=torch.bool), *(torch.zeros(n, dtype=torch.long) for _ in range(4))
        for t in range(1, T_EP + 1):
            ins = torch.where(t == start, ~never, torch.where(U_(n) < rate, ~ins & (t > start) & ~never, ins))
            touch = torch.where((t == start) & (U_(n) < 0.8), False, torch.where(U_(n) < rate, ~touch, touch))
            moved = torch.where(U_(n) < rate * 0.3, ~moved, moved)
            sgn = 2 * (U_(n, 2) > 0.5).float() - 1
            obj.data.root_pos_w = torch.cat([torch.where(ins[:, None], 0.99, 1.02) * half * sgn, U_(n, 1) * 0.1], 1)
            bin_.data.root_pos_w = torch.cat([torch.where(moved, 0.0128, 0.0126)[:, None] * (t > 1), torch.zeros(n, 2)], 1)
            obj.data.root_pos_w[:, :2] += bin_.data.root_pos_w[:, :2]
            f = torch.zeros(n, 1, 7, 3)
            f[torch.arange(n), 0, torch.randint(0, 7, (n,), generator=g), 2] = torch.where(touch, 0.06, 0.04)
            sensor.data.normal_force_matrix_w = sensor.data.force_matrix_w = f
            env.episode_length_buf, env.common_step_counter = env.episode_length_buf + 1, t
            to = bt.task_time_out(env, confirm_time_s=5.0, duration_scale=POLICY_STEPS / (30 * HZ))
            fa = bt.benchmark_failure(env, ["object_1"], "plastic_bin", min_episode_time_s=1.0, displacement_baseline_time_s=0.0,
                                      enforce_max_grasp_attempts=False, failure_confirm_time_s=5.0)
            su = bt.task_success(env, ["object_1"], "plastic_bin", min_episode_time_s=0.5, confirm_time_s=5.0)
            p = torch.zeros(n, PRIV_DIM)
            p[:, PRIV["obj_pos"]], p[:, PRIV["bin_pos"]] = obj.data.root_pos_w, bin_.data.root_pos_w
            p[:, PRIV["obj_in_bin"]] = obj.data.root_pos_w - bin_.data.root_pos_w
            p[:, PRIV["robot_force"]] = f.norm(dim=-1).amax((1, 2))[:, None]
            mach.step(p)
            eo = torch.where(su, 1, torch.where(fa, 2, torch.where(to, 3, 0)))
            mo = torch.where(mach.success, 1, torch.where(mach.fall, 2, torch.where(mach.timeout, 3, 0)))
            for o, x, tt in ((eo, env_o, env_t), (mo, m_o, m_t)):
                new = (o > 0) & (x == 0)
                x[new], tt[new] = o[new], t
        bad = (env_o != m_o) | (env_t != m_t)
        assert not bad.any(), (b, env_o[bad][:5], m_o[bad][:5], env_t[bad][:5], m_t[bad][:5])
        assert (env_o > 0).all(), "an episode never ended within T_EP"
        outcomes += np.bincount(env_o.numpy(), minlength=5)
        lengths.append(env_t)
    L = torch.cat(lengths)
    print("rules: episodes", batches * n, "outcomes strict/fail/timeout", outcomes[1:4], "ended after the 855-step budget",
          int((L > POLICY_STEPS).sum()), "longest", int(L.max()), "(cap", T_EP, "confirm", CONFIRM_STEPS, ") mismatches 0")


def test_sets():
    seen = set()
    for s in bin1_conds.SETS:
        c = bin1_conds.load(s)
        assert len(c) % N_ENV == 0
        for x in c:
            key = (x["object"], *np.round(x["obj_pos"][:2], 4))
            assert key not in seen
            seen.add(key)
    rng = random.Random("train:1")
    draws = [bin1_conds.sample(i % N_ENV, rng) for i in range(480)]
    print("sets:", len(seen), "distinct placements; training draws per bin pose", np.bincount([d["pose"] for d in draws]))


if __name__ == "__main__":
    test_units()
    test_rules()
    test_sets()
