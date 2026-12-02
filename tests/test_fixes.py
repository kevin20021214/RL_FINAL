"""CPU tests of the 2026-12-02 changes: buffer link fix, faster observe/sample, sac_noise6, random_noise,
run_report and eval_agent. No Isaac Lab, no SmolVLA."""
import json
import math

import numpy as np
import torch

from t1rl.rl.agents import AGENTS
from t1rl.rl.agents.base import EXEC_STEPS, N_STAGES, NOISE_DIM, ChunkOutcome, DecisionObs
from t1rl.rl.buffer import DSRLBuffer
from t1rl.rl.sac import SAC

N = 4
SMALL = {"warmup_decisions": 8, "batch": 8, "replay_size_decisions": 64}


def obs(rem=9.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return DecisionObs(torch.randn(N, 960, generator=g), torch.randn(N, 19, generator=g), torch.randn(N, 38, generator=g),
                       torch.randint(0, N_STAGES, (N,), generator=g), torch.full((N,), float(rem)))


def outcome(done=()):
    end = torch.tensor([i in done for i in range(N)])
    return ChunkOutcome(torch.zeros(N, EXEC_STEPS), torch.full((N,), EXEC_STEPS), torch.zeros(N, EXEC_STEPS, N_STAGES, dtype=torch.bool),
                        end, torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool))


def test_add_batch_matches_sequential_add():
    rng = np.random.default_rng(0)
    a, b = DSRLBuffer(24, N, 960, 19), DSRLBuffer(24, N, 960, 19)  # small cap: the ring wraps
    for t in range(15):
        feat, low, priv = (torch.tensor(rng.standard_normal((N, d)), dtype=torch.float32) for d in (960, 19, 38))
        stage, rem, w = torch.tensor(rng.integers(0, 5, N)), torch.tensor(rng.random(N), dtype=torch.float32), torch.randn(N, 32)
        r, k = torch.tensor(rng.random((N, 16)), dtype=torch.float32), torch.tensor(rng.integers(1, 17, N))
        fe = torch.tensor(rng.random((N, 16, 5)) < 0.1)
        s, f, to = (torch.tensor(rng.random(N) < 0.1) for _ in range(3))
        for i in range(N):
            a.add(i, feat[i], low[i], priv[i], stage[i], rem[i], w[i], r[i], k[i], fe[i], bool(s[i]), bool(f[i]), bool(to[i]))
        b.add_batch(feat, low, priv, stage, rem, w, r, k, fe, s, f, to)
    for name in ("feat", "low", "priv", "stage", "remaining", "w", "r", "k", "first_entry", "success", "fall", "timeout",
                 "next_idx", "next_stamp", "stamp"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert (a.last_row, a.ptr, a.writes) == (b.last_row, b.ptr, b.writes)


def test_cached_valid_rows_give_the_same_samples():
    agent = AGENTS["sac_noise"](n_env=N, arm="R0", seed=0, device="cpu", overrides=SMALL)
    for t in range(6):
        agent.observe(obs(9.0 - t), agent.act(obs(9.0 - t), False), outcome(done=(1,) if t == 3 else ()))
    buf = agent.buf
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    cached = [buf.sample(8, g1) for _ in range(5)]
    fresh = []
    for _ in range(5):
        buf._valid_key = None
        fresh.append(buf.sample(8, g2))
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(cached, fresh))


def test_reset_without_done_does_not_link_rows():
    """After an evaluation the loop resets every env without a done flag; the last row before it must not
    bootstrap from the first state after it (study code: _reset_all sets last_row = -1)."""
    agent = AGENTS["sac_noise"](n_env=N, arm="R0", seed=0, device="cpu", overrides=SMALL)
    rows = []
    for rem in (9.0, 8.7, 8.4):  # one episode
        o = obs(rem)
        agent.observe(o, agent.act(o, False), outcome())
        rows.append(agent.buf.ptr - N)
    o = obs(592 / 60)  # evaluation, then cenv.reset(): remaining back to the start, no done flag
    agent.observe(o, agent.act(o, False), outcome())
    buf = agent.buf
    assert all(int(buf.next_idx[rows[0] + i]) == rows[1] + i for i in range(N))  # inside the episode: linked
    assert all(int(buf.next_idx[rows[2] + i]) == -1 for i in range(N))  # across the reset: not linked
    valid = set(buf.valid().tolist())
    assert not valid & {rows[2] + i for i in range(N)} and {rows[0] + i for i in range(N)} <= valid


def test_done_rows_still_end_episodes():
    agent = AGENTS["sac_noise"](n_env=N, arm="R0", seed=0, device="cpu", overrides=SMALL)
    o = obs(9.0)
    agent.observe(o, agent.act(o, False), outcome(done=(2,)))
    first = agent.buf.ptr - N
    o = obs(9.8)  # env 2 starts a new episode, the others continue... with a larger remaining: all cut
    agent.observe(o, agent.act(o, False), outcome())
    assert bool(agent.buf.success[first + 2]) and int(agent.buf.next_idx[first + 2]) == -1


def test_sac_noise6_controls_6_dims_and_learns():
    agent = AGENTS["sac_noise6"](n_env=N, arm="R0", seed=0, device="cpu", overrides=SMALL)
    assert agent.buf.w.shape[1] == 6 and agent.sac.target_entropy == -3.0
    for t in range(4):
        o = obs(9.0 - 0.3 * t, seed=t)
        w = agent.act(o, deterministic=False)
        assert w.shape == (N, NOISE_DIM) and not w[:, 6:].any() and w[:, :6].abs().max() <= 1.5
        agent.observe(o, w, outcome(done=(0,) if t == 3 else ()))
    stats = agent.update()
    assert stats["n_critic"] > 0 and all(math.isfinite(v) for v in stats.values())
    assert agent.act(obs(), deterministic=True)[:, 6:].abs().sum() == 0


def test_alpha_floor_holds():
    sac = SAC(8, 3, 5, 2, hidden=16, layers=1, n_critics=2, init_alpha=1e-3, alpha_min=5e-4, lr_alpha=0.05,
              target_entropy=-10.0, scale=1.5)
    b = {"feat": torch.randn(32, 8), "low_a": torch.randn(32, 3), "low_c": torch.randn(32, 5)}
    for _ in range(200):  # entropy stays far above the target, so alpha keeps falling until the floor
        sac.actor_step(b, "shaped")
    assert abs(float(sac.alpha) - 5e-4) < 1e-9


def test_update_reports_timings_after_warmup():
    agent = AGENTS["sac_noise"](n_env=N, arm="R0", seed=0, device="cpu", overrides=SMALL)
    for t in range(3):
        agent.update()
        o = obs(9.0 - 0.3 * t, seed=t)
        agent.observe(o, agent.act(o, False), outcome())
    s = agent.update()
    assert s["update_ms"] > 0 and s["decision_ms"] > 0 and "wait_ms" in s and "prefix_ms_warmup" in s


def test_random_noise_agent():
    a1, a2 = (AGENTS["random_noise"](n_env=N, seed=3, device="cpu") for _ in range(2))
    w1, w2 = a1.act(obs(), deterministic=True), a2.act(obs(), deterministic=True)
    assert w1.shape == (N, NOISE_DIM) and torch.equal(w1, w2) and w1.abs().max() <= 1.5
    assert not torch.equal(w1, a1.act(obs(), deterministic=True))  # a new draw at every decision


def _write_run(tmp, conds):
    """A fake run folder in the layout loop/train.py writes."""
    json.dump({"config_values": {"eval_conditions": str(tmp / "conds.json")}}, open(tmp / "run_config.json", "w"))
    json.dump({"conditions": conds}, open(tmp / "conds.json", "w"))

    def ep(c, strict, grasp):
        fe = [0, 30 if grasp else -1, -1, -1, -1]
        return {"cond": c["id"], "outcome": "strict" if strict else "timeout", "length": 592, "stages": [[0, 0]],
                "first_entry_steps": fe}

    for step, far_ok in ((0, False), (100000, True)):
        eps = [ep(c, c["cup_x"] < 0.91 or far_ok, c["cup_x"] < 0.91 or far_ok) for c in conds]
        k = sum(e["outcome"] == "strict" for e in eps)
        json.dump({"summary": {"env_steps": step, "successes": k, "n": len(eps), "success_strict": k / len(eps), "wall_s": 10.0},
                   "episodes": eps}, open(tmp / f"eval_{step:08d}.json", "w"))
    with open(tmp / "episodes.jsonl", "w") as f:
        for i in range(40):
            far = i % 2 == 0
            f.write(json.dumps({"env_steps_at_end": 10000 * i, "outcome": "timeout" if far else "strict",
                                "first_entry_steps": [0, -1, -1, -1, -1],
                                "initial_condition": {"cup_pos": [0.93 if far else 0.82, -0.10, 0.74],
                                                      "wall_pos": [0.85, -0.19, 0.73], "tray_pos": [0.85, -0.345, 0.743]}}) + "\n")
    with open(tmp / "train.jsonl", "w") as f:
        for t in range(3):
            f.write(json.dumps({"env_steps": 40000 * (t + 1), "alpha": 1e-7, "entropy": 20.0, "q_mean": 0.5, "wall_s": 30.0,
                                "update_ms": 200.0, "wait_ms": 0.5, "decision_ms": 500.0, "prefix_ms_warmup": 90.0}) + "\n")


def test_run_report_tables_and_warnings(tmp_path):
    from t1rl.analysis import run_report as rr

    conds = [{"id": i, "cup_x": x, "wall_y": -0.19, "wall_height": h, "cup_clearance": 0.09}
             for i, (x, h) in enumerate([(0.80, 0.09), (0.86, 0.12), (0.90, 0.09), (0.92, 0.09), (0.94, 0.06)])]
    _write_run(tmp_path, conds)
    run = rr.load_run(str(tmp_path))
    table = rr.eval_by_bin(run["evals"], {c["id"]: c for c in conds})
    assert table[0][1] == [(1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 0, 0), (1, 0, 0)]
    assert table[1][1][3] == (1, 1, 1)
    fb = rr.failure_breakdown(run["evals"][0][1], {c["id"]: c for c in conds})
    assert fb["wall_height"]["above"][:3] == [1, 1, 1] and fb["wall_height"]["below"][:3] == [1, 0, 0]
    tb = rr.train_by_bin(run["episodes"], 100000)
    assert sum(c[0] for cells in tb.values() for c in cells) == 40 and all(cells[4][1] == 0 for cells in tb.values())
    text = rr.report(str(tmp_path))
    assert "far cups" in text and "alpha ended" in text and "longer than the prefix" in text
    assert abs(rr.dims_of_initial({"cup_pos": [0.9, -0.1, 0.74], "wall_pos": [0.85, -0.19, 0.73]})["wall_height"] - 0.09) < 1e-9


def test_run_report_best_of(tmp_path):
    from t1rl.analysis import run_report as rr

    conds = [{"id": i, "cup_x": x, "wall_y": -0.19, "wall_height": 0.09, "cup_clearance": 0.09}
             for i, x in enumerate([0.80, 0.86, 0.90, 0.92, 0.94])]
    for s in ("s1", "s2"):
        (tmp_path / s).mkdir()
        _write_run(tmp_path / s, conds)
    per, cells = rr.best_of([str(tmp_path / "s1"), str(tmp_path / "s2")], {c["id"]: c for c in conds})
    assert per[3] == [4, True, True] and cells[4] == [1, 4, 1, 1]


def test_eval_agent_parses_without_isaac():
    from t1rl.tools import eval_agent

    a = eval_agent.parse_args(["--load", "x.pt", "--out", "o", "--repeats", "2"])
    assert (a.config, a.agent, a.repeats) == ("configs/eval_twide.yaml", "sac_noise", 2)
