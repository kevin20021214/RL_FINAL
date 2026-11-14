"""Sim side: the Isaac Lab task seen one decision (16 steps) at a time.

Import only after Isaac Sim is started (`t1rl.app.launch`). Logic is moved unchanged from the
study's `DSRL` class (`_observe`, `_step`, `train_chunk`, episode bookkeeping); nothing RL-specific
is left here, so the agent never touches Isaac Lab.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import t1rl.envs.t1_env_cfg as envcfg
from t1rl.data import conditions as C
from t1rl.envs.stages import OUTCOMES, PRIV, outcome
from t1rl.rl.agents.base import ChunkOutcome, EXEC_STEPS, N_STAGES

T_EP, HZ = 592, 60


def make_env(n_env: int, seed: int):
    """The training env: cameras are read directly and rendered only at decision boundaries."""
    import gymnasium as gym

    import t1rl.envs  # noqa: F401  registers T1-SO101-RL-v0

    cfg = envcfg.T1EnvCfg()
    cfg.scene.num_envs, cfg.seed = n_env, seed
    cfg.observations.rgb_camera = None
    cfg.sim.render_interval = 10 ** 6
    cfg.num_rerenders_on_reset = 0  # re-rendered at the next boundary instead, see ChunkEnv.observe
    return gym.make("T1-SO101-RL-v0", cfg=cfg).unwrapped


def reset_state(conds, dev):
    """Fixed initial conditions (eval_conditions/*.json) -> the state tree Isaac Lab's reset_to expects."""
    tree = [C.state_arrays(c) for c in conds]
    return {k: {n: {a: torch.as_tensor(np.stack([s[k][n][a] for s in tree]), device=dev) for a in tree[0][k][n]}
                for n in tree[0][k]} for k in tree[0]}


def first_entries(stages):
    """[[t, stage], ...] -> first step each stage 0..4 was entered (-1 = never)."""
    return [next((t for t, s in stages if s == k), -1) for k in range(N_STAGES)]


class ChunkEnv:
    def __init__(self, env, log_dir: str | None = None):
        self.env, self.dev, self.N = env, env.device, env.num_envs
        self.robot, self.tm = env.scene["robot"], env.termination_manager
        self.term = self.tm.get_term_cfg("strict_success").func  # holds the env's StageMachine
        self.log_path = os.path.join(log_dir, "episodes.jsonl") if log_dir else None
        self.env_steps, self.n_episodes = 0, 0

    # ---------- episodes ----------
    def _new_episode(self, i):
        p = self.priv[i].cpu().numpy()
        self.ep[i] = {"episode_id": self.n_episodes, "t": 0, "stages": [[0, 0]],
                      "initial_condition": {k: np.round(p[PRIV[k]], 4).tolist() for k in ("cup_pos", "wall_pos", "tray_pos")}}
        self.n_episodes += 1

    def _end_episode(self, i, reason):
        if self.log_path:
            e = self.ep[i]
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"episode_id": e["episode_id"], "env_id": i, "env_steps_at_end": self.env_steps,
                                    "initial_condition": e["initial_condition"], "stage_sequence": e["stages"],
                                    "first_entry_steps": first_entries(e["stages"]),
                                    "outcome": OUTCOMES[reason] if reason else "interrupted", "length": e["t"]}) + "\n")

    def reset(self):
        obs, _ = self.env.reset()
        self._after_reset(obs)

    def _after_reset(self, obs):
        self.priv = obs["critic_priv"].clone()
        self.ep = [None] * self.N
        for i in range(self.N):
            self._new_episode(i)
        self.last_target = self.robot.data.joint_pos.clone()
        self.hold_target = self.last_target.clone()
        self.rerender = True

    # ---------- one decision ----------
    def observe(self):
        """Images and state at a decision boundary.

        Returns (images uint8 [N, 2, 480, 640, 3] numpy (wrist, table), joint pos rad [N, 6] numpy,
        low [N, 19], priv [N, 38], stage [N], remaining seconds [N]).
        """
        for _ in range(3 if self.rerender else 1):  # 3 renders after a reset, as Isaac Lab's rerender-on-reset
            self.env.sim.render()
        self.rerender = False
        img = np.stack([self.env.scene[f"{c}_camera"].data.output["rgb"].cpu().numpy() for c in ("wrist", "table")], 1)
        q, qd = self.robot.data.joint_pos, self.robot.data.joint_vel
        rem = (T_EP - self.env.episode_length_buf).float() / HZ
        low = torch.cat([q, qd, rem[:, None], self.last_target], 1)
        return img, q.cpu().numpy(), low, self.priv.clone(), self.term.machine.stage.clone(), rem

    def _step(self, act):
        obs, *_ = self.env.step(act)
        self.last_target = act
        self.priv = obs["critic_priv"].clone()
        g = self.tm.get_term
        return obs, outcome(g("strict_success"), g("cup_fell"), g("time_out"))

    def step_chunk(self, chunk: torch.Tensor) -> ChunkOutcome:
        """Run the first 16 actions of chunk [N, 50, 6] (joint targets, rad).

        An env whose episode ends inside the chunk is reset by Isaac Lab and holds its reset pose
        for the rest of the chunk; its next decision is the first of the new episode.
        """
        N, dev = self.N, self.dev
        r = torch.zeros(N, EXEC_STEPS, device=dev)
        fe = torch.zeros(N, EXEC_STEPS, N_STAGES, dtype=torch.bool, device=dev)
        k = torch.zeros(N, dtype=torch.long, device=dev)
        end = torch.zeros(N, dtype=torch.long, device=dev)  # 0 running, 1 strict, 2 fall, 3 timeout
        holding = np.zeros(N, bool)
        for j in range(EXEC_STEPS):
            act = chunk[:, j].clone()
            if holding.any():
                h = torch.as_tensor(holding, device=dev)
                act[h] = self.hold_target[h]
            _, reason_t = self._step(act)
            self.env_steps += N
            reason = reason_t.cpu().numpy()
            st, new = self.term.last_stage.cpu().numpy(), self.term.last_new
            for i in range(N):
                e = self.ep[i]
                e["t"] += 1
                if st[i] != e["stages"][-1][1]:
                    e["stages"].append([e["t"], int(st[i])])
                if not holding[i]:
                    fe[i, k[i]] = new[i]
                    r[i, k[i]] = float(reason[i] == 1)
                    k[i] += 1
                if reason[i]:
                    if not holding[i]:
                        end[i] = int(reason[i])
                    self._end_episode(i, int(reason[i]))
                    self._new_episode(i)
                    holding[i], self.rerender = True, True
                    self.hold_target[i] = self.robot.data.joint_pos[i]
            assert all(self.ep[i]["t"] == int(self.env.episode_length_buf[i]) for i in range(N)), "episode step count mismatch"
        return ChunkOutcome(r=r, k=k, first_entry=fe, success=end == 1, fall=end == 2, timeout=end == 3)

    # ---------- evaluation ----------
    def interrupt_all(self):
        """End running training episodes before an evaluation (logged as interrupted)."""
        for i in range(self.N):
            if self.ep[i]["t"] > 0:
                self._end_episode(i, 0)

    def reset_to(self, conds):
        """Reset the first len(conds) envs to fixed conditions (evaluation)."""
        b = len(conds)
        obs, _ = self.env.reset_to(reset_state(conds, self.dev), torch.arange(b, device=self.dev), is_relative=True)
        self.priv, self.rerender = obs["critic_priv"].clone(), True
        self.last_target = self.robot.data.joint_pos.clone()

    def eval_step(self, act):
        """One sim step during evaluation -> (stage [N] numpy, end reason [N] numpy)."""
        _, reason = self._step(act)
        return self.term.last_stage.cpu().numpy(), reason.cpu().numpy()
