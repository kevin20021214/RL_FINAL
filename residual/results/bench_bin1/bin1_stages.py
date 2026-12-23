"""Single-object bin task: the 38-D privileged state, the five critic stages and the benchmark's episode rules in pure torch.

Bin1Machine re-implements the benchmark's bin rules (mdp/terminations.py: task_time_out, benchmark_failure, task_success, in
that order) from the privileged state alone. The environment terminates through the benchmark's own functions; the trainer's
evaluation loop steps this machine next to it and reports every disagreement (termination_mismatch).
  success  object root XY inside the bin footprint (bin frame) and contact force with every robot link <= 0.05 N, held 150 steps
           with no failure condition active
  failure  bin moved > 0.5 in (XY) from where it stood when the policy started, held 150 steps; or the success confirmation that was
           pending at the time limit broke
  timeout  855 policy steps (30 s minus the official 1.5 s initial hold), unless a success confirmation is pending
Stages (one-hot input of the critic and diagnostics; the sparse R0 reward never reads them): 0 reach, 1 grasped (both jaws touch), 2 grasped
and lifted, 3 over / in the bin but still touched, 4 in the bin and released (the instantaneous success condition).
"""
from dataclasses import dataclass

import torch

from bin1_common import BIN_MOVE_LIMIT_M, CONFIRM_STEPS, CONTACT_N, HZ, MIN_FAILURE_AGE_S, MIN_SUCCESS_AGE_S, POLICY_STEPS

# 38 values as in T1 (t1rl.envs.stages.PRIV), so the replay buffer is unchanged. Keys cup_pos / wall_pos / tray_pos are what the
# trainer logs as "initial_condition": here the object, the bin and the object in the bin's frame.
_FIELDS = [("cup_pos", 3), ("cup_quat", 4), ("cup_lin_vel", 3), ("cup_ang_vel", 3), ("wall_pos", 3), ("tray_pos", 3),
           ("ee_pos", 3), ("jaw_pos", 3), ("cup_minus_ee", 3), ("force_gripper", 3), ("force_jaw", 3), ("force_norms", 2),
           ("gripper_joint", 1), ("robot_force", 1)]
PRIV, _i = {}, 0
for _name, _n in _FIELDS:
    PRIV[_name] = slice(_i, _i + _n)
    _i += _n
PRIV_DIM = _i
assert PRIV_DIM == 38
PRIV["obj_pos"], PRIV["bin_pos"], PRIV["obj_in_bin"] = PRIV["cup_pos"], PRIV["wall_pos"], PRIV["tray_pos"]


@dataclass
class Bin1Cfg:
    bin_half: tuple = (0.1609725, 0.092075)  # 12.675 x 7.25 in footprint (layouts.PLASTIC_BIN_FOOTPRINT_SIZE_IN)
    f_grasp_n: float = 0.2     # as T1
    lift_z: float = 0.04       # object root height (all layouts put the root on the table)
    debounce_steps: int = 2    # T1's 3 / 15 / 5 steps at 60 Hz -> the same times at 30 Hz
    grasp_exit_lost_steps: int = 8
    grasp_exit_none_steps: int = 3


class Bin1Machine:
    """Same interface as t1rl.envs.stages.StageMachine: step(priv), reset(ids), stage, first_entry, t, success, fall; plus timeout."""

    def __init__(self, num_envs, cfg=None, device="cpu"):
        self.cfg, self.n, self.device = cfg or Bin1Cfg(), num_envs, device
        z = lambda dt=torch.bool: torch.zeros(num_envs, dtype=dt, device=device)  # noqa: E731
        self.grasp, self.lift, self.inside = z(), z(), z()
        self.count = {k: z(torch.long) for k in ("on", "lost", "none", "lift", "inside")}
        self.hold, self.fail_hold, self.t, self.stage = z(torch.long), z(torch.long), z(torch.long), z(torch.long)
        self.extended, self.success, self.fall, self.timeout, self.ok = z(), z(), z(), z(), z()
        self.bin0 = torch.zeros(num_envs, 2, device=device)
        self.first_entry = torch.full((num_envs, 5), -1, dtype=torch.long, device=device)
        self.half = torch.tensor(self.cfg.bin_half, dtype=torch.float32, device=device)
        self.reset()

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        for x in (self.grasp, self.lift, self.inside, self.hold, self.fail_hold, self.t, self.stage, self.extended,
                  self.success, self.fall, self.timeout, self.ok, self.bin0, *self.count.values()):
            x[ids] = 0
        self.first_entry[ids] = -1
        self.first_entry[ids, 0] = 0

    def step(self, priv):
        c, cfg = self.count, self.cfg
        self.t += 1
        age = self.t.float() * (1.0 / HZ)
        obj_bin, force = priv[:, PRIV["obj_in_bin"]], priv[:, PRIV["robot_force"]].squeeze(1)
        bin_xy = priv[:, PRIV["bin_pos"]][:, :2]
        inside = (obj_bin[:, :2].abs() <= self.half).all(1)
        # --- time limit: runs before the success counter moves, so it sees the previous step's counter
        over = self.t >= POLICY_STEPS
        self.extended |= over & (self.hold > 0) & (self.hold < CONFIRM_STEPS)
        breached = self.extended & (self.hold == 0)
        self.timeout = over & ~self.extended & (self.hold == 0)
        # --- failure
        first = (self.t == 1)[:, None]
        self.bin0 = torch.where(first, bin_xy, self.bin0)
        moved = (bin_xy - self.bin0).norm(dim=1) > BIN_MOVE_LIMIT_M
        self.fail_hold = torch.where(moved, self.fail_hold + 1, 0)
        self.fall = ((self.fail_hold >= CONFIRM_STEPS) & (age >= MIN_FAILURE_AGE_S)) | breached
        # --- success
        self.ok = inside & (force <= CONTACT_N)
        self.hold = torch.where(self.ok, self.hold + 1, 0)
        confirmed = self.hold >= CONFIRM_STEPS
        active = moved | breached
        self.hold = torch.where(active, 0, self.hold)
        self.success = confirmed & ~active & (age >= MIN_SUCCESS_AGE_S)
        # --- stages
        touch = priv[:, PRIV["force_norms"]] > cfg.f_grasp_n
        inc = lambda k, cond: torch.where(cond, c[k] + 1, 0)  # noqa: E731
        c["on"], c["lost"] = inc("on", ~self.grasp & touch.all(1)), inc("lost", self.grasp & ~touch.all(1))
        c["none"] = inc("none", self.grasp & ~touch.any(1))
        leave = (c["lost"] >= cfg.grasp_exit_lost_steps) | (c["none"] >= cfg.grasp_exit_none_steps)
        self.grasp = (self.grasp | (c["on"] >= cfg.debounce_steps)) & ~leave
        for k, raw in (("lift", priv[:, PRIV["obj_pos"]][:, 2] > cfg.lift_z), ("inside", inside)):
            c[k] = inc(k, raw != getattr(self, k))
            flip = c[k] >= cfg.debounce_steps
            setattr(self, k, torch.where(flip, raw, getattr(self, k)))
            c[k] = torch.where(flip, 0, c[k])
        st = torch.where(self.grasp, torch.where(self.lift, 2, 1), 0)
        self.stage = torch.where(self.inside, torch.where(force <= CONTACT_N, 4, 3), st)
        rows = torch.nonzero(self.first_entry.gather(1, self.stage[:, None]).squeeze(1) < 0).squeeze(1)
        self.first_entry[rows, self.stage[rows]] = self.t[rows]
        return {"moved": moved, "inside": inside}
