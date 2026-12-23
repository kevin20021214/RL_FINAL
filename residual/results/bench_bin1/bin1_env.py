"""16-env single-object bin environment for the When-gate trainer, built from the benchmark's own scene, robot, cameras and
termination functions (Isaac process only; import after the app is launched).

env i holds object i for the whole run (bin1_common.OBJECTS); every reset draws a bin pose and an object placement with the
benchmark's layout sampler (bin1_conds.sample), or takes the condition given to reset_to. Differences from the official
evaluator, all recorded here:
  * Isaac Sim 6.2 / Isaac Lab 3.0 (port62.patch) instead of 5.1 / 2.3; 16 envs in one stage, 16 m apart (the room is 12 x 11 m);
  * no 1.5 s hold of the initial pose: bin, object and arm start where that hold leaves them (settled.json, measured by
    sim_check.py settle), and the policy gets the remaining 855 of the 900 steps;
  * the appearance is the canonical one (background 1, orange robot, default light and cameras), set once at start-up;
  * the postmortem / grasp-attempt trackers are switched off: they are diagnostics (the grasp-attempt cap is disabled upstream).
Unchanged: physics (240 Hz, decimation 8), gains, success / failure / time-limit functions, the 15 deg per step target clamp.
"""
import json
import os
import random
import sys

import torch

from bin1_common import (ALL_OBJECTS, BENCH_PKG, DECIMATION, HERE, HZ, MAX_JOINT_STEP_RAD, N_ENV, OBJECTS, POLICY_STEPS, T_EP, TASK)

sys.path.insert(0, str(BENCH_PKG))
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.envs.mdp.actions import JointPositionActionCfg  # noqa: E402
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction  # noqa: E402
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402

import so101_bench.mdp.terminations as bt  # noqa: E402
from so101_bench.benchmark import TASK_BIN  # noqa: E402
from so101_bench.lab_compat import as_torch, contact_force_matrix, lab_quat, unbind_wxyz  # noqa: E402
from so101_bench.mdp import resets as br  # noqa: E402
from so101_bench.tasks.direct.so101_bench import so101_bench_env_cfg as bc  # noqa: E402

import bin1_conds  # noqa: E402
from bin1_stages import PRIV_DIM, Bin1Machine  # noqa: E402
from bin1_units import SIM_JOINTS  # noqa: E402

OBJ, BIN = ["object_1"], "plastic_bin"
TIME_SCALE = POLICY_STEPS / (30 * HZ)  # 855 / 900: the official time limit minus the skipped hold
SETTLED = json.loads((HERE / "settled.json").read_text()) if (HERE / "settled.json").exists() else None

# Diagnostics only (see the module docstring); benchmark_failure and task_success keep their decisions.
bt._update_grasp_attempts = lambda *a, **k: None
bt.benchmark_postmortem_failure_diagnostics = lambda *a, **k: []


def rpy_quat(rpy, device):
    return br._rpy_quat(tuple(float(v) for v in rpy), device)


def reset_bin1(env, env_ids):
    """Reset event: robot at the benchmark's initial pose, bin and object from the sampler or from env.forced."""
    ids = br._env_ids_tensor(env, env_ids)
    dev, n = env.device, env.num_envs
    if not getattr(env, "_bin1_look_set", False):  # canonical appearance, once
        br.apply_domain_randomization(env, torch.arange(n, device=dev), None)
        env._bin1_look_set = True
        env._so101_task_family = [TASK_BIN] * n
        env._so101_active_object_mask = torch.ones((n, 1), dtype=torch.bool, device=dev)
    R = br._reset_tensor_rows
    for name, shape, dt, fill in (
            ("target_object_ids", (n,), torch.long, 0), ("initial_object_pos_w", (n, 1, 3), torch.float32, 0.0),
            ("initial_bin_pos_w", (n, 3), torch.float32, 0.0), ("failure_object_pos_w", (n, 1, 3), torch.float32, 0.0),
            ("failure_bin_pos_w", (n, 3), torch.float32, 0.0), ("failure_baseline_recorded", (n,), torch.bool, False),
            ("robot_started_moving", (n,), torch.bool, False), ("robot_start_step", (n,), torch.long, -1),
            ("robot_start_time_s", (n,), torch.float32, float("nan")), ("grasp_attempt_counts", (n, 1), torch.long, 0),
            ("max_object_lift", (n, 1), torch.float32, 0.0), ("bin_success_counter", (n,), torch.long, 0),
            ("attempt_failure_counter", (n,), torch.long, 0), ("bin_failure_counter", (n,), torch.long, 0),
            ("non_target_failure_counter", (n,), torch.long, 0), ("move_boundary_failure_counter", (n,), torch.long, 0),
            ("failure_conditions_active", (n,), torch.bool, False),
            ("timeout_success_confirmation_active", (n,), torch.bool, False),
            ("timeout_success_confirmation_failed", (n,), torch.bool, False),
            ("bin_footprint_half_extents", (n, 2), torch.float32, 0.0),
            ("bin_footprint_center_offsets", (n, 2), torch.float32, 0.0)):
        setattr(env, f"_so101_{name}", R(env, f"_so101_{name}", shape, dt, ids, fill))
    if hasattr(env, "_so101_termination_step_state_cache"):
        del env._so101_termination_step_state_cache
    robot, obj, bin_ = env.scene["robot"], env.scene[OBJ[0]], env.scene[BIN]
    pose = {"obj": torch.zeros(len(ids), 7, device=dev), "bin": torch.zeros(len(ids), 7, device=dev)}
    for j, i in enumerate(ids.tolist()):
        c = env.forced.pop(i, None) or bin1_conds.sample(i, env.layout_rng)
        assert c["env"] == i and c["object"] == OBJECTS[i]
        env.layout[i] = c
        op, bp = list(c["obj_pos"]), list(c["bin_pos"])
        oq, bq = rpy_quat((0.0, 0.0, c["obj_yaw"]), dev), rpy_quat(c["bin_rpy"], dev)
        if SETTLED and not env.raw_layout:  # where the official 1.5 s hold leaves them
            k = ALL_OBJECTS.index(OBJECTS[i])
            op[2], bp[2] = SETTLED["obj_z"][k], SETTLED["bin_z"]
            oq = math_utils.quat_mul(oq[None], torch.tensor([lab_quat(SETTLED["obj_tilt_wxyz"][k])], device=dev))[0]
        pose["obj"][j] = torch.cat([torch.tensor(op, dtype=torch.float32, device=dev), oq])
        pose["bin"][j] = torch.cat([torch.tensor(bp, dtype=torch.float32, device=dev), bq])
        env._so101_bin_footprint_half_extents[i] = torch.tensor(c["bin_half"], dtype=torch.float32, device=dev)
        env._so101_bin_footprint_center_offsets[i] = torch.tensor(c["bin_center"], dtype=torch.float32, device=dev)
    o = env.scene.env_origins[ids]
    for a, p in ((obj, pose["obj"]), (bin_, pose["bin"])):
        p[:, :3] += o
        _ix(a, "write_root_pose_to_sim")(root_pose=p, env_ids=ids)
        _ix(a, "write_root_velocity_to_sim")(root_velocity=torch.zeros(len(ids), 6, device=dev), env_ids=ids)
    env._so101_initial_object_pos_w[ids, 0] = env._so101_failure_object_pos_w[ids, 0] = pose["obj"][:, :3]
    env._so101_initial_bin_pos_w[ids] = env._so101_failure_bin_pos_w[ids] = pose["bin"][:, :3]
    target = as_torch(robot.data.default_joint_pos)[ids].clone()
    q = target.clone()
    if SETTLED and not env.raw_layout:
        q[:] = torch.tensor(SETTLED["robot_q"], device=dev)
    _ix(robot, "write_joint_state_to_sim")(position=q, velocity=torch.zeros_like(q), env_ids=ids)
    _ix(robot, "set_joint_position_target")(target=target, env_ids=ids)


def _ix(asset, name):
    """Isaac Lab 3.0 writer `<name>_index`, else the Isaac Lab 2.3 one `<name>` (same arguments)."""
    return getattr(asset, name + "_index", None) or getattr(asset, name)


def object_links_force(env):
    """Normal contact force on the object from each robot link [N, 7, 3] (base, shoulder, upper_arm, lower_arm, wrist, gripper, jaw)."""
    return contact_force_matrix(env.scene["object_1_robot_contact"].data)[:, 0]


def critic_priv(env):
    robot, obj, bin_ = env.scene["robot"], env.scene[OBJ[0]], env.scene[BIN]
    o = env.scene.env_origins
    body = as_torch(robot.data.body_pos_w)
    ee, jaw = body[:, robot.body_names.index("gripper")] - o, body[:, robot.body_names.index("jaw")] - o
    op, bp = as_torch(obj.data.root_pos_w), as_torch(bin_.data.root_pos_w)
    quat = torch.stack(unbind_wxyz(obj.data.root_quat_w), 1)
    in_bin = math_utils.quat_apply(math_utils.quat_inv(as_torch(bin_.data.root_quat_w)), op - bp)  # centre offset is 0
    f = object_links_force(env)
    f = torch.where((env.episode_length_buf == 0)[:, None, None], 0.0, f)  # after a reset the sensor still holds the old contact
    norms = f.norm(dim=2)
    q = as_torch(robot.data.joint_pos)
    out = torch.cat([op - o, quat, as_torch(obj.data.root_lin_vel_w), as_torch(obj.data.root_ang_vel_w), bp - o, in_bin, ee, jaw,
                     op - o - ee, f[:, 5], f[:, 6], norms[:, 5:7], q[:, 5:6], norms.amax(1, keepdim=True)], 1)
    assert out.shape[1] == PRIV_DIM
    return out


class StrictSuccess(ManagerTermBase):
    """The benchmark's task_success plus the stage machine; same attributes as T1's StrictSuccessTerm."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.machine = Bin1Machine(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.machine.reset(env_ids)

    def __call__(self, env):
        done = bt.task_success(env, OBJ, BIN, bc.TABLE_BOUNDS, min_episode_time_s=bc.MIN_RESET_TIME_S,
                               confirm_time_s=bc.SUCCESS_CONFIRM_TIME_S, contact_grace_time_s=bc.CONTACT_GRACE_TIME_S)
        self.last_success, self.last_fall = done.clone(), env._bin1_failure.clone()  # read by dsrl._step
        self.last_priv = critic_priv(env)
        m = self.machine
        m.step(self.last_priv)
        self.last_stage = m.stage.clone()
        self.last_new = m.first_entry == m.t[:, None]
        self.last_ok = m.ok.clone()
        return done


def time_out(env):
    return bt.task_time_out(env, confirm_time_s=bc.SUCCESS_CONFIRM_TIME_S, duration_scale=TIME_SCALE)


def failure(env):
    """benchmark_failure; the bin's displacement baseline is the first policy step (official: the end of the hold)."""
    env._bin1_failure = bt.benchmark_failure(env, OBJ, BIN, min_episode_time_s=bc.MIN_FAILURE_TIME_S, displacement_baseline_time_s=0.0,
                                             enforce_max_grasp_attempts=False, failure_confirm_time_s=bc.FAILURE_CONFIRM_TIME_S,
                                             contact_grace_time_s=bc.CONTACT_GRACE_TIME_S, table_bounds=bc.TABLE_BOUNDS)
    return env._bin1_failure


def instant_success(env):
    """Lenient metric (the trainer's "legacy" column): the object is in the bin and released at this step, no 5 s hold."""
    p = critic_priv(env)
    half = bt._bin_footprint_half_extents(env)  # also called once before the first reset (observation shape check)
    return ((p[:, 19:21].abs() <= half).all(1) & (p[:, 37] <= 0.05)).float()[:, None]


class ClampedJointPosition(JointPositionAction):
    """Absolute joint targets with the official evaluator's limit: if any joint is more than 15 deg from the measured position, the
    whole step is scaled back to 15 deg. Below the limit the target is untouched."""

    def process_actions(self, actions):
        cur = as_torch(self._asset.data.joint_pos)[:, self._joint_ids]
        delta = actions - cur
        big = delta.abs().amax(1, keepdim=True)
        super().process_actions(torch.where(big > MAX_JOINT_STEP_RAD, cur + delta * (MAX_JOINT_STEP_RAD / big), actions))


@configclass
class Actions:
    joint_positions = JointPositionActionCfg(class_type=ClampedJointPosition, asset_name="robot", joint_names=SIM_JOINTS, scale=1.0,
                                             use_default_offset=False, preserve_order=True)


@configclass
class Observations:
    @configclass
    class Priv(ObservationGroupCfg):
        value = ObservationTermCfg(func=critic_priv)

    @configclass
    class Metrics(ObservationGroupCfg):
        value = ObservationTermCfg(func=instant_success)

    critic_priv: Priv = Priv()
    metrics: Metrics = Metrics()


@configclass
class Events:
    reset = EventTermCfg(func=reset_bin1, mode="reset")


@configclass
class Terminations:
    # the benchmark's order; the names are the trainer's (cup_fell = the benchmark's failure)
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    cup_fell = TerminationTermCfg(func=failure)
    strict_success = TerminationTermCfg(func=StrictSuccess)


@configclass
class Bin1EnvCfg(bc.So101BenchEnvCfg):
    observations: Observations = Observations()
    actions: Actions = Actions()
    events: Events = Events()
    terminations: Terminations = Terminations()

    def __post_init__(self):
        super().__post_init__()
        assert self.decimation == DECIMATION
        s = self.scene
        s.num_envs, s.env_spacing = N_ENV, 16.0
        bc.configure_scene_objects(s, [OBJECTS[0]])
        for k in [k for k in s.__dict__ if k.startswith(("object_2", "object_3", "object_4"))] + ["object_1_contacts", "ee_frame"]:
            setattr(s, k, None)
        spawns = [bc._benchmark_object_cfg(0, name).spawn for name in OBJECTS]
        # random_choice=False: env i gets object i (Isaac Lab 2.3 draws a random object per env by default; 3.0 assigns in order)
        s.object_1.spawn = sim_utils.MultiAssetSpawnerCfg(assets_cfg=spawns, activate_contact_sensors=True, random_choice=False)
        s.wrist_camera, s.table_camera = s.camera_wrist, s.camera_overhead  # the trainer's camera names
        s.camera_wrist = s.camera_overhead = None
        s.wrist_camera.update_period = s.table_camera.update_period = 0.0  # rendered only on explicit sim.render()
        self.episode_length_s = T_EP / HZ
        self.num_rerenders_on_reset = 0


class Bin1Env(ManagerBasedRLEnv):
    def __init__(self, cfg, raw_layout=False, **kw):
        self.forced, self.layout, self.raw_layout = {}, [None] * cfg.scene.num_envs, raw_layout
        self.layout_rng = random.Random(f"train:{cfg.seed}")
        super().__init__(cfg, **kw)
        assert list(self.scene["robot"].joint_names) == SIM_JOINTS, self.scene["robot"].joint_names

    def reset_to(self, state, env_ids=None, seed=None, is_relative=True):
        """state: a list of conditions (bin1_conds), one per env in env_ids."""
        ids = list(range(len(state))) if env_ids is None else [int(i) for i in env_ids]
        assert len(ids) == len(state)
        self.forced = {i: c for i, c in zip(ids, state)}
        return self.reset(env_ids=torch.tensor(ids, dtype=torch.int32, device=self.device), seed=seed)


def make_env(n_env, seed, raw_layout=False, render_interval=10 ** 6):
    assert n_env == N_ENV, "one env per object"
    cfg = Bin1EnvCfg()
    cfg.seed = seed
    cfg.sim.render_interval = render_interval  # cameras are rendered at chunk boundaries by the trainer, as in T1
    if dev := os.environ.get("T1RL_SIM_DEVICE"):
        cfg.sim.device = dev
    return Bin1Env(cfg, raw_layout=raw_layout)


__all__ = ["Bin1Env", "Bin1EnvCfg", "make_env", "critic_priv", "TASK"]
