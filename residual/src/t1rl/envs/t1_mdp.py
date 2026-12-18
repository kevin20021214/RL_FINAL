"""T1 專用的 mdp 項：critic_priv 觀測、strict success 終止（內含階段機）、掉落終止、legacy 指標。"""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from . import mdp
from .stages import PRIV_DIM, StageCfg, StageMachine


def critic_priv(env, ee_body: str = "gripper", jaw_body: str = "moving_jaw_so101_v1") -> torch.Tensor:
    """38 維模擬真值，欄位順序見 stages.PRIV。位置為 env-local。"""
    robot, cup, wall, tray = (env.scene[k] for k in ("robot", "cup", "wall", "tray"))
    o = env.scene.env_origins
    bi = robot.body_names
    ee = robot.data.body_pos_w[:, bi.index(ee_body)] - o
    jaw = robot.data.body_pos_w[:, bi.index(jaw_body)] - o
    cup_pos = cup.data.root_pos_w - o
    q = cup.data.root_quat_w  # (w, x, y, z)
    fg = env.scene["contact_gripper"].data.force_matrix_w[:, 0, 0]
    fj = env.scene["contact_jaw"].data.force_matrix_w[:, 0, 0]
    # reset 後、下一個 physics 步之前，ContactSensor 讀到的是 reset 前最後一步的接觸（舊值）。
    # 所有 reset 狀態夾爪都張開、沒碰杯子，所以 episode 第 0 步的接觸力設為 0。
    fresh = (env.episode_length_buf == 0)[:, None]
    fg, fj = torch.where(fresh, 0.0, fg), torch.where(fresh, 0.0, fj)
    out = torch.cat([
        cup_pos, q, cup.data.root_lin_vel_w, cup.data.root_ang_vel_w,
        wall.data.root_pos_w - o, tray.data.root_pos_w - o, ee, jaw, cup_pos - ee,
        fg, fj, torch.stack([fg.norm(dim=1), fj.norm(dim=1)], dim=1),
        robot.data.joint_pos[:, robot.joint_names.index("gripper")][:, None],
        (1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))[:, None],
    ], dim=1)
    assert out.shape[1] == PRIV_DIM
    return out


class StrictSuccessTerm(ManagerTermBase):
    """strict success 終止項。每步用 critic_priv 更新階段機；env.unwrapped 外部可讀 .machine。
    自動 reset 會清掉階段機，所以這一步（reset 前）的 priv、階段、哪些段是第一次進入另存成 last_*。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.machine = StageMachine(env.num_envs, StageCfg(**cfg.params["stage_cfg"]), device=env.device)
        self.last_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.last_fall = torch.zeros_like(self.last_success)

    def reset(self, env_ids=None):
        self.machine.reset(env_ids)

    def __call__(self, env, stage_cfg: dict) -> torch.Tensor:
        self.last_priv = critic_priv(env)  # reset 不會清掉：終止那一步的 priv 外部仍可讀
        m = self.machine
        m.step(self.last_priv)
        self.last_stage = m.stage.clone()
        self.last_new = m.first_entry == m.t[:, None]  # [N, 5]；階段 0 的 first_entry 是 0，t ≥ 1，不會標
        # Isaac auto-reset clears the stage machine before env.step() returns.
        # Keep this step's terminal predicates alongside last_priv/last_stage.
        self.last_success = m.success.clone()
        self.last_fall = m.fall.clone()
        return self.last_success


def cup_fell(env) -> torch.Tensor:
    """掉落終止：讀 strict_success 這一步剛更新的同一台階段機（stages.raw_conditions 的 fall），cfg 裡要排在它後面。"""
    tm = env.termination_manager
    assert tm.active_terms.index("cup_fell") > tm.active_terms.index("strict_success")
    return tm.get_term_cfg("strict_success").func.machine.fall.clone()


def legacy_success(env, xy_tolerance, height_range, tray_half_height, max_linear_speed, max_angular_speed,
                   min_upright_cosine) -> torch.Tensor:
    """legacy：原 env 的成功判定（不查放手），只當指標。"""
    return mdp.object_stably_placed_in_tray(env, xy_tolerance, height_range, tray_half_height, max_linear_speed,
                                            max_angular_speed, min_upright_cosine).float()[:, None]


def legacy_grasp(env) -> torch.Tensor:
    """legacy：夾爪 joint < 0.35 rad 且杯子離 EE < 0.20 m（空夾停在杯子上方也會觸發）。"""
    return mdp.object_grasped_single_jaw(env).float()[:, None]


__all__ = ["critic_priv", "StrictSuccessTerm", "cup_fell", "legacy_success", "legacy_grasp", "SceneEntityCfg"]
