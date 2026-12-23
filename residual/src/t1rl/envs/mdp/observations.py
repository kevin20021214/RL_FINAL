# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for the SO-101 wall-and-tray Mimic pipeline."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _ee_body_index(robot: Articulation, body_name: str) -> int:
    return robot.body_names.index(body_name)


def object_grasped_single_jaw(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cup"),
    ee_body_name: str = "gripper",
    gripper_joint_name: str = "gripper",
    gripper_closed_threshold: float = 0.35,
    diff_threshold: float = 0.20,
) -> torch.Tensor:
    """Whether the single-jaw gripper is holding the object.

    t1rl 註（M1）：LEGACY，只當指標。docstring 下文說 0.20 rad 分開夾緊與張開，但預設值
    ``gripper_closed_threshold`` 是 0.35，兩者不一致；實際生效的是 0.35。而且 0.20 m 的距離門檻
    涵蓋了「空夾停在杯子上方」，所以 RL 與評估改用 ContactSensor 兩指接觸（t1rl.envs.stages）。

    True when the gripper joint is closed below ``gripper_closed_threshold`` (rad) AND the object
    is within ``diff_threshold`` meters of the end-effector body origin.

    Thresholds calibrated on real teleop demos (replayed): while holding the cup the gripper joint
    reads -0.16..-0.10 rad and the EE(pivot)-to-cup-root distance is 15.5..17.9 cm; while open it
    reads +0.40..+0.68 rad. So 0.20 rad separates squeezing from open, and 0.20 m covers the
    holding distance (the cup root is at the cup's bottom, far from the gripper pivot).
    """
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]

    body_idx = _ee_body_index(robot, ee_body_name)
    joint_idx = robot.joint_names.index(gripper_joint_name)

    ee_pos = robot.data.body_pos_w[:, body_idx]
    pose_diff = torch.linalg.vector_norm(obj.data.root_pos_w - ee_pos, dim=1)
    gripper_closed = robot.data.joint_pos[:, joint_idx] < gripper_closed_threshold

    return torch.logical_and(gripper_closed, pose_diff < diff_threshold)
