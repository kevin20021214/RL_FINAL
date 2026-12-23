# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom termination functions for the SO-101 tabletop tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_stably_placed_in_tray(
    env: ManagerBasedRLEnv,
    xy_tolerance: tuple[float, float],
    height_range: tuple[float, float],
    tray_half_height: float,
    max_linear_speed: float,
    max_angular_speed: float,
    min_upright_cosine: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cup"),
    tray_cfg: SceneEntityCfg = SceneEntityCfg("tray"),
) -> torch.Tensor:
    """Return true when the upright object is settled inside the tray.

    The object root is at the bottom of the cup. Its XY position must be within
    ``xy_tolerance`` of the tray center and its bottom must be close to the top
    surface of the tray base. Velocity gates reject fly-throughs, the upright
    gate rejects a cup lying on its side.
    """

    obj: RigidObject = env.scene[object_cfg.name]
    tray: RigidObject = env.scene[tray_cfg.name]

    position_error = obj.data.root_pos_w - tray.data.root_pos_w
    inside_xy = torch.logical_and(
        torch.abs(position_error[:, 0]) <= xy_tolerance[0],
        torch.abs(position_error[:, 1]) <= xy_tolerance[1],
    )

    tray_top_z = tray.data.root_pos_w[:, 2] + tray_half_height
    bottom_height = obj.data.root_pos_w[:, 2] - tray_top_z
    at_tray_height = torch.logical_and(
        bottom_height >= height_range[0],
        bottom_height <= height_range[1],
    )

    linear_speed = torch.linalg.vector_norm(obj.data.root_lin_vel_w, dim=1)
    angular_speed = torch.linalg.vector_norm(obj.data.root_ang_vel_w, dim=1)
    settled = torch.logical_and(
        linear_speed <= max_linear_speed,
        angular_speed <= max_angular_speed,
    )

    # For a wxyz quaternion, this is the world-Z component of the cup's local
    # +Z axis. It equals one when upright.
    quat = obj.data.root_quat_w
    upright_cosine = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    upright = upright_cosine >= min_upright_cosine

    return inside_xy & at_tray_height & settled & upright


