# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom termination functions for the SO-101 tabletop tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from ..isaaclab_compat import quat_wxyz

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_lifted(
    env: ManagerBasedRLEnv, minimal_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("cup")
) -> torch.Tensor:
    """Terminate (success) when the object's root height rises above ``minimal_height``.

    The object rests on the table at ~0.74 m, so a ``minimal_height`` of 0.84 m corresponds to
    lifting it 10 cm off the table.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_pos_w[:, 2] > minimal_height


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
    quat = quat_wxyz(obj.data.root_quat_w)
    upright_cosine = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    upright = upright_cosine >= min_upright_cosine

    return inside_xy & at_tray_height & settled & upright


def object_stably_released_across_wall(
    env: ManagerBasedRLEnv,
    wall_clearance: float,
    surface_height: float,
    height_range: tuple[float, float],
    max_linear_speed: float,
    max_angular_speed: float,
    min_upright_cosine: float,
    gripper_open_threshold: float,
    require_released: bool = True,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cup"),
    wall_cfg: SceneEntityCfg = SceneEntityCfg("wall"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    gripper_joint_name: str = "gripper",
) -> torch.Tensor:
    """Return true after an object is released upright and stable on the wall's far side."""

    obj: RigidObject = env.scene[object_cfg.name]
    wall: RigidObject = env.scene[wall_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    across_wall = obj.data.root_pos_w[:, 1] <= wall.data.root_pos_w[:, 1] - wall_clearance
    bottom_height = obj.data.root_pos_w[:, 2] - surface_height
    at_surface_height = (bottom_height >= height_range[0]) & (bottom_height <= height_range[1])

    linear_speed = torch.linalg.vector_norm(obj.data.root_lin_vel_w, dim=1)
    angular_speed = torch.linalg.vector_norm(obj.data.root_ang_vel_w, dim=1)
    settled = (linear_speed <= max_linear_speed) & (angular_speed <= max_angular_speed)

    quat = quat_wxyz(obj.data.root_quat_w)
    upright_cosine = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    upright = upright_cosine >= min_upright_cosine

    if require_released:
        gripper_joint_index = robot.joint_names.index(gripper_joint_name)
        released = robot.data.joint_pos[:, gripper_joint_index] >= gripper_open_threshold
    else:
        released = torch.ones_like(across_wall)
    return across_wall & at_surface_height & settled & upright & released


def all_objects_stably_released_across_wall(
    env: ManagerBasedRLEnv,
    object_cfgs: tuple[SceneEntityCfg, ...],
    wall_clearance: float,
    surface_height: float,
    height_range: tuple[float, float],
    max_linear_speed: float,
    max_angular_speed: float,
    min_upright_cosine: float,
    gripper_open_threshold: float,
    wall_cfg: SceneEntityCfg = SceneEntityCfg("wall"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    gripper_joint_name: str = "gripper",
) -> torch.Tensor:
    """Return true only when every configured object satisfies the far-side placement check."""

    if not object_cfgs:
        raise ValueError("object_cfgs must contain at least one object")
    flags = [
        object_stably_released_across_wall(
            env,
            object_cfg=object_cfg,
            wall_cfg=wall_cfg,
            robot_cfg=robot_cfg,
            wall_clearance=wall_clearance,
            surface_height=surface_height,
            height_range=height_range,
            max_linear_speed=max_linear_speed,
            max_angular_speed=max_angular_speed,
            min_upright_cosine=min_upright_cosine,
            gripper_open_threshold=gripper_open_threshold,
            gripper_joint_name=gripper_joint_name,
        )
        for object_cfg in object_cfgs
    ]
    return torch.stack(flags, dim=0).all(dim=0)


def any_object_below_minimum(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    object_cfgs: tuple[SceneEntityCfg, ...],
) -> torch.Tensor:
    """Return true if any configured object has fallen below ``minimum_height``."""

    if not object_cfgs:
        raise ValueError("object_cfgs must contain at least one object")
    return torch.stack(
        [env.scene[object_cfg.name].data.root_pos_w[:, 2] < minimum_height for object_cfg in object_cfgs],
        dim=0,
    ).any(dim=0)
