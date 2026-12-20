# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events for the SO-101 tabletop tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def reset_divided_workspace(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    wall_y_range: tuple[float, float],
    wall_height_range: tuple[float, float],
    cup_x_range: tuple[float, float],
    cup_wall_clearance_range: tuple[float, float],
    table_height: float,
    wall_size_z: float,
    wall_cfg: SceneEntityCfg = SceneEntityCfg("wall"),
    cup_cfg: SceneEntityCfg = SceneEntityCfg("cup"),
    distractor_cup_cfgs: tuple[SceneEntityCfg, ...] = (),
    distractor_x_offset_ranges: tuple[tuple[float, float], ...] = (),
    distractor_y_jitter_range: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Randomize a divider wall and keep the cup on its robot-facing side.

    Environment-local ``-Y`` points away from the robot. The wall position and
    exposed height are sampled separately. The wall mesh always has
    ``wall_size_z`` height; lowering its bottom into the tabletop produces the
    requested exposed height without changing a collider scale while PhysX is
    running.

    The target cup Y coordinate is sampled relative to the wall, so it cannot
    cross to the far side even when the wall position changes. Optional
    Optional additional cups are placed to the center cup's left/right using
    disjoint X offset ranges. They share its near-side Y lane with a small
    independent jitter; the environment config decides whether they are task
    targets or visual distractors.
    """

    wall: RigidObject = env.scene[wall_cfg.name]
    cup: RigidObject = env.scene[cup_cfg.name]
    if isinstance(env_ids, slice):  # Isaac Lab 3.0 passes slice(None) when every env resets
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    num_envs = len(env_ids)
    device = wall.device
    origins = env.scene.env_origins[env_ids]

    # These are deliberately separate samples: wall position and height must not
    # be correlated.
    wall_y = math_utils.sample_uniform(*wall_y_range, (num_envs,), device=device)
    wall_height = math_utils.sample_uniform(*wall_height_range, (num_envs,), device=device)

    wall_state = wall.data.default_root_state[env_ids].clone()
    wall_state[:, :3] += origins
    wall_state[:, 1] = origins[:, 1] + wall_y
    wall_state[:, 2] = origins[:, 2] + table_height + wall_height - 0.5 * wall_size_z
    wall_state[:, 7:] = 0.0
    wall.write_root_state_to_sim(wall_state, env_ids=env_ids)

    cup_x = math_utils.sample_uniform(*cup_x_range, (num_envs,), device=device)
    cup_clearance = math_utils.sample_uniform(*cup_wall_clearance_range, (num_envs,), device=device)

    cup_state = cup.data.default_root_state[env_ids].clone()
    cup_state[:, :3] += origins
    cup_state[:, 0] = origins[:, 0] + cup_x
    # Positive clearance moves the cup toward the robot (+Y), i.e. to the near side.
    cup_state[:, 1] = origins[:, 1] + wall_y + cup_clearance
    cup_state[:, 2] = origins[:, 2] + table_height
    cup_state[:, 7:] = 0.0
    cup.write_root_state_to_sim(cup_state, env_ids=env_ids)

    if len(distractor_cup_cfgs) != len(distractor_x_offset_ranges):
        raise ValueError(
            "distractor_cup_cfgs and distractor_x_offset_ranges must have the same length"
        )

    for distractor_cfg, x_offset_range in zip(
        distractor_cup_cfgs, distractor_x_offset_ranges, strict=True
    ):
        distractor: RigidObject = env.scene[distractor_cfg.name]
        x_offset = math_utils.sample_uniform(*x_offset_range, (num_envs,), device=device)
        y_jitter = math_utils.sample_uniform(
            *distractor_y_jitter_range, (num_envs,), device=device
        )

        distractor_state = distractor.data.default_root_state[env_ids].clone()
        distractor_state[:, :3] += origins
        distractor_state[:, 0] = cup_state[:, 0] + x_offset
        distractor_state[:, 1] = cup_state[:, 1] + y_jitter
        distractor_state[:, 2] = origins[:, 2] + table_height
        distractor_state[:, 7:] = 0.0
        distractor.write_root_state_to_sim(distractor_state, env_ids=env_ids)
