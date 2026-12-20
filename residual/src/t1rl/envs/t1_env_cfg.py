# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from . import mdp
from .isaaclab_compat import ISAACLAB_XYZW, from_isaaclab, to_isaaclab

##
# Pre-defined configs
##

from .so101 import SO101_CFG  # isort:skip

##
# Local assets (copied into ROOT/assets; see PROVENANCE.md)
##

_ROOT = Path(__file__).resolve().parents[3]
# In RL_FINAL the frozen Study-3 package is vendored under residual/, while
# the table/cup simulation assets remain at the workspace root.
if not (_ROOT / "assets" / "ikea_table" / "ikea_table.usdc").is_file():
    workspace_root = _ROOT.parent
    if (workspace_root / "assets" / "ikea_table" / "ikea_table.usdc").is_file():
        _ROOT = workspace_root
TABLE_USD_PATH = str(_ROOT / "assets" / "ikea_table" / "ikea_table.usdc")
CUP_USD_PATH = str(_ROOT / "assets" / "kalas_cup" / "kalas_cup.usdc")

# Tabletop obstacle layout (environment-local coordinates).
TABLE_TOP_Z = 0.74
TABLE_CENTER = (0.85, 0.0)
# Move the robot and the near-side cup 3 cm toward +Y, away from the divider,
# and center the entire workspace on the tabletop while preserving all relative
# robot/cup/wall/tray distances.
ROBOT_BASE_POS = (TABLE_CENTER[0] - 0.15, 0.03, TABLE_TOP_Z)
WALL_CENTER_X = TABLE_CENTER[0]
# t1rl（M2）：牆 mesh 高度由 0.10 加高到 0.20。露出高度靠把牆往桌面下沉調整，寬分布的露出高度上限會超過 0.10；
# 多出來的部分都在桌面以下。SRC_DEMOS 的 HDF5 狀態是 0.10 版，用 adapt_hdf5_state() 換算。
WALL_SIZE = (0.48, 0.018, 0.20)
HDF5_WALL_SIZE_Z = 0.10
WALL_Y_RANGE = (-0.195, -0.185)
WALL_HEIGHT_RANGE = (0.08, 0.10)
CUP_X_RANGE = (TABLE_CENTER[0], TABLE_CENTER[0] + 0.04)
CUP_WALL_CLEARANCE_RANGE = (0.08, 0.10)
# Three-cup robustness variant: the original target remains in the center and
# two visually identical distractors occupy non-overlapping left/right lanes.
# The smallest center distance is 10 cm, safely above the ~7.5 cm cup diameter.
DISTRACTOR_CUP_X_OFFSET_RANGES = ((-0.14, -0.10), (0.10, 0.14))
DISTRACTOR_CUP_Y_JITTER_RANGE = (-0.015, 0.015)
THREE_CUP_OBJECT_NAMES = ("cup_distractor_left", "cup", "cup_distractor_right")
THREE_CUP_WALL_CLEARANCE = 0.05
THREE_CUP_SURFACE_HEIGHT_RANGE = (-0.01, 0.03)
THREE_CUP_GRIPPER_OPEN_THRESHOLD = 0.35
# The tray stays far enough behind the wall that the gripper body can descend
# without straddling the wall, while its far rim remains on the tabletop.
TRAY_CENTER = (TABLE_CENTER[0], -0.345)
# A larger target makes the cross-wall placement visually clear and leaves
# enough room for the 7.5 cm cup to settle without balancing on a rim.
TRAY_SIZE = (0.22, 0.14, 0.006)
# The success region follows the enlarged tray's usable interior. This checks
# the cup center, while the physical tray rails keep the cup on the base.
PLACE_SUCCESS_XY_TOLERANCE = (0.09, 0.05)
PLACE_SUCCESS_HEIGHT_RANGE = (-0.003, 0.020)
PLACE_SUCCESS_MAX_LINEAR_SPEED = 0.08
PLACE_SUCCESS_MAX_ANGULAR_SPEED = 0.75
PLACE_SUCCESS_MIN_UPRIGHT_COSINE = 0.90


##
# Scene definition
##


def _make_cup_cfg(prim_path: str, init_pos: tuple[float, float, float]) -> RigidObjectCfg:
    """Create an independent dynamic cup config for a scene entity."""

    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=CUP_USD_PATH,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos),
    )


# Solid cup colors for appearance-generalization experiments, as sRGB hex. ``pink`` matches the
# median of the KALAS base-color texture, so a solid-pink cup looks like the textured original
# while sharing the exact material model of every other preset (only the color differs).
CUP_COLOR_PRESETS = {
    "pink": "#E4A6AC",
    "red": "#D02020",
    "orange": "#E87820",
    "yellow": "#E8C820",
    "green": "#30A040",
    "blue": "#2050D0",
    "purple": "#8040B0",
    "white": "#F0F0F0",
    "black": "#202020",
}
CUP_COLOR_ORIGINAL = "original"


def _srgb_to_linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def parse_color(color: str) -> tuple[float, float, float] | None:
    """Return a linear RGB diffuse color, or None to keep the USD texture.

    Accepts a preset name, ``original``, ``#RRGGBB`` (sRGB) or ``r,g,b`` floats in [0, 1] (sRGB).
    """
    spec = color.strip().lower()
    if spec == CUP_COLOR_ORIGINAL:
        return None
    spec = CUP_COLOR_PRESETS.get(spec, spec)
    if spec.startswith("#") and len(spec) == 7:
        srgb = tuple(int(spec[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
    else:
        try:
            srgb = tuple(float(value) for value in spec.split(","))
        except ValueError:
            srgb = ()
        if len(srgb) != 3 or not all(0.0 <= value <= 1.0 for value in srgb):
            raise ValueError(
                f"Unknown cup color {color!r}; use one of {sorted(CUP_COLOR_PRESETS)}, "
                f"{CUP_COLOR_ORIGINAL!r}, '#RRGGBB' or 'r,g,b' in [0, 1]."
            )
    return tuple(_srgb_to_linear(value) for value in srgb)


def apply_cup_color(env_cfg, color: str | None, cup_names: tuple[str, ...] = ("cup",)) -> None:
    """Override the visual material of the named cups before the env is created."""
    if color is None:
        return
    diffuse = parse_color(color)
    if diffuse is None:
        return
    for name in cup_names:
        cup_cfg = getattr(env_cfg.scene, name, None)
        if cup_cfg is None:
            continue
        # Bound with stronger-than-descendants strength, so it replaces the textured KALAS material.
        cup_cfg.spawn = cup_cfg.spawn.replace(
            visual_material_path="CupColorMaterial",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=diffuse, roughness=0.5),
        )


def apply_background(
    env_cfg,
    table_color: str | None = None,
    ground_color: str | None = None,
    light_scale: float | None = None,
) -> None:
    """Override background appearance (table top, ground plane, dome light) before env creation.

    Colors use the same syntax as :func:`parse_color`; ``original``/None keeps the default look.
    ``light_scale`` multiplies the dome light intensity.
    """
    if table_color is not None:
        diffuse = parse_color(table_color)
        if diffuse is not None:
            env_cfg.scene.table.spawn = env_cfg.scene.table.spawn.replace(
                visual_material_path="TableColorMaterial",
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=diffuse, roughness=0.7),
            )
    if ground_color is not None:
        diffuse = parse_color(ground_color)
        if diffuse is not None:
            env_cfg.scene.ground.spawn = env_cfg.scene.ground.spawn.replace(color=diffuse)
    if light_scale is not None:
        if light_scale <= 0:
            raise ValueError(f"light_scale must be positive, got {light_scale}")
        light_spawn = env_cfg.scene.dome_light.spawn
        env_cfg.scene.dome_light.spawn = light_spawn.replace(intensity=light_spawn.intensity * light_scale)


##
# LIBERO-Plus style evaluation perturbations (arXiv 2510.13626), applied to a config before env creation.
##


def _quat_mul(q1, q2):
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_from_euler_deg(roll: float, pitch: float, yaw: float):
    """(w, x, y, z) for intrinsic X-Y-Z rotations given in degrees."""
    q = (1.0, 0.0, 0.0, 0.0)
    for axis, angle in ((0, roll), (1, pitch), (2, yaw)):
        half = math.radians(angle) / 2.0
        axis_q = [math.cos(half), 0.0, 0.0, 0.0]
        axis_q[axis + 1] = math.sin(half)
        q = _quat_mul(q, tuple(axis_q))
    return q


def _quat_from_matrix(m):
    """(w, x, y, z) from a 3x3 rotation matrix given as rows."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        return (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    i = max(range(3), key=lambda k: m[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + m[i][i] - m[j][j] - m[k][k])
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (m[k][j] - m[j][k]) / s
    q[i + 1] = 0.25 * s
    q[j + 1] = (m[j][i] + m[i][j]) / s
    q[k + 1] = (m[k][i] + m[i][k]) / s
    return tuple(q)


def _ros_look_at(eye, target):
    """ROS-convention camera quaternion (x right, y down, z forward) looking from eye to target.

    Image "down" is kept as close as possible to world +Y, matching the default overhead camera.
    """
    z = [t - e for t, e in zip(target, eye)]
    norm = math.sqrt(sum(c * c for c in z))
    z = [c / norm for c in z]
    up = (0.0, 1.0, 0.0)
    dot = sum(u * c for u, c in zip(up, z))
    y = [u - dot * c for u, c in zip(up, z)]
    norm = math.sqrt(sum(c * c for c in y))
    y = [c / norm for c in y]
    x = [y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0]]
    # Columns are the camera axes expressed in the parent frame.
    rows = [[x[r], y[r], z[r]] for r in range(3)]
    return _quat_from_matrix(rows)


def apply_camera_perturbation(
    env_cfg,
    table_dist_scale: float | None = None,
    table_tilt_deg: float | None = None,
    table_azimuth_deg: float = 0.0,
    wrist_offset_m: tuple[float, float, float] | None = None,
    wrist_rot_deg: tuple[float, float, float] | None = None,
) -> None:
    """Move the overhead camera on a sphere around the table center and/or nudge the wrist camera mount.

    ``table_dist_scale`` scales the camera-to-tabletop distance (LIBERO-Plus C1); ``table_tilt_deg`` tilts
    the view away from straight-down toward ``table_azimuth_deg`` (0 = +X, 90 = +Y) while still looking
    at the table center (C2). The wrist offset/rotation are applied in the camera's own ROS frame (C3).
    """
    if table_dist_scale is not None or table_tilt_deg is not None:
        target = (TABLE_CENTER[0], TABLE_CENTER[1], TABLE_TOP_Z)
        default_pos = env_cfg.scene.table_camera.offset.pos
        radius = (default_pos[2] - TABLE_TOP_Z) * (table_dist_scale or 1.0)
        tilt = math.radians(table_tilt_deg or 0.0)
        azimuth = math.radians(table_azimuth_deg)
        eye = (
            target[0] + radius * math.sin(tilt) * math.cos(azimuth),
            target[1] + radius * math.sin(tilt) * math.sin(azimuth),
            target[2] + radius * math.cos(tilt),
        )
        env_cfg.scene.table_camera.offset = env_cfg.scene.table_camera.offset.replace(
            pos=eye, rot=to_isaaclab(_ros_look_at(eye, target)), convention="ros"
        )
    if wrist_offset_m is not None or wrist_rot_deg is not None:
        offset = env_cfg.scene.wrist_camera.offset
        rot = from_isaaclab(offset.rot)
        pos = offset.pos
        if wrist_offset_m is not None:
            # Rotate the camera-frame translation into the gripper frame: p += R(rot) * d.
            d = (0.0, *wrist_offset_m)
            conj = (rot[0], -rot[1], -rot[2], -rot[3])
            moved = _quat_mul(_quat_mul(rot, d), conj)
            pos = tuple(p + m for p, m in zip(pos, moved[1:]))
        if wrist_rot_deg is not None:
            rot = _quat_mul(rot, _quat_from_euler_deg(*wrist_rot_deg))
        env_cfg.scene.wrist_camera.offset = offset.replace(pos=pos, rot=to_isaaclab(rot))


def apply_init_joint_noise(env_cfg, position_range_rad: float | None) -> None:
    """Widen the reset joint-offset range (training data uses +/-0.1 rad); LIBERO-Plus robot initial state."""
    if position_range_rad is None:
        return
    params = env_cfg.events.reset_robot_joints.params
    params["position_range"] = (-position_range_rad, position_range_rad)


def apply_cup_shift(env_cfg, dx: float = 0.0, dy: float = 0.0) -> None:
    """Shift the target cup's reset sampling region (LIBERO-Plus layout O2). +dy moves toward the robot."""
    if dx == 0.0 and dy == 0.0:
        return
    params = env_cfg.events.reset_divided_workspace.params
    params["cup_x_range"] = tuple(v + dx for v in params["cup_x_range"])
    params["cup_wall_clearance_range"] = tuple(v + dy for v in params["cup_wall_clearance_range"])


# Visual-only distractors on the robot-facing side, clear of the arm's path to the cup and tray.
DISTRACTOR_LAYOUT = (
    ("box", (0.05, 0.05, 0.05), (1.03, -0.09), "#2050D0"),
    ("cylinder", (0.03, 0.09), (0.99, 0.07), "#E8C820"),
    ("box", (0.08, 0.04, 0.03), (0.63, -0.12), "#30A040"),
)


def add_distractors(env_cfg, count: int) -> None:
    """Add up to three unseen, collision-free objects to the tabletop (LIBERO-Plus layout O1)."""
    for index, (shape, size, (x, y), color) in enumerate(DISTRACTOR_LAYOUT[:count]):
        material = sim_utils.PreviewSurfaceCfg(diffuse_color=parse_color(color), roughness=0.6)
        if shape == "box":
            spawn = sim_utils.CuboidCfg(size=size, visual_material=material)
            height = size[2]
        else:
            spawn = sim_utils.CylinderCfg(radius=size[0], height=size[1], visual_material=material)
            height = size[1]
        setattr(
            env_cfg.scene,
            f"distractor_{index}",
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Distractor{index}",
                spawn=spawn,
                init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, TABLE_TOP_Z + 0.5 * height)),
            ),
        )


def apply_light_perturbation(
    env_cfg,
    dome_color: str | None = None,
    sun: tuple[float, float, float] | None = None,
) -> None:
    """Tint the dome light (LIBERO-Plus L1) and/or add a shadow-casting sun (L2/L4).

    ``sun`` is (elevation_deg, azimuth_deg, intensity); the light travels from that direction toward
    the table.
    """
    if dome_color is not None:
        color = parse_color(dome_color)
        if color is not None:
            env_cfg.scene.dome_light.spawn = env_cfg.scene.dome_light.spawn.replace(color=color)
    if sun is not None:
        elevation, azimuth, intensity = sun
        # A distant light shines along its local -Z. Point -Z from the sun direction toward the table.
        toward_sun = (
            math.cos(math.radians(elevation)) * math.cos(math.radians(azimuth)),
            math.cos(math.radians(elevation)) * math.sin(math.radians(azimuth)),
            math.sin(math.radians(elevation)),
        )
        z = toward_sun
        helper = (0.0, 0.0, 1.0) if abs(z[2]) < 0.99 else (1.0, 0.0, 0.0)
        x = (helper[1] * z[2] - helper[2] * z[1], helper[2] * z[0] - helper[0] * z[2], helper[0] * z[1] - helper[1] * z[0])
        norm = math.sqrt(sum(c * c for c in x))
        x = tuple(c / norm for c in x)
        y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
        rows = [[x[r], y[r], z[r]] for r in range(3)]
        env_cfg.scene.sun_light = AssetBaseCfg(
            prim_path="/World/SunLight",
            spawn=sim_utils.DistantLightCfg(intensity=intensity, angle=0.5, color=(1.0, 0.97, 0.92)),
            init_state=AssetBaseCfg.InitialStateCfg(rot=to_isaaclab(_quat_from_matrix(rows))),
        )


@configclass
class So101IsaaclabSceneCfg(InteractiveSceneCfg):
    """Scene with the SO-101 arm, an IKEA table next to it and a cup on the table."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # robot, mounted on the table top (table top is 1.4 x 0.78 m at z = 0.74 m)
    robot: ArticulationCfg = SO101_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=SO101_CFG.spawn.replace(
            visual_material_path="WhiteMaterial",
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.92, 0.92, 0.92),
                roughness=0.75,
            ),
        ),
        init_state=SO101_CFG.init_state.replace(pos=ROBOT_BASE_POS),
    )

    # Wrist-mounted RGB camera. TiledCameraCfg batches all environments into one render product.
    wrist_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/Camera",
        update_period=1.0 / 60.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            # Slightly wider than the overhead camera so both jaws remain visible
            # even though this camera is mounted close to the gripper.
            focal_length=10.0,
            focus_distance=0.4,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 10.0),
        ),
        # Mounted close to the gripper's wide (+Y) side, where the X-axis separation
        # between the fixed and moving jaws remains visible. Attaching it to the gripper
        # link also makes it follow wrist roll correctly.
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.04, 0.055, 0.06),
            # Look toward the jaw tips and work surface from the wide side. Camera X
            # stays aligned with gripper X so both jaws appear side-by-side in-frame.
            rot=to_isaaclab((0.190569, 0.960176, -0.039776, -0.200410)),  # (w, x, y, z)
            convention="ros",
        ),
    )

    # ikea table
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD_PATH),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_CENTER[0], TABLE_CENTER[1], 0.0)),
    )

    # Kinematic divider across the reachable workspace. Its 10 cm mesh is lowered
    # into the tabletop at reset to expose a random 8-10 cm wall.
    wall = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall",
        spawn=sim_utils.CuboidCfg(
            size=WALL_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.72, 0.30, 0.12),
                roughness=0.8,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(WALL_CENTER_X, sum(WALL_Y_RANGE) / 2.0, TABLE_TOP_Z + WALL_SIZE[2] / 2.0)
        ),
    )

    # White shallow tray on the far (-Y) side of the divider.
    tray = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TrayBase",
        spawn=sim_utils.CuboidCfg(
            size=TRAY_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.92, 0.92, 0.92),
                roughness=0.75,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(TRAY_CENTER[0], TRAY_CENTER[1], TABLE_TOP_Z + TRAY_SIZE[2] / 2.0)
        ),
    )

    # Four raised rails make the target visibly and physically tray-shaped.
    tray_rim_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TrayRimLeft",
        spawn=sim_utils.CuboidCfg(
            size=(0.008, TRAY_SIZE[1], 0.018),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.92, 0.92, 0.92),
                roughness=0.75,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(TRAY_CENTER[0] - 0.5 * (TRAY_SIZE[0] - 0.008), TRAY_CENTER[1], TABLE_TOP_Z + 0.009)
        ),
    )
    tray_rim_right = tray_rim_left.replace(
        prim_path="{ENV_REGEX_NS}/TrayRimRight",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(TRAY_CENTER[0] + 0.5 * (TRAY_SIZE[0] - 0.008), TRAY_CENTER[1], TABLE_TOP_Z + 0.009)
        ),
    )
    tray_rim_near = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TrayRimNear",
        spawn=sim_utils.CuboidCfg(
            size=(TRAY_SIZE[0], 0.008, 0.018),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.92, 0.92, 0.92),
                roughness=0.75,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(TRAY_CENTER[0], TRAY_CENTER[1] + 0.5 * (TRAY_SIZE[1] - 0.008), TABLE_TOP_Z + 0.009)
        ),
    )
    tray_rim_far = tray_rim_near.replace(
        prim_path="{ENV_REGEX_NS}/TrayRimFar",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(TRAY_CENTER[0], TRAY_CENTER[1] - 0.5 * (TRAY_SIZE[1] - 0.008), TABLE_TOP_Z + 0.009)
        ),
    )

    # Overhead RGB camera centered above the table and looking straight down.
    table_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/TableCamera",
        update_period=1.0 / 60.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=20.0,
            focus_distance=1.5,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 10.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(TABLE_CENTER[0], TABLE_CENTER[1], 2.4),
            rot=to_isaaclab((0.0, 0.0, 1.0, 0.0)),  # (w, x, y, z)
            convention="ros",
        ),
    )

    # cup on the table, in front of the arm (the arm points towards -y in its default pose)
    cup = _make_cup_cfg("{ENV_REGEX_NS}/Cup", (0.35, -0.25, TABLE_TOP_Z))

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


@configclass
class So101IsaaclabThreeCupSceneCfg(So101IsaaclabSceneCfg):
    """Three-cup scene; all three cups are task targets in left-to-right order."""

    cup_distractor_left = _make_cup_cfg(
        "{ENV_REGEX_NS}/CupDistractorLeft", (0.73, -0.25, TABLE_TOP_Z)
    )
    cup_distractor_right = _make_cup_cfg(
        "{ENV_REGEX_NS}/CupDistractorRight", (0.99, -0.25, TABLE_TOP_Z)
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Joint-space action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=True
    )


# proximal joints used for inverse kinematics: exactly 3 DOF for the XYZ position, so the wrist
# stays free for direct joint control (mirroring a leader arm / replaying demo wrist poses)
IK_ARM_JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex"]
WRIST_JOINT_NAMES = ["wrist_flex", "wrist_roll"]


@configclass
class IKActionsCfg:
    """Hybrid task-space actions: XYZ via differential IK on the 3 proximal joints, wrist and
    gripper as direct joint-position targets.

    Action layout (6 dims): ``[dx, dy, dz, wrist_flex, wrist_roll, gripper]`` where the joint
    entries are target offsets from the default pose.
    """

    # end-effector position control (relative XYZ deltas) on the proximal joints. Action dim = 3.
    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=IK_ARM_JOINT_NAMES,
        body_name="gripper",
        controller=DifferentialIKControllerCfg(
            command_type="position", use_relative_mode=True, ik_method="dls"
        ),
        scale=1.0,
    )
    # wrist orientation, controlled directly in joint space. Action dim = 2.
    wrist_action = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=WRIST_JOINT_NAMES, scale=1.0, use_default_offset=True
    )
    # gripper opening, controlled directly in joint space. Action dim = 1.
    gripper_action = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["gripper"], scale=1.0, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class RGBCameraCfg(ObsGroup):
        """Parallel RGB observations from the wrist and overhead tiled cameras."""

        # Isaac Lab 3.0 renamed mdp.image to mdp.image_rgb (the RL loop drops this group; chunk_env reads the cameras).
        wrist = ObsTerm(
            func=mdp.image if hasattr(mdp, "image") else mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("wrist_camera"), "data_type": "rgb", "normalize": False},
        )
        table = ObsTerm(
            func=mdp.image if hasattr(mdp, "image") else mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("table_camera"), "data_type": "rgb", "normalize": False},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    rgb_camera: RGBCameraCfg = RGBCameraCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # reset
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
        },
    )

    # Randomize wall position/height independently, then place the cup on the
    # robot-facing side with a safe gap from the wall.
    reset_divided_workspace = EventTerm(
        func=mdp.reset_divided_workspace,
        mode="reset",
        params={
            "wall_cfg": SceneEntityCfg("wall"),
            "cup_cfg": SceneEntityCfg("cup"),
            "wall_y_range": WALL_Y_RANGE,
            "wall_height_range": WALL_HEIGHT_RANGE,
            "cup_x_range": CUP_X_RANGE,
            "cup_wall_clearance_range": CUP_WALL_CLEARANCE_RANGE,
            "table_height": TABLE_TOP_Z,
            "wall_size_z": WALL_SIZE[2],
        },
    )


@configclass
class ThreeCupEventCfg(EventCfg):
    """Reset all three task cups with independent near-side position jitter."""

    reset_divided_workspace = EventTerm(
        func=mdp.reset_divided_workspace,
        mode="reset",
        params={
            "wall_cfg": SceneEntityCfg("wall"),
            "cup_cfg": SceneEntityCfg("cup"),
            "distractor_cup_cfgs": (
                SceneEntityCfg("cup_distractor_left"),
                SceneEntityCfg("cup_distractor_right"),
            ),
            "distractor_x_offset_ranges": DISTRACTOR_CUP_X_OFFSET_RANGES,
            "distractor_y_jitter_range": DISTRACTOR_CUP_Y_JITTER_RANGE,
            "wall_y_range": WALL_Y_RANGE,
            "wall_height_range": WALL_HEIGHT_RANGE,
            "cup_x_range": CUP_X_RANGE,
            "cup_wall_clearance_range": CUP_WALL_CLEARANCE_RANGE,
            "table_height": TABLE_TOP_Z,
            "wall_size_z": WALL_SIZE[2],
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP (none for now)."""


# Intermediate lift threshold used by Mimic/SkillGen subtask signals.
CUP_TABLE_HEIGHT = TABLE_TOP_Z
LIFT_SUCCESS_HEIGHT = CUP_TABLE_HEIGHT + 0.1


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Success: the cup is upright and settled inside the tray.
    success = DoneTerm(
        func=mdp.object_stably_placed_in_tray,
        params={
            "object_cfg": SceneEntityCfg("cup"),
            "tray_cfg": SceneEntityCfg("tray"),
            "xy_tolerance": PLACE_SUCCESS_XY_TOLERANCE,
            "height_range": PLACE_SUCCESS_HEIGHT_RANGE,
            "tray_half_height": 0.5 * TRAY_SIZE[2],
            "max_linear_speed": PLACE_SUCCESS_MAX_LINEAR_SPEED,
            "max_angular_speed": PLACE_SUCCESS_MAX_ANGULAR_SPEED,
            "min_upright_cosine": PLACE_SUCCESS_MIN_UPRIGHT_COSINE,
        },
    )
    # (3) Failure: the cup fell off the table
    cup_dropped = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"asset_cfg": SceneEntityCfg("cup"), "minimum_height": CUP_TABLE_HEIGHT - 0.15},
    )


@configclass
class ThreeCupTerminationsCfg(TerminationsCfg):
    """Finish only after all three cups are released stably on the wall's far side."""

    success = DoneTerm(
        func=mdp.all_objects_stably_released_across_wall,
        params={
            "object_cfgs": tuple(SceneEntityCfg(name) for name in THREE_CUP_OBJECT_NAMES),
            "wall_cfg": SceneEntityCfg("wall"),
            "robot_cfg": SceneEntityCfg("robot"),
            "wall_clearance": THREE_CUP_WALL_CLEARANCE,
            "surface_height": CUP_TABLE_HEIGHT,
            "height_range": THREE_CUP_SURFACE_HEIGHT_RANGE,
            "max_linear_speed": PLACE_SUCCESS_MAX_LINEAR_SPEED,
            "max_angular_speed": PLACE_SUCCESS_MAX_ANGULAR_SPEED,
            "min_upright_cosine": PLACE_SUCCESS_MIN_UPRIGHT_COSINE,
            "gripper_open_threshold": THREE_CUP_GRIPPER_OPEN_THRESHOLD,
        },
    )
    cup_dropped = DoneTerm(
        func=mdp.any_object_below_minimum,
        params={
            "object_cfgs": tuple(SceneEntityCfg(name) for name in THREE_CUP_OBJECT_NAMES),
            "minimum_height": CUP_TABLE_HEIGHT - 0.15,
        },
    )


##
# Environment configuration
##


@configclass
class So101IsaaclabEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: So101IsaaclabSceneCfg = So101IsaaclabSceneCfg(num_envs=4096, env_spacing=3.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 10
        # viewer settings
        self.viewer.eye = (1.6, 1.2, 1.7)
        self.viewer.lookat = (0.4, -0.1, 0.8)
        # simulation settings
        self.sim.dt = 1 / 120
        # Keep one camera frame per 60 Hz control step so video frames align with recorded actions.
        self.sim.render_interval = self.decimation
        # enable continuous collision detection so fast finger/cup contacts are not missed (tunneling)
        if hasattr(self.sim, "physx"):  # Isaac Lab 2.x
            self.sim.physx.enable_ccd = True
        else:  # Isaac Lab 3.0 moved PhysX settings to sim.physics; keep the 2.x default for external forces
            from isaaclab_physx.physics import PhysxCfg

            self.sim.physics = PhysxCfg(enable_ccd=True, enable_external_forces_every_iteration=False)
        # Joint-policy inference must use the same arm dynamics as Hybrid-IK SkillGen replay.  A
        # low-gain joint environment made identical joint targets sag and lag far behind the
        # demonstrations, creating a large train/deploy dynamics mismatch.
        self.scene.robot.actuators["arm"].effort_limit_sim = 10.0
        self.scene.robot.actuators["arm"].stiffness = 400.0
        self.scene.robot.actuators["arm"].damping = 40.0


@configclass
class So101IsaaclabIKEnvCfg(So101IsaaclabEnvCfg):
    """SO-101 environment controlled in task space: command the gripper's XYZ position."""

    actions: IKActionsCfg = IKActionsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # The shared base config already applies the same high-gain arm actuator to joint and IK
        # tasks. The gripper retains the gentle actuator from SO101_CFG to avoid tunneling.


@configclass
class So101IsaaclabThreeCupEnvCfg(So101IsaaclabEnvCfg):
    """Joint-control environment that requires moving all three cups across the wall."""

    scene: So101IsaaclabThreeCupSceneCfg = So101IsaaclabThreeCupSceneCfg(
        num_envs=4096, env_spacing=3.0
    )
    events: ThreeCupEventCfg = ThreeCupEventCfg()
    terminations: ThreeCupTerminationsCfg = ThreeCupTerminationsCfg()


@configclass
class So101IsaaclabIKThreeCupEnvCfg(So101IsaaclabThreeCupEnvCfg):
    """Hybrid-IK version of the three-cup robustness environment."""

    actions: IKActionsCfg = IKActionsCfg()


##
# T1 RL environment (t1rl additions; everything above is the copied source)
##

import yaml  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402

from . import t1_mdp  # noqa: E402

DEFAULT_ENV_YAML = Path(__file__).resolve().parents[3] / "configs" / "env.yaml"


def env_yaml_path() -> Path:
    """Return the explicitly selected environment YAML (legacy default unchanged)."""
    value = os.environ.get("T1RL_ENV_CONFIG")
    if not value:
        return DEFAULT_ENV_YAML
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = DEFAULT_ENV_YAML.parents[1] / path
    if not path.is_file():
        raise FileNotFoundError(f"T1RL_ENV_CONFIG does not exist: {path}")
    return path


def adapt_hdf5_state(tree: dict) -> dict:
    """SRC_DEMOS 的 HDF5 狀態（牆 mesh 0.10）換到目前的牆 mesh：牆中心 z 平移，牆頂位置不變。回傳新 dict，不改原陣列。"""
    out = {kind: {name: dict(ent) for name, ent in tree[kind].items()} for kind in tree}
    pose = tree["rigid_object"]["wall"]["root_pose"]
    pose = pose.clone() if hasattr(pose, "clone") else pose.copy()
    pose[..., 2] -= 0.5 * (WALL_SIZE[2] - HDF5_WALL_SIZE_Z)  # 牆頂 = 中心 + 半高；mesh 變高，中心往下移
    out["rigid_object"]["wall"]["root_pose"] = pose
    return out


def set_action_mode(cfg, mode: str) -> None:
    """hold：Isaac Lab 預設；interp：substep 線性插值（t1rl.envs.actions）。"""
    from .actions import InterpJointPositionActionCfg

    if mode == "interp":
        cfg.actions.joint_pos = InterpJointPositionActionCfg(
            asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=True)
    elif mode != "hold":
        raise ValueError(f"unknown action_mode {mode!r}")


def load_env_yaml() -> dict:
    with open(env_yaml_path()) as f:
        return yaml.safe_load(f)


def stage_cfg_from_yaml(y: dict) -> dict:
    from dataclasses import asdict

    from .stages import stage_cfg_from_yaml as _from_yaml

    return asdict(_from_yaml(y, TABLE_TOP_Z, tuple(0.5 * v for v in WALL_SIZE), 0.5 * TRAY_SIZE[2]))


_LEGACY_SUCCESS_PARAMS = {
    "xy_tolerance": PLACE_SUCCESS_XY_TOLERANCE,
    "height_range": PLACE_SUCCESS_HEIGHT_RANGE,
    "tray_half_height": 0.5 * TRAY_SIZE[2],
    "max_linear_speed": PLACE_SUCCESS_MAX_LINEAR_SPEED,
    "max_angular_speed": PLACE_SUCCESS_MAX_ANGULAR_SPEED,
    "min_upright_cosine": PLACE_SUCCESS_MIN_UPRIGHT_COSINE,
}


@configclass
class T1ObservationsCfg(ObservationsCfg):
    @configclass
    class CriticPrivCfg(ObsGroup):
        """critic 用的 38 維模擬真值；階段機也只從它計算。"""

        priv = ObsTerm(func=t1_mdp.critic_priv)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class MetricsCfg(ObsGroup):
        """legacy 判定，只當指標，不進任何網路。"""

        legacy_success = ObsTerm(func=t1_mdp.legacy_success, params=_LEGACY_SUCCESS_PARAMS)
        legacy_grasp = ObsTerm(func=t1_mdp.legacy_grasp)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    critic_priv: CriticPrivCfg = CriticPrivCfg()
    metrics: MetricsCfg = MetricsCfg()


@configclass
class T1TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    strict_success = DoneTerm(func=t1_mdp.StrictSuccessTerm, params={"stage_cfg": {}})
    cup_fell = DoneTerm(func=t1_mdp.cup_fell)  # 讀 strict_success 的階段機，順序不能換


@configclass
class T1EnvCfg(So101IsaaclabEnvCfg):
    """T1 RL 環境：joint-position action（絕對 rad），ContactSensor、critic_priv、strict success、粉紅杯。"""

    observations: T1ObservationsCfg = T1ObservationsCfg()
    terminations: T1TerminationsCfg = T1TerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        y = load_env_yaml()
        self.episode_length_s = y["episode_length_steps"] / y["control_hz"]  # 592/60 → 剛好 592 步
        self.scene.robot.spawn.activate_contact_sensors = True
        for name, body in (("contact_gripper", "gripper"), ("contact_jaw", "moving_jaw_so101_v1")):
            setattr(self.scene, name, ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Cup"],
            ))
        if ISAACLAB_XYZW:  # Isaac Lab 3.x / Isaac Sim 6.2: same sensors, PhysX view built per env
            from .contact_sensor_compat import PerEnvContactSensor
            for name in ("contact_gripper", "contact_jaw"):
                getattr(self.scene, name).class_type = PerEnvContactSensor
        self.terminations.strict_success.params["stage_cfg"] = stage_cfg_from_yaml(y)
        apply_cup_color(self, y["cup_color"])
        set_action_mode(self, y["action_mode"])
        r = y["init_distribution"]["ranges"]  # reset 隨機化範圍（M2：可設定，寬分布為窄分布的超集）
        ev = self.events.reset_divided_workspace.params
        ev["wall_y_range"], ev["wall_height_range"] = tuple(r["wall_y"]), tuple(r["wall_height"])
        ev["cup_x_range"], ev["cup_wall_clearance_range"] = tuple(r["cup_x"]), tuple(r["cup_clearance"])
