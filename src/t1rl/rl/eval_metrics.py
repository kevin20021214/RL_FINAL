"""Secondary evaluation predicates from pre-reset critic state; no reward changes."""
from t1rl.envs.stages import PRIV


def legacy_from_priv(priv, xy_tolerance, height_range, tray_half_height,
                     max_linear_speed, max_angular_speed, min_upright_cosine):
    """Same inequalities as mdp.object_stably_placed_in_tray, before reset."""
    cup, tray = priv[:, PRIV["cup_pos"]], priv[:, PRIV["tray_pos"]]
    xy = cup[:, :2] - tray[:, :2]
    height = cup[:, 2] - (tray[:, 2] + tray_half_height)
    # Derive the cosine from the saved quaternion, exactly as the legacy function.
    quat = priv[:, PRIV["cup_quat"]]
    upright = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    return ((xy[:, 0].abs() <= xy_tolerance[0]) & (xy[:, 1].abs() <= xy_tolerance[1])
            & (height >= height_range[0]) & (height <= height_range[1])
            & (priv[:, PRIV["cup_lin_vel"]].norm(dim=1) <= max_linear_speed)
            & (priv[:, PRIV["cup_ang_vel"]].norm(dim=1) <= max_angular_speed)
            & (upright >= min_upright_cosine))
