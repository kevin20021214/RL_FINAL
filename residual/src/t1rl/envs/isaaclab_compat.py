"""Small compatibility layer so the env runs on Isaac Lab 2.x (study) and Isaac Lab 3.0 / Isaac Sim 6.2.

Quaternion order at the Isaac Lab boundary:

Isaac Lab 2.x (used by the study) stores quaternions as (w, x, y, z); Isaac Lab 3.0 stores them as
(x, y, z, w). This package keeps (w, x, y, z) everywhere internally (env config math, observations,
the stage machine, the privileged agent input and the logs), and converts only where a value is
handed to Isaac Lab (``rot=`` in configs) or read back from it (``*_quat_w``). On Isaac Lab 2.x
both conversions are the identity, so the study behaviour is unchanged there.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    ISAACLAB_XYZW = int(version("isaaclab").split(".")[0]) >= 3
except PackageNotFoundError:  # CPU tests without Isaac Lab
    ISAACLAB_XYZW = False


def to_isaaclab(q):
    """(w, x, y, z) tuple -> the order Isaac Lab expects in configs."""
    if not ISAACLAB_XYZW:
        return tuple(q)
    w, x, y, z = q
    return (x, y, z, w)


def from_isaaclab(q):
    """Config quaternion as Isaac Lab stores it -> (w, x, y, z) tuple."""
    if not ISAACLAB_XYZW:
        return tuple(q)
    x, y, z, w = q
    return (w, x, y, z)


def quat_wxyz(data_quat):
    """Isaac Lab quaternion data [..., 4] (torch tensor or 3.0 ProxyArray) -> torch tensor in (w, x, y, z)."""
    t = data_quat.torch if hasattr(data_quat, "torch") else data_quat
    if not ISAACLAB_XYZW:
        return t
    return t[..., [3, 0, 1, 2]]


# Contact forces between the gripper links and the cup.
#
# The study (Isaac Lab 2.x) puts a filtered ContactSensor on each link with the cup as filter and reads
# ``force_matrix_w``, which on 2.x is the normal force. On 3.0 / Isaac Sim 6.2 ``force_matrix_w`` became
# normal + friction, so read ``normal_force_matrix_w`` there to keep the study's semantics.
# (On 3.x the sensors also use ``contact_sensor_compat.PerEnvContactSensor``; see that module.)


def contact_force_on_link(sensor):
    """Normal contact force [N, 3] on the sensed link from the cup: the study's ``force_matrix_w[:, 0, 0]``."""
    data = sensor.data
    m = data.normal_force_matrix_w if hasattr(data, "normal_force_matrix_w") else data.force_matrix_w
    m = m.torch if hasattr(m, "torch") else m
    return m[:, 0, 0]
