"""Isaac Sim 6.2 / Isaac Lab 3.0 only: a filtered ContactSensor that builds its PhysX contact view per env.

On Isaac Sim 6.2 the filtered rigid-contact view checks a wildcard filter pattern against the number of
collision *shapes* of the sensor bodies. The study's gripper link has two collision meshes, so the
study's sensor (gripper link, filtered by the cup) fails to build: "expected 32, found 16".
A filter pattern that matches a single prim is exempt from that check (documented single-prim
exception of ``create_rigid_contact_view``), so this sensor passes one sensor pattern per env
(``.../env_i/Robot/gripper``) with that env's own filter (``.../env_i/Cup``). Sensor, filter and the
forces it reports are the same as in the study; only how the PhysX view is addressed changes.

Imported lazily (after the app is launched) from ``t1_env_cfg`` when running on Isaac Lab 3.x.
"""
from __future__ import annotations

import re

from isaaclab_physx.physics import PhysxManager
from isaaclab_physx.sensors.contact_sensor import ContactSensor

_ENV_SEGMENT = re.compile(r"/env_\*/")


class PerEnvContactSensor(ContactSensor):
    def _initialize_impl(self):
        view = PhysxManager.get_physics_sim_view()
        create = view.create_rigid_contact_view
        num_envs = self._num_envs if hasattr(self, "_num_envs") else None

        def per_env(pattern, filter_patterns=[], max_contact_data_count=0):
            patterns = pattern if isinstance(pattern, list) else [pattern]
            if not filter_patterns or not all(_ENV_SEGMENT.search(p) for p in patterns):
                return create(pattern, filter_patterns, max_contact_data_count)
            filters = filter_patterns if isinstance(pattern, list) else [filter_patterns]
            n = num_envs if num_envs is not None else self._num_envs
            sensors, sensor_filters = [], []
            # Isaac Lab orders a list-of-patterns view body-major: view_id = body_id * num_envs + env_id
            for p, fs in zip(patterns, filters):
                for i in range(n):
                    sensors.append(_ENV_SEGMENT.sub(f"/env_{i}/", p, count=1))
                    sensor_filters.append([_ENV_SEGMENT.sub(f"/env_{i}/", f, count=1) for f in fs])
            return create(sensors, sensor_filters, max_contact_data_count)

        view.create_rigid_contact_view = per_env
        try:
            super()._initialize_impl()
        finally:
            del view.create_rigid_contact_view  # back to the class method
        # the forces are read per env from the contact view; the body view must list the envs in the same order
        paths = list(self.body_physx_view.prim_paths)
        env_ids = [int(m.group(1)) for m in (re.search(r"/env_(\d+)/", p) for p in paths)]
        n = self._num_envs
        if env_ids != [i for _ in range(len(paths) // n) for i in range(n)]:
            raise RuntimeError(f"PerEnvContactSensor: body view env order {env_ids} is not 0..{n - 1} per body")
