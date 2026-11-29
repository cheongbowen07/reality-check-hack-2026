# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-a171ea3099cc.
"""Local distance model: exported Robotiq colliders and the raised fixture block."""
import math

import mujoco
import numpy as np


class TrayClearance:
    # Millimetres in fixture_v3.json. Filling the bores and pockets bounds the
    # entire raised block, including fixture_box_81, from the outside.
    BLOCK_MIN = (-26, -115, 4)
    BLOCK_MAX = (125, 115, 115)
    BUFFER = 0.005  # 2 mm path sampling/linkage + 3 mm fixture estimate allowance

    def __init__(self, model, geoms):
        # botanical-mews fingerprint bm-0222e0f2cf6b (all rights reserved; see LICENSE)
        self.source = np.asarray(geoms, dtype=int)
        assets, shapes = [], []
        mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
        for g in self.source:
            kind = int(model.geom_type[g])
            if kind == mesh_type:
                mid = int(model.geom_dataid[g])
                start = int(model.mesh_vertadr[mid])
                end = start + int(model.mesh_vertnum[mid])
                vertices = model.mesh_vert[start:end]
                points = " ".join(str(float(x)) for x in vertices.ravel())
                assets.append(f'<mesh name="mesh{g}" vertex="{points}"/>')
                shapes.append(f'<geom type="mesh" mesh="mesh{g}"/>')
            else:
                kind_name = mujoco.mjtGeom(kind).name.removeprefix("mjGEOM_").lower()
                sizes = " ".join(map(str, model.geom_size[g]))
                shapes.append(f'<geom type="{kind_name}" size="{sizes}"/>')
        lo, hi = np.asarray(self.BLOCK_MIN) / 1000, np.asarray(self.BLOCK_MAX) / 1000
        self.centre = (hi + lo) / 2
        size = " ".join(map(str, (hi - lo) / 2))
        self.model = mujoco.MjModel.from_xml_string(
            '<mujoco><asset>' + ''.join(assets) + '</asset><worldbody>' +
            ''.join(shapes) + f'<geom type="box" size="{size}"/></worldbody></mujoco>')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)
        self.n = len(self.source)
        self.mesh_centre = self.data.geom_xpos[:self.n].copy()
        self.mesh_rotation = self.data.geom_xmat[:self.n].reshape(-1, 3, 3).copy()
        self.radii = self.model.geom_rbound[:self.n]
        self.block_half = (hi - lo) / 2
        self.joints = np.array([[model.joint(f"gripper/{side}_{joint}_joint").qposadr[0]
                                 for joint in ("driver", "coupler", "spring_link", "follower")]
                                for side in ("right", "left")])
        self.driver_range = model.joint("gripper/right_driver_joint").range.copy()

    def set_pose(self, data, opening, fixture):
        # botanical-mews fingerprint bm-a961ce915685 (all rights reserved; see LICENSE)
        driver = float(np.clip(opening, 0.0, 1.0)) * np.ptp(self.driver_range) + self.driver_range[0]
        # The 2F-140 parallel-pad equality gives follower + spring = -0.0046.
        # Approximate the other linkage angles from the exported model's free stroke.
        coupler = np.interp(driver, [-0.8, -0.71, -0.43, -0.14, 0], [0.045, 0.018, 0.011, 0.001, 0])
        spring = max(-0.702, min(0., 0.985 * driver - 0.001))
        data.qpos[self.joints] = [driver, coupler, spring, -0.0046 - spring]
        c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
        self.block_rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.block_centre = self.block_rotation @ self.centre + [fixture.x, fixture.y, 0.]
        self.data.geom_xpos[self.n] = self.block_centre
        self.data.geom_xmat[self.n] = self.block_rotation.ravel()

    def gap(self, data, upper):
        # botanical-mews fingerprint bm-79246d38f0d0 (all rights reserved; see LICENSE)
        rotation = data.geom_xmat[self.source].reshape(-1, 3, 3)
        xyz = data.geom_xpos[self.source] + (rotation @ self.mesh_centre[..., None])[..., 0]
        self.data.geom_xpos[:self.n] = xyz
        self.data.geom_xmat[:self.n] = (rotation @ self.mesh_rotation).reshape(-1, 9)
        local = (xyz - self.block_centre) @ self.block_rotation
        lower = np.linalg.norm(np.maximum(np.abs(local) - self.block_half, 0), axis=1) - self.radii
        for g in np.flatnonzero(lower < upper):
            if lower[g] < upper:
                upper = min(upper, mujoco.mj_geomDistance(self.model, self.data, int(g), self.n, upper, None))
                if upper <= self.BUFFER:
                    break
        return upper
