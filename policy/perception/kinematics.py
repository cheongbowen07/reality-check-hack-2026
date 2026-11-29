# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-b3996e35e828.
"""Exact forward kinematics of the arm for the wrist camera and the TCP, from robot_kin.xml (the engine's
compiled chain without meshes; regenerate with perception/dump_kinematics.py). World frame = engine world
(table top z = 0, robot base at z = 0.187)."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

KIN_XML = Path(__file__).resolve().parent / "robot_kin.xml"
BASE_Z = 0.187


class RobotKin:
    def __init__(self, xml: str | Path = KIN_XML) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.cam = self.m.camera("wrist").id
        self.site = self.m.site("gripperframe").id
        self.fovy = float(self.m.cam_fovy[self.cam])

    def _fk(self, q) -> None:
        self.d.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)  # camera poses (not computed by mj_kinematics in every version)

    def wrist_camera(self, q) -> tuple[np.ndarray, np.ndarray, float]:
        """World position, rotation (columns: image right, image up, backwards) and fovy of the wrist camera."""
        self._fk(q)
        return self.d.cam_xpos[self.cam].copy(), self.d.cam_xmat[self.cam].reshape(3, 3).copy(), self.fovy

    def tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        """World pose of the gripperframe site (palm; +z approach, +y finger opening)."""
        self._fk(q)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()
