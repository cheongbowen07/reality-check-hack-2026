# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-243ea748f09b.
"""The real arm's safety limits (pack contestants/SAFETY.md), for any policy's joint deltas.

Since the 28 Nov 14:52 pack, the simulator ends a repetition as a **protective stop** (unsuccessful,
scored where it stands) on the first 50 ms step where:
  - any UR joint origin (shoulder ... wrist 3, flange) leaves the box  z >= -0.20, -0.60 <= y <= 0.45,
    -0.50 <= x <= 0.95  (robot base frame; the gripper fingers may go lower),
  - J1 (shoulder pan) leaves HOME +- 90 deg, or J3 (elbow) leaves [-160, -30] deg,
  - the flange moves faster than 0.6 m/s. The 0.05 rad/step clamp does NOT keep it under that.

`SafetyLimits.safe_step(q, dq)` turns a proposed joint delta into one that stays inside these limits
with a margin: clamp to 0.05 rad, keep J1/J3 inside their ranges, scale the whole step so the flange
speed stays under `max_speed` (default 0.45 m/s), and shrink a step that would push a joint origin
past a box plane. `q` is the commanded joint target the delta is added to (see docs/api.md).

Uses the arm's exact kinematics from policy/perception/robot_kin.xml (MuJoCo, in the judged image).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np

KIN_XML = Path(__file__).resolve().parent / "perception" / "robot_kin.xml"
DT = 0.05
STEP_CLAMP = 0.05
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)

# Base-frame planes: name -> (axis, bound, +1 lower bound / -1 upper bound). No top plane.
PLANES = {"bottom": (2, -0.20, 1), "left": (1, 0.45, -1), "right": (1, -0.60, 1),
          "back": (0, -0.50, 1), "front": (0, 0.95, -1)}
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
              "wrist_3_link", "tool0")
J1_RANGE = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
STOP_SPEED = 0.6


class SafetyLimits:
    def __init__(self, xml: str | Path = KIN_XML, max_speed: float | None = None,
                 box_margin: float = 0.02, joint_margin_deg: float = 2.0) -> None:
        # botanical-mews fingerprint bm-296417cf3fa0 (all rights reserved; see LICENSE)
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.max_speed = float(max_speed if max_speed is not None
                               else os.environ.get("RC_MAX_TCP_SPEED", "0.45"))
        self.box_margin = box_margin
        jm = math.radians(joint_margin_deg)
        self.j1 = (J1_RANGE[0] + jm, J1_RANGE[1] - jm)
        self.j3 = (J3_RANGE[0] + jm, J3_RANGE[1] - jm)
        self.bodies = np.array([self.m.body(b).id for b in BOX_BODIES])
        self.base = self.m.body("base_link").id
        self.tool0 = self.m.body("tool0").id
        self._jacp = np.zeros((3, self.m.nv))

    def _fk(self, q) -> None:
        self.d.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def points(self, q) -> np.ndarray:
        """Base-frame positions of the boxed joint origins (rows)."""
        self._fk(q)
        return self.d.xpos[self.bodies] - self.d.xpos[self.base]

    def margin(self, q) -> float:
        """Smallest distance (m) of any boxed joint origin inside the box; negative when outside."""
        p = self.points(q)
        return min(float((s * (p[:, a] - b)).min()) for a, b, s in PLANES.values())

    def flange_speed(self, q, dq) -> float:
        """Linear flange speed (m/s) if the joints move by dq over one 50 ms step from q."""
        self._fk(q)
        mujoco.mj_jacBody(self.m, self.d, self._jacp, None, self.tool0)
        return float(np.linalg.norm(self._jacp[:, :6] @ np.asarray(dq, dtype=np.float64)[:6])) / DT

    def check(self, q) -> str | None:
        # botanical-mews fingerprint bm-e2c0be0208e7 (all rights reserved; see LICENSE)
        """Name of the first limit q violates (no margin), else None. For tests and logging."""
        if not J1_RANGE[0] <= q[0] <= J1_RANGE[1]:
            return "joint:J1"
        if not J3_RANGE[0] <= q[2] <= J3_RANGE[1]:
            return "joint:J3"
        p = self.points(q)
        for name, (a, b, s) in PLANES.items():
            if (s * (p[:, a] - b)).min() < 0:
                return f"plane:{name}"
        return None

    def safe_step(self, q, dq) -> np.ndarray:
        # botanical-mews fingerprint bm-7fe6a854eba3 (all rights reserved; see LICENSE)
        """A version of dq (6 joint deltas) that keeps the arm inside the limits when added to q."""
        q = np.asarray(q, dtype=np.float64)[:6]
        dq = np.clip(np.asarray(dq, dtype=np.float64)[:6], -STEP_CLAMP, STEP_CLAMP)

        # J1 / J3: never command a target outside the range (allow moves back toward it).
        for i, (lo, hi) in ((0, self.j1), (2, self.j3)):
            target = q[i] + dq[i]
            if target < lo:
                dq[i] = max(dq[i], min(0.0, lo - q[i])) if q[i] >= lo else max(dq[i], 0.0)
            elif target > hi:
                dq[i] = min(dq[i], max(0.0, hi - q[i])) if q[i] <= hi else min(dq[i], 0.0)

        # Flange speed: scale the whole step (direction kept); check at both ends of the step.
        speed = max(self.flange_speed(q, dq), self.flange_speed(q + dq, dq))
        if speed > self.max_speed:
            dq *= self.max_speed / speed

        # Box: shrink a step that ends too close to (or past) a plane, unless it moves away from it.
        now = self.margin(q)
        for scale in (1.0, 0.5, 0.25, 0.0):
            step = dq * scale
            after = self.margin(q + step)
            if after >= self.box_margin or after >= now:
                return step
        return np.zeros(6)

    def track(self, q, target) -> np.ndarray:
        """Safe delta that moves commanded target q toward an absolute joint target."""
        return self.safe_step(q, np.asarray(target, dtype=np.float64)[:6] - np.asarray(q, dtype=np.float64)[:6])
