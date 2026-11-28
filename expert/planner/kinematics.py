"""Arm kinematics on a MuJoCo copy of the cell: FK of the gripper frame and damped least-squares IK.

Works with any MjModel that contains the UR12e + 2F-140 chain and the `gripperframe` site (the
judge's rc_engine model, or the exported MJCF used to build the Isaac scene), so the expert plans
the same joint targets whichever simulator executes them.

Frames: the `gripperframe` site's +z is the approach direction (straight down when the tool
points at the table) and its +y is the finger closing axis. The pad centres sit `pad_depth`
beyond the site along +z; `pad_depth` grows as the fingers close (2F-140 linkage).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

NUM_JOINTS = 6
SITE = "gripperframe"
HOME_J1 = -2.932028
# Protective-stop limits of the real arm (contestants/SAFETY.md), with margin: J1 within HOME +-90 deg,
# J3 in [-160, -30] deg (the elbow-bent branch of HOME); others +-2 pi.
JOINT_LIMITS = np.array([[-2 * math.pi, 2 * math.pi]] * 6)
JOINT_LIMITS[0] = (HOME_J1 - math.radians(85.0), HOME_J1 + math.radians(85.0))
JOINT_LIMITS[2] = (math.radians(-156.0), math.radians(-34.0))
# Safety box on every UR joint origin, base frame: axis, bound, +1 lower / -1 upper bound.
SAFETY_PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
              "tool0")

# Inner pad gap (m) and pad-centre depth beyond the site (m), measured on the judge model
# (gripper command g in [0, 1], 1 = open); see scratch grip sweep 2026-11-28.
_GRIP_TABLE = np.array([
    # g,    inner gap, pad depth
    [0.0, 0.0000, 0.1056],
    [0.1, 0.0000, 0.1056],
    [0.2, 0.0108, 0.1054],
    [0.3, 0.0266, 0.1046],
    [0.4, 0.0422, 0.1032],
    [0.5, 0.0575, 0.1011],
    [0.6, 0.0726, 0.0984],
    [0.8, 0.1013, 0.0913],
    [1.0, 0.1273, 0.0819],
])


def pad_depth_for_width(width: float) -> float:
    """Pad-centre depth beyond the site when the fingers rest on an object `width` wide."""
    gaps, depths = _GRIP_TABLE[1:, 1], _GRIP_TABLE[1:, 2]
    return float(np.interp(width, gaps, depths))


def command_for_width(width: float) -> float:
    """Gripper command whose free opening is `width` (m)."""
    return float(np.interp(width, _GRIP_TABLE[1:, 1], _GRIP_TABLE[1:, 0]))


def down_rotation(yaw: float) -> np.ndarray:
    """Site rotation (columns = site axes in world) with +z straight down and the closing axis +y at
    world direction (-sin yaw, cos yaw, 0). yaw = 0 is the HOME orientation."""
    c, s = math.cos(yaw), math.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rz @ np.diag([-1.0, 1.0, -1.0])


def closing_yaw(direction_xy: np.ndarray) -> float:
    """Yaw that puts the closing axis along `direction_xy` (either sign)."""
    return math.atan2(-float(direction_xy[0]), float(direction_xy[1]))


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Arm:
    """FK/IK for the six arm joints of `model` (qpos[:6]); the rest of the state is left alone."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(SITE).id
        self._jp = np.zeros((3, model.nv))
        self._box = np.array([model.body(b).id for b in BOX_BODIES])
        self._flange = model.body("tool0").id
        self._base = model.body("base_link").id
        self._jr = np.zeros((3, model.nv))
        self._fixture = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fixture")
        under = lambda b: b != 0 and (b == self._base or under(int(model.body_parentid[b])))
        self._robot = np.array([under(b) for b in range(model.nbody)])

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[:NUM_JOINTS] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def flange(self, q: np.ndarray) -> np.ndarray:
        """Flange (tool0) origin at q: the point the tool speed limit applies to."""
        self.data.qpos[:NUM_JOINTS] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self._flange].copy()

    def box_margin(self, q: np.ndarray) -> float:
        """Smallest distance (m) of the joint origins at q inside the safety box; negative when outside."""
        self.data.qpos[:NUM_JOINTS] = q
        mujoco.mj_kinematics(self.model, self.data)
        pts = (self.data.xpos[self._box] - self.data.xpos[self._base]) @ self.data.xmat[self._base].reshape(3, 3)
        return min(float((sign * (pts[:, axis] - bound)).min()) for axis, bound, sign in SAFETY_PLANES)

    def hits_fixture(self, q: np.ndarray) -> bool:
        """Whether the arm or gripper at q (the gripper as last solved, the parts at their defaults)
        touches the fixture."""
        if self._fixture < 0:
            return False
        self.data.qpos[:NUM_JOINTS] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        con = self.data.contact
        b1, b2 = self.model.geom_bodyid[con.geom1[:self.data.ncon]], self.model.geom_bodyid[con.geom2[:self.data.ncon]]
        return bool(np.any(((b1 == self._fixture) & self._robot[b2]) | ((b2 == self._fixture) & self._robot[b1])))

    def site_yaw(self, q: np.ndarray) -> float:
        """Yaw (as in `down_rotation`) of the closing axis at q."""
        _, rot = self.fk(q)
        y = rot[:, 1]
        return math.atan2(-y[0], y[1])

    def ik(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, *, iters: int = 60,
           tol: float = 1e-4, damping: float = 1e-3) -> tuple[np.ndarray, float]:
        """Joint angles near q0 that put the site at (pos, rot). Returns (q, residual)."""
        q = np.array(q0, dtype=float)
        err = np.zeros(6)
        for _ in range(iters):
            p, r = self.fk(q)
            err[:3] = pos - p
            rel = rot @ r.T  # rotation still to apply, world frame
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rel.flatten())
            mujoco.mju_quat2Vel(err[3:], quat, 1.0)
            residual = float(np.linalg.norm(err[:3]) + 0.1 * np.linalg.norm(err[3:]))
            if residual < tol:
                break
            mujoco.mj_comPos(self.model, self.data)  # mj_jac reads cdof, which mj_kinematics leaves stale
            mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
            jac = np.vstack([self._jp[:, :NUM_JOINTS], self._jr[:, :NUM_JOINTS]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            step = np.max(np.abs(dq))
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        return q, residual
