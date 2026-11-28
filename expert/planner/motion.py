"""Cartesian motion primitives that turn gripper-frame waypoints into per-step joint deltas.

The controller mirrors the judge's command model: the arm target T accumulates clamped deltas
(|d| <= 0.05 rad per 50 ms step) and the low-level servo then chases T. Each primitive yields
`Command(delta, gripper, phase)` once per control step; the caller applies it to its simulator
and reports back the measured joint positions through `Tracker.observe`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import Arm, down_rotation

DT = 0.05  # s per control step (20 Hz)
STEP_CLAMP = 0.05  # rad per step, every joint
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
IK_OK = 2e-3


@dataclass
class Command:
    delta: np.ndarray  # (6,) joint delta, already clamped
    gripper: float  # 0 closed .. 1 open
    phase: str


@dataclass
class Pose:
    """Gripper-site pose: position and rotation matrix (columns = site axes in world)."""
    pos: np.ndarray
    rot: np.ndarray

    @staticmethod
    def down(pos, yaw: float) -> "Pose":
        return Pose(np.asarray(pos, dtype=float), down_rotation(yaw))


def _quat(rot: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).flatten())
    return q


def _slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1 - s) * theta) * q0 + math.sin(s * theta) * q1) / math.sin(theta)


def rotation_angle(r0: np.ndarray, r1: np.ndarray) -> float:
    c = (np.trace(r0.T @ r1) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


def yaw_of(rot: np.ndarray) -> float:
    """Closing-axis yaw of a (roughly) down-pointing site rotation."""
    y = rot[:, 1]
    return math.atan2(-y[0], y[1])


def nearest_down(rot_now: np.ndarray, yaw: float) -> float:
    """The tool is symmetric under a half turn about its axis: pick yaw or yaw + pi, whichever is nearer."""
    now = yaw_of(rot_now)
    d = math.remainder(yaw - now, 2 * math.pi)
    if abs(d) > math.pi / 2:
        d = math.remainder(d - math.copysign(math.pi, d), 2 * math.pi)
    return now + d


class Tracker:
    """Joint target bookkeeping plus the latest measured state."""

    def __init__(self, arm: Arm, q_home: np.ndarray, gripper: float = 1.0) -> None:
        self.arm = arm
        self.target = np.array(q_home, dtype=float)
        self.q_meas = np.array(q_home, dtype=float)
        self.q_ref = np.array(q_home, dtype=float)
        self.gripper = gripper
        pos, rot = arm.fk(self.target)
        self.ref = Pose(pos, rot)

    def observe(self, joint_pos: np.ndarray, target: np.ndarray | None = None) -> None:
        self.q_meas = np.asarray(joint_pos, dtype=float).copy()
        if target is not None:  # a simulator that rescales steps (speed limit) reports its real target
            self.target = np.asarray(target, dtype=float).copy()

    def step_towards(self, q_goal: np.ndarray, phase: str) -> Command:
        delta = np.clip(q_goal - self.target, -STEP_CLAMP, STEP_CLAMP)
        self.target = self.target + delta
        return Command(delta, self.gripper, phase)

    def measured(self) -> tuple[np.ndarray, np.ndarray]:
        return self.arm.fk(self.q_meas)


def _quintic(tau: float) -> float:
    return tau ** 3 * (10 - 15 * tau + 6 * tau * tau)


def move(tr: Tracker, goal: Pose, *, speed: float, phase: str, turn_speed: float = 3.0,
         tol: float = 0.004, settle_max: int = 12) -> Iterator[Command]:
    """Straight-line site move with slerped orientation and a quintic time profile (peak ~= speed)."""
    start = Pose(tr.ref.pos.copy(), tr.ref.rot.copy())
    goal = Pose(np.asarray(goal.pos, dtype=float), np.asarray(goal.rot, dtype=float))
    q0, q1 = _quat(start.rot), _quat(goal.rot)
    dist = float(np.linalg.norm(goal.pos - start.pos))
    angle = rotation_angle(start.rot, goal.rot)
    duration = max(1.875 * dist / speed, 1.875 * angle / turn_speed, 2 * DT)
    n = max(1, math.ceil(duration / DT))
    q = tr.q_ref
    rot = start.rot
    for k in range(1, n + 1):
        s = _quintic(k / n)
        pos = start.pos + s * (goal.pos - start.pos)
        quat = _slerp(q0, q1, s)
        rot9 = np.zeros(9)
        mujoco.mju_quat2Mat(rot9, quat)
        rot = rot9.reshape(3, 3)
        q_new, residual = tr.arm.ik(pos, rot, q)
        if residual > IK_OK:  # stuck in a local minimum: restart from the home configuration
            q_home, res_home = tr.arm.ik(pos, rot, HOME_Q, iters=120)
            if res_home < residual:
                q_new, residual = q_home, res_home
        q = q_new
        tr.ik_residual = max(getattr(tr, "ik_residual", 0.0), residual)
        tr.q_ref = q
        tr.ref = Pose(pos, rot)
        yield tr.step_towards(q, phase)
    for _ in range(settle_max):
        if np.linalg.norm(tr.measured()[0] - goal.pos) <= tol:
            break
        yield tr.step_towards(q, phase)


def move_joints(tr: Tracker, q_goal: np.ndarray, *, phase: str, speed: float = 0.8,
                settle_max: int = 10) -> Iterator[Command]:
    """Joint-space move (quintic) to q_goal at <= `speed` rad/s on the farthest joint."""
    q_goal = np.asarray(q_goal, dtype=float)
    q_start = tr.q_ref.copy()
    span = float(np.max(np.abs(q_goal - q_start)))
    n = max(1, math.ceil(1.875 * span / speed / DT))
    for k in range(1, n + 1):
        q = q_start + _quintic(k / n) * (q_goal - q_start)
        tr.q_ref = q
        yield tr.step_towards(q, phase)
    tr.ref = Pose(*tr.arm.fk(q_goal))
    for _ in range(settle_max):
        if np.max(np.abs(tr.q_meas - q_goal)) < 0.01:
            break
        yield tr.step_towards(q_goal, phase)


def hold(tr: Tracker, steps: int, phase: str, gripper: float | None = None) -> Iterator[Command]:
    if gripper is not None:
        tr.gripper = gripper
    for _ in range(steps):
        yield tr.step_towards(tr.q_ref, phase)
