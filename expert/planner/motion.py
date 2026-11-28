"""Cartesian motion primitives that turn gripper-frame waypoints into per-step joint deltas.

The controller mirrors the judge's command model: the arm target T accumulates clamped deltas
(|d| <= 0.05 rad per 50 ms step) and the low-level servo then chases T. Each primitive yields
`Command(delta, gripper, phase)` once per control step; the caller applies it to its simulator
and reports back the measured joint positions through `Tracker.observe`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import JOINT_LIMITS, Arm, down_rotation

DT = 0.05  # s per control step (20 Hz)
STEP_CLAMP = 0.05  # rad per step, every joint
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
IK_OK = 2e-3
FLANGE_SPEED = 0.45  # m/s planned flange speed; the protective stop is at 0.6 (contestants/SAFETY.md)
SITE_TO_FLANGE = 0.135  # m, lever arm of a tool rotation at the flange
WRIST_FLIP = 0.6  # rad, largest joint jump accepted from an IK restart
LEAD_CAP = 1.5  # flange lead of the target over the measured arm, in steps at FLANGE_SPEED
LEAD_RELAX = 0.2  # fraction of an over-cap lead given back per step
BOX_MARGIN = 0.025  # m, closest a joint origin may be commanded to a safety plane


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
        self.limited: Counter = Counter()  # (limit, phase) -> steps shortened by step_towards
        pos, rot = arm.fk(self.target)
        self.ref = Pose(pos, rot)

    def observe(self, joint_pos: np.ndarray, target: np.ndarray | None = None) -> None:
        self.q_meas = np.asarray(joint_pos, dtype=float).copy()
        if target is not None:  # a simulator that rescales steps (speed limit) reports its real target
            self.target = np.asarray(target, dtype=float).copy()

    def step_towards(self, q_goal: np.ndarray, phase: str) -> Command:
        """One clamped step of the target towards q_goal, kept inside the joint ranges, slowed to the flange
        speed cap, and shortened (to zero) rather than taking a joint origin out of the safety box."""
        goal = np.clip(q_goal, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        delta = np.clip(goal - self.target, -STEP_CLAMP, STEP_CLAMP)
        f0, fm = self.arm.flange(self.target), self.arm.flange(self.q_meas)
        if np.any(delta):
            moved = float(np.linalg.norm(self.arm.flange(self.target + delta) - f0))
            if moved > FLANGE_SPEED * DT:
                delta *= FLANGE_SPEED * DT / moved
                self.limited[("speed", phase)] += 1
            # Keep the target close to the measured arm: the servo catches up on a lead, and that is fast. A lead
            # already over the cap (a contact holds the arm up) is let out towards the arm instead of frozen.
            lead = float(np.linalg.norm(f0 - fm))
            cap = LEAD_CAP * FLANGE_SPEED * DT
            if lead > cap:
                delta = np.clip(LEAD_RELAX * (self.q_meas - self.target), -STEP_CLAMP, STEP_CLAMP)
                self.limited[("relax", phase)] += 1
            else:
                lead_next = float(np.linalg.norm(self.arm.flange(self.target + delta) - fm))
                if lead_next > cap:
                    delta *= max(0.0, (cap - lead) / max(lead_next - lead, 1e-9))
                    self.limited[("lead", phase)] += 1
            now = self.arm.box_margin(self.target)
            for _ in range(4):
                m = self.arm.box_margin(self.target + delta)
                if m >= BOX_MARGIN or m >= now:
                    break
                delta *= 0.5
                self.limited[("box", phase)] += 1
            else:
                delta[:] = 0.0
        self.target = self.target + delta
        return Command(delta, self.gripper, phase)

    def measured(self) -> tuple[np.ndarray, np.ndarray]:
        return self.arm.fk(self.q_meas)


RAMP = 0.25  # fraction of a move spent in each smooth (raised-cosine) speed ramp
PEAK = 1.0 / (1.0 - RAMP)  # peak / mean speed of _profile


def _profile(tau: float) -> float:
    """Progress 0..1 at time fraction tau: raised-cosine speed ramps at both ends, cruise between."""
    tau = min(max(tau, 0.0), 1.0)
    if tau > 0.5:
        return 1.0 - _profile(1.0 - tau)
    v = PEAK
    if tau < RAMP:
        return v * (0.5 * tau - RAMP / (2 * math.pi) * math.sin(math.pi * tau / RAMP))
    return v * (0.5 * RAMP + (tau - RAMP))


def move(tr: Tracker, goal: Pose, *, speed: float, phase: str, turn_speed: float = 3.0,
         tol: float = 0.004, settle_max: int = 12, lag_max: float | None = None) -> Iterator[Command]:
    """Straight-line site move with slerped orientation and a quintic time profile (peak ~= speed).
    `lag_max` (rad): the path waits (up to doubling the move) while the limited target lags its reference
    by more, so IK continued from the reference doesn't drift to another branch ahead of the arm."""
    start = Pose(tr.ref.pos.copy(), tr.ref.rot.copy())
    goal = Pose(np.asarray(goal.pos, dtype=float), np.asarray(goal.rot, dtype=float))
    q0, q1 = _quat(start.rot), _quat(goal.rot)
    dist = float(np.linalg.norm(goal.pos - start.pos))
    angle = rotation_angle(start.rot, goal.rot)
    duration = max(PEAK * dist / speed, PEAK * angle / turn_speed,
                   PEAK * (dist + SITE_TO_FLANGE * angle) / FLANGE_SPEED, 2 * DT)
    n = max(1, math.ceil(duration / DT))
    q = tr.q_ref
    rot = start.rot
    wait = n
    for k in range(1, n + 1):
        s = _profile(k / n)
        pos = start.pos + s * (goal.pos - start.pos)
        quat = _slerp(q0, q1, s)
        rot9 = np.zeros(9)
        mujoco.mju_quat2Mat(rot9, quat)
        rot = rot9.reshape(3, 3)
        q_new, residual = tr.arm.ik(pos, rot, q)
        if residual > IK_OK:  # stuck in a local minimum: restart from the home configuration
            q_home, res_home = tr.arm.ik(pos, rot, HOME_Q, iters=120)
            # Only when it stays near: a far restart is a wrist flip, a fast swing of the held part.
            if res_home < residual and float(np.max(np.abs(q_home - q))) < WRIST_FLIP:
                q_new, residual = q_home, res_home
        q = q_new
        tr.ik_residual = max(getattr(tr, "ik_residual", 0.0), residual)
        tr.q_ref = q
        tr.ref = Pose(pos, rot)
        yield tr.step_towards(q, phase)
        while lag_max is not None and wait > 0 and float(np.max(np.abs(tr.target - q))) > lag_max:
            wait -= 1
            yield tr.step_towards(q, phase)
    for _ in range(settle_max):
        if np.linalg.norm(tr.measured()[0] - goal.pos) <= tol:
            break
        yield tr.step_towards(q, phase)


def path_margin(tr: Tracker, waypoints, sub: int = 6) -> tuple[float, float]:
    """(smallest safety-box margin of the joint origins, smallest |sin wrist 2|) along `move`s through
    (pos, rot) waypoints from the current reference, solved the way `move` solves them (IK continued step
    to step), so the branch the arm actually ends in is the one checked. Margin -1 where IK fails, -0.5
    where the arm or gripper touches the fixture; wrist 2 near 0 or 180 deg lines wrist 3 up with wrist 1,
    where small tool moves swing both far."""
    q, pos0, rot0 = tr.q_ref.copy(), tr.ref.pos.copy(), tr.ref.rot.copy()
    worst, wrist = np.inf, 1.0
    for pos1, rot1 in waypoints:
        qa, qb = _quat(rot0), _quat(rot1)
        for k in range(1, sub + 1):
            s = k / sub
            rot9 = np.zeros(9)
            mujoco.mju_quat2Mat(rot9, _slerp(qa, qb, s))
            q_new, res = tr.arm.ik(pos0 + s * (np.asarray(pos1) - pos0), rot9.reshape(3, 3), q)
            if res > IK_OK:
                q_home, res_home = tr.arm.ik(pos0 + s * (np.asarray(pos1) - pos0), rot9.reshape(3, 3), HOME_Q,
                                             iters=120)
                if res_home < res and float(np.max(np.abs(q_home - q))) < WRIST_FLIP:
                    q_new, res = q_home, res_home
            q = q_new
            worst = min(worst, tr.arm.box_margin(q) if res < 5e-3 else -1.0,
                        -0.5 if tr.arm.hits_fixture(q) else np.inf)
            wrist = min(wrist, abs(math.sin(float(q[4]))))
        pos0, rot0 = np.asarray(pos1, dtype=float), np.asarray(rot1, dtype=float)
    return worst, wrist


def move_joints(tr: Tracker, q_goal: np.ndarray, *, phase: str, speed: float = 0.8,
                settle_max: int = 10) -> Iterator[Command]:
    """Joint-space move (smooth profile) to q_goal at <= `speed` rad/s on the farthest joint."""
    q_goal = np.asarray(q_goal, dtype=float)
    q_start = tr.q_ref.copy()
    span = float(np.max(np.abs(q_goal - q_start)))
    path = tr.arm.flange(q_start)
    flange_len = 0.0
    for k in range(1, 21):
        p = tr.arm.flange(q_start + k / 20 * (q_goal - q_start))
        flange_len += float(np.linalg.norm(p - path))
        path = p
    n = max(1, math.ceil(PEAK * max(span / speed, flange_len / FLANGE_SPEED) / DT))
    for k in range(1, n + 1):
        q = q_start + _profile(k / n) * (q_goal - q_start)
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
