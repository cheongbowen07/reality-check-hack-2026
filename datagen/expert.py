"""Privileged scripted expert for the Reality Check fastener tasks.

It reads the true part and seat poses straight from the engine (which a judged policy cannot do),
plans grasps and placements, solves IK on a copy of the sim's own MuJoCo model, and emits the same
20 Hz `JointDelta` actions a policy sends. Episodes it solves become training demonstrations.

    expert = Expert(env)      # env: rc_engine.tasks.tabletop.TabletopEnv
    expert.reset()            # right after env.reset(seed, options)
    action = expert.act()     # JointDelta, or None when finished
    expert.failed, expert.reason

Strategies (by part and start pose):
    bolt lying      top-down grasp across the shank; tray: lay it along the tray; hole: grasp tilted
                    toward the head, swing it head-up, drop the shank into the hole
    bolt standing   (on its head, shank up) grasp the shank from above; tray: stand it in the tray;
    / leaning       hole: put it down lying, then as above
    nut flat        grasp across two flats; pocket: turn the flats onto the pocket's, lower, release
    nut on edge     grasp across its faces; tray: drop it in; pocket: put it down flat first
    washer          grasp across its rim; tray: drop it in; hole: lay it on the top face over the hole
"""
from __future__ import annotations

import math
import zlib
from typing import Iterator

import mujoco
import numpy as np

from dataclasses import dataclass


@dataclass(frozen=True)
class JointDelta:
    """Same fields as rc_engine.schema.JointDelta (the engine reads them by name), so the expert runs
    without the engine (inside the judged policy, where rc_engine is not installed)."""
    values: tuple
    gripper: float


class Sync:
    """Yielded where the expert needs a fresh observation before going on. The data generator skips
    these; a policy ends its action chunk there so the next call brings new proprio/images."""


SYNC = Sync()

DT = 0.05
STEP_CLAMP = 0.05
STEP_LIMIT = 0.045  # what we plan for, below the engine's clamp
DOWN = np.array([0.0, 0.0, -1.0])
UP = np.array([0.0, 0.0, 1.0])
TRANSIT_Z = 0.30  # TCP height for moves across the cell (fixture top is 0.115)
TABLE_CLEAR = 0.003

# Gripper command -> inner pad gap and how far the pad tips / pad tops sit below the TCP along the
# approach (measured on the sim's 2F-140; the four-bar pushes the pads out as they close).
_CMD = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_GAP = np.array([-0.0006, -0.0004, 0.0107, 0.0265, 0.0421, 0.0574, 0.0725, 0.1011, 0.1272])
_TIP = np.array([0.1381, 0.1381, 0.1379, 0.1371, 0.1357, 0.1337, 0.1310, 0.1239, 0.1146])
PAD_HALF_X = 0.0135  # pad half width across the fingers' plane (site x)
PAD_DEPTH = 0.065  # pad length along the approach


def cmd_for_gap(gap: float) -> float:
    return float(np.clip(np.interp(gap, _GAP[1:], _CMD[1:]), 0.0, 1.0))


def tip_for_gap(gap: float) -> float:
    return float(np.interp(gap, _GAP[1:], _TIP[1:]))


class ExpertFail(Exception):
    pass


# ----------------------------------------------------------------------------- rotations

def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ExpertFail("degenerate direction")
    return v / n


def rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    k = unit(np.asarray(axis, float))
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def topdown(finger: np.ndarray) -> np.ndarray:
    """Site rotation with the approach straight down and the fingers opening along `finger`."""
    y = unit(np.array([finger[0], finger[1], 0.0]))
    z = DOWN
    return np.column_stack([np.cross(y, z), y, z])


def mat_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def quat_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking R to R_target."""
    qt, qc, qi, qe = mat_quat(R_target), mat_quat(R), np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(qi, qc)
    mujoco.mju_mulQuat(qe, qt, qi)
    if qe[0] < 0:
        qe = -qe
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, qe, 1.0)
    return v


def rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.linalg.norm(rot_err(R1, R2)))


def slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    v = rot_err(R1, R0)
    ang = float(np.linalg.norm(v))
    if ang < 1e-9:
        return R1.copy()
    return rot_axis(v, ang * s) @ R0


def min_jerk(s: float) -> float:
    return s * s * s * (10 - 15 * s + 6 * s * s)


def yaw_of(v: np.ndarray) -> float:
    return math.atan2(v[1], v[0])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------- IK

class IK:
    """Damped least squares on the TCP site of a private copy of the sim model."""

    def __init__(self, model: mujoco.MjModel, site: int) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = site
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.lo = model.actuator_ctrlrange[:6, 0].copy()
        self.hi = model.actuator_ctrlrange[:6, 1].copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0: np.ndarray, pos: np.ndarray, R: np.ndarray, iters: int = 80,
              pos_tol: float = 3e-4, rot_tol: float = 3e-3) -> tuple[np.ndarray, bool]:
        q = np.array(q0, float)
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            eo = rot_err(R, Rc)
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(eo) < rot_tol:
                return q, True
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            J = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            e = np.concatenate([ep, 0.5 * eo])
            Jw = J.copy()
            Jw[3:] *= 0.5
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-4 * np.eye(6), e)
            peak = float(np.abs(dq).max())
            if peak > 0.25:
                dq *= 0.25 / peak
            q = np.clip(q + dq, self.lo, self.hi)
        p, Rc = self.fk(q)
        ok = np.linalg.norm(pos - p) < 3 * pos_tol and np.linalg.norm(rot_err(R, Rc)) < 3 * rot_tol
        return q, bool(ok)


# ----------------------------------------------------------------------------- expert

class Expert:
    def __init__(self, env, rng: np.random.Generator | None = None, speed: float = 1.0,
                 vary: bool = True) -> None:
        self.env = env
        self.rng = rng if rng is not None else np.random.default_rng()
        self.base_speed = speed
        self.speed = speed
        # vary: per-episode speed (0.85-1.25x) and a few cm of noise on hover points, which the
        # expert then corrects from, so demos are not one fixed path per layout.
        self.vary = vary
        self.ik: IK | None = None
        self.failed = False
        self.reason = ""
        self.done = False

    # ------------------------------------------------------------------ driver

    def reset(self) -> None:
        env = self.env
        if self.ik is None or self.ik.m is not env.model:  # variants swap models on reset
            self.ik = IK(env.model, env.tip)
        self.q = np.array(env.target, float)
        self.grip = 1.0
        self.carry = 1.0  # speed factor while holding a part (slower for fragile grasps)
        self.failed, self.reason, self.done = False, "", False
        if self.vary:
            # Seeded from the episode so a given (task, seed) replays identically.
            ep = getattr(env, "episode", None)
            self.rng = np.random.default_rng(zlib.crc32(f"{env.task.task_id}:{getattr(ep, 'seed', 0)}".encode()))
            self.speed = self.base_speed * float(self.rng.uniform(0.85, 1.25))
        self._gen = self._script()

    def start_recovery(self) -> None:
        """After a failure: let go, lift, go home, then stop (the caller re-observes and re-plans)."""
        self.failed, self.reason, self.done = False, "", False
        self.carry = 1.0
        self._gen = self._recover()

    def _recover(self) -> Iterator[JointDelta]:
        yield from self._set_grip(1.0, steps=10)
        p, R = self.tcp()
        try:
            yield from self._move(np.array([p[0], p[1], max(p[2], 0.25)]), R, speed=0.2)
        except ExpertFail:
            pass
        home = getattr(self.env, "home_q", None)
        if home is not None:
            yield from self._move_joints(np.asarray(home, float))
        yield from self._hold(6)
        yield SYNC

    def act(self, sync: bool = False) -> JointDelta | Sync | None:
        """Next action; None when finished. With sync=True, Sync markers are returned too."""
        if self.done:
            return None
        try:
            while True:
                item = next(self._gen)
                if sync or not isinstance(item, Sync):
                    return item
        except StopIteration:
            self.done = True
        except ExpertFail as exc:
            self.failed, self.reason, self.done = True, str(exc), True
        return None

    # ------------------------------------------------------------------ low-level motion

    def _cmd(self, q: np.ndarray) -> JointDelta:
        delta = np.clip(np.asarray(q) - self.env.target, -STEP_CLAMP, STEP_CLAMP)
        self.q = np.array(q, float)
        return JointDelta(tuple(float(x) for x in delta), float(self.grip))

    def _hold(self, steps: int) -> Iterator[JointDelta]:
        for _ in range(steps):
            yield self._cmd(self.q)

    def _settle(self, tol: float = 0.004, max_steps: int = 25) -> Iterator[JointDelta]:
        d = self.env.data
        for i in range(max_steps):
            if i % 4 == 0:
                yield SYNC
            if np.abs(d.qpos[:6] - self.q).max() < tol and np.abs(d.qvel[:6]).max() < 0.05:
                return
            yield self._cmd(self.q)

    def _set_grip(self, value: float, steps: int = 12) -> Iterator[JointDelta]:
        self.grip = float(np.clip(value, 0.0, 1.0))
        yield from self._hold(steps)

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        """Commanded TCP pose (forward kinematics of the commanded joint target)."""
        return self.ik.fk(self.q)

    def _move(self, pos: np.ndarray, R: np.ndarray, speed: float = 0.30, wspeed: float = 1.5,
              min_steps: int = 2, fine: bool = False) -> Iterator[JointDelta]:
        """Straight-line TCP move with min-jerk timing; each step is solved from the last.
        `fine` moves (approach, grasp, lift, release) ignore the per-episode speed factor."""
        factor = (self.base_speed if fine else self.speed) * self.carry
        speed *= factor
        wspeed *= factor
        p0, R0 = self.tcp()
        pos = np.asarray(pos, float)
        dist = float(np.linalg.norm(pos - p0))
        ang = rot_angle(R, R0)
        n = max(min_steps, int(math.ceil(dist / (speed * DT))), int(math.ceil(ang / (wspeed * DT))))
        qs = []
        q = self.q
        for i in range(1, n + 1):
            s = min_jerk(i / n)
            q, ok = self.ik.solve(q, p0 + s * (pos - p0), slerp(R0, R, s))
            if not ok:
                raise ExpertFail(f"IK failed moving to {np.round(pos, 3)}")
            qs.append(q)
        prev = self.q
        for q in qs:
            jump = float(np.abs(q - prev).max())
            sub = max(1, int(math.ceil(jump / STEP_LIMIT)))
            for k in range(1, sub + 1):
                yield self._cmd(prev + (q - prev) * k / sub)
            prev = q

    def _move_joints(self, q_goal: np.ndarray, peak: float = 0.035) -> Iterator[JointDelta]:
        """Joint-space move with min-jerk timing (no IK; used to go home)."""
        q0 = self.q.copy()
        span = float(np.abs(q_goal - q0).max())
        n = max(2, int(math.ceil(1.9 * span / peak)))
        for i in range(1, n + 1):
            yield self._cmd(q0 + (q_goal - q0) * min_jerk(i / n))

    def _hover_noise(self) -> np.ndarray:
        n = self.rng.normal(0.0, [0.012, 0.012, 0.010])
        return np.clip(n, [-0.025, -0.025, 0.0], [0.025, 0.025, 0.025])

    def _transit(self, pos: np.ndarray, R: np.ndarray, z: float = TRANSIT_Z) -> Iterator[JointDelta]:
        """Up to transit height, across, down to `pos`."""
        p0, R0 = self.tcp()
        z = max(z, p0[2], pos[2])
        if p0[2] < z - 0.01:
            yield from self._move(np.array([p0[0], p0[1], z]), R0, speed=0.25)
        if rot_angle(R, R0) > 0.6:  # big reorientations happen in place, at height
            yield from self._move(np.array([p0[0], p0[1], z]), R, speed=0.25)
        yield from self._move(np.array([pos[0], pos[1], z]), R, speed=0.40)
        yield from self._move(pos, R, speed=0.20)

    # ------------------------------------------------------------------ geometry helpers

    def part(self, name: str):
        return self.env._parts[name].part

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.env.part_pose(name)

    def pad_lowest(self, p: np.ndarray, R: np.ndarray, gap: float) -> float:
        """Lowest world z of the pad boxes for a TCP pose and inner gap."""
        tip = tip_for_gap(gap)
        low = math.inf
        for sx in (-PAD_HALF_X, PAD_HALF_X):
            for sy in (-0.5 * gap - 0.008, 0.5 * gap + 0.008):
                for sz in (tip - PAD_DEPTH, tip):
                    low = min(low, float(p[2] + R[2] @ np.array([sx, sy, sz])))
        return low

    def grasp_tcp(self, centre: np.ndarray, R: np.ndarray, gap: float, depth: float = 0.016,
                  floor: float = TABLE_CLEAR) -> np.ndarray:
        """TCP position putting the object centre `depth` short of the pad tips, raised clear of the table."""
        p = centre - R[:, 2] * (tip_for_gap(gap) - depth)
        low = self.pad_lowest(p, R, gap)
        if low < floor:
            p = p + UP * (floor - low)
        return p

    def finger_choice(self, finger: np.ndarray) -> np.ndarray:
        """Of ±finger, the one closer to the current finger direction (less wrist-3 travel)."""
        _, R = self.tcp()
        return finger if float(R[:, 1] @ finger) >= 0 else -finger

    # ------------------------------------------------------------------ pick / place

    def _pick(self, name: str, R: np.ndarray, centre: np.ndarray, width: float,
              depth: float = 0.016, approach: float = 0.07, floor: float = TABLE_CLEAR,
              carry: float = 1.0) -> Iterator[JointDelta]:
        gap = min(0.125, width + 0.035)
        p = self.grasp_tcp(centre, R, width, depth, floor=floor)
        pre = p - R[:, 2] * approach
        self.grip = max(self.grip, cmd_for_gap(gap))
        if self.vary:  # arrive a little off, then correct at height before the straight descent
            yield from self._transit(pre + self._hover_noise(), R)
            yield from self._move(pre, R, speed=0.10, fine=True)
        else:
            yield from self._transit(pre, R)
        refine = getattr(self.env, "refine_part", None)
        if refine is not None:  # look again from just above with the wrist camera
            yield from self._hold(3)
            yield SYNC
            p0, R0 = self.pose(name)
            if refine(name):
                p1, R1 = self.pose(name)
                centre, R = _rigid_correct(centre, R, p0, R0, p1, R1, self.part(name).shape)
                p = self.grasp_tcp(centre, R, width, depth, floor=floor)
                yield from self._move(p - R[:, 2] * approach, R, speed=0.10, fine=True)
        yield from self._set_grip(cmd_for_gap(gap), steps=2)
        yield from self._move(p, R, speed=0.12, fine=True)
        yield from self._settle()
        z0 = self.pose(name)[0][2]
        yield from self._set_grip(0.0, steps=14)
        yield SYNC
        hook = getattr(self.env, "on_grasp", None)
        if hook is not None:
            hook(name, width)  # a policy-side world attaches its pose estimate to the gripper
        self.carry = carry
        yield from self._move(p + UP * 0.10, R, speed=0.15, fine=True)
        yield from self._hold(3)
        yield SYNC
        check = getattr(self.env, "grasp_ok", None)
        if check is not None:
            if not check(name, width):
                raise ExpertFail(f"grasp of {name} missed")
        elif self.pose(name)[0][2] - z0 < 0.06:
            raise ExpertFail(f"grasp of {name} slipped")

    def _place(self, name: str, p_part: np.ndarray, R_part: np.ndarray, above: float = 0.06,
               release_gap: float | None = None, retreat: float = 0.08,
               face_outward: bool = False, on_fixture: bool = True) -> Iterator[JointDelta]:
        """Move so the held part reaches (p_part, R_part), release, back off along the approach."""
        p_tcp, R_tcp = self.tcp()
        pp, Rp = self.pose(name)
        # In-hand transform from the live state (the commanded TCP matches the real one once settled).
        d = self.env.data
        p_site, R_site = d.site_xpos[self.env.tip].copy(), d.site_xmat[self.env.tip].reshape(3, 3).copy()
        R_in = R_site.T @ Rp
        o_in = R_site.T @ (pp - p_site)
        R_t = R_part @ R_in.T
        if face_outward:
            # The part is symmetric about the vertical, so the whole pose may spin about it. Try
            # headings for the tool, pointing back toward the robot first (the wrist then stays
            # well out, away from the elbow limit), and keep the first one IK can reach.
            a = R_t[:, 2]
            if math.hypot(a[0], a[1]) > 0.1:
                base = wrap(yaw_of(p_part) + math.pi - yaw_of(a))
                for off in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                    R_try = rot_axis(UP, base + math.radians(off)) @ R_part
                    Rt_try = R_try @ R_in.T
                    pt_try = p_part - Rt_try @ o_in
                    if all(self._reachable(x, Rt_try) for x in (
                            pt_try, pt_try + UP * above, np.array([pt_try[0], pt_try[1], TRANSIT_Z]))):
                        R_part, R_t = R_try, Rt_try
                        break
                else:
                    raise ExpertFail("no reachable heading for the placement")
        p_t = p_part - R_t @ o_in
        hover = p_t + UP * above
        if self.vary:
            yield from self._transit(hover + self._hover_noise(), R_t)
            yield from self._move(hover, R_t, speed=0.10, fine=True)
        else:
            yield from self._transit(hover, R_t)
        refine = getattr(self.env, "refine_fixture", None)
        if refine is not None and on_fixture:  # look at the seat from just above, correct the target
            yield from self._hold(3)
            yield SYNC
            res = refine()
            if res:
                (fx0, fy0, fyaw0), (fx1, fy1, fyaw1) = res
                dyaw = float(np.clip(wrap(fyaw1 - fyaw0), -0.35, 0.35))
                Rz = rot_axis(UP, dyaw)
                off = np.array([p_part[0] - fx0, p_part[1] - fy0, 0.0])
                shift = Rz @ off - off + np.array([fx1 - fx0, fy1 - fy0, 0.0])
                if np.linalg.norm(shift) < 0.03:
                    p_part, R_part = p_part + shift, Rz @ R_part
                    R_t = R_part @ R_in.T
                    p_t = p_part - R_t @ o_in
                    yield from self._move(p_t + UP * above, R_t, speed=0.10, fine=True)
        yield from self._move(p_t, R_t, speed=0.08, fine=True)
        yield from self._settle(max_steps=12)
        gap = release_gap if release_gap is not None else 0.125
        yield from self._set_grip(cmd_for_gap(gap), steps=10)
        hook = getattr(self.env, "on_release", None)
        if hook is not None:
            hook(name, p_part, R_part)  # where the part should now be
        self.carry = 1.0
        yield from self._move(p_t - R_t[:, 2] * retreat, R_t, speed=0.12, fine=True)

    def _reachable(self, p: np.ndarray, R: np.ndarray) -> bool:
        _, ok = self.ik.solve(self.q, p, R, iters=200)
        return ok

    def _yaw_to(self, R: np.ndarray, yaw: float) -> np.ndarray:
        return rot_axis(UP, yaw) @ R

    # ------------------------------------------------------------------ script

    def _script(self) -> Iterator[JointDelta]:
        env = self.env
        slots = env._tray_slots()
        goals = list(env.task.goals)
        for goal in goals:
            yield from self._achieve(goal, *slots.get(goal.part, (0, 1)))
        p, R = self.tcp()
        yield from self._move(np.array([p[0], p[1], max(p[2], 0.32)]), R, speed=0.25)
        yield from self._hold(40)  # the env ends the episode once the success hold is met

    def _achieve(self, goal, slot: int, slots: int) -> Iterator[JointDelta]:
        name = goal.part
        part = self.part(name)
        seat = self.env.seats.get(goal.seat) if goal.seat else None
        if seat is None:
            if goal.on and part.shape == "washer":
                yield from self._washer_onto_bolt(name, goal.on)
                return
            raise ExpertFail("goal without a seat that is not a washer on a bolt")
        pos, rot = self.pose(name)
        if part.shape == "bolt":
            axis = rot[:, 0]
            if abs(axis[2]) < 0.6:
                state = "lying"
            elif axis[2] < 0:
                state = "head_down"
            else:
                state = "head_up"
            if seat.kind == "tray":
                if state != "lying":
                    yield from self._bolt_upright_to_tray(name, goal, slot, slots)
                elif goal.pose == "standing":
                    yield from self._bolt_lying_to_standing(name, goal, slot, slots)
                else:
                    yield from self._bolt_lying_to_tray(name, goal, slot, slots)
            elif seat.kind == "hole_vertical":
                if state != "lying":
                    yield from self._topple_bolt(name)
                    pos, rot = self.pose(name)
                    if abs(rot[2, 0]) > 0.6:
                        raise ExpertFail("bolt did not fall over")
                yield from self._bolt_to_hole(name, seat)
            else:
                raise ExpertFail(f"bolt to {seat.kind}")
        elif part.shape == "nut":
            flat = abs(rot[2, 2]) > 0.8
            if seat.kind == "tray":
                yield from (self._flat_to_tray(name, goal, slot, slots) if flat else self._nut_edge_to_tray(name, goal, slot, slots))
            elif seat.kind == "hex_pocket":
                if not flat:
                    yield from self._topple_nut(name)
                    if abs(self.pose(name)[1][2, 2]) < 0.8:
                        raise ExpertFail("nut did not fall flat")
                yield from self._nut_to_pocket(name, seat)
            else:
                raise ExpertFail(f"nut to {seat.kind}")
        else:  # washer
            if seat.kind == "tray":
                yield from self._flat_to_tray(name, goal, slot, slots)
            elif seat.kind == "hole_vertical":
                yield from self._washer_to_hole(name, seat)
            else:
                raise ExpertFail(f"washer to {seat.kind}")

    # ------------------------------------------------------------------ strategies

    def _tray_target(self, goal, slot: int, slots: int) -> tuple[np.ndarray, np.ndarray]:
        return self.env.seated_pose(goal, slot, slots)

    def _bolt_lying_grasp(self, name: str, tilt: float = 0.0, toward_head: float = 0.0):
        """Grasp across the shank. `tilt` leans the approach toward the tip by that angle (in the
        vertical plane of the bolt), `toward_head` slides the grasp toward the head (0 = near the
        centre of mass, 1 = just under the head)."""
        part = self.part(name)
        pos, rot = self.pose(name)
        h = rot[:, 0]  # head direction
        h_flat = unit(np.array([h[0], h[1], 0.0]))
        com_x = float(np.clip(0.012 * part.length / 0.1, part.tip_x + 0.02, part.under_head_x - 0.016))
        x_near_head = part.under_head_x - PAD_HALF_X - 0.004
        gx = com_x + toward_head * (x_near_head - com_x)
        centre = pos + h * gx
        finger = self.finger_choice(unit(np.cross(UP, h_flat)))
        R = topdown(finger)
        if tilt:
            k = unit(np.cross(h_flat, UP))
            R = rot_axis(k, -tilt) @ R
        return R, centre, part.diameter

    def _bolt_lying_to_tray(self, name, goal, slot, slots):
        R, centre, width = self._bolt_lying_grasp(name)
        yield from self._pick(name, R, centre, width)
        seat = self.env.seats[goal.seat]
        p_goal, q_goal = self._tray_target(goal, slot, slots)
        # Keep the bolt's own roll, turn its axis onto the tray's long side (either way round).
        _, Rp = self.pose(name)
        target_axis = quat_mat(q_goal)[:, 0]
        h = Rp[:, 0]
        yaw = wrap(yaw_of(target_axis) - yaw_of(h))
        if abs(yaw) > math.pi / 2:
            yaw = wrap(yaw + math.pi)
        R_part = rot_axis(UP, yaw) @ Rp
        p_part = np.array([p_goal[0], p_goal[1], Rp_z_for_drop(self.part(name), seat)])
        yield from self._place(name, p_part, R_part)

    def _bolt_head_down_grasp(self, name: str):
        """A bolt on its head, standing or leaning on the fixture: straight-down approach, fingers
        across the lean plane (parallel to the wall it leans on), pad tips just above the head, so
        most of the shank sits between the pads and the pads stay clear of the wall."""
        part = self.part(name)
        pos, rot = self.pose(name)
        h = rot[:, 0]  # points at the head, i.e. downward here
        lean = np.array([-h[0], -h[1], 0.0])  # horizontal direction from head toward tip
        if np.linalg.norm(lean) > 0.05:
            finger = self.finger_choice(unit(np.cross(UP, unit(lean))))
        else:
            _, R0 = self.tcp()
            finger = R0[:, 1]
        R = topdown(finger)
        under = pos + h * part.under_head_x  # bearing face centre (top of the head here)
        pad_tip_z = under[2] + 0.006
        z_mid = pad_tip_z + 0.022
        # Point on the shank axis at height z_mid.
        tipp = pos + h * part.tip_x
        s = float(np.clip((z_mid - under[2]) / max(tipp[2] - under[2], 1e-6), 0.0, 1.0))
        axis_pt = under + s * (tipp - under)
        p = np.array([axis_pt[0], axis_pt[1], pad_tip_z + tip_for_gap(part.diameter)])
        return R, p, part.diameter

    def _pick_at(self, name: str, R: np.ndarray, p: np.ndarray, width: float,
                 approach: float = 0.07) -> Iterator[JointDelta]:
        """Like _pick, but with the grasp TCP position given directly."""
        centre = p + R[:, 2] * (tip_for_gap(width) - 0.016)
        yield from self._pick(name, R, centre, width, depth=0.016, approach=approach)

    def _bolt_upright_to_tray(self, name, goal, slot, slots):
        """On its head (standing or leaning): grasp low on the shank, stand it on its head in the tray."""
        part = self.part(name)
        R, p, width = self._bolt_head_down_grasp(name)
        yield from self._pick_at(name, R, p, width)
        seat = self.env.seats[goal.seat]
        # Stand it on its head in the tray: axis straight down, at its tray slot.
        p_goal, _ = self._tray_target(goal, slot, slots)
        _, Rp = self.pose(name)
        R_part = rot_axis(*_align(Rp[:, 0], DOWN)) @ Rp
        z = seat.floor_z + 0.5 * (part.length + part.head_height) + 0.008
        yield from self._place(name, np.array([p_goal[0], p_goal[1], z]), R_part)

    def _flat_to_tray(self, name, goal, slot, slots):
        """A flat nut or washer: grasp across flats / rim, drop it in its tray slot."""
        part = self.part(name)
        pos, rot = self.pose(name)
        if part.shape == "nut":
            finger = self.finger_choice(unit(np.array([rot[0, 0], rot[1, 0], 0.0])))
            width = part.across_flats
        else:
            _, R0 = self.tcp()
            finger = R0[:, 1]
            width = part.outer_diameter
        R = topdown(finger)
        if part.shape == "washer":
            yield from self._pick(name, R, pos, width, depth=0.010, floor=0.0015, carry=1.0)
        else:
            yield from self._pick(name, R, pos, width, depth=0.010)
        seat = self.env.seats[goal.seat]
        p_goal, _ = self._tray_target(goal, slot, slots)
        _, Rp = self.pose(name)
        if part.shape == "washer":  # a rim grip creeps; let it drop flat from a few cm, the walls hold it
            z = seat.floor_z + 0.04
            yield from self._place(name, np.array([p_goal[0], p_goal[1], z]), Rp, above=0.03)
        else:
            z = seat.floor_z + 0.5 * max(part.thickness, 0.004) + 0.012
            yield from self._place(name, np.array([p_goal[0], p_goal[1], z]), Rp)

    def _nut_edge_to_tray(self, name, goal, slot, slots):
        part = self.part(name)
        pos, rot = self.pose(name)
        finger = self.finger_choice(unit(np.array([rot[0, 2], rot[1, 2], 0.0])))
        R = topdown(finger)
        yield from self._pick(name, R, pos, part.thickness, depth=0.012)
        seat = self.env.seats[goal.seat]
        p_goal, _ = self._tray_target(goal, slot, slots)
        _, Rp = self.pose(name)
        z = seat.floor_z + 0.5 * part.across_flats + 0.012
        yield from self._place(name, np.array([p_goal[0], p_goal[1], z]), Rp)

    def _nut_to_pocket(self, name, seat):
        part = self.part(name)
        pos, rot = self.pose(name)
        finger = self.finger_choice(unit(np.array([rot[0, 0], rot[1, 0], 0.0])))
        R = topdown(finger)
        depth_in_pocket = seat.top_z - seat.floor_z
        # Hold it by its top so the pads stay above the fixture's top face once the nut is seated.
        bottom = pos[2] - 0.5 * part.thickness
        pad_tip_z = bottom + depth_in_pocket + 0.006
        p = self.grasp_tcp(pos, R, part.across_flats)
        p[2] = max(p[2], pad_tip_z + tip_for_gap(part.across_flats))
        centre_depth = tip_for_gap(part.across_flats) - (p[2] - pos[2])
        yield from self._pick(name, R, pos, part.across_flats, depth=centre_depth)
        _, Rp = self.pose(name)
        # Seated: flats on the pocket's (60° symmetry), centred, bottom just above the floor.
        _, q_seat = self.env.seated_pose(_Goal(name, seat.seat_id))
        target_x = quat_mat(q_seat)[:, 0]
        yaw = wrap(yaw_of(target_x) - yaw_of(Rp[:, 0]))
        yaw = (yaw + math.pi / 6) % (math.pi / 3) - math.pi / 6
        R_part = rot_axis(UP, yaw) @ Rp
        R_part = rot_axis(*_align(R_part[:, 2] * np.sign(R_part[2, 2]), UP)) @ R_part
        z = seat.floor_z + 0.5 * part.thickness + 0.003
        yield from self._place(name, np.array([seat.xy[0], seat.xy[1], z]), R_part, above=0.05)

    def _washer_to_hole(self, name, seat):
        part = self.part(name)
        pos, rot = self.pose(name)
        _, R0 = self.tcp()
        R = topdown(R0[:, 1])
        yield from self._pick(name, R, pos, part.outer_diameter, depth=0.008, floor=0.0015, carry=1.0)
        _, Rp = self.pose(name)
        R_part = rot_axis(*_align(Rp[:, 2] * np.sign(Rp[2, 2]), UP)) @ Rp
        z = seat.top_z + 0.5 * part.thickness + 0.004
        yield from self._place(name, np.array([seat.xy[0], seat.xy[1], z]), R_part, above=0.05)

    def _bolt_to_hole(self, name, seat, tilt: float = math.radians(15), toward_head: float = 0.0):
        part = self.part(name)
        R, centre, width = self._bolt_lying_grasp(name, tilt=tilt, toward_head=toward_head)
        yield from self._pick(name, R, centre, width)
        _, Rp = self.pose(name)
        R_part = rot_axis(*_align(Rp[:, 0], UP)) @ Rp
        # Shank tip just inside the hole's chamfer, then let go: it drops in and seats on its head.
        tip_depth = 0.010
        z = seat.top_z - tip_depth - part.tip_x
        yield from self._place(name, np.array([seat.xy[0], seat.xy[1], z]), R_part, above=0.05,
                               face_outward=True)

    def _bolt_lying_to_standing(self, name, goal, slot, slots, tilt: float = math.radians(15)):
        """Lying bolt to stand on its head in the tray: grasp tilted toward the head, swing head-down."""
        part = self.part(name)
        R, centre, width = self._bolt_lying_grasp(name, tilt=-tilt)
        yield from self._pick(name, R, centre, width)
        seat = self.env.seats[goal.seat]
        p_goal, _ = self._tray_target(goal, slot, slots)
        _, Rp = self.pose(name)
        R_part = rot_axis(*_align(Rp[:, 0], DOWN)) @ Rp
        z = seat.floor_z + 0.5 * (part.length + part.head_height) + 0.006
        yield from self._place(name, np.array([p_goal[0], p_goal[1], z]), R_part, above=0.05,
                               face_outward=True)

    def _washer_onto_bolt(self, name: str, bolt: str):
        """Washer around the shank of a bolt standing on its head: centre it over the shank top, let it
        slide down onto the head."""
        part = self.part(name)
        pos, rot = self.pose(name)
        _, R0 = self.tcp()
        R = topdown(R0[:, 1])
        yield from self._pick(name, R, pos, part.outer_diameter, depth=0.008, floor=0.0015)
        pts = self.env.bolt_points(bolt)
        top = pts["tip"] if pts["tip"][2] > pts["head"][2] else pts["head"]
        _, Rp = self.pose(name)
        R_part = rot_axis(*_align(Rp[:, 2] * np.sign(Rp[2, 2]), UP)) @ Rp
        z = top[2] + 0.5 * part.thickness + 0.008
        yield from self._place(name, np.array([top[0], top[1], z]), R_part, above=0.04, on_fixture=False)

    # ------------------------------------------------------------------ regrasps

    def _drop_tilted(self, name: str, R_part: np.ndarray, xy: np.ndarray, lowest_local, clear: float = 0.012):
        """Hold the part in orientation R_part over xy with its lowest point `clear` above the table,
        release (it falls over onto its side / flat), back off upward. `lowest_local(R_part)` gives
        how far the part reaches below its centre."""
        d = self.env.data
        pp, Rp = self.pose(name)
        p_site, R_site = d.site_xpos[self.env.tip].copy(), d.site_xmat[self.env.tip].reshape(3, 3).copy()
        R_in, o_in = R_site.T @ Rp, R_site.T @ (pp - p_site)
        z = lowest_local(R_part) + clear
        R_t = R_part @ R_in.T
        p_part = np.array([xy[0], xy[1], z])
        p_t = p_part - R_t @ o_in
        low = self.pad_lowest(p_t, R_t, 0.03)
        if low < 0.006:
            p_part[2] += 0.006 - low
        yield from self._place(name, p_part, R_part, above=0.05, retreat=0.06, on_fixture=False)
        p, R = self.tcp()
        yield from self._move(np.array([p[0], p[1], max(p[2], 0.20)]), R, speed=0.25)
        yield from self._hold(10)
        yield from self._reobserve(name)

    def _reobserve(self, name: str):
        """Where did the part land? The simulator knows; a policy-side world looks again: the arm
        goes to its home pose (out of the side cameras' way), then the world re-estimates the part."""
        hook = getattr(self.env, "reobserve", None)
        if hook is None:
            return
        home = getattr(self.env, "home_q", None)
        if home is not None:
            p, R = self.tcp()
            yield from self._move(np.array([p[0], p[1], max(p[2], 0.22)]), R, speed=0.2)
            yield from self._move_joints(np.asarray(home, float))
        yield from self._hold(4)
        yield SYNC
        if not hook(name):
            raise ExpertFail(f"lost track of {name} after putting it down")

    def _topple_bolt(self, name: str):
        """A bolt on its head (standing or leaning): grasp low on the shank, tilt it 60 degrees and let
        go just above the table so it falls onto its side."""
        part = self.part(name)
        start = self.pose(name)[0][:2].copy()
        R, p, width = self._bolt_head_down_grasp(name)
        yield from self._pick_at(name, R, p, width)
        _, Rp = self.pose(name)
        R_up = rot_axis(*_align(Rp[:, 0], DOWN)) @ Rp  # straighten first (head down)
        _, Rt = self.tcp()
        # Drop back where it started, a little away from the fixture side it may have leaned on.
        away = start - np.array([self.env.fixture_pose.x, self.env.fixture_pose.y])
        xy = start + 0.03 * unit(away)
        best = None
        for sign in (1.0, -1.0):
            R_part = rot_axis(Rt[:, 1], sign * math.radians(60)) @ R_up
            best = R_part
            def lowest(Rq, part=part):
                h = Rq[:, 0]
                head = h * part.head_local_x
                tip = h * part.tip_x
                return max(-head[2] + part.across_flats / math.sqrt(3) * math.sqrt(max(0.0, 1 - h[2] ** 2)),
                           -tip[2] + 0.5 * part.diameter)
            try:
                yield from self._drop_tilted(name, R_part, xy, lowest)
                return
            except ExpertFail:
                if sign < 0:
                    raise
                continue

    def _topple_nut(self, name: str):
        """A nut on its edge: grasp across its faces, tilt it 60 degrees, let go so it falls flat."""
        part = self.part(name)
        pos, rot = self.pose(name)
        start = pos[:2].copy()
        finger = self.finger_choice(unit(np.array([rot[0, 2], rot[1, 2], 0.0])))
        R = topdown(finger)
        yield from self._pick(name, R, pos, part.thickness, depth=0.012)
        _, Rp = self.pose(name)
        _, Rt = self.tcp()
        R_part = rot_axis(Rt[:, 0], math.radians(60)) @ Rp
        def lowest(Rq, part=part):
            a = Rq[:, 2]
            return 0.5 * part.thickness * abs(a[2]) + part.across_flats / math.sqrt(3) * math.sqrt(max(0.0, 1 - a[2] ** 2))
        yield from self._drop_tilted(name, R_part, start, lowest)


def _rigid_correct(centre, R, p0, R0, p1, R1, shape: str):
    """Move a planned grasp (centre, R) with the part from pose (p0, R0) to its refined pose
    (p1, R1): a translation (<= 3 cm) and a yaw about vertical (<= 20 deg) from the part's main axis."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    if np.linalg.norm(d[:2]) > 0.03:
        return centre, R
    dyaw = 0.0
    if shape in ("bolt", "nut"):
        a0, a1 = R0[:, 0], R1[:, 0]
        if math.hypot(a0[0], a0[1]) > 0.3 and math.hypot(a1[0], a1[1]) > 0.3:
            dyaw = wrap(yaw_of(a1) - yaw_of(a0))
            period = math.pi / 3 if shape == "nut" else math.pi
            dyaw = (dyaw + period / 2) % period - period / 2
            if abs(dyaw) > math.radians(20):
                dyaw = 0.0
    Rz = rot_axis(UP, dyaw)
    c = np.asarray(centre, float)
    new_c = Rz @ (c - p0) + p0 + np.array([d[0], d[1], d[2]])
    return new_c, Rz @ R


def _align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis and angle of the smallest rotation taking direction a onto direction b."""
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    ang = math.atan2(s, float(a @ b))
    if s < 1e-9:
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return perp, ang
    return c, ang


def Rp_z_for_drop(part, seat) -> float:
    return seat.floor_z + part.lying_radius + 0.015


class _Goal:
    """Minimal stand-in for tabletop.Goal when asking seated_pose about a seat."""

    def __init__(self, part: str, seat: str) -> None:
        self.part, self.seat, self.on, self.pose = part, seat, "", ""
