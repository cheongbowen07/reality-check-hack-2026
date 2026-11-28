"""Scripted expert for the Reality Check public tasks.

The expert runs in-process against the practice simulator (`rc_engine`) and reads the *true* part and seat
poses, which a judged policy never sees. Its use is to generate successful demonstrations to train on.

Run from the kit's engine folder so `rc_engine` imports:
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "<repo>/expert/scripted.py" --task bolt_to_tray --seeds 0-7
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import mujoco
import numpy as np

from rc_engine.schema import JointDelta
from rc_engine.embodiment import HOME_Q
from rc_engine.tasks.tabletop import TabletopEnv

NJ = 6
HOME = np.array(HOME_Q)
POSTURE_GAIN = 0.1           # pull toward the home posture, in the IK's null space
STEP_CLAMP = 0.05          # rad per 50 ms step, the engine's clamp
PINCH = 0.082              # pinch point below the gripperframe site, along its z (measured from the pads)
LEAN_DEPTHS = (0.075, 0.03, 0.06, 0.09)  # grasp depth down a leaning bolt's shank, one per attempt
PAD_FLOOR = 0.037           # lowest useful pinch height: the pad bottoms touch the table
ROT_RATE_HELD = 0.03        # rad per step when turning a part in the hand (faster flings it out)
RELEASE_ABOVE = 0.006       # let go of a bolt with its bearing face this far above its seated height
VMAX = 0.012               # m per step of the commanded pinch point (0.24 m/s)
OPEN, CLOSED = 1.0, 0.0


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def rot_down(yaw: float) -> np.ndarray:
    """Site frame with z pointing down and the finger-opening axis (site y) at `yaw` in the table plane."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


class Kinematics:
    """Damped least-squares IK for the pinch point and orientation, on a scratch copy of the model data."""

    def __init__(self, env: TabletopEnv) -> None:
        self.env, self.m = env, env.model
        self.d = mujoco.MjData(self.m)
        self.site = env.tip
        self.body = int(self.m.site_bodyid[self.site])

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:] = self.env.data.qpos
        self.d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)  # mj_jac needs the com-based quantities too
        R = self.d.site_xmat[self.site].reshape(3, 3).copy()
        return self.d.site_xpos[self.site] + R[:, 2] * PINCH, R

    def ik(self, q0: np.ndarray, p_des: np.ndarray, R_des: np.ndarray, iters: int = 30) -> np.ndarray:
        q = np.array(q0, dtype=float)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            e_p = p_des - p
            e_r = 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
                break
            mujoco.mj_jac(self.m, self.d, jacp, jacr, p, self.body)
            J = np.vstack([jacp[:, :NJ], jacr[:, :NJ]])
            e = np.concatenate([e_p, 0.5 * e_r])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = J_pinv @ e
            # Secondary task in the null space: stay near the home posture (elbow up, wrist off the table).
            dq += (np.eye(NJ) - J_pinv @ J) @ (POSTURE_GAIN * (HOME - q))
            q += np.clip(dq, -0.2, 0.2)
        return q


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def frame(z: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Rotation whose z is `z` and whose y is as close as possible to `y_hint`."""
    z = z / np.linalg.norm(z)
    y = y_hint - z * (y_hint @ z)
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def rot_step(R: np.ndarray, R_goal: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    """Rotate R toward R_goal by at most max_angle (radians); returns the new R and the remaining angle."""
    E = R_goal @ R.T
    angle = math.acos(float(np.clip((np.trace(E) - 1) / 2, -1, 1)))
    if angle < 1e-6:
        return R_goal.copy(), 0.0
    t = min(1.0, max_angle / angle)
    w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2 * math.sin(angle))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    a = t * angle
    step = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return step @ R, angle - a


def nearest_yaw(yaw: float, ref: float) -> float:
    """The yaw equal to `yaw` modulo pi (the gripper is symmetric) nearest `ref`."""
    return ref + wrap(2 * (yaw - ref)) / 2


class Expert:
    """Pick-and-place from Cartesian waypoints for the pinch point, re-planned from the live state when a
    grasp misses."""

    LIFT_Z = 0.22
    MAX_ATTEMPTS = 5

    def __init__(self, env: TabletopEnv) -> None:
        self.env = env
        self.kin = Kinematics(env)

    # ---------------------------------------------------------------- planning
    def grasp_for(self, name: str, ref_yaw: float, attempt: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
        """World pinch point, gripper rotation and grasp kind to pick up part `name`."""
        part = self.env.task.part(name).part
        if part.shape == "bolt":
            pts = self.env.bolt_points(name)
            axis = pts["axis"]  # toward the head
            if abs(axis[2]) > 0.7:  # standing on its head, or leaning: grasp the shank near the top end
                top = pts["tip"] if pts["tip"][2] > pts["head"][2] else pts["head"]
                down = pts["centre"] - top
                down /= np.linalg.norm(down)
                depth = LEAN_DEPTHS[attempt % len(LEAN_DEPTHS)] if down[2] >= -0.95 else 0.03
                depth = min(depth, max(0.012, (top[2] - PAD_FLOOR) / max(-down[2], 0.3)))  # short bolts: stay above the table
                g = top + down * depth
                if down[2] < -0.95:
                    return g, rot_down(ref_yaw), "vertical"
                # leaning: approach along the shank, fingers across it, horizontal
                y = np.cross(down, [0.0, 0.0, 1.0])
                return g, frame(down, y), "leaning"
            if getattr(self, "for_hole", False):
                # hold the head, so the shank sticks out to go into the hole once the wrist turns it upright
                g = pts["head"].copy()
                g[2] = max(g[2], PAD_FLOOR)  # a little higher: closing fingers dip and jam on the table
            else:
                g = pts["under_head"] + 0.35 * (pts["tip"] - pts["under_head"])
            g[2] = max(g[2], PAD_FLOOR)  # pads reach the table here; lower only jams the fingers
            yaw = nearest_yaw(math.atan2(axis[1], axis[0]) + math.pi / 2, ref_yaw)
            return g, rot_down(yaw), "lying"
        pos, R = self.env.part_pose(name)
        if part.shape == "washer":
            # Too thin to pinch from above: the finger housings reach the table first. Inside grip:
            # lower the closed fingers into the hole, then open them against its inner rim.
            return np.array([pos[0], pos[1], 0.028]), rot_down(ref_yaw), "inside"
        yaw = nearest_yaw(math.atan2(R[1, 0], R[0, 0]), ref_yaw)  # a nut: pinch across two flats
        return np.array([pos[0], pos[1], pos[2]]), rot_down(yaw), "flat"

    def needs_relay(self, name: str) -> bool:
        """True when part `name` must first be set down lying flat: a nut standing on a flat (we can only seat a
        nut held flat), or a bolt bound for a hole that leans or stands head-down."""
        part = self.env.task.part(name).part
        pos, R = self.env.part_pose(name)
        if part.shape == "nut":
            return abs(R[2, 2]) < 0.5
        if part.shape == "bolt" and getattr(self, "for_hole", False):
            return self.env.bolt_points(name)["axis"][2] < -0.3
        return False

    def relay(self, name: str, ref_yaw: float, attempt: int) -> bool:
        """Pick the part up as it stands, turn it a quarter (or most of one) in the air, and set it down lying
        flat beside where it was. Returns False when the episode ended."""
        env = self.env
        part = env.task.part(name).part
        pos, Rp = env.part_pose(name)
        if part.shape == "nut":
            yaw = nearest_yaw(math.atan2(Rp[1, 2], Rp[0, 2]), ref_yaw)  # pads on its two faces
            g, R_g = np.array([pos[0], pos[1], max(pos[2] + 0.008, PAD_FLOOR)]), rot_down(yaw)
            turn_axis, turn = 0, math.radians(65)  # about the hand's x: the nut's faces turn toward up/down
        else:
            # From straight above (a hand tilted along the shank runs into the fixture it leans on): pads
            # across the shank just below its top end.
            pts = env.bolt_points(name)
            top = pts["tip"] if pts["tip"][2] > pts["head"][2] else pts["head"]
            down = pts["centre"] - top
            down /= np.linalg.norm(down)
            g = top + down * (0.012 + 0.008 * attempt)
            g[2] = max(g[2], PAD_FLOOR)
            side = np.cross(down, [0.0, 0.0, 1.0])
            yaw = math.atan2(side[1], side[0]) if np.linalg.norm(side) > 0.1 else ref_yaw
            R_g = rot_down(nearest_yaw(yaw, ref_yaw))
            turn_axis, turn = 1, None  # about the finger axis, by whatever lays the shank flat
        approach = R_g[:, 2]
        self._go(np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], self.LIFT_Z)]), self.R, OPEN)
        self._go(g - approach * 0.10, R_g, OPEN)
        self._go(g, R_g, OPEN, hold=3)
        self._go(g, R_g, CLOSED, hold=15)
        z0 = pos[2]
        self._go(np.array([g[0], g[1], 0.16]), R_g, CLOSED)
        if env.part_pose(name)[0][2] < z0 + 0.04:
            self._go(self.cmd, self.R, OPEN, hold=5)
            return True  # missed; the caller plans again
        u = R_g[:, turn_axis]
        K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        best = None
        if turn is None:  # the bolt's tilt in the hand: turn until its shank is horizontal
            a = env.bolt_points(name)["axis"]
            cands = [math.radians(d) for d in range(-120, 121, 5)]
            def flat(ang):
                Q = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                return abs((Q @ a)[2])
            cands = sorted(cands, key=flat)[:2]
        else:
            cands = [turn, -turn]
        for ang in cands:  # whichever way keeps the hand reachable
            Q = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
            R2 = Q @ R_g
            q = self.kin.ik(env.target, self.cmd, R2, iters=60)
            p, _ = self.kin.fk(q)
            err = float(np.linalg.norm(p - self.cmd))
            if best is None or err < best[0]:
                best = (err, R2)
        self._go(self.cmd, best[1], CLOSED, hold=5, rot_rate=ROT_RATE_HELD)
        low = self.lowest_below_pinch(name)
        self._go(np.array([self.cmd[0], self.cmd[1], low + 0.012]), best[1], CLOSED, hold=3)
        self._go(self.cmd, best[1], OPEN, hold=15)
        self._go(np.array([self.cmd[0], self.cmd[1], self.LIFT_Z]), best[1], OPEN)
        self._go(self.cmd, rot_down(ref_yaw), OPEN, hold=10)
        return True

    def lowest_below_pinch(self, name: str) -> float:
        """How far the part's lowest point hangs below the pinch point right now."""
        part = self.env.task.part(name).part
        pinch, _ = self.kin.fk(self.env.data.qpos[:NJ])
        if part.shape == "bolt":
            pts = self.env.bolt_points(name)
            low = min(pts["tip"][2], pts["head"][2]) - 0.5 * part.across_flats * 0.5
        else:
            low = self.env.part_pose(name)[0][2] - 0.5 * part.thickness
        return float(pinch[2] - low)

    # ---------------------------------------------------------------- motion
    def move(self, target: np.ndarray, R_goal: np.ndarray, grip: float, hold: int = 0,
             rot_rate: float = 0.08) -> bool:
        """Drive the pinch point to `target` and the gripper to `R_goal`; False when the episode ended."""
        env = self.env
        while True:
            delta = target - self.cmd
            dist = float(np.linalg.norm(delta))
            self.cmd = target.copy() if dist <= VMAX else self.cmd + delta / dist * VMAX
            self.R, rest = rot_step(self.R, R_goal, rot_rate)
            q_des = self.kin.ik(env.target, self.cmd, self.R)
            dq = np.clip(q_des - env.target, -STEP_CLAMP, STEP_CLAMP)
            if not self._step(dq, grip):
                return False
            if dist <= VMAX and rest == 0.0 and np.abs(q_des - env.target).max() < 0.01:
                break
        for _ in range(hold):
            if not self._step(np.zeros(NJ), grip):
                return False
        if self.verbose:
            pp, _ = self.kin.fk(env.data.qpos[:NJ])
            print(f"  step={self.steps} cmd={self.cmd.round(3)} pinch={pp.round(3)} "
                  f"part={env.part_pose(self.name)[0].round(3)} grip={self.last.obs.gripper:.2f}")
        return True

    def _step(self, dq: np.ndarray, grip: float) -> bool:
        before = self.obs
        self.last = self.env.step(JointDelta(tuple(float(v) for v in dq), grip))
        self.obs = self.last.obs
        self.steps += 1
        if self.recorder is not None:  # (observation the action was chosen from, joint step sent, gripper)
            self.recorder(before, np.asarray(dq, dtype=float), grip)
        return not (self.last.done or self.steps >= self.max_steps)

    # ---------------------------------------------------------------- one episode
    def run(self, seed: int, max_steps: int = 1200, verbose: bool = False, recorder=None) -> dict:
        env = self.env
        self.obs = env.reset(seed)
        self.kin = Kinematics(env)  # a reset can swap in another scene (model and data) for this seed
        self.verbose, self.recorder, self.max_steps = verbose, recorder, max_steps
        self.steps, self.last = 0, None
        self.cmd, self.R = self.kin.fk(np.array(env.target))
        kinds = []
        try:
            for goal in env.task.goals:
                self.name = goal.part
                if not self.pick_and_place(goal, kinds):
                    break
            while self._step(np.zeros(NJ), self.free_g):  # hold still until success or time
                pass
        except _EpisodeOver:
            pass
        return self._summary(seed, "+".join(kinds), self.steps, self.last)

    def pick_and_place(self, goal, kinds: list[str]) -> bool:
        env, name = self.env, self.name
        ref_yaw = math.atan2(self.R[1, 1], self.R[0, 1])
        seat0 = env.seats.get(goal.seat) if goal.seat else None
        self.for_hole = seat0 is not None and seat0.kind == "hole_vertical"
        for attempt in range(self.MAX_ATTEMPTS):
            if self.needs_relay(name):
                kinds.append("relay")
                self.relay(name, ref_yaw, attempt)
                continue
            g_pos, R_g, kind = self.grasp_for(name, ref_yaw, attempt)
            kinds.append(kind)
            hold_g, self.free_g = (OPEN, CLOSED) if kind == "inside" else (CLOSED, OPEN)
            approach = R_g[:, 2]
            z0 = env.part_pose(name)[0][2]
            ok = (self.move(np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], self.LIFT_Z)]), self.R, self.free_g)
                  and self.move(g_pos - approach * 0.10 + [0, 0, 0.0], R_g, self.free_g)
                  and self.move(g_pos, R_g, self.free_g, hold=3)
                  and self.move(g_pos, R_g, hold_g, hold=15))
            ok = ok and self.move(np.array([g_pos[0], g_pos[1], self.LIFT_Z]), R_g, hold_g)
            if not ok:
                raise _EpisodeOver
            if env.part_pose(name)[0][2] > z0 + 0.04:
                break
            self.move(self.cmd, self.R, self.free_g, hold=5)  # missed: let go and re-plan from what we see now
        else:
            return False
        seat = env.seats.get(goal.seat) if goal.seat else None
        if seat is not None and seat.kind == "hole_vertical":
            return self.place_in_hole(goal, seat, R_g, hold_g)
        if seat is not None and seat.kind == "hex_pocket":
            return self.place_in_pocket(goal, seat, hold_g)
        seat_pos, _ = env.seated_pose(goal)
        if kind == "lying" and seat is not None:
            place_R = rot_down(nearest_yaw(seat.yaw, ref_yaw))  # bolt along the tray's long side
        else:
            place_R = rot_down(ref_yaw)
        above = np.array([seat_pos[0], seat_pos[1], self.LIFT_Z])
        if not self.move(above, place_R, hold_g, hold=5):
            raise _EpisodeOver
        floor = seat.floor_z if seat is not None else seat_pos[2]
        release_z = floor + self.lowest_below_pinch(name) + 0.012
        ok = (self.move(np.array([seat_pos[0], seat_pos[1], release_z]), place_R, hold_g, hold=3)
              and self.move(self.cmd, place_R, self.free_g, hold=12)
              and self.move(above, place_R, self.free_g))
        if not ok:
            raise _EpisodeOver
        return True

    def _go(self, *args, **kw) -> None:
        if not self.move(*args, **kw):
            raise _EpisodeOver

    def place_in_pocket(self, goal, seat, hold_g: float) -> bool:
        """Nut held across two flats: turn a flat to a pocket flat, centre over the pocket, drop it in."""
        env, name = self.env, self.name
        part = env.task.part(name).part
        cur = math.atan2(self.R[1, 1], self.R[0, 1])
        yaw = cur + wrap(6 * (seat.flat_normal_yaw - cur)) / 6  # the nearest of the six flat normals
        R = rot_down(yaw)
        hover = seat.top_z + 0.06
        self._go(np.array([seat.xy[0], seat.xy[1], max(self.LIFT_Z, hover)]), R, hold_g, hold=3)
        for _ in range(3):  # servo the nut's true centre onto the pocket axis
            err = np.array(seat.xy) - env.part_pose(name)[0][:2]
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=2)
        drop = seat.top_z + 0.004 + 0.5 * part.thickness  # nut bottom 4 mm above the top face
        nut_z = env.part_pose(name)[0][2]
        self._go(self.cmd + [0, 0, drop - nut_z], R, hold_g, hold=3)
        err = np.array(seat.xy) - env.part_pose(name)[0][:2]
        self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=2)
        self._go(self.cmd, R, self.free_g, hold=10)
        self._go(self.cmd + [0, 0, 0.10], R, self.free_g)
        return True

    def place_in_hole(self, goal, seat, R_g: np.ndarray, hold_g: float) -> bool:
        """Bolt held by its head: a slow quarter turn of the wrist makes it head-up, then the tip goes into
        the hole and the hand lets go just above the seat."""
        env, name = self.env, self.name
        axis = env.bolt_points(name)["axis"]  # toward the head
        low_pinch = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.09])  # roughly where we let go
        arm_bodies = [self.env.model.body(n).id for n in ("forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")]
        best = None
        for phi in np.radians(np.arange(-180, 180, 15)):
            # spin the wrist by phi first; each spin gives a different hand direction after the quarter turn
            Rz = np.array([[math.cos(phi), -math.sin(phi), 0], [math.sin(phi), math.cos(phi), 0], [0, 0, 1]])
            R1, a1 = Rz @ self.R, Rz @ axis
            y = R1[:, 1]
            K = np.array([[0, -y[2], y[1]], [y[2], 0, -y[0]], [-y[1], y[0], 0]])
            for ang in (math.pi / 2, -math.pi / 2):
                Q = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                if (Q @ a1)[2] < 0.9:
                    continue  # this turn would leave the head down
                R2 = Q @ R1
                q = self.kin.ik(env.target, low_pinch, R2, iters=60)
                p, Rr = self.kin.fk(q)
                if np.linalg.norm(p - low_pinch) > 0.005 or np.linalg.norm(Rr - R2) > 0.05:
                    continue  # out of reach
                clear = min(float(self.kin.d.xpos[b][2]) for b in arm_bodies)  # keep the arm off the table
                score = min(clear, 0.25) - 0.05 * float(np.abs(q - env.target).max())
                if best is None or score > best[0]:
                    best = (score, R2)
        if best is None:
            return False
        R = best[1]
        self._go(np.array([self.cmd[0], self.cmd[1], 0.30]), self.R, hold_g)
        self._go(np.array([seat.xy[0], seat.xy[1], 0.30]), R, hold_g, hold=5, rot_rate=ROT_RATE_HELD)
        for _ in range(3):  # the bolt can turn a little in the fingers: turn the wrist on until it is upright
            a = env.bolt_points(name)["axis"]
            y = R[:, 1]
            tilt = math.atan2(float(np.cross(a, [0.0, 0.0, 1.0]) @ y), float(a[2]))
            if abs(tilt) < 0.03:
                break
            K = np.array([[0, -y[2], y[1]], [y[2], 0, -y[0]], [-y[1], y[0], 0]])
            R = (np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K) @ R
            self._go(self.cmd, R, hold_g, hold=4, rot_rate=ROT_RATE_HELD)
        for _ in range(4):  # servo the shank (tip and bearing face) onto the hole axis
            pts = env.bolt_points(name)
            if pts["axis"][2] < 0.5:
                return False  # it slipped in the hand
            err = np.array(seat.xy) - 0.5 * (pts["tip"][:2] + pts["under_head"][:2])
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=3)
        tip_z = env.bolt_points(name)["tip"][2]
        self._go(self.cmd + [0, 0, (seat.top_z + 0.008) - tip_z], R, hold_g, hold=4)
        err = np.array(seat.xy) - env.bolt_points(name)["tip"][:2]
        self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=3)
        rest = seat.top_z - env.head_sink(env.task.part(name).part, seat)  # bearing face when seated
        uh = env.bolt_points(name)["under_head"][2]
        self._go(self.cmd + [0, 0, (rest + RELEASE_ABOVE) - uh], R, hold_g, hold=3)
        self._go(self.cmd, R, OPEN, hold=12)
        self._go(self.cmd + [0, 0, 0.10], R, OPEN)
        return True

    def _summary(self, seed: int, kind: str, step: int, r) -> dict:
        return {"seed": seed, "start": kind, "steps": step, "success": bool(r.success),
                "score": round(float(r.score), 2), "quality": round(float(r.quality), 2),
                "limit": r.quality_limit,
                "placed": "".join("Y" if self.env._goal_ok(g) else "n" for g in self.env.task.goals)}


class _EpisodeOver(Exception):
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--render", action="store_true", help="render camera images (slower)")
    args = ap.parse_args()
    env = TabletopEnv(args.task)
    env.render = args.render
    ex = Expert(env)
    rows = []
    for seed in parse_seeds(args.seeds):
        t = time.time()
        r = ex.run(seed, verbose=args.verbose)
        r["wall_s"] = round(time.time() - t, 1)
        rows.append(r)
        print(r, flush=True)
    ok = sum(r["success"] for r in rows)
    print(f"SUMMARY {args.task}: {ok}/{len(rows)} success, mean score "
          f"{np.mean([r['score'] for r in rows]):.2f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
