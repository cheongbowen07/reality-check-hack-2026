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
from rc_engine.tasks.tabletop import TabletopEnv

NJ = 6
STEP_CLAMP = 0.05          # rad per 50 ms step, the engine's clamp
PINCH = 0.082              # pinch point below the gripperframe site, along its z (measured from the pads)
LEAN_DEPTHS = (0.075, 0.03, 0.06, 0.09)  # grasp depth down a leaning bolt's shank, one per attempt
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
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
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
    MAX_ATTEMPTS = 4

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
                g = top + down * (LEAN_DEPTHS[attempt % len(LEAN_DEPTHS)] if down[2] >= -0.95 else 0.03)
                if down[2] < -0.95:
                    return g, rot_down(ref_yaw), "vertical"
                # leaning: approach along the shank, fingers across it, horizontal
                y = np.cross(down, [0.0, 0.0, 1.0])
                return g, frame(down, y), "leaning"
            g = pts["under_head"] + 0.35 * (pts["tip"] - pts["under_head"])
            g[2] = max(g[2], 0.5 * part.diameter)
            yaw = nearest_yaw(math.atan2(axis[1], axis[0]) + math.pi / 2, ref_yaw)
            return g, rot_down(yaw), "lying"
        pos, R = self.env.part_pose(name)
        if part.shape == "washer":
            # Too thin to pinch from above: the finger housings reach the table first. Inside grip:
            # lower the closed fingers into the hole, then open them against its inner rim.
            return np.array([pos[0], pos[1], 0.028]), rot_down(ref_yaw), "inside"
        yaw = nearest_yaw(math.atan2(R[1, 0], R[0, 0]), ref_yaw)  # a nut: pinch across two flats
        return np.array([pos[0], pos[1], pos[2]]), rot_down(yaw), "flat"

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
    def move(self, target: np.ndarray, R_goal: np.ndarray, grip: float, hold: int = 0) -> bool:
        """Drive the pinch point to `target` and the gripper to `R_goal`; False when the episode ended."""
        env = self.env
        while True:
            delta = target - self.cmd
            dist = float(np.linalg.norm(delta))
            self.cmd = target.copy() if dist <= VMAX else self.cmd + delta / dist * VMAX
            self.R, rest = rot_step(self.R, R_goal, 0.08)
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
        self.last = self.env.step(JointDelta(tuple(float(v) for v in dq), grip))
        self.steps += 1
        if self.recorder is not None:
            self.recorder(self.last, dq, grip)
        return not (self.last.done or self.steps >= self.max_steps)

    # ---------------------------------------------------------------- one episode
    def run(self, seed: int, max_steps: int = 1200, verbose: bool = False, recorder=None) -> dict:
        env = self.env
        env.reset(seed)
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
        for attempt in range(self.MAX_ATTEMPTS):
            g_pos, R_g, kind = self.grasp_for(name, ref_yaw, attempt)
            kinds.append(kind)
            hold_g, self.free_g = (OPEN, CLOSED) if kind == "inside" else (CLOSED, OPEN)
            approach = R_g[:, 2]
            z0 = env.part_pose(name)[0][2]
            ok = (self.move(np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], self.LIFT_Z)]), self.R, self.free_g)
                  and self.move(g_pos - approach * 0.10 + [0, 0, 0.0], R_g, self.free_g)
                  and self.move(g_pos, R_g, self.free_g, hold=3)
                  and self.move(g_pos, R_g, hold_g, hold=15)
                  and self.move(np.array([g_pos[0], g_pos[1], self.LIFT_Z]), R_g, hold_g))
            if not ok:
                raise _EpisodeOver
            if env.part_pose(name)[0][2] > z0 + 0.04:
                break
            self.move(self.cmd, self.R, self.free_g, hold=5)  # missed: let go and re-plan from what we see now
        else:
            return False
        seat_pos, _ = env.seated_pose(goal)
        seat = env.seats.get(goal.seat) if goal.seat else None
        if kind == "lying" and seat is not None:
            place_R = rot_down(nearest_yaw(seat.yaw, ref_yaw))  # bolt along the tray's long side
        else:
            place_R = rot_down(ref_yaw)
        above = np.array([seat_pos[0], seat_pos[1], self.LIFT_Z])
        if not self.move(above, place_R, hold_g, hold=5):
            raise _EpisodeOver
        floor = seat.floor_z if seat is not None and hasattr(seat, "floor_z") else seat_pos[2]
        release_z = floor + self.lowest_below_pinch(name) + 0.012
        ok = (self.move(np.array([seat_pos[0], seat_pos[1], release_z]), place_R, hold_g, hold=3)
              and self.move(self.cmd, place_R, self.free_g, hold=12)
              and self.move(above, place_R, self.free_g))
        if not ok:
            raise _EpisodeOver
        return True

    def _summary(self, seed: int, kind: str, step: int, r) -> dict:
        return {"seed": seed, "start": kind, "steps": step, "success": bool(r.success),
                "score": round(float(r.score), 2), "quality": round(float(r.quality), 2),
                "limit": r.quality_limit}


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
