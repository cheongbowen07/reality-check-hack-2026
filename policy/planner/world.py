# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-243c4276e8f7.
"""A stand-in for the simulator env that lets datagen.expert.Expert plan inside the judged policy.

The expert reads a handful of env attributes (model, tip, target, data.qpos/qvel/site pose, part
poses, seats, goals). In the simulator those are exact; here they come from:
    robot kinematics   planner/robot.mjb (exported from the engine by scripts/export_planner_assets.py)
    seats              planner/fixture_v3.json + the estimated fixture pose (x, y, yaw)
    part poses         the perception estimate; a held part rides with the gripper
    joint state        the latest proprio; the commanded target is tracked from the deltas we send
World frame = the engine's: table top z = 0, robot base at (0, 0, base_z).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

MM = 0.001
_HEAD_UP_QUAT = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])
_HEAD_DOWN_QUAT = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
JOINT_LIMIT = 6.28319
ELBOW_LIMIT = 2.7925268
STEP_CLAMP = 0.05


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


@dataclass(frozen=True)
class PartDims:
    part_id: str
    shape: str
    across_flats: float = 0.0
    thickness: float = 0.0
    hole: float = 0.0
    outer_diameter: float = 0.0
    diameter: float = 0.0
    length: float = 0.0
    head_height: float = 0.0
    lying_radius: float = 0.0
    head_local_x: float = 0.0
    under_head_x: float = 0.0
    tip_x: float = 0.0


@dataclass(frozen=True)
class FixturePose:
    x: float
    y: float
    yaw: float

    def to_world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.x + c * local[0] - s * local[1], self.y + s * local[0] + c * local[1]])

    def to_local(self, world) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world[0]) - self.x, float(world[1]) - self.y
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def distance(self, world) -> float:
        """Distance from a world xy point to the footprint rectangle (0 inside), as the engine's."""
        lx, ly = self.to_local(world)
        return float(math.hypot(max(abs(lx) - HALF_FOOTPRINT[0], 0.0), max(abs(ly) - HALF_FOOTPRINT[1], 0.0)))


# fixture_v3.json "footprint" (250 x 230 mm), the same numbers rc_engine.tasks.fixture uses
HALF_FOOTPRINT = (0.125, 0.115)


@dataclass(frozen=True)
class Seat:
    seat_id: str
    kind: str
    xy: tuple
    floor_z: float
    top_z: float
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    pose: FixturePose | None = None
    half: tuple = (0.0, 0.0)

    @property
    def yaw(self) -> float:
        return self.pose.yaw

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    def world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.xy[0] + c * local[0] - s * local[1], self.xy[1] + s * local[0] + c * local[1]])

    def local(self, world) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world[0]) - self.xy[0], float(world[1]) - self.xy[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy])


def seats_for(spec: dict, pose: FixturePose) -> dict[str, Seat]:
    # botanical-mews fingerprint bm-628ad3fb92b5 (all rights reserved; see LICENSE)
    """The fixture's seats in world metres for a fixture standing at `pose` (same as the engine's)."""
    top = spec["block"]["top_z"] * MM

    def wxy(local_mm) -> tuple:
        p = pose.to_world((local_mm[0] * MM, local_mm[1] * MM))
        return (float(p[0]), float(p[1]))

    tray = spec["tray"]
    half = (0.5 * (tray["inner_x"][1] - tray["inner_x"][0]) * MM, 0.5 * (tray["inner_y"][1] - tray["inner_y"][0]) * MM)
    seats = {"tray": Seat("tray", "tray", wxy([0.5 * sum(tray["inner_x"]), 0.5 * sum(tray["inner_y"])]),
                          tray["floor_z"] * MM, tray["wall_top_z"] * MM, pose=pose, half=half)}
    for b in spec["bores"]:
        seats[b["id"]] = Seat(b["id"], "hole_vertical", wxy(b["xy"]), b["floor_z"] * MM, top,
                              diameter=b["diameter"] * MM, chamfer=b["mouth_chamfer"] * MM, pose=pose)
    for h in spec["hex_pockets"]:
        seats[h["id"]] = Seat(h["id"], "hex_pocket", wxy(h["xy"]), h["floor_z"] * MM, top,
                              across_flats=h["across_flats"] * MM, chamfer=h["mouth_chamfer"] * MM,
                              flat_normal_yaw=math.pi / 2 + pose.yaw, pose=pose)
    return seats


class _Data:
    """The few MjData fields the expert reads: arm qpos/qvel and the TCP site pose (from FK)."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.qpos = np.zeros(model.nq)
        self.qvel = np.zeros(model.nv)
        self.site_xpos = np.zeros((model.nsite, 3))
        self.site_xmat = np.zeros((model.nsite, 9))


class PolicyWorld:
    def __init__(self, assets: str | Path) -> None:
        # botanical-mews fingerprint bm-5eadd53dbad6 (all rights reserved; see LICENSE)
        assets = Path(assets)
        self.model = mujoco.MjModel.from_binary_path(str(assets / "robot.mjb"))
        cell = json.loads((assets / "cell.json").read_text())
        self.tip = self.model.site(cell.get("gripperframe", "gripperframe")).id
        self.home_q = np.array(cell["home_q"], float)
        self.fixture_origin = cell["fixture_origin"]
        self.fixture_nominal_yaw = float(cell["fixture_nominal_yaw"])
        self.spec = json.loads((assets / "fixture_v3.json").read_text())
        self.kit = {pid: PartDims(**{k: v for k, v in d.items() if k in PartDims.__dataclass_fields__})
                    for pid, d in json.loads((assets / "kit.json").read_text()).items()}
        self._fk = mujoco.MjData(self.model)
        self.data = _Data(self.model)
        self.target = self.home_q.copy()
        self.gripper = 1.0
        self.task = SimpleNamespace(task_id="policy", goals=[])
        self.episode = SimpleNamespace(seed=0)
        self._parts: dict[str, SimpleNamespace] = {}
        self._poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.held: tuple[str, np.ndarray, np.ndarray] | None = None  # name, R_in, o_in (site frame)
        self.set_fixture(self.fixture_origin[0], self.fixture_origin[1], self.fixture_nominal_yaw)

    # ------------------------------------------------------------------ scene

    def set_fixture(self, x: float, y: float, yaw: float) -> None:
        self.fixture_pose = FixturePose(float(x), float(y), float(yaw))
        self.seats = seats_for(self.spec, self.fixture_pose)

    def set_parts(self, parts: list[tuple[str, str, np.ndarray, np.ndarray]]) -> None:
        """parts: (name, part_id, world position, 3x3 rotation)."""
        self._parts = {name: SimpleNamespace(part=self.kit[pid]) for name, pid, _, _ in parts}
        self._poses = {name: (np.asarray(p, float), np.asarray(R, float)) for name, _, p, R in parts}
        self.held = None

    def set_pose(self, name: str, pos: np.ndarray, R: np.ndarray) -> None:
        self._poses[name] = (np.asarray(pos, float), np.asarray(R, float))

    def reset_episode(self, joint_pos, step: int, seed: int = 0) -> None:
        self.target = self.home_q.copy() if step == 0 else np.array(joint_pos, float)
        self.episode = SimpleNamespace(seed=seed)
        self.held = None

    # ------------------------------------------------------------------ robot state

    def update(self, proprio: dict) -> None:
        # botanical-mews fingerprint bm-d9c763189e34 (all rights reserved; see LICENSE)
        q = np.asarray(proprio["joint_pos"], float)
        self.data.qpos[:6] = q
        self.data.qvel[:6] = np.asarray(proprio.get("joint_vel", np.zeros(6)), float)
        self.gripper = float(proprio.get("gripper", 1.0))
        emu = os.environ.get("RC_GRIP_EMU_REAL", "")
        if emu:  # TEST ONLY (unset in every build): report the sim reading on the real 2F-140's scale, minus emu mm
            from datagen.expert import REAL_GRIP_0, REAL_GRIP_K, SIM_GRIP_R, SIM_GRIP_W
            width = float(np.interp(self.gripper, SIM_GRIP_R, SIM_GRIP_W)) - float(emu) / 1000.0
            self.gripper = float(np.clip(REAL_GRIP_0 + REAL_GRIP_K * max(width, 0.0), 0.0, 1.0))
        self._fk.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self._fk)
        self.data.site_xpos[:] = self._fk.site_xpos
        self.data.site_xmat[:] = self._fk.site_xmat

    def apply(self, values) -> None:
        """Track the commanded target the way the engine does (clip per step, clamp ranges)."""
        v = np.clip(np.asarray(values, float), -STEP_CLAMP, STEP_CLAMP)
        lim = np.array([JOINT_LIMIT, JOINT_LIMIT, ELBOW_LIMIT, JOINT_LIMIT, JOINT_LIMIT, JOINT_LIMIT])
        self.target = np.clip(self.target + v, -lim, lim)

    def _site_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._fk.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self._fk)
        return self._fk.site_xpos[self.tip].copy(), self._fk.site_xmat[self.tip].reshape(3, 3).copy()

    # ------------------------------------------------------------------ what the expert reads

    def part_pose(self, name: str, data=None) -> tuple[np.ndarray, np.ndarray]:
        if self.held is not None and self.held[0] == name:
            p, R = self._site_pose(self.data.qpos[:6])
            return p + R @ self.held[2], R @ self.held[1]
        p, R = self._poses[name]
        return p.copy(), R.copy()

    def bolt_points(self, name: str, data=None) -> dict[str, np.ndarray]:
        pos, rot = self.part_pose(name)
        part = self._parts[name].part
        axis = rot[:, 0]
        return {"head": pos + axis * part.head_local_x, "under_head": pos + axis * part.under_head_x,
                "tip": pos + axis * part.tip_x, "axis": axis, "centre": pos}

    def _tray_slots(self) -> dict[str, tuple[int, int]]:
        tray = [g.part for g in self.task.goals if g.seat == "tray"]
        return {name: (i, len(tray)) for i, name in enumerate(tray)}

    @staticmethod
    def head_sink(part: PartDims, seat: Seat) -> float:
        corner = part.across_flats / math.sqrt(3.0)
        return float(np.clip(seat.radius + seat.chamfer - corner, 0.0, seat.chamfer))

    def seated_pose(self, goal, slot: int = 0, slots: int = 1, data=None) -> tuple[np.ndarray, np.ndarray]:
        # botanical-mews fingerprint bm-e9ac652c0722 (all rights reserved; see LICENSE)
        part = self._parts[goal.part].part
        if not goal.seat:
            under = self.bolt_points(goal.on)["under_head"]
            return np.array([under[0], under[1], under[2] + 0.5 * part.thickness]), np.array([1.0, 0, 0, 0])
        seat = self.seats[goal.seat]
        if seat.kind == "hole_vertical" and part.shape == "washer":
            return np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness]), yaw_quat(seat.yaw)
        if seat.kind == "hole_vertical":
            if goal.on:
                rest = seat.top_z + self._parts[goal.on].part.thickness
            else:
                rest = seat.top_z - self.head_sink(part, seat)
            return np.array([seat.xy[0], seat.xy[1], rest - part.under_head_x]), _HEAD_UP_QUAT.copy()
        if seat.kind == "hex_pocket":
            yaw = seat.flat_normal_yaw - math.pi / 2 + math.pi / 6
            return np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * part.thickness]), yaw_quat(yaw)
        v = -seat.half[1] + (slot + 0.5) * 2 * seat.half[1] / slots
        xy = seat.world((0.0, v))
        if getattr(goal, "pose", "") == "standing":
            z = seat.floor_z + 0.5 * (part.length + part.head_height)
            return np.array([xy[0], xy[1], z]), quat_mul(yaw_quat(seat.yaw), _HEAD_DOWN_QUAT)
        yaw = (math.pi / 2 if part.shape == "bolt" else 0.0) + seat.yaw
        return np.array([xy[0], xy[1], seat.floor_z + part.lying_radius]), yaw_quat(yaw)

    # ------------------------------------------------------------------ expert hooks

    def on_grasp(self, name: str, width: float) -> None:
        """The part is now in the hand: keep its pose relative to the TCP (from the commanded pose)."""
        p_site, R_site = self._site_pose(self.target)
        pp, Rp = self._poses[name]
        self.held = (name, R_site.T @ Rp, R_site.T @ (pp - p_site))

    def grip_opening(self) -> float:
        """Measured gripper opening (0 closed .. 1 open) at the last observation."""
        return self.gripper

    def grasp_ok(self, name: str, width: float) -> bool:
        # Closed on nothing reads ~0.07 (sim; 0.009 on the real arm); anything held keeps the fingers apart.
        from datagen.expert import grasp_ok_min
        return self.gripper > grasp_ok_min()

    def on_release(self, name: str, p: np.ndarray, R: np.ndarray) -> None:
        self._poses[name] = (np.asarray(p, float), np.asarray(R, float))
        self.held = None
