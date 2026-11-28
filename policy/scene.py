"""SceneState: everything the controller needs to know about the table, in world metres.

It is the one interface between "where things are" and "how to move". Today it is filled from the
simulator's true state (`scene_from_env`, used in-process and by the local oracle side channel); later a
perception model fills it from the cameras. The controller never reads anything else about the scene.

World frame = the simulator's world frame (the robot base sits where `robot_spec()` puts it). Pure numpy:
no simulator imports, so it runs in the judged image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np

# A seated bolt in a hole: body +x (toward the head) points up. Quaternions are wxyz.
HEAD_UP_QUAT = (math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0)
HEAD_DOWN_QUAT = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)


@dataclass
class PartSpec:
    """Geometry of one kit part (metres). Bolt body +x runs from the tip toward the head."""

    part_id: str
    shape: str  # "bolt", "nut", "washer"
    across_flats: float = 0.0
    thickness: float = 0.0
    hole: float = 0.0
    outer_diameter: float = 0.0
    diameter: float = 0.0
    length: float = 0.0
    head_height: float = 0.0

    @property
    def head_local_x(self) -> float:
        return 0.5 * self.length

    @property
    def under_head_x(self) -> float:
        return 0.5 * (self.length - self.head_height)

    @property
    def tip_x(self) -> float:
        return -0.5 * (self.length + self.head_height)

    @property
    def lying_radius(self) -> float:
        return 0.5 * self.across_flats if self.shape == "bolt" else 0.5 * self.thickness


@dataclass
class Seat:
    seat_id: str
    kind: str  # "tray", "hole_vertical", "hex_pocket"
    xy: tuple[float, float]
    floor_z: float
    top_z: float
    yaw: float = 0.0  # the fixture's yaw
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    half: tuple[float, float] = (0.0, 0.0)  # tray inner half extents along the fixture's x and y

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    def world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.xy[0] + c * local[0] - s * local[1], self.xy[1] + s * local[0] + c * local[1]])


@dataclass
class Goal:
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""


@dataclass
class PartState:
    name: str
    spec: PartSpec
    pos: np.ndarray  # body origin, world
    R: np.ndarray  # 3x3 body rotation, world


@dataclass
class SceneState:
    parts: dict[str, PartState]
    seats: dict[str, Seat]
    goals: list[Goal]
    step: int = 0
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------ queries the controller uses
    def spec(self, name: str) -> PartSpec:
        return self.parts[name].spec

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        p = self.parts[name]
        return p.pos.copy(), p.R.copy()

    def bolt_points(self, name: str) -> dict[str, np.ndarray]:
        p = self.parts[name]
        axis = p.R[:, 0]
        s = p.spec
        return {"head": p.pos + axis * s.head_local_x, "under_head": p.pos + axis * s.under_head_x,
                "tip": p.pos + axis * s.tip_x, "axis": axis.copy(), "centre": p.pos.copy()}

    @staticmethod
    def head_sink(part: PartSpec, seat: Seat) -> float:
        """How far a seated bolt head sits below the top face, its hex corners on the hole's 45° chamfer."""
        corner = part.across_flats / math.sqrt(3.0)
        return float(np.clip(seat.radius + seat.chamfer - corner, 0.0, seat.chamfer))

    def tray_slot(self, part: str) -> tuple[int, int]:
        tray = [g.part for g in self.goals if g.seat == "tray"]
        return (tray.index(part), len(tray)) if part in tray else (0, 1)

    def seated_pose(self, goal: Goal) -> np.ndarray:
        """Body position of `goal`'s part in its seat (the engine's `seated_pose`, position only)."""
        part = self.spec(goal.part)
        if not goal.seat:  # a washer on a standing bolt's head
            under = self.bolt_points(goal.on)["under_head"]
            return np.array([under[0], under[1], under[2] + 0.5 * part.thickness])
        seat = self.seats[goal.seat]
        if seat.kind == "hole_vertical" and part.shape == "washer":
            return np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness])
        if seat.kind == "hole_vertical":
            rest = (seat.top_z + self.spec(goal.on).thickness if goal.on
                    else seat.top_z - self.head_sink(part, seat))
            return np.array([seat.xy[0], seat.xy[1], rest - part.under_head_x])
        if seat.kind == "hex_pocket":
            return np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * part.thickness])
        slot, slots = self.tray_slot(goal.part)
        v = -seat.half[1] + (slot + 0.5) * 2 * seat.half[1] / slots
        xy = seat.world((0.0, v))
        if goal.pose == "standing":
            return np.array([xy[0], xy[1], seat.floor_z + 0.5 * (part.length + part.head_height)])
        return np.array([xy[0], xy[1], seat.floor_z + part.lying_radius])

    # ------------------------------------------------------------ wire format
    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "parts": {n: {"spec": asdict(p.spec), "pos": p.pos.tolist(), "R": p.R.tolist()}
                      for n, p in self.parts.items()},
            "seats": {k: asdict(s) for k, s in self.seats.items()},
            "goals": [asdict(g) for g in self.goals],
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SceneState":
        parts = {n: PartState(n, PartSpec(**p["spec"]), np.array(p["pos"], float), np.array(p["R"], float))
                 for n, p in d["parts"].items()}
        seats = {k: Seat(**{**s, "xy": tuple(s["xy"]), "half": tuple(s["half"])}) for k, s in d["seats"].items()}
        return cls(parts, seats, [Goal(**g) for g in d["goals"]], int(d.get("step", 0)), d.get("extra", {}))


def _spec_from_engine(part) -> PartSpec:
    return PartSpec(part.part_id, part.shape, part.across_flats, part.thickness, part.hole,
                    part.outer_diameter, part.diameter, part.length, part.head_height)


def scene_from_env(env) -> SceneState:
    """The true scene of a live `rc_engine` TabletopEnv (duck-typed: imports nothing from the engine).
    Includes clutter parts, which a perception model would also see."""
    parts = {}
    for name, tp in env._parts.items():
        b = env.part_body[name]
        parts[name] = PartState(name, _spec_from_engine(tp.part), env.data.xpos[b].copy(),
                                env.data.xmat[b].reshape(3, 3).copy())
    seats = {k: Seat(s.seat_id, s.kind, tuple(float(v) for v in s.xy), float(s.floor_z), float(s.top_z),
                     float(s.yaw), float(s.diameter), float(s.chamfer), float(s.across_flats),
                     float(s.flat_normal_yaw), tuple(float(v) for v in s.half))
             for k, s in env.seats.items()}
    goals = [Goal(g.part, g.seat, g.on, g.pose) for g in env.task.goals]
    active = set(getattr(env, "active_clutter", ()) or ())
    task_parts = {tp.name for tp in env.task.parts}
    parts = {n: p for n, p in parts.items() if n in task_parts or n in active}
    return SceneState(parts, seats, goals, int(env.step_count))
