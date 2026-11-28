"""Scripted pick-and-place skills on privileged part state.

The scene is reached through a small interface (`Scene`) so the same script runs against the
judge's rc_engine (MuJoCo) and the Isaac port. Grasps are top-down with the closing axis
horizontal: across a bolt shank or across a washer's/nut's outside. Bolts going into a hole are
taken just under the head and turned tip-down with the tool horizontal, its body over the tray
side of the fixture, then dropped the last few centimetres into the hole.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .kinematics import closing_yaw, command_for_width, pad_depth_for_width
from .motion import HOME_Q, Command, Pose, Tracker, hold, move, move_joints, nearest_down, yaw_of

PAD_HALF = 0.0325  # pad half-length along the approach axis
TABLE_CLEAR = 0.0025  # pad bottom above the table at a low grasp
FLAT_CLEAR = 0.001  # washers/nuts: short edges need most of their height in the pads
FIXTURE_TOP = 0.115  # highest fixture face (hole/pocket tops)
TRANSFER_CLEAR = 0.04  # part bottom above FIXTURE_TOP while carrying
UNDER_HEAD_GRIP = 0.0165  # insertion grasp: pad centre this far down the shank from the bearing face
INSERT_RELEASE_SITE_Z = 0.137  # pad centre height when a bolt is let go over its hole
NUT_DROP = 0.003  # nut bottom above the pocket top at release
THREAD_DEPTH = 0.012  # washer underside this far below a standing bolt's tip at release


class Scene(Protocol):
    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]: ...
    def part_info(self, name: str): ...  # shape, diameter, length, head_height, across_flats, thickness, outer_diameter
    def part_points(self, name: str) -> dict[str, np.ndarray]: ...  # world points incl. "centre", "lowest"
    def part_com(self, name: str) -> np.ndarray: ...
    def seat(self, seat_id: str): ...  # kind, xy, floor_z, top_z, diameter, chamfer, across_flats, flat_normal_yaw
    def fixture_yaw(self) -> float: ...
    def fixture_xy(self) -> np.ndarray: ...
    def head_sink(self, name: str, seat_id: str) -> float: ...


@dataclass
class Grasp:
    pad: np.ndarray  # pad-centre point between the fingers, world
    yaw: float  # closing-axis yaw
    width: float  # object width across the closing axis
    kind: str


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def plan_grasp(scene: Scene, name: str, rot_now: np.ndarray, *, near_head: bool = False,
               laydown: bool = False, near_tip: bool = False) -> Grasp:
    info = scene.part_info(name)
    pos, rot = scene.part_pose(name)
    low_pad = TABLE_CLEAR + PAD_HALF
    if info.shape == "bolt":
        pts = scene.part_points(name)
        under, tip = pts["under_head"], pts["tip"]
        u = _unit(tip - under)
        shank = float(np.linalg.norm(tip - under))
        horiz = np.array([u[0], u[1]])
        perp = np.array([-horiz[1], horiz[0]])
        yaw = closing_yaw(perp) if np.linalg.norm(horiz) > 0.2 else yaw_of(rot_now)
        yaw = nearest_down(rot_now, yaw)
        if abs(u[2]) < 0.45:  # lying
            if near_head:
                t = UNDER_HEAD_GRIP
            elif near_tip:  # to stand it on its head: pads well clear of the tray floor
                t = max(UNDER_HEAD_GRIP, shank - 0.014)
            else:  # across the shank near the centre of mass
                t = float(np.clip(np.dot(scene.part_com(name) - under, u), 0.018, shank - 0.012))
            point = under + u * t
            pad = np.array([point[0], point[1], max(point[2], low_pad)])
            return Grasp(pad, yaw, info.diameter, "bolt_lying")
        top, bottom = (tip, under) if tip[2] > under[2] else (under, tip)
        point = top + _unit(bottom - top) * 0.022
        if laydown and tip[2] > under[2] and abs(u[2]) < 0.95:
            # Leaning on the fixture: the tip touches its face, so keep the pads (+-13.5 mm along the
            # bolt) clear of it by gripping just above the head.
            point = under + u * 0.008
        if tip[2] <= under[2]:  # head up: grip the shank just under the head
            point = under + _unit(tip - under) * UNDER_HEAD_GRIP
        return Grasp(np.array([point[0], point[1], max(point[2], low_pad)]), yaw, info.diameter,
                     "bolt_upright" if abs(u[2]) > 0.9 else "bolt_leaning")
    width = info.outer_diameter if info.shape == "washer" else info.across_flats
    low_pad = FLAT_CLEAR + PAD_HALF
    if info.shape == "nut":
        # Close across a pair of flats: flat normals are the nut body's x axis rotated by k*60 deg.
        normal_yaw = math.atan2(rot[1, 0], rot[0, 0])
        yaw = nearest_down(rot_now, min(
            (closing_yaw(np.array([math.cos(normal_yaw + k * math.pi / 3), math.sin(normal_yaw + k * math.pi / 3)]))
             for k in range(6)),
            key=lambda y: abs(math.remainder(y - yaw_of(rot_now), math.pi))))
    else:
        yaw = yaw_of(rot_now)
    return Grasp(np.array([pos[0], pos[1], max(float(pos[2]), low_pad)]), yaw, width, info.shape)


def site_for_pad(pad: np.ndarray, width: float) -> np.ndarray:
    """Site position whose pad centres land on `pad` once the fingers close on `width` (tool down)."""
    return pad + np.array([0.0, 0.0, pad_depth_for_width(width)])


def _in_site(scene: Scene, name: str, tr: Tracker) -> dict[str, np.ndarray]:
    """Part points in the measured site frame, plus `hang`: site height above the part's lowest point."""
    site_pos, site_rot = tr.measured()
    out = {k: site_rot.T @ (v - site_pos) for k, v in scene.part_points(name).items() if v.shape == (3,)}
    out["hang"] = np.array(site_pos[2] - scene.part_points(name)["lowest"][2])
    out["site_yaw"] = np.array(yaw_of(site_rot))
    return out


def pick(scene: Scene, tr: Tracker, name: str, *, fast: float, slow: float,
         near_head: bool = False, laydown: bool = False, near_tip: bool = False) -> Iterator[Command]:
    grasp = plan_grasp(scene, name, tr.ref.rot, near_head=near_head, laydown=laydown, near_tip=near_tip)
    open_cmd = min(1.0, command_for_width(grasp.width + 0.035))
    site = site_for_pad(grasp.pad, grasp.width)
    tr.gripper = open_cmd
    yield from move(tr, Pose.down(site + [0, 0, 0.09], grasp.yaw), speed=fast, phase="approach")
    yield from move(tr, Pose.down(site, grasp.yaw), speed=slow, phase="descend", tol=0.003)
    yield from hold(tr, 8, "close", gripper=0.0)
    yield from move(tr, Pose.down(site + [0, 0, 0.06], grasp.yaw), speed=slow, phase="lift")


def lifted(scene: Scene, name: str, start_low: float) -> bool:
    return float(scene.part_points(name)["lowest"][2]) > start_low + 0.025


def _carry_height(tr: Tracker, hang: float) -> float:
    return max(float(tr.ref.pos[2]), FIXTURE_TOP + TRANSFER_CLEAR + hang)


def place_in_tray(scene: Scene, tr: Tracker, name: str, *, fast: float, slow: float) -> Iterator[Command]:
    tray = scene.seat("tray")
    local = _in_site(scene, name, tr)
    hang = float(local["hang"])
    # Carry the long axis of the part along the tray's long side (fixture +y).
    fyaw = scene.fixture_yaw()
    yaw = nearest_down(tr.ref.rot, closing_yaw(np.array([math.cos(fyaw), math.sin(fyaw)])))
    goal = Pose.down(np.zeros(3), yaw)
    site_xy = np.asarray(tray.xy) - (goal.rot @ local["centre"])[:2]
    carry_z = _carry_height(tr, hang)
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], carry_z]), tr.ref.rot), speed=fast, phase="raise")
    yield from move(tr, Pose.down([*site_xy, carry_z], yaw), speed=fast, phase="transfer")
    release_z = tray.floor_z + 0.012 + hang
    yield from move(tr, Pose.down([*site_xy, release_z], yaw), speed=slow, phase="lower", tol=0.004)
    yield from hold(tr, 5, "release", gripper=1.0)
    yield from move(tr, Pose.down([*site_xy, release_z + 0.10], yaw), speed=slow, phase="retreat")


def _frame_from(u_local: np.ndarray, a_local: np.ndarray, u_world: np.ndarray, a_world: np.ndarray) -> np.ndarray:
    """Rotation taking local direction u to u_world, with local a (made orthogonal to u) towards a_world."""
    def basis(u, a):
        u = _unit(u)
        a = _unit(a - np.dot(a, u) * u)
        return np.column_stack([u, a, np.cross(u, a)])
    return basis(u_world, a_world) @ basis(u_local, a_local).T


def _insert_plan(scene: Scene, tr: Tracker, name: str, seat) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """(tool rotation, site at release, align height above it, in-hand points) from the bolt's current
    pose in the hand. Called again after the turn: long bolts swing in the pads while being turned."""
    local = _in_site(scene, name, tr)
    u_local = _unit(local["tip"] - local["under_head"])
    fyaw = scene.fixture_yaw()
    approach = np.array([math.cos(fyaw), math.sin(fyaw), 0.0])  # tray side -> holes: tool body over the tray
    rot = _frame_from(u_local, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), approach)
    hole = np.array([*seat.xy, 0.0])
    # Site such that the bolt axis passes through the hole axis; pad centre at the release height.
    pad_local = local["under_head"] + u_local * UNDER_HEAD_GRIP
    site_release = hole - rot @ pad_local
    site_release[2] = INSERT_RELEASE_SITE_Z - (rot @ pad_local)[2]
    # Long bolts reach well into the hole at the release height: align with the tip 1.5 cm above the
    # mouth, then go straight down, so the tip never cuts across the fixture's top face.
    tip_release_z = float((site_release + rot @ local["tip"])[2])
    align_dz = max(0.03, seat.top_z + 0.015 - tip_release_z)
    return rot, site_release, align_dz, local


def insert_bolt(scene: Scene, tr: Tracker, name: str, seat_id: str, *, fast: float, slow: float,
                over_part: bool = False) -> Iterator[Command]:
    """Turn the grasped bolt tip-down over its hole with the tool horizontal, lower, and let it drop in.
    With `over_part` (a washer already lies on the hole) the bolt is turned before it travels and carried a
    full bolt length higher: turning on the way lets the tip dip and sweep the washer off the fixture."""
    seat = scene.seat(seat_id)
    fyaw = scene.fixture_yaw()
    approach = np.array([math.cos(fyaw), math.sin(fyaw), 0.0])
    rot, site_release, align_dz, local = _insert_plan(scene, tr, name, seat)
    hang = float(local["hang"])
    if over_part:
        hang = max(hang, float(np.linalg.norm(local["tip"])))
    carry_z = _carry_height(tr, hang)
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], carry_z]), tr.ref.rot), speed=fast, phase="raise")
    above = site_release + np.array([0.0, 0.0, max(0.06, align_dz + 0.03, carry_z - site_release[2])]) - 0.05 * approach
    if over_part:
        yield from move(tr, Pose(np.array([*tr.ref.pos[:2], above[2]]), rot), speed=fast, phase="turn", turn_speed=2.5)
    yield from move(tr, Pose(above, rot), speed=fast, phase="transfer", turn_speed=2.5)
    yield from hold(tr, 3, "transfer_settle")
    rot, site_release, align_dz, _ = _insert_plan(scene, tr, name, seat)  # re-measure after the turn
    yield from move(tr, Pose(site_release + [0, 0, align_dz], rot), speed=slow, phase="align", tol=0.003)
    hole_xy = np.asarray(seat.xy, dtype=float)
    for _ in range(3):  # put the tip itself over the hole axis
        yield from hold(tr, 2, "align_settle")
        err = hole_xy - scene.part_points(name)["tip"][:2]
        if float(np.linalg.norm(err)) < 0.0012:
            break
        site_release[:2] += err
        yield from move(tr, Pose(site_release + [0, 0, align_dz], rot), speed=slow, phase="align_fix", tol=0.0015)
    yield from move(tr, Pose(site_release, rot), speed=0.15, phase="insert", tol=0.002)
    yield from hold(tr, 6, "release", gripper=1.0)
    yield from move(tr, Pose(site_release - 0.06 * approach + [0, 0, 0.05], rot), speed=slow, phase="retreat")
    yield from move_joints(tr, HOME_Q, phase="reorient", speed=1.0)


def seat_nut(scene: Scene, tr: Tracker, name: str, seat_id: str, *, fast: float, slow: float) -> Iterator[Command]:
    """Carry a flat-held nut over its pocket with a flat lined up, then drop it the last few mm."""
    seat = scene.seat(seat_id)
    local = _in_site(scene, name, tr)
    _, nut_rot = scene.part_pose(name)
    site_rot_now = tr.measured()[1]
    offset = math.atan2(nut_rot[1, 0], nut_rot[0, 0]) - yaw_of(site_rot_now)  # nut yaw relative to the tool
    now = yaw_of(tr.ref.rot)
    yaw = min((seat.flat_normal_yaw + k * math.pi / 3 - offset for k in range(-6, 7)),
              key=lambda y: abs(y - now))
    goal = Pose.down(np.zeros(3), yaw)
    site_xy = np.asarray(seat.xy) - (goal.rot @ local["centre"])[:2]
    hang = float(local["hang"])
    carry_z = _carry_height(tr, hang)
    release_z = seat.top_z + NUT_DROP + hang
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], carry_z]), tr.ref.rot), speed=fast, phase="raise")
    yield from move(tr, Pose.down([*site_xy, max(carry_z, release_z + 0.05)], yaw), speed=fast, phase="transfer")
    yield from move(tr, Pose.down([*site_xy, release_z], yaw), speed=0.15, phase="lower", tol=0.002)
    yield from hold(tr, 6, "release", gripper=1.0)
    yield from move(tr, Pose.down([*site_xy, release_z + 0.08], yaw), speed=slow, phase="retreat")


def _pick_with_retries(scene: Scene, tr: Tracker, name: str, *, fast: float, slow: float, attempts: int,
                       near_head: bool = False, laydown: bool = False, near_tip: bool = False) -> Iterator[Command]:
    """Yields the pick motion; the generator's return value says whether the part came up."""
    for _ in range(attempts):
        start_low = float(scene.part_points(name)["lowest"][2])
        yield from pick(scene, tr, name, fast=fast, slow=slow, near_head=near_head, laydown=laydown,
                        near_tip=near_tip)
        if lifted(scene, name, start_low):
            return True
        yield from hold(tr, 3, "regrasp_open", gripper=1.0)
        yield from move(tr, Pose(tr.ref.pos + [0, 0, 0.05], tr.ref.rot), speed=slow, phase="regrasp_up")
    return False


def bolt_is_upright_or_leaning(scene: Scene, name: str) -> bool:
    pts = scene.part_points(name)
    return abs(float(_unit(pts["tip"] - pts["under_head"])[2])) >= 0.45


def nut_on_edge(scene: Scene, name: str) -> bool:
    _, rot = scene.part_pose(name)
    return abs(float(rot[2, 2])) < 0.7


def _away_from_fixture(scene: Scene, point: np.ndarray) -> np.ndarray:
    centre = np.asarray(scene.fixture_xy())
    d = np.asarray(point[:2]) - centre
    return _unit(np.array([d[0], d[1], 0.0]))


def _axis_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = _unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _tilted(rot: np.ndarray, local: dict, away: np.ndarray, angle: float) -> np.ndarray:
    """`rot` turned by `angle` about the closing axis, in the sense that swings the bolt's head (the
    end far from the grasp) towards `away`."""
    best, score = rot, -np.inf
    for sign in (1.0, -1.0):
        r = _axis_rot(rot[:, 1], sign * angle) @ rot
        head = r @ local["head"]
        if float(np.dot(head[:2], away[:2])) > score:
            best, score = r, float(np.dot(head[:2], away[:2]))
    return best


def lay_down_bolt(scene: Scene, tr: Tracker, name: str, *, fast: float, slow: float) -> Iterator[Command]:
    """A bolt leaning or standing head-down: take it near the tip, carry it clear of the fixture and
    let it fall over onto the table, so the lying-bolt grasp applies."""
    ok = yield from _pick_with_retries(scene, tr, name, fast=fast, slow=slow, attempts=2, laydown=True)
    if not ok:
        return False
    pts = scene.part_points(name)
    away = _away_from_fixture(scene, pts["centre"])
    local = _in_site(scene, name, tr)
    hang = float(local["hang"])
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], tr.ref.pos[2] + 0.03]), tr.ref.rot), speed=slow, phase="laydown_lift")
    if abs(float(_unit(pts["tip"] - pts["under_head"])[2])) > 0.9:
        # Standing on its head: it would land on its head again, so tilt it ~70 deg about the closing
        # axis (head swinging away from the fixture) and set the head down beside the grasp.
        rot = _tilted(tr.ref.rot, local, away, math.radians(70))
        radius = 0.5 * scene.part_info(name).across_flats / math.cos(math.pi / 6)
        low = min(float((rot @ local[k])[2]) for k in ("head", "tip", "under_head")) - radius
        target = tr.ref.pos + 0.05 * away
        target[2] = 0.015 - low
        yield from move(tr, Pose(target + [0, 0, 0.04], rot), speed=slow, phase="laydown_tilt", turn_speed=2.0)
        yield from move(tr, Pose(target, rot), speed=slow, phase="laydown_move")
    else:
        target = tr.ref.pos + 0.07 * away
        target[2] = hang + 0.012  # lowest point (the head) just above the table
        yield from move(tr, Pose(target, tr.ref.rot), speed=slow, phase="laydown_move")
    yield from hold(tr, 5, "laydown_release", gripper=1.0)
    yield from move(tr, Pose(tr.ref.pos + [0, 0, 0.08], tr.ref.rot), speed=slow, phase="laydown_up")
    yield from hold(tr, 6, "laydown_settle")
    return True


def topple_nut(scene: Scene, tr: Tracker, name: str, *, fast: float, slow: float) -> Iterator[Command]:
    """A nut standing on a side flat: push its top over along its axis with the closed fingers."""
    pos, rot = scene.part_pose(name)
    info = scene.part_info(name)
    axis = _unit(np.array([rot[0, 2], rot[1, 2], 0.0]))
    if np.dot(axis, _away_from_fixture(scene, pos)) < 0:
        axis = -axis  # fall away from the fixture
    yaw = nearest_down(tr.ref.rot, closing_yaw(axis[:2]))  # the pads' broad faces push along the closing axis
    pad_z = 0.85 * info.across_flats + PAD_HALF  # pads touch only the top 15% of the standing nut
    start = pos - axis * (0.5 * info.thickness + 0.02)
    end = pos + axis * max(0.02, 1.0 * info.across_flats)  # far enough that the top passes over the base edge
    depth = pad_depth_for_width(0.0)
    tr.gripper = 0.0
    yield from move(tr, Pose.down([start[0], start[1], pad_z + depth + 0.08], yaw), speed=fast, phase="topple_approach")
    yield from move(tr, Pose.down([start[0], start[1], pad_z + depth], yaw), speed=slow, phase="topple_descend")
    yield from move(tr, Pose.down([end[0], end[1], pad_z + depth], yaw), speed=0.12, phase="topple_push")
    yield from move(tr, Pose.down([end[0], end[1], pad_z + depth + 0.08], yaw), speed=slow, phase="topple_up")
    yield from hold(tr, 12, "topple_settle", gripper=1.0)


def place_washer(scene: Scene, tr: Tracker, name: str, target_xy: np.ndarray, rest_z: float, *, fast: float,
                 slow: float, guide_bolt: str | None = None) -> Iterator[Command]:
    """A flat-held washer centred over `target_xy` and let go 3 mm above `rest_z`. With `guide_bolt` (a bolt
    standing on its head) the washer is threaded over the tip and slid down the shank onto the head."""
    local = _in_site(scene, name, tr)
    hang = float(local["hang"])
    yaw = yaw_of(tr.ref.rot)
    goal = Pose.down(np.zeros(3), yaw)
    site_xy = np.asarray(target_xy, dtype=float) - (goal.rot @ local["centre"])[:2]
    carry_z = _carry_height(tr, hang)
    hover = rest_z + 0.02
    if guide_bolt is not None:
        tip_z = float(scene.part_points(guide_bolt)["tip"][2])
        carry_z = max(carry_z, tip_z + 0.04 + hang)
        hover = tip_z + 0.008
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], carry_z]), tr.ref.rot), speed=fast, phase="raise")
    yield from move(tr, Pose.down([*site_xy, carry_z], yaw), speed=fast, phase="transfer")

    def centre_on(z_bottom: float, phase: str):
        for _ in range(3):
            yield from hold(tr, 2, phase + "_settle")
            want = np.asarray(target_xy, dtype=float)
            if guide_bolt is not None:  # the shank axis at the washer's height
                pts = scene.part_points(guide_bolt)
                u = _unit(pts["tip"] - pts["under_head"])
                k = (z_bottom - pts["under_head"][2]) / max(u[2], 0.2)
                want = (pts["under_head"] + u * k)[:2]
            err = want - scene.part_pose(name)[0][:2]
            if float(np.linalg.norm(err)) < 0.0008:
                return
            site_xy[:] = site_xy + err
            yield from move(tr, Pose.down([*site_xy, z_bottom + hang], yaw), speed=slow, phase=phase, tol=0.0015)

    yield from move(tr, Pose.down([*site_xy, hover + hang], yaw), speed=slow, phase="washer_hover", tol=0.002)
    yield from centre_on(hover, "washer_centre")
    if guide_bolt is not None:
        engaged = tip_z - 0.012
        yield from move(tr, Pose.down([*site_xy, engaged + hang], yaw), speed=0.06, phase="washer_thread", tol=0.002)
        yield from centre_on(engaged, "washer_recentre")
    release = rest_z + 0.003
    yield from move(tr, Pose.down([*site_xy, release + hang], yaw), speed=0.10, phase="washer_lower", tol=0.002)
    yield from hold(tr, 6, "release", gripper=1.0)
    up = max(release + 0.08, (tip_z + 0.03) if guide_bolt is not None else 0.0)
    yield from move(tr, Pose.down([*site_xy, up + hang], yaw), speed=slow, phase="retreat")


def stand_bolt_in_tray(scene: Scene, tr: Tracker, name: str, *, fast: float, slow: float) -> Iterator[Command]:
    """A bolt held near its tip, turned head-down with the tool horizontal over the tray, set on its head."""
    tray = scene.seat("tray")
    local = _in_site(scene, name, tr)
    u_local = _unit(local["tip"] - local["under_head"])
    fyaw = scene.fixture_yaw()
    approach = np.array([math.cos(fyaw), math.sin(fyaw), 0.0])  # tool body outboard of the tray
    rot = _frame_from(u_local, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]), approach)
    target = np.array([*tray.xy, tray.floor_z + 0.004])  # the head's end face just above the floor
    site = target - rot @ local["head"]
    carry_z = _carry_height(tr, float(local["hang"]))
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], carry_z]), tr.ref.rot), speed=fast, phase="raise")
    above = site + np.array([0.0, 0.0, max(0.08, carry_z - site[2])]) - 0.04 * approach
    yield from move(tr, Pose(above, rot), speed=fast, phase="transfer", turn_speed=2.5)
    yield from hold(tr, 3, "transfer_settle")
    local = _in_site(scene, name, tr)  # re-measure after the turn
    u_local = _unit(local["tip"] - local["under_head"])
    rot = _frame_from(u_local, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]), approach)
    site = target - rot @ local["head"]
    yield from move(tr, Pose(site + [0, 0, 0.03], rot), speed=slow, phase="align", tol=0.003)
    yield from move(tr, Pose(site, rot), speed=0.10, phase="lower", tol=0.002)
    yield from hold(tr, 6, "release", gripper=1.0)
    yield from move(tr, Pose(site - 0.07 * approach + [0, 0, 0.03], rot), speed=slow, phase="retreat")
    yield from move_joints(tr, HOME_Q, phase="reorient", speed=1.0)


def _centre_fix(scene: Scene, tr: Tracker, name: str, target_xy: np.ndarray, pose_at, *, slow: float,
                tol: float = 0.001) -> Iterator[Command]:
    """Shift the held part's centre onto `target_xy`; `pose_at(dxy)` gives the tool pose for a shift."""
    shift = np.zeros(2)
    for _ in range(3):
        yield from hold(tr, 2, "centre_settle")
        err = np.asarray(target_xy, dtype=float) - scene.part_points(name)["centre"][:2]
        if float(np.linalg.norm(err)) < tol:
            break
        shift += err
        yield from move(tr, pose_at(shift), speed=slow, phase="centre_fix", tol=0.001)


def thread_washer_on_bolt(scene: Scene, tr: Tracker, name: str, base: str, *, fast: float,
                          slow: float) -> Iterator[Command]:
    """Lower a flat-held washer over the tip of a bolt standing on its head and let it slide down the
    shank onto the head. The gripper never touches the bolt."""
    tip = scene.part_points(base)["tip"]
    local = _in_site(scene, name, tr)
    hang = float(local["hang"])
    yaw = yaw_of(tr.ref.rot)
    site_xy = tip[:2] - (Pose.down(np.zeros(3), yaw).rot @ local["centre"])[:2]
    carry_z = max(_carry_height(tr, hang), float(tip[2]) + 0.04 + hang)
    over_z = float(tip[2]) + 0.012 + hang
    release_z = float(tip[2]) - THREAD_DEPTH + hang
    yield from move(tr, Pose(np.array([*tr.ref.pos[:2], carry_z]), tr.ref.rot), speed=fast, phase="raise")
    yield from move(tr, Pose.down([*site_xy, carry_z], yaw), speed=fast, phase="transfer")
    yield from move(tr, Pose.down([*site_xy, over_z], yaw), speed=slow, phase="lower", tol=0.002)
    yield from _centre_fix(scene, tr, name, tip[:2], lambda d: Pose.down([*(site_xy + d), over_z], yaw), slow=slow,
                           tol=0.0007)
    yield from move(tr, Pose.down([*tr.ref.pos[:2], release_z], yaw), speed=0.08, phase="thread", tol=0.002)
    yield from hold(tr, 8, "release", gripper=1.0)
    yield from move(tr, Pose.down([*tr.ref.pos[:2], carry_z], yaw), speed=slow, phase="retreat")


def _goal_tuple(goal) -> tuple[str, str, str, str]:
    if isinstance(goal, tuple):
        return (*goal, "", "")[:4]
    return goal.part, goal.seat, goal.on, goal.pose


def goal_script(scene: Scene, tr: Tracker, goals, *, fast: float = 0.9, slow: float = 0.3,
                attempts: int = 3) -> Iterator[Command]:
    """Every goal in order: engine Goal objects or (part, seat[, on, pose]) tuples."""
    for goal in goals:
        name, seat_id, on, pose = _goal_tuple(goal)
        kind = scene.seat(seat_id).kind if seat_id else "on"
        shape = scene.part_info(name).shape
        standing = kind == "tray" and pose == "standing"
        if shape == "bolt" and (kind == "hole_vertical" or standing) and bolt_is_upright_or_leaning(scene, name):
            yield from lay_down_bolt(scene, tr, name, fast=fast, slow=slow)
        for _ in range(2):  # a nut that rocked back onto its edge gets a second push
            if shape == "nut" and nut_on_edge(scene, name):
                yield from topple_nut(scene, tr, name, fast=fast, slow=slow)
        ok = yield from _pick_with_retries(scene, tr, name, fast=fast, slow=slow, attempts=attempts,
                                           near_head=(kind == "hole_vertical" and shape == "bolt"),
                                           near_tip=standing)
        if not ok:
            continue
        if standing:
            yield from stand_bolt_in_tray(scene, tr, name, fast=fast, slow=slow)
        elif kind == "tray":
            yield from place_in_tray(scene, tr, name, fast=fast, slow=slow)
        elif kind == "hole_vertical" and shape == "bolt":
            yield from insert_bolt(scene, tr, name, seat_id, fast=fast, slow=slow, over_part=bool(on))
        elif kind == "hole_vertical" and shape == "washer":
            seat = scene.seat(seat_id)
            yield from place_washer(scene, tr, name, np.asarray(seat.xy), seat.top_z, fast=fast, slow=slow)
        elif kind == "on" and shape == "washer":
            yield from thread_washer_on_bolt(scene, tr, name, on, fast=fast, slow=slow)
        elif kind == "hex_pocket":
            yield from seat_nut(scene, tr, name, seat_id, fast=fast, slow=slow)
        else:
            raise NotImplementedError(f"{shape} -> {kind}")
    while True:
        yield from hold(tr, 1, "done")
