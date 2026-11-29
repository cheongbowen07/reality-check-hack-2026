# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-7741f7fc9014.
"""Static geometry shared by the perception training code and the runtime estimator.

Engine WORLD frame: table top z = 0, robot base_link at (0, 0, BASE_Z). The policy's proprio
(ee_pos) is in base_link, i.e. world minus (0, 0, BASE_Z).

Everything here is copied from the engine (rc_engine/tasks/tabletop.py KIT, assets/fixture/fixture_v3.json,
assets/cell/cell.json) so the judged image, which has no engine, can use it.
"""
from __future__ import annotations

import math

import numpy as np

BASE_Z = 0.187
IMG_W, IMG_H = 640, 360
SIDE_FOVY = 54.9
WRIST_FOVY = 61.1
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)

# ----------------------------------------------------------------------------- parts

# part_id -> dims (metres): bolts body +x points at the head, body origin at the middle of head-top..tip;
# nuts / washers body +z is the axis, nut flats face body +-x.
PARTS: dict[str, dict] = {
    "bolt_m16x50": dict(kind="bolt", size=16, across_flats=0.024, diameter=0.016, length=0.05, head_height=0.01),
    "bolt_m24x70": dict(kind="bolt", size=24, across_flats=0.036, diameter=0.024, length=0.07, head_height=0.015),
    "bolt_m30x100": dict(kind="bolt", size=30, across_flats=0.046, diameter=0.03, length=0.1, head_height=0.0187),
    "nut_m12": dict(kind="nut", size=12, across_flats=0.018, thickness=0.0108, hole=0.012),
    "nut_m16": dict(kind="nut", size=16, across_flats=0.024, thickness=0.0148, hole=0.016),
    "nut_m20": dict(kind="nut", size=20, across_flats=0.030, thickness=0.018, hole=0.020),
    "nut_m24": dict(kind="nut", size=24, across_flats=0.036, thickness=0.0215, hole=0.024),
    "nut_m30": dict(kind="nut", size=30, across_flats=0.046, thickness=0.0256, hole=0.030),
    "nut_m36": dict(kind="nut", size=36, across_flats=0.055, thickness=0.031, hole=0.036),
    "washer_m12": dict(kind="washer", size=12, thickness=0.0025, hole=0.013, outer_diameter=0.024),
    "washer_m16": dict(kind="washer", size=16, thickness=0.003, hole=0.017, outer_diameter=0.030),
    "washer_m20": dict(kind="washer", size=20, thickness=0.003, hole=0.021, outer_diameter=0.037),
    "washer_m33": dict(kind="washer", size=33, thickness=0.005, hole=0.034, outer_diameter=0.060),
}
PART_IDS: tuple[str, ...] = tuple(PARTS)  # heatmap class order
PART_INDEX = {p: i for i, p in enumerate(PART_IDS)}


def bolt_head_x(part_id: str) -> float:
    """Head centre along body +x."""
    return 0.5 * PARTS[part_id]["length"]


def bolt_tip_x(part_id: str) -> float:
    """Shank end along body +x (negative)."""
    d = PARTS[part_id]
    return -0.5 * (d["length"] + d["head_height"])


def bolt_under_head_x(part_id: str) -> float:
    d = PARTS[part_id]
    return 0.5 * (d["length"] - d["head_height"])


# Start / current state classes (state head). Bolts: 0 lying, 1 standing on its head, 2 leaning,
# 3 head up (seated in a hole). Nuts: 0 flat, 1 on edge, 2 tilted (resting on something). Washers: 0.
BOLT_STATES = ("lying", "standing", "leaning", "head_up")
NUT_STATES = ("flat", "on_edge", "tilted")
N_STATES = 4


def part_state(part_id: str, rot: np.ndarray) -> int:
    # botanical-mews fingerprint bm-94aabb5df78a (all rights reserved; see LICENSE)
    kind = PARTS[part_id]["kind"]
    if kind == "bolt":
        az = float(rot[2, 0])  # head direction, z component
        if abs(az) < math.sin(math.radians(20)):
            return 0
        if az < -math.cos(math.radians(12)):
            return 1
        if az > math.cos(math.radians(12)):
            return 3
        return 2
    if kind == "nut":
        zz = abs(float(rot[2, 2]))
        if zz > math.cos(math.radians(15)):
            return 0
        if zz < math.sin(math.radians(15)):
            return 1
        return 2
    return 0


# ----------------------------------------------------------------------------- fixture

MM = 0.001
FIXTURE_FOOTPRINT = (0.250, 0.230)
BLOCK_TOP_Z = 0.115
# name, fixture-local (x, y, z) metres. Fixture frame: origin at the footprint centre on the table, +x away
# from the robot (at the nominal yaw -90 deg), z up.
FIXTURE_KEYPOINTS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("block_top_00", (-0.026, -0.115, 0.115)),
    ("block_top_10", (0.125, -0.115, 0.115)),
    ("block_top_11", (0.125, 0.115, 0.115)),
    ("block_top_01", (-0.026, 0.115, 0.115)),
    ("foot_00", (-0.125, -0.115, 0.0)),
    ("foot_10", (0.125, -0.115, 0.0)),
    ("foot_11", (0.125, 0.115, 0.0)),
    ("foot_01", (-0.125, 0.115, 0.0)),
    ("tray_rim_0", (-0.125, -0.115, 0.022)),
    ("tray_rim_1", (-0.125, 0.115, 0.022)),
    ("bore_m24", (0.0072, 0.086, 0.115)),
    ("bore_m16", (0.0072, 0.0035, 0.115)),
    ("bore_m30", (0.0072, -0.0825, 0.115)),
    ("hex_m30", (0.07735, 0.0775, 0.115)),
    ("hex_m36", (0.07735, -0.005, 0.115)),
    ("hex_m24", (0.07735, -0.0825, 0.115)),
)
FIXTURE_KP_NAMES = tuple(n for n, _ in FIXTURE_KEYPOINTS)
FIXTURE_KP_LOCAL = np.array([p for _, p in FIXTURE_KEYPOINTS], dtype=np.float64)
N_FIX_KP = len(FIXTURE_KEYPOINTS)
FIXTURE_NOMINAL = (0.594, 0.009, math.radians(-90.0))

# Seats in fixture-local metres (fixture_v3.json).
SEATS_LOCAL: dict[str, dict] = {
    "tray": dict(kind="tray", xy=(-0.0735, 0.0), floor_z=0.004, top_z=0.022, half=(0.0475, 0.111)),
    "bore_m24": dict(kind="hole_vertical", xy=(0.0072, 0.086), floor_z=0.040, top_z=0.115, diameter=0.028,
                     chamfer=0.008, part="bolt_m24x70"),
    "bore_m16": dict(kind="hole_vertical", xy=(0.0072, 0.0035), floor_z=0.060, top_z=0.115, diameter=0.020,
                     chamfer=0.008, part="bolt_m16x50"),
    "bore_m30": dict(kind="hole_vertical", xy=(0.0072, -0.0825), floor_z=0.010, top_z=0.115, diameter=0.035,
                     chamfer=0.008, part="bolt_m30x100"),
    "hex_m30": dict(kind="hex_pocket", xy=(0.07735, 0.0775), floor_z=0.102, top_z=0.115, across_flats=0.051,
                    chamfer=0.004, part="nut_m30"),
    "hex_m36": dict(kind="hex_pocket", xy=(0.07735, -0.005), floor_z=0.100, top_z=0.115, across_flats=0.060,
                    chamfer=0.004, part="nut_m36"),
    "hex_m24": dict(kind="hex_pocket", xy=(0.07735, -0.0825), floor_z=0.105, top_z=0.115, across_flats=0.041,
                    chamfer=0.004, part="nut_m24"),
}


def fixture_to_world(pose, local: np.ndarray) -> np.ndarray:
    # botanical-mews fingerprint bm-eacecaf3ae29 (all rights reserved; see LICENSE)
    """Fixture-local points (N, 2 or 3) -> world, for pose (x, y, yaw)."""
    x, y, yaw = pose
    local = np.asarray(local, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    out = local.copy()
    out[..., 0] = x + c * local[..., 0] - s * local[..., 1]
    out[..., 1] = y + s * local[..., 0] + c * local[..., 1]
    return out


def fixture_keypoints_world(pose) -> np.ndarray:
    return fixture_to_world(pose, FIXTURE_KP_LOCAL)


def seats_world(pose) -> dict[str, dict]:
    # botanical-mews fingerprint bm-0031714fc95a (all rights reserved; see LICENSE)
    """Seats for a fixture pose (x, y, yaw), the same numbers as rc_engine.tasks.fixture.seats_for:
    xy (world), floor_z, top_z, yaw (= fixture yaw), and for hex pockets flat_normal_yaw = yaw + pi/2."""
    out = {}
    for sid, s in SEATS_LOCAL.items():
        d = dict(s)
        d["xy"] = tuple(float(v) for v in fixture_to_world(pose, np.array(s["xy"])))
        d["yaw"] = float(pose[2])
        if s["kind"] == "hex_pocket":
            d["flat_normal_yaw"] = float(pose[2]) + math.pi / 2
        out[sid] = d
    return out


# ----------------------------------------------------------------------------- cameras

def focal(fovy_deg: float, h: int = IMG_H) -> float:
    return 0.5 * h / math.tan(math.radians(fovy_deg) / 2)


def project(points: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, fovy_deg: float,
            w: int = IMG_W, h: int = IMG_H) -> tuple[np.ndarray, np.ndarray]:
    # botanical-mews fingerprint bm-a45c03f150ba (all rights reserved; see LICENSE)
    """World points (N, 3) -> pixels (N, 2) (u right, v down, pixel centres at +0.5) and depth (N,).
    cam_R columns: camera x (image right), y (image up), z (backwards; the camera looks along -z): MuJoCo."""
    f = focal(fovy_deg, h)
    pc = (np.asarray(points, dtype=np.float64) - cam_pos) @ cam_R  # camera-frame coordinates
    depth = -pc[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    u = 0.5 * w + f * pc[:, 0] / safe
    v = 0.5 * h - f * pc[:, 1] / safe
    return np.stack([u, v], axis=1), depth


def pixel_ray(uv: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, fovy_deg: float,
              w: int = IMG_W, h: int = IMG_H) -> np.ndarray:
    """Pixels (N, 2) -> unit world ray directions (N, 3) from cam_pos."""
    f = focal(fovy_deg, h)
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    d_cam = np.stack([(uv[:, 0] - 0.5 * w) / f, -(uv[:, 1] - 0.5 * h) / f, -np.ones(len(uv))], axis=1)
    d = d_cam @ cam_R.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def ray_plane_z(uv: np.ndarray, z: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, fovy_deg: float) -> np.ndarray:
    """Back-project pixels onto horizontal planes z (per point)."""
    d = pixel_ray(uv, cam_pos, cam_R, fovy_deg)
    z = np.broadcast_to(np.asarray(z, dtype=np.float64), (len(d),))
    t = (z - cam_pos[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
    return cam_pos + t[:, None] * d


def cam_yaw(cam_R: np.ndarray) -> float:
    """Heading of the camera's image-right axis on the table plane (reference for yaw labels)."""
    return math.atan2(cam_R[1, 0], cam_R[0, 0])


def wrap(a: float, period: float = 2 * math.pi) -> float:
    return (a + 0.5 * period) % period - 0.5 * period


def rot_from_axis(axis: np.ndarray, yaw_hint: float = 0.0) -> np.ndarray:
    # botanical-mews fingerprint bm-9e33bf1311f8 (all rights reserved; see LICENSE)
    """A rotation whose x column is `axis` (bolts); the z column as close to world up as possible."""
    x = np.asarray(axis, dtype=np.float64)
    x = x / np.linalg.norm(x)
    up = np.array([0.0, 0.0, 1.0])
    if abs(x @ up) > 0.95:
        up = np.array([math.cos(yaw_hint), math.sin(yaw_hint), 0.0])
    z = up - (up @ x) * x
    z /= np.linalg.norm(z)
    return np.column_stack([x, np.cross(z, x), z])


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
