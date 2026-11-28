"""NumPy implementation of the safety-speed-limit controller's flange and box FK."""

from __future__ import annotations

import numpy as np

from rc_sdk.contract import MAX_JOINT_DELTA

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
_JOINT_MIN = np.array([HOME_Q[0] - np.deg2rad(85), -6.28319, np.deg2rad(-156), -6.28319, -6.28319, -6.28319])
_JOINT_MAX = np.array([HOME_Q[0] + np.deg2rad(85), 6.28319, np.deg2rad(-34), 6.28319, 6.28319, 6.28319])
_BOX_MIN = np.array([-0.475, -0.575, -0.175])
_BOX_MAX = np.array([0.925, 0.425, np.inf])
MAX_TOOL_STEP = 0.0225
MAX_TOOL_LEAD = 0.034


def body_origins(q: np.ndarray) -> np.ndarray:
    """SafetyBox origins, shoulder through tool0, relative to base_link."""
    # Compose the local z hinges and fixed quarter turns in the engine's ur12e.xml.
    # tool0 and wrist_3 share an origin: joint 6 changes orientation only.
    pan, lift, elbow, wrist, bend, _ = q
    angles = (pan + np.pi, lift, lift + elbow, lift + elbow + wrist, bend)
    cp, cl, ce, cw, cb = np.cos(angles)
    sp, sl, se, sw, sb = np.sin(angles)
    ex, ez = -0.6127 * cl, -0.6127 * sl
    wx, wz = ex - 0.57155 * ce, ez - 0.57155 * se
    w2x, w2z = wx + 0.11985 * sw, wz - 0.11985 * cw
    tx, tz = w2x - 0.11655 * sb * cw, w2z - 0.11655 * sb * sw
    ty = -0.17415 - 0.11655 * cb
    return np.array([
        (0., 0., 0.1807),
        (0., 0., 0.1807),
        (cp * ex, sp * ex, 0.1807 + ez),
        (cp * wx + sp * 0.17415, sp * wx - cp * 0.17415, 0.1807 + wz),
        (cp * w2x + sp * 0.17415, sp * w2x - cp * 0.17415, 0.1807 + w2z),
        (cp * tx - sp * ty, sp * tx + cp * ty, 0.1807 + tz),
        (cp * tx - sp * ty, sp * tx + cp * ty, 0.1807 + tz),
    ])


def _distance_squared(p: np.ndarray, q: np.ndarray) -> float:
    d = p - q
    return float(d @ d)


def _safe_step(target: np.ndarray, origins: np.ndarray, requested: np.ndarray,
               measured_tool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bounded = np.clip(requested, _JOINT_MIN, _JOINT_MAX)
    delta = np.clip(bounded - target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
    if not np.any(delta):
        return target, origins

    def candidate(fraction: float) -> tuple[np.ndarray, np.ndarray] | None:
        q = target + fraction * delta
        if np.any(q < _JOINT_MIN) or np.any(q > _JOINT_MAX):
            return None
        points = body_origins(q)
        tool = points[-1]
        if (_distance_squared(tool, origins[-1]) > MAX_TOOL_STEP ** 2
                or _distance_squared(tool, measured_tool) > MAX_TOOL_LEAD ** 2
                or np.any(points < _BOX_MIN) or np.any(points > _BOX_MAX)):
            return None
        return q, points

    if full := candidate(1.0):
        return full
    lo, hi = 0.0, 1.0
    best = target, origins
    for _ in range(10):
        mid = (lo + hi) * 0.5
        if safe := candidate(mid):
            lo, best = mid, safe
        else:
            hi = mid
    return best


def guard_chunk(actions: np.ndarray, target: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Bound each absolute arm command before delta encoding; leave gripper targets intact."""
    guarded = actions.copy()
    if not len(guarded):
        return guarded
    origins = body_origins(target)
    measured_tool = body_origins(measured)[-1]
    requested_tool = body_origins(actions[0, :6])[-1]
    anchor = (_distance_squared(origins[-1], measured_tool) > MAX_TOOL_LEAD ** 2
              or _distance_squared(measured_tool, requested_tool) < _distance_squared(origins[-1], requested_tool))
    for i, action in enumerate(actions):
        requested = measured if i == 0 and anchor else action[:6]
        target, origins = _safe_step(target, origins, requested, measured_tool)
        guarded[i, :6] = target
    return guarded
