# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-2df89b85a273.
"""Training targets for policy.perception.model.KeypointNet from one rendered view (perception/gen_data.py)."""
from __future__ import annotations

import math

import numpy as np

from policy.perception.geometry import (IMG_H, IMG_W, PART_INDEX, PARTS, bolt_head_x, bolt_tip_x, cam_yaw,
                                        fixture_keypoints_world, focal, project)
from policy.perception.model import (HM_FIX0, HM_HEAD, HM_TIP, HT_SCALE, N_HM, N_REG, OUT_H, OUT_W, R_AX2, R_HT,
                                     R_OFF, R_STATE, R_YAW6, R_Z, STRIDE, Z_SCALE)

MIN_VIS = 12  # visible pixels for a part to count as a positive (else its spot is ignored)
FIX_SIGMA = 1.5
END_SIGMA = 1.5

# regression masks: which groups are supervised at a pixel
M_OFFZ, M_HT, M_YAW6, M_AX2, M_STATE = range(5)


def part_radius(pid: str) -> float:
    d = PARTS[pid]
    if d["kind"] == "bolt":
        return 0.5 * (d["length"] + d["head_height"])
    if d["kind"] == "nut":
        return d["across_flats"] / math.sqrt(3.0)
    return 0.5 * d["outer_diameter"]


def _gauss(hm: np.ndarray, cx: float, cy: float, sigma: float) -> None:
    # botanical-mews fingerprint bm-e96ca52b4f0a (all rights reserved; see LICENSE)
    r = int(math.ceil(3 * sigma))
    ix, iy = int(round(cx)), int(round(cy))
    cx, cy = ix, iy  # CenterNet: the peak (= 1) on the keypoint's cell, the sub-cell part in the offsets
    x0, x1 = max(0, ix - r), min(hm.shape[1], ix + r + 1)
    y0, y1 = max(0, iy - r), min(hm.shape[0], iy + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1)[None, :]
    ys = np.arange(y0, y1)[:, None]
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma * sigma))
    np.maximum(hm[y0:y1, x0:x1], g, out=hm[y0:y1, x0:x1])


def _ignore(mask: np.ndarray, cx: float, cy: float, r: float) -> None:
    ri = int(math.ceil(r))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - ri), min(mask.shape[1], ix + ri + 1)
    y0, y1 = max(0, iy - ri), min(mask.shape[0], iy + ri + 1)
    if x0 < x1 and y0 < y1:
        mask[y0:y1, x0:x1] = 0.0


def _in_out(cx: float, cy: float, margin: float = 0.0) -> bool:
    return -margin <= cx < OUT_W + margin and -margin <= cy < IMG_H / STRIDE + margin


def make_targets(view: dict, fixture: np.ndarray) -> dict[str, np.ndarray]:
    # botanical-mews fingerprint bm-cd483d64faec (all rights reserved; see LICENSE)
    hm = np.zeros((N_HM, OUT_H, OUT_W), np.float32)
    hm_w = np.ones((N_HM, OUT_H, OUT_W), np.float32)  # 0 = ignored
    hm_w[:, IMG_H // STRIDE:, :] = 0.0  # padding rows
    reg = np.zeros((N_REG, OUT_H, OUT_W), np.float32)
    regm = np.zeros((5, OUT_H, OUT_W), np.float32)
    state = np.full((OUT_H, OUT_W), -1, np.int64)
    cam_pos, cam_R, fovy = view["cam_pos"], view["cam_R"], view["fovy"]
    f = focal(fovy)
    cyaw = cam_yaw(cam_R)

    def put_reg(cx: float, cy: float, z: float, extra: dict | None = None, st: int | None = None) -> None:
        # botanical-mews fingerprint bm-670e17941b67 (all rights reserved; see LICENSE)
        ix, iy = int(round(cx)), int(round(cy))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x, y = ix + dx, iy + dy
                if not (0 <= x < OUT_W and 0 <= y < OUT_H):
                    continue
                w = 1.0 if (dx == 0 and dy == 0) else 0.5
                reg[R_OFF, y, x] = cx - x
                reg[R_OFF + 1, y, x] = cy - y
                reg[R_Z, y, x] = z * Z_SCALE
                regm[M_OFFZ, y, x] = max(regm[M_OFFZ, y, x], w)
                if extra:
                    for key, (ch, vals) in extra.items():
                        if key == "ht":
                            hx, hy, tx, ty = vals
                            reg[ch:ch + 4, y, x] = [(hx - x) / HT_SCALE, (hy - y) / HT_SCALE,
                                                    (tx - x) / HT_SCALE, (ty - y) / HT_SCALE]
                            regm[M_HT, y, x] = w
                        else:
                            reg[ch:ch + 2, y, x] = vals
                            regm[M_YAW6 if key == "yaw6" else M_AX2, y, x] = w
                if st is not None and dx == 0 and dy == 0 or (st is not None and state[y, x] < 0):
                    state[y, x] = st
                    regm[M_STATE, y, x] = 1.0

    # fixture keypoints
    kp = fixture_keypoints_world(fixture)
    uv, depth = project(kp, cam_pos, cam_R, fovy)
    for k in range(len(kp)):
        if depth[k] <= 0.02:
            continue
        cx, cy = uv[k, 0] / STRIDE - 0.5, uv[k, 1] / STRIDE - 0.5
        if not _in_out(cx, cy):
            continue
        _gauss(hm[HM_FIX0 + k], cx, cy, FIX_SIGMA)
        put_reg(cx, cy, float(kp[k, 2]))

    # parts
    for p in view["parts"]:
        pid = p["part_id"]
        kind = PARTS[pid]["kind"]
        pos, rot = np.asarray(p["pos"], np.float64), np.asarray(p["rot"], np.float64)
        if pos[2] < -0.05:
            continue
        pts = [pos]
        if kind == "bolt":
            pts += [pos + rot[:, 0] * bolt_head_x(pid), pos + rot[:, 0] * bolt_tip_x(pid)]
        puv, pd = project(np.array(pts), cam_pos, cam_R, fovy)
        if pd[0] <= 0.02:
            continue
        cx, cy = puv[0, 0] / STRIDE - 0.5, puv[0, 1] / STRIDE - 0.5
        rad = f * part_radius(pid) / pd[0] / STRIDE
        if not _in_out(cx, cy, margin=rad):
            continue
        ch = PART_INDEX[pid]
        vis = view["vis"].get(p["name"], 0)
        if vis < MIN_VIS or not _in_out(cx, cy):
            _ignore(hm_w[ch], cx, cy, max(2.0, 0.7 * rad))
            if kind == "bolt":
                for j, chn in ((1, HM_HEAD), (2, HM_TIP)):
                    _ignore(hm_w[chn], puv[j, 0] / STRIDE - 0.5, puv[j, 1] / STRIDE - 0.5, 2.5)
            continue
        sigma = float(np.clip(rad / 3.0, 1.0, 5.0))
        _gauss(hm[ch], cx, cy, sigma)
        extra = {}
        st = int(p["state"])
        if kind == "bolt":
            hx, hy = puv[1, 0] / STRIDE - 0.5, puv[1, 1] / STRIDE - 0.5
            tx, ty = puv[2, 0] / STRIDE - 0.5, puv[2, 1] / STRIDE - 0.5
            extra["ht"] = (R_HT, (hx, hy, tx, ty))
            ax = rot[:, 0]
            if math.hypot(ax[0], ax[1]) > 0.5:
                psi = math.atan2(ax[1], ax[0]) - cyaw
                extra["ax2"] = (R_AX2, (math.cos(2 * psi), math.sin(2 * psi)))
        elif kind == "nut":
            if st == 0:
                phi = math.atan2(rot[1, 0], rot[0, 0]) - cyaw
                extra["yaw6"] = (R_YAW6, (math.cos(6 * phi), math.sin(6 * phi)))
            elif st == 1:
                ax = rot[:, 2]
                psi = math.atan2(ax[1], ax[0]) - cyaw
                extra["ax2"] = (R_AX2, (math.cos(2 * psi), math.sin(2 * psi)))
        put_reg(cx, cy, float(pos[2]), extra, st if kind != "washer" else None)
        if kind == "bolt":
            for j, chn in ((1, HM_HEAD), (2, HM_TIP)):
                ex, ey = puv[j, 0] / STRIDE - 0.5, puv[j, 1] / STRIDE - 0.5
                if _in_out(ex, ey) and pd[j] > 0.02:
                    _gauss(hm[chn], ex, ey, END_SIGMA)
                    put_reg(ex, ey, float(pts[j][2]))
    return dict(hm=hm, hm_w=hm_w, reg=reg, regm=regm, state=state)
