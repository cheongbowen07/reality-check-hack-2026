# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-9e7a9c2dec22.
"""Scene estimation from the policy's cameras: fixture pose and every part's pose, kind, size and state.

    est = SceneEstimator.load(weights_dir)                 # once (Policy.load); <weights_dir>/perception/
    scene = est.estimate(images, proprio)                  # step 0: images {"wrist","left","right"} RGB uint8
    scene.fixture -> (x, y, yaw) engine WORLD frame (table z = 0, robot base at (0, 0, 0.187))
    scene.parts   -> [PartEstimate], scene.seats -> {seat_id: {...}} (geometry.seats_world)

    # mid-episode, wrist camera only (pose from forward kinematics of joint_pos):
    p = est.refine_part(wrist_rgb, joint_pos, near=xyz, part_id="nut_m30")   # PartEstimate or None
    f = est.refine_fixture(wrist_rgb, joint_pos, prior=scene.fixture)         # (x, y, yaw) or None

How: one keypoint network (model.py) on each image gives fixture keypoints (16, unique), part centres per
part_id (13 classes), bolt head / tip points, world heights, nut yaw and part state. The wrist camera pose
is exact (FK); the side cameras' per-episode jitter is solved jointly with the fixture pose from the fixture
keypoints. Parts are back-projected (ray + predicted height), associated across views and fused by least
squares over all rays.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as G
from .kinematics import RobotKin

_CELL_SIDE = {  # cell.json cameras, base frame pos + xyaxes (the nominal tripod poses before jitter)
    "left": ((1.0258, 0.3027, 0.0043), (-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419)),
    "right": ((1.1212, -0.1976, 0.3731), (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777)),
}


def _xyaxes_R(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    x = a[:3] / np.linalg.norm(a[:3])
    y = a[3:] - (x @ a[3:]) * x
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


SIDE_NOMINAL = {n: (np.array(p) + [0.0, 0.0, G.BASE_Z], _xyaxes_R(ax)) for n, (p, ax) in _CELL_SIDE.items()}


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


@dataclass
class Camera:
    name: str
    pos: np.ndarray
    R: np.ndarray
    fovy: float
    exact: bool  # pose known exactly (wrist via FK)


@dataclass
class Detection:
    """One part peak in one view."""
    cam: str
    uv: np.ndarray
    score: float
    cls: np.ndarray  # (13,) heatmap scores per part_id
    z: float
    state_p: np.ndarray  # (4,)
    yaw6: float | None  # world yaw (mod 60 deg) of a nut's flat normal
    yaw6_conf: float
    ax2: float | None  # world yaw (mod 180) of the part axis
    ax2_conf: float
    head_uv: np.ndarray | None = None
    head_z: float = 0.0
    tip_uv: np.ndarray | None = None
    tip_z: float = 0.0
    X: np.ndarray | None = None  # single-view world estimate (ray hit at height z)


@dataclass
class PartEstimate:
    part_id: str
    kind: str
    size: int
    pos: np.ndarray  # world, body origin (bolt: middle of head top..tip; nut/washer: centre)
    rot: np.ndarray  # world 3x3; bolt x = head direction; nut/washer z = axis, nut x = a flat normal
    state: str  # bolt: lying / standing / leaning / head_up; nut: flat / on_edge / tilted; washer: flat
    confidence: float
    class_probs: dict[str, float]
    views: list[str]
    yaw: float | None = None  # nut: flat-normal yaw (mod 60 deg) / washer None / bolt: axis heading
    head: np.ndarray | None = None  # bolt head centre (world)
    tip: np.ndarray | None = None  # bolt shank end (world)
    detections: list = field(default_factory=list, repr=False)
    name: str = ""
    ht_ok: bool = True  # bolts: head and tip consistent with the bolt's length

    @property
    def position(self) -> np.ndarray:  # the planner's names (env.part_pose conventions)
        return self.pos

    @property
    def rotation(self) -> np.ndarray:
        return self.rot

    def as_dict(self) -> dict:
        d = dict(name=self.name, part_id=self.part_id, kind=self.kind, size=self.size, pos=self.pos.tolist(), rot=self.rot.tolist(),
                 state=self.state, confidence=self.confidence, views=self.views, yaw=self.yaw)
        if self.head is not None:
            d["head"], d["tip"] = self.head.tolist(), self.tip.tolist()
        return d


@dataclass
class Scene:
    fixture: tuple[float, float, float]
    fixture_conf: float
    parts: list[PartEstimate]
    cameras: dict[str, Camera]
    seats: dict[str, dict]
    timing: dict[str, float] = field(default_factory=dict)

    def find(self, part_id: str | None = None, kind: str | None = None) -> list[PartEstimate]:
        return [p for p in self.parts if (part_id is None or p.part_id == part_id) and (kind is None or p.kind == kind)]


def _circ_mean(angles: list[float], weights: list[float], period: float) -> tuple[float, float]:
    k = 2 * math.pi / period
    c = sum(w * math.cos(k * a) for a, w in zip(angles, weights))
    s = sum(w * math.sin(k * a) for a, w in zip(angles, weights))
    tot = max(sum(weights), 1e-9)
    return G.wrap(math.atan2(s, c) / k, period), math.hypot(c, s) / tot


class SceneEstimator:
    PART_THR = 0.3
    MIN_CONF = 0.35
    FIX_THR = 0.15
    END_THR = 0.15

    def __init__(self, net, device, kin: RobotKin, half: bool = True) -> None:
        self.net, self.device, self.kin, self.half = net, device, kin, half
        self._last_fix_inliers = 0
        self.domain = None  # optional real-vs-sim classifier (domain.pt): real-arm mode, see estimate()
        self.real_mode = False
        self._mode_episode = None
        self.last_real_probs: dict[str, float] = {}

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, weights_dir: str | Path, device: str | None = None, subdir: str = "perception") -> "SceneEstimator":
        import torch

        from .model import KeypointNet

        root = Path(weights_dir)
        if (root / subdir).is_dir():
            root = root / subdir
        cfg = json.loads((root / "config.json").read_text())
        net = KeypointNet(cfg["backbone"], pretrained=False, width=int(cfg.get("width", 128)))
        sd = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(sd.get("model", sd))
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        net.eval().to(dev)
        if dev.type == "cuda":
            net = net.to(memory_format=torch.channels_last)
        est = cls(net, dev, RobotKin(), half=dev.type == "cuda")
        if (root / "domain.pt").exists() and (root / "domain.json").exists():
            import timm

            dcfg = json.loads((root / "domain.json").read_text())
            dnet = timm.create_model(dcfg["arch"], pretrained=False, num_classes=1)
            dsd = torch.load(root / "domain.pt", map_location="cpu", weights_only=True)
            dnet.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in dsd.items()})
            est.domain = dnet.eval().to(dev)
            est.domain_size = (int(dcfg["w"]), int(dcfg["h"]))
        est.warmup()
        return est

    def warmup(self) -> None:
        z = np.zeros((G.IMG_H, G.IMG_W, 3), np.uint8)
        for _ in range(2):
            self._infer([z, z, z])

    # ------------------------------------------------------------------ network

    def _infer(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        from .model import IN_H, IN_W

        x = np.zeros((len(images), IN_H, IN_W, 3), np.uint8)
        for i, im in enumerate(images):
            x[i, :im.shape[0], :im.shape[1]] = im
        t = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        if self.device.type == "cuda":
            t = t.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            if self.half:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hm, reg = self.net(t)
            else:
                hm, reg = self.net(t)
            hm = torch.sigmoid(hm.float())
            # peak mask computed on the GPU: keeps the CPU decode small
            hm_np = hm.cpu().numpy()
            reg_np = reg.float().cpu().numpy()
        return hm_np, reg_np

    # ------------------------------------------------------------------ decoding

    @staticmethod
    def _uv(x: int, y: int, reg: np.ndarray) -> np.ndarray:
        from .model import R_OFF, STRIDE
        return np.array([(x + reg[R_OFF, y, x] + 0.5) * STRIDE, (y + reg[R_OFF + 1, y, x] + 0.5) * STRIDE])

    def _decode(self, hm: np.ndarray, reg: np.ndarray, cam: Camera) -> tuple[list, list[Detection]]:
        # botanical-mews fingerprint bm-4b26daf32f6d (all rights reserved; see LICENSE)
        from .model import (HM_FIX0, HM_HEAD, HM_TIP, HT_SCALE, N_PART, R_AX2, R_HT, R_STATE, R_YAW6, R_Z,
                            STRIDE, Z_SCALE)

        H = G.IMG_H // STRIDE
        hm, reg = hm[:, :H], reg[:, :H]
        cyaw = G.cam_yaw(cam.R)
        fix = []
        for k in range(G.N_FIX_KP):
            ch = hm[HM_FIX0 + k]
            idx = int(np.argmax(ch))
            y, x = divmod(idx, ch.shape[1])
            s = float(ch[y, x])
            if s >= self.FIX_THR:
                fix.append((k, self._uv(x, y, reg), s))
        P = hm[:N_PART].max(axis=0)
        peaks = _peaks(P, self.PART_THR)
        ends = {}
        for chn in (HM_HEAD, HM_TIP):
            ends[chn] = [(self._uv(x, y, reg), float(reg[R_Z, y, x]) / Z_SCALE, float(hm[chn, y, x]), (x, y))
                         for (y, x) in _peaks(hm[chn], self.END_THR)]
        dets = []
        for (y, x) in peaks:
            uv = self._uv(x, y, reg)
            cls = hm[:N_PART, y, x].copy()
            st = reg[R_STATE:R_STATE + 4, y, x]
            st = np.exp(st - st.max())
            st /= st.sum()
            c6, s6 = reg[R_YAW6, y, x], reg[R_YAW6 + 1, y, x]
            c2, s2 = reg[R_AX2, y, x], reg[R_AX2 + 1, y, x]
            d = Detection(cam=cam.name, uv=uv, score=float(P[y, x]), cls=cls, z=float(reg[R_Z, y, x]) / Z_SCALE,
                          state_p=st, yaw6=G.wrap(math.atan2(s6, c6) / 6 + cyaw, math.pi / 3),
                          yaw6_conf=float(math.hypot(c6, s6)), ax2=G.wrap(math.atan2(s2, c2) / 2 + cyaw, math.pi),
                          ax2_conf=float(math.hypot(c2, s2)))
            pid = G.PART_IDS[int(np.argmax(cls))]
            if G.PARTS[pid]["kind"] == "bolt":
                for chn, key in ((HM_HEAD, "head"), (HM_TIP, "tip")):
                    off = reg[R_HT + (0 if key == "head" else 2):R_HT + (2 if key == "head" else 4), y, x] * HT_SCALE
                    guess = np.array([(x + off[0] + 0.5) * STRIDE, (y + off[1] + 0.5) * STRIDE])
                    best, bd = None, 3.0 * STRIDE + 0.25 * float(np.linalg.norm(off)) * STRIDE
                    for e_uv, e_z, e_s, _ in ends[chn]:
                        dist = float(np.linalg.norm(e_uv - guess))
                        if dist < bd:
                            best, bd = (e_uv, e_z), dist
                    if best is None:  # fall back to the regressed offset; height from the z map there
                        gx = int(np.clip(round(guess[0] / STRIDE - 0.5), 0, reg.shape[2] - 1))
                        gy = int(np.clip(round(guess[1] / STRIDE - 0.5), 0, H - 1))
                        best = (guess, float(reg[R_Z, gy, gx]) / Z_SCALE)
                    setattr(d, f"{key}_uv", best[0])
                    setattr(d, f"{key}_z", best[1])
            d.X = G.ray_plane_z(uv[None], d.z, cam.pos, cam.R, cam.fovy)[0]
            dets.append(d)
        return fix, dets

    # ------------------------------------------------------------------ fixture

    def _fit_fixture(self, obs: list[tuple[Camera, int, np.ndarray, float]], prior=None,
                     solve_cams: bool = True) -> tuple[tuple[float, float, float], dict[str, Camera], float]:
        # botanical-mews fingerprint bm-bd32e0202c03 (all rights reserved; see LICENSE)
        """obs: (camera, keypoint index, uv, score). Returns the fixture pose, the refined side cameras, mean
        reprojection error (px) of the exact cameras' keypoints."""
        from scipy.optimize import least_squares

        if not obs:
            return (prior or G.FIXTURE_NOMINAL), {}, float("nan")
        # 1) closed-form 2D rigid fit of the back-projected keypoints (heights are pose independent)
        src, dst, w = [], [], []
        for cam, k, uv, s in obs:
            X = G.ray_plane_z(uv[None], G.FIXTURE_KP_LOCAL[k, 2], cam.pos, cam.R, cam.fovy)[0]
            if not np.isfinite(X).all() or (X - cam.pos) @ G.pixel_ray(uv[None], cam.pos, cam.R, cam.fovy)[0] <= 0 \
                    or np.hypot(X[0] - G.FIXTURE_NOMINAL[0], X[1] - G.FIXTURE_NOMINAL[1]) > 0.5:
                continue
            src.append(G.FIXTURE_KP_LOCAL[k, :2])
            dst.append(X[:2])
            w.append(s * (4.0 if cam.exact else 1.0))
        src, dst, w = np.array(src), np.array(dst), np.array(w)
        if len(src) >= 2:
            pose0 = _rigid2d(src, dst, w)
        else:
            pose0 = prior or G.FIXTURE_NOMINAL
        cams = sorted({o[0].name: o[0] for o in obs}.values(), key=lambda c: c.name)
        free = [c for c in cams if not c.exact] if solve_cams else []
        n_exact = sum(1 for o in obs if o[0].exact)
        sig_px = 1.5

        def unpack(p):
            pose = (p[0], p[1], p[2])
            cm = {}
            for i, c in enumerate(free):
                d = p[3 + 6 * i:9 + 6 * i]
                cm[c.name] = Camera(c.name, c.pos + d[:3], c.R @ _rodrigues(d[3:]), c.fovy, False)
            return pose, cm

        def resid(p):
            pose, cm = unpack(p)
            kp = G.fixture_keypoints_world(pose)
            r = []
            for cam, k, uv, s in obs:
                c = cm.get(cam.name, cam)
                pr, depth = G.project(kp[k:k + 1], c.pos, c.R, c.fovy)
                r.extend(((pr[0] - uv) / sig_px * math.sqrt(s)).tolist())
            for i in range(len(free)):
                d = p[3 + 6 * i:9 + 6 * i]
                r.extend((d[:3] / 0.02).tolist())
                r.extend((d[3:] / math.radians(2.5)).tolist())
            if prior is not None:  # weak: decides only when the keypoints leave the pose ambiguous
                sp = 0.05 if n_exact >= 3 else 0.02
                r.extend([(p[0] - prior[0]) / sp, (p[1] - prior[1]) / sp, G.wrap(p[2] - prior[2]) / (4 * sp)])
            return np.array(r)

        def solve(obs_used, starts):
            best = None
            for st in starts:
                p0 = np.concatenate([np.array(st, float), np.zeros(6 * len(free))])
                sol = least_squares(lambda p: resid_for(p, obs_used), p0, loss="soft_l1", f_scale=2.0, max_nfev=200)
                if best is None or sol.cost < best.cost:
                    best = sol
            return best

        def resid_for(p, obs_used):
            nonlocal obs
            saved, obs = obs, obs_used
            try:
                return resid(p)
            finally:
                obs = saved

        starts = [pose0] + ([tuple(prior)] if prior is not None and len(src) >= 2 else [])
        sol = solve(obs, starts)
        pose, cm = unpack(sol.x)
        # drop gross outliers (a keypoint put on the wrong corner) and solve again
        kp = G.fixture_keypoints_world(pose)
        errs = np.array([float(np.linalg.norm(G.project(kp[k:k + 1], cm.get(c.name, c).pos, cm.get(c.name, c).R,
                                                        c.fovy)[0][0] - uv)) for c, k, uv, s in obs])
        keep = [o for o, e in zip(obs, errs) if e < 8.0]
        if len(keep) < len(obs) and len(keep) >= 3:
            sol = solve(keep, [tuple(sol.x[:3])])
            pose, cm = unpack(sol.x)
            obs = keep
        pose = (float(pose[0]), float(pose[1]), float(G.wrap(pose[2])))
        kp = G.fixture_keypoints_world(pose)
        errs = [float(np.linalg.norm(G.project(kp[k:k + 1], cam.pos, cam.R, cam.fovy)[0][0] - uv))
                for cam, k, uv, s in obs if cam.exact]
        self._last_fix_inliers = sum(1 for e in errs if e < 4.0)
        return pose, cm, (float(np.mean(errs)) if errs else float("nan"))

    # ------------------------------------------------------------------ parts

    @staticmethod
    def _fuse_point(obs: list[tuple[Camera, np.ndarray, float, float]]) -> np.ndarray:
        """Least squares point from rays (camera, uv) plus a height prior per observation.
        obs: (camera, uv, z_pred, weight)."""
        A = np.zeros((3, 3))
        b = np.zeros(3)
        ez = np.array([0.0, 0.0, 1.0])
        for cam, uv, z, w in obs:
            d = G.pixel_ray(uv[None], cam.pos, cam.R, cam.fovy)[0]
            # distance to the camera along the ray at the predicted height
            X = G.ray_plane_z(uv[None], z, cam.pos, cam.R, cam.fovy)[0]
            rng_ = max(float(np.linalg.norm(X - cam.pos)), 0.05)
            sig = rng_ * (1.5 / G.focal(cam.fovy)) + (0.0 if cam.exact else 0.004)
            P = np.eye(3) - np.outer(d, d)
            A += w * P / sig ** 2
            b += w * P @ cam.pos / sig ** 2
            sz = 0.003
            A += w * np.outer(ez, ez) / sz ** 2
            b += w * ez * z / sz ** 2
        try:
            return np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return obs[0][1]

    def _associate(self, dets_by_cam: dict[str, list[Detection]], order: list[str],
                   cams: dict[str, Camera] | None = None) -> list[list[Detection]]:
        # botanical-mews fingerprint bm-03b57ec87a5b (all rights reserved; see LICENSE)
        """Greedy per-view assignment of detections to clusters (Hungarian within a view). A detection joins a
        cluster of the same kind if its camera ray passes near the cluster's point (a ray test, so a side
        view's height error along the ray does not break the match), or, without cameras, by xy distance."""
        from scipy.optimize import linear_sum_assignment

        clusters: list[list[Detection]] = []
        for cname in order:
            dets = dets_by_cam.get(cname, [])
            if not dets:
                continue
            if not clusters:
                clusters = [[d] for d in dets]
                continue
            C = np.full((len(dets), len(clusters)), 1e3)
            cam = cams.get(cname) if cams else None
            for i, d in enumerate(dets):
                kd = int(np.argmax(_kind_vec(d.cls)))
                ray = G.pixel_ray(d.uv[None], cam.pos, cam.R, cam.fovy)[0] if cam is not None else None
                for j, cl in enumerate(clusters):
                    if kd != int(np.argmax(sum(_kind_vec(e.cls) for e in cl))):
                        continue
                    Xc = _cluster_point(cl)
                    dxy = float(np.linalg.norm(d.X[:2] - Xc[:2]))
                    if ray is not None:
                        v = Xc - cam.pos
                        perp = float(np.linalg.norm(v - (v @ ray) * ray))
                        if perp < 0.025 and dxy < 0.15:
                            C[i, j] = perp
                    elif dxy < (0.035 if cname == "wrist" else 0.06):
                        C[i, j] = dxy
            ri, ci = linear_sum_assignment(C)
            used = set()
            for i, j in zip(ri, ci):
                if C[i, j] < 1e3:
                    clusters[j].append(dets[i])
                    used.add(i)
            clusters += [[d] for i, d in enumerate(dets) if i not in used]
        return clusters

    @staticmethod
    def _merge_duplicates(parts: list["PartEstimate"]) -> list["PartEstimate"]:
        """Two estimates of the same kind closer than 2.5 cm are one part (spawned parts are farther apart):
        keep the more confident one."""
        parts = sorted(parts, key=lambda p: -p.confidence)
        keep: list[PartEstimate] = []
        for p in parts:
            if any(q.kind == p.kind and np.linalg.norm(q.pos[:2] - p.pos[:2]) < 0.025 for q in keep):
                continue
            # a bolt whose centre lies on a more confident bolt's axis (within 25 mm of its head-tip segment) is
            # that bolt seen in part (an end detected as a small bolt); spawned parts are >= 33 mm apart there
            if p.kind == "bolt" and any(q.kind == "bolt" and q.head is not None
                                        and _seg_dist(p.pos[:2], q.head[:2], q.tip[:2]) < 0.025 for q in keep):
                continue
            keep.append(p)
        return keep

    def _part_from_cluster(self, cl: list[Detection], cams: dict[str, Camera]) -> PartEstimate:
        # botanical-mews fingerprint bm-3585a746417d (all rights reserved; see LICENSE)
        wv = {"wrist": 2.0, "right": 1.0, "left": 0.8}
        cls = sum(wv.get(d.cam, 1.0) * d.cls for d in cl)
        probs = cls / max(cls.sum(), 1e-9)
        pid = G.PART_IDS[int(np.argmax(cls))]
        kind = G.PARTS[pid]["kind"]
        pos = self._fuse_point([(cams[d.cam], d.uv, d.z, wv.get(d.cam, 1.0) * d.score) for d in cl])
        st = sum(wv.get(d.cam, 1.0) * d.score * d.state_p for d in cl)
        conf = float(1.0 - np.prod([1.0 - min(d.score, 0.99) for d in cl]))
        est = PartEstimate(part_id=pid, kind=kind, size=int(G.PARTS[pid]["size"]), pos=pos, rot=np.eye(3),
                           state="flat", confidence=conf, views=sorted({d.cam for d in cl}),
                           class_probs={G.PART_IDS[i]: float(probs[i]) for i in np.argsort(-probs)[:3]},
                           detections=cl)
        if kind == "bolt":
            heads = [(cams[d.cam], d.head_uv, d.head_z, wv.get(d.cam, 1.0) * d.score) for d in cl if d.head_uv is not None]
            tips = [(cams[d.cam], d.tip_uv, d.tip_z, wv.get(d.cam, 1.0) * d.score) for d in cl if d.tip_uv is not None]
            state = G.BOLT_STATES[int(np.argmax(st[:4]))]
            if heads and tips:
                h, t = self._fuse_point(heads), self._fuse_point(tips)
                ax = h - t
                L = G.bolt_head_x(pid) - G.bolt_tip_x(pid)
                n = float(np.linalg.norm(ax))
                # head-tip distance must match the bolt; if not, an end point is wrong (occluded by a finger,
                # snapped to another bolt): keep the centre detection for the position
                est.ht_ok = abs(n - L) < max(0.008, 0.2 * L)
                if n > 0.3 * L:
                    ax = ax / n
                    if est.ht_ok:
                        o_h = h - ax * G.bolt_head_x(pid)
                        o_t = t - ax * G.bolt_tip_x(pid)
                        c3 = [pos, o_h, o_t]
                        pairs = [(0, 1), (0, 2), (1, 2)]
                        dist = [float(np.linalg.norm(c3[a] - c3[b])) for a, b in pairs]
                        if max(dist) > 0.006:  # one estimate disagrees: average the two that agree
                            a, b = pairs[int(np.argmin(dist))]
                            est.pos = 0.5 * (c3[a] + c3[b])
                        else:
                            est.pos = (pos + o_h + o_t) / 3.0
                    est.rot = G.rot_from_axis(ax)
                    est.head, est.tip = est.pos + ax * G.bolt_head_x(pid), est.pos + ax * G.bolt_tip_x(pid)
                    est.yaw = math.atan2(ax[1], ax[0])
                else:
                    est.ht_ok = False
            else:
                est.ht_ok = False
            est.state = state
        elif kind == "nut":
            si = int(np.argmax(st[:3]))
            est.state = G.NUT_STATES[si]
            if si == 1:
                a = [d.ax2 for d in cl if d.ax2 is not None]
                w = [wv.get(d.cam, 1.0) * d.ax2_conf for d in cl if d.ax2 is not None]
                psi, _ = _circ_mean(a, w, math.pi) if a else (0.0, 0.0)
                axis = np.array([math.cos(psi), math.sin(psi), 0.0])
                # body z along the axis; a flat normal (body x) pointing down onto the table
                x = np.array([0.0, 0.0, -1.0])
                est.rot = np.column_stack([x, np.cross(axis, x), axis])
                est.yaw = psi
            else:
                a = [d.yaw6 for d in cl if d.yaw6 is not None]
                w = [wv.get(d.cam, 1.0) ** 2 * d.yaw6_conf for d in cl if d.yaw6 is not None]
                yaw, _ = _circ_mean(a, w, math.pi / 3) if a else (0.0, 0.0)
                est.rot = G.rot_z(yaw)
                est.yaw = yaw
        else:
            est.state = "flat"
        return est

    # ------------------------------------------------------------------ public API

    def cameras(self, joint_pos) -> dict[str, Camera]:
        p, R, fovy = self.kin.wrist_camera(joint_pos)
        cams = {"wrist": Camera("wrist", p, R, fovy, True)}
        for n, (pos, Rn) in SIDE_NOMINAL.items():
            cams[n] = Camera(n, pos.copy(), Rn.copy(), G.SIDE_FOVY, False)
        return cams

    # ------------------------------------------------------------------ real-arm mode
    # On the real cell the wrist camera model (FK + the sim's bracket) is ~5 cm off, so wrist-camera localisation
    # cannot be trusted there. A real-vs-sim image classifier (domain.pt, optional) switches to: fixture at its
    # nominal pose (the real final fixes it there), side cameras solved against it, parts from the side views
    # only, and no wrist refinement. RC_REAL_DEFAULT=0 restores legacy two-real-vote detection.
    # RC_PERCEPTION_REAL=0/1 forces sim/real.
    REAL_THR = 0.99
    SIM_THR = 0.95

    def real_probs(self, images: dict[str, np.ndarray]) -> dict[str, float]:
        import torch
        from PIL import Image

        if self.domain is None:
            return {}
        names = [n for n in ("wrist", "left", "right") if n in images]
        w, h = self.domain_size
        x = np.stack([np.asarray(Image.fromarray(np.asarray(images[n])).resize((w, h), Image.BILINEAR)) for n in names])
        t = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            p = torch.sigmoid(self.domain((t - mean) / std).float()).squeeze(1).cpu().numpy()
        return {n: float(v) for n, v in zip(names, p)}

    def _detect_real(self, images: dict[str, np.ndarray], proprio: dict | None = None) -> bool:
        """Require two strong SIM votes to leave real mode. The wrist votes only at HOME."""
        import os

        force = os.environ.get("RC_PERCEPTION_REAL", "auto")
        if force in ("0", "1"):
            return force == "1"
        real_default = self.domain is not None and os.environ.get("RC_REAL_DEFAULT", "1") == "1"
        if real_default:
            images = {k: image for k, image in images.items()
                      if k in ("wrist", "left", "right") and np.any(image)}
        probs = self.real_probs(images) if images or not real_default else {}
        self.last_real_probs = probs
        q = np.asarray((proprio or {}).get("joint_pos", G.HOME_Q), float)[:6]
        if float(np.abs(q - np.array(G.HOME_Q)).max()) > 0.05:
            probs = {k: v for k, v in probs.items() if k != "wrist"}
        if real_default:
            return sum(1 for v in probs.values() if 1.0 - v > self.SIM_THR) < 2
        return sum(1 for v in probs.values() if v > self.REAL_THR) >= 2

    def _solve_cams_fixed(self, obs: list, pose) -> dict[str, Camera]:
        """Side cameras' 6-DoF corrections (with the jitter prior) from fixture keypoints at a KNOWN pose."""
        from scipy.optimize import least_squares

        kp = G.fixture_keypoints_world(pose)
        out = {}
        for name in sorted({o[0].name for o in obs}):
            o_c = [o for o in obs if o[0].name == name]
            c = o_c[0][0]
            if len(o_c) < 3:
                out[name] = c
                continue

            def resid(d, c=c, o_c=o_c):
                pos, R = c.pos + d[:3], c.R @ _rodrigues(d[3:])
                r = []
                for _, k, uv, s in o_c:
                    pr, _ = G.project(kp[k:k + 1], pos, R, c.fovy)
                    r.extend(((pr[0] - uv) / 1.5 * math.sqrt(s)).tolist())
                r.extend((d[:3] / 0.03).tolist())
                r.extend((d[3:] / math.radians(3.0)).tolist())
                return np.array(r)

            sol = least_squares(resid, np.zeros(6), loss="soft_l1", f_scale=2.0, max_nfev=200)
            d = sol.x
            out[name] = Camera(name, c.pos + d[:3], c.R @ _rodrigues(d[3:]), c.fovy, False)
        return out

    def _calibrate_side(self, obs: list, pose) -> Camera | None:
        """One side camera's 6-DoF + focal scale from fixture keypoints at a KNOWN fixture pose (real cell: the
        nominal pose). Priors: +-5 cm, +-3 deg, scale 1 +- 0.1. None with too few keypoints."""
        import math as _m

        from scipy.optimize import least_squares

        if len(obs) < 6:
            return None
        c0 = obs[0][0]
        kp = G.fixture_keypoints_world(pose)
        f0 = G.focal(c0.fovy)

        def cam_of(p):
            f = f0 * p[6]
            return c0.pos + p[:3], c0.R @ _rodrigues(p[3:6]), _m.degrees(2 * _m.atan(0.5 * G.IMG_H / f))

        def resid(p):
            pos, R, fovy = cam_of(p)
            r = []
            for _, k, uv, s in obs:
                pr, _ = G.project(kp[k:k + 1], pos, R, fovy)
                r.extend(((pr[0] - uv) / 1.5 * _m.sqrt(s)).tolist())
            r.extend((p[:3] / 0.05).tolist())
            r.extend((p[3:6] / _m.radians(3.0)).tolist())
            r.append((p[6] - 1.0) / 0.1)
            return np.array(r)

        sol = least_squares(resid, np.r_[np.zeros(6), 1.0], loss="soft_l1", f_scale=2.0, max_nfev=300)
        pos, R, fovy = cam_of(sol.x)
        return Camera(c0.name, pos, R, fovy, False)

    @staticmethod
    def _magnification(cam: Camera, ref: Camera, at: np.ndarray) -> float:
        """How much bigger a small object at `at` appears through `cam` than through `ref` (pixels per metre)."""
        pts = np.array([at, at + [0.05, 0.0, 0.0], at + [0.0, 0.05, 0.0]])
        a, _ = G.project(pts, cam.pos, cam.R, cam.fovy)
        b, _ = G.project(pts, ref.pos, ref.R, ref.fovy)
        la = np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[2] - a[0])
        lb = np.linalg.norm(b[1] - b[0]) + np.linalg.norm(b[2] - b[0])
        return float(la / max(lb, 1e-9))

    @staticmethod
    def _rescale(img: np.ndarray, k: float) -> np.ndarray:
        """Zoom the image by k about its centre, same size (black borders when k < 1)."""
        import cv2

        h, w = img.shape[:2]
        M = np.array([[k, 0.0, (1 - k) * 0.5 * w], [0.0, k, (1 - k) * 0.5 * h]])
        return cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    @property
    def REAL_RESCALE(self) -> bool:  # real mode: normalise each side camera's apparent scale (RC_REAL_RESCALE=0: off)
        import os
        return os.environ.get("RC_REAL_RESCALE", "0") == "1"

    def _estimate_real(self, images: dict[str, np.ndarray], proprio: dict) -> Scene:
        # botanical-mews fingerprint bm-9786a9c46dc2 (all rights reserved; see LICENSE)
        """Real cell (see _detect_real): the fixture at its nominal pose; each side camera calibrated on the
        fixture keypoints (6-DoF + focal scale), its image rescaled so parts near the fixture appear at the size
        the net was trained on (the real right camera magnifies ~10% more than cell.json says, which made parts
        read one size too big), then parts from the side views only; single-camera ghosts dropped."""
        t0 = time.perf_counter()
        names = [n for n in ("left", "right") if n in images]
        pose = tuple(G.FIXTURE_NOMINAL)
        if not names:
            return Scene(fixture=pose, fixture_conf=0.5, parts=[], cameras=self.cameras(proprio["joint_pos"]),
                         seats=G.seats_world(pose), timing={"real_mode": 1.0})
        imgs = {n: np.asarray(images[n]) for n in names}
        nominal = self.cameras(proprio["joint_pos"])
        cams = dict(nominal)
        hm, reg = self._infer([imgs[n] for n in names])
        info = {}
        if self.REAL_RESCALE:
            centre = np.array([pose[0], pose[1], 0.06])
            redo = []
            for i, n in enumerate(names):
                f, _ = self._decode(hm[i], reg[i], nominal[n])
                cal = self._calibrate_side([(nominal[n], k, uv, s) for k, uv, s in f], pose)
                if cal is None:
                    continue
                m = self._magnification(cal, nominal[n], centre)
                info[f"mag_{n}"] = m
                k = float(np.clip(1.0 / m, 0.85, 1.15))
                if abs(k - 1.0) > 0.03:
                    imgs[n] = self._rescale(imgs[n], k)
                    f_new = G.focal(cal.fovy) * k
                    cal = Camera(n, cal.pos, cal.R, math.degrees(2 * math.atan(0.5 * G.IMG_H / f_new)), False)
                    redo.append(n)
                cams[n] = cal
            if redo:
                hm, reg = self._infer([imgs[n] for n in names])
        t1 = time.perf_counter()
        fix_obs, dets = [], {}
        for i, n in enumerate(names):
            f, d = self._decode(hm[i], reg[i], cams[n])
            fix_obs += [(cams[n], k, uv, s) for k, uv, s in f]
            dets[n] = d
        if not self.REAL_RESCALE:
            cams.update(self._solve_cams_fixed(fix_obs, pose))
            for n in names:
                for d in dets.get(n, []):
                    c = cams[n]
                    d.X = G.ray_plane_z(d.uv[None], d.z, c.pos, c.R, c.fovy)[0]
        clusters = self._associate(dets, ["right", "left"], cams)
        parts = [self._part_from_cluster(cl, cams) for cl in clusters]
        parts = [p for p in parts if p.pos[2] > -0.05 and p.confidence >= self.MIN_CONF]
        parts = self._merge_duplicates(parts)
        # ghosts: a part seen by one camera only is dropped when weak, or when a part of the same kind seen by
        # both cameras lies within 8 cm (the real left camera adds phantoms near real parts)
        multi = [p for p in parts if len(p.views) >= 2]
        parts = [p for p in parts if len(p.views) >= 2 or (p.confidence >= 0.5 and not any(
            q.kind == p.kind and np.linalg.norm(q.pos[:2] - p.pos[:2]) < 0.08 for q in multi))]
        parts.sort(key=lambda p: -p.confidence)
        for i, p in enumerate(parts):
            p.name = f"p{i}_{p.part_id}"
        return Scene(fixture=pose, fixture_conf=0.5, parts=parts, cameras=cams, seats=G.seats_world(pose),
                     timing={"net": t1 - t0, "geometry": time.perf_counter() - t1, "real_mode": 1.0, **info,
                             **{f"p_real_{k}": v for k, v in self.last_real_probs.items()}})

    def estimate(self, images: dict[str, np.ndarray], proprio: dict, obs: dict | None = None,
                 solve_cams: bool = True) -> Scene:
        # real-vs-sim is decided once per episode (the first estimate of each episode_id); calls without an
        # episode (estimate_part, tools) keep the current episode's decision
        # botanical-mews fingerprint bm-0542d9a2c44a (all rights reserved; see LICENSE)
        ep = (obs or {}).get("episode_id")
        if ep is not None and ep != self._mode_episode:
            self._mode_episode = ep
            self.real_mode = self._detect_real(images, proprio)
            if self.real_mode or max(self.last_real_probs.values(), default=0.0) > 0.5:
                # visible in run logs: the real-cell path changes everything downstream
                print(f"[perception] episode {ep}: real_mode={self.real_mode} "
                      f"p_real={ {k: round(v, 3) for k, v in self.last_real_probs.items()} }", flush=True)
        elif ep is None and self._mode_episode is None and len(images) >= 2:
            self.real_mode = self._detect_real(images, proprio)
        if self.real_mode:
            return self._estimate_real(images, proprio)
        t0 = time.perf_counter()
        names = [n for n in ("wrist", "left", "right") if n in images]
        hm, reg = self._infer([images[n] for n in names])
        t1 = time.perf_counter()
        cams = self.cameras(proprio["joint_pos"])
        fix_obs, dets = [], {}
        for i, n in enumerate(names):
            f, d = self._decode(hm[i], reg[i], cams[n])
            fix_obs += [(cams[n], k, uv, s) for k, uv, s in f]
            dets[n] = d
        pose, cam_fit, err = self._fit_fixture(fix_obs, solve_cams=solve_cams)
        cams.update(cam_fit)
        # re-decode side views with the calibrated cameras (only the back-projections change)
        for n in cam_fit:
            for d in dets.get(n, []):
                c = cams[n]
                d.X = G.ray_plane_z(d.uv[None], d.z, c.pos, c.R, c.fovy)[0]
        clusters = self._associate(dets, ["wrist", "right", "left"], cams)
        parts = [self._part_from_cluster(cl, cams) for cl in clusters]
        parts = [p for p in parts if p.pos[2] > -0.05 and p.confidence >= self.MIN_CONF]
        parts = self._merge_duplicates(parts)
        parts.sort(key=lambda p: -p.confidence)
        for i, p in enumerate(parts):
            p.name = f"p{i}_{p.part_id}"
        n_wrist = sum(1 for o in fix_obs if o[0].exact)
        conf = float(min(1.0, n_wrist / 8.0)) if n_wrist else 0.3
        t2 = time.perf_counter()
        return Scene(fixture=pose, fixture_conf=conf, parts=parts, cameras=cams, seats=G.seats_world(pose),
                     timing={"net": t1 - t0, "geometry": t2 - t1, "fixture_reproj_px": err})

    def observe_wrist(self, wrist_rgb: np.ndarray, joint_pos) -> tuple[list, list[Detection], Camera]:
        hm, reg = self._infer([wrist_rgb])
        cam = self.cameras(joint_pos)["wrist"]
        fix, dets = self._decode(hm[0], reg[0], cam)
        return fix, dets, cam

    def refine_part_wrist(self, wrist_rgb: np.ndarray, joint_pos, near=None, part_id: str | None = None,
                          kind: str | None = None, max_dist: float = 0.05) -> PartEstimate | None:
        """Re-estimate one part from the current wrist image. `near`: world xyz of the current estimate
        (the nearest compatible detection within max_dist in xy wins; without it the most confident)."""
        _, dets, cam = self.observe_wrist(wrist_rgb, joint_pos)
        best, bscore = None, -1e9
        for d in dets:
            pid = G.PART_IDS[int(np.argmax(d.cls))]
            k = G.PARTS[pid]["kind"]
            if kind and k != kind:
                continue
            if part_id and G.PARTS[part_id]["kind"] != k:
                continue
            score = d.score + (0.5 * float(d.cls[G.PART_INDEX[part_id]]) if part_id else 0.0)
            if near is not None:
                dist = float(np.linalg.norm(d.X[:2] - np.asarray(near)[:2]))
                if dist > max_dist:
                    continue
                score -= dist / max_dist
            if score > bscore:
                best, bscore = d, score
        if best is None:
            return None
        return self._part_from_cluster([best], {"wrist": cam})

    def refine_fixture_wrist(self, wrist_rgb: np.ndarray, joint_pos, prior=None, min_kp: int = 3,
                             max_err_px: float = 3.0):
        """Fixture pose from the current wrist image alone (exact camera). None if fewer than min_kp keypoints
        agree with the fit or the mean reprojection error is above max_err_px."""
        fix, _, cam = self.observe_wrist(wrist_rgb, joint_pos)
        if len(fix) < min_kp:
            return None
        pose, _, err = self._fit_fixture([(cam, k, uv, s) for k, uv, s in fix], prior=prior, solve_cams=False)
        if self._last_fix_inliers < min_kp or not (err <= max_err_px):
            return None
        return pose

    # ------------------------------------------------------------------ planner interface
    # (policy/scripted_policy.py): images {"wrist","left","right"} RGB, proprio as in the request.

    def estimate_part(self, images: dict[str, np.ndarray], proprio: dict, part_id: str, prior,
                      max_dist: float = 0.10) -> tuple[np.ndarray, np.ndarray] | None:
        """Re-find one part with the arm back at HOME (all cameras): the estimate of that part_id nearest
        the prior xy; else the nearest of the same kind whose class scores favour part_id."""
        scene = self.estimate(images, proprio)
        prior = np.asarray(prior, float)
        kind = G.PARTS[part_id]["kind"]
        cands = [p for p in scene.parts if p.part_id == part_id]
        if not cands:
            cands = [p for p in scene.parts if p.kind == kind and p.class_probs.get(part_id, 0.0) > 0.15]
        cands = [p for p in cands if np.linalg.norm(p.pos[:2] - prior[:2]) < max_dist]
        if not cands:
            return None
        best = min(cands, key=lambda p: np.linalg.norm(p.pos[:2] - prior[:2]))
        return best.pos.copy(), best.rot.copy()

    def refine_part(self, images: dict[str, np.ndarray], proprio: dict, part_id: str, prior_position,
                    prior_rotation=None, max_dist: float = 0.04) -> tuple[np.ndarray, np.ndarray] | None:
        """Wrist-camera re-estimate of one part (TCP hovering above it). None if not found near the prior."""
        if self.real_mode:
            return None
        img = images.get("wrist") if isinstance(images, dict) else images
        if img is None:
            return None
        e = self.refine_part_wrist(img, proprio["joint_pos"], near=prior_position, part_id=part_id,
                                   max_dist=max_dist)
        if e is None or e.confidence < 0.3:
            return None
        rot = e.rot
        if prior_rotation is not None and (e.kind == "washer" or (e.kind == "bolt" and not e.ht_ok)):
            rot = np.asarray(prior_rotation, float)
        return e.pos.copy(), rot.copy()

    def refine_fixture(self, images: dict[str, np.ndarray], proprio: dict, prior_fixture,
                       max_shift: float = 0.005, max_turn: float = math.radians(2)) -> tuple[float, float, float] | None:
        """Wrist-camera re-estimate of the fixture pose (hovering above a seat). None if too few keypoints
        or the answer jumps implausibly far from the prior (the step-0 fixture is good to ~1 mm, so a correct
        refinement never moves it by more than a few mm; larger jumps are mis-detections)."""
        if self.real_mode:
            return None
        img = images.get("wrist") if isinstance(images, dict) else images
        if img is None:
            return None
        f = self.refine_fixture_wrist(img, proprio["joint_pos"], prior=tuple(prior_fixture))
        if f is None:
            return None
        if math.hypot(f[0] - prior_fixture[0], f[1] - prior_fixture[1]) > max_shift or \
                abs(G.wrap(f[2] - prior_fixture[2])) > max_turn:
            return None
        return f


# ----------------------------------------------------------------------------- helpers

def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _cluster_point(cl: list) -> np.ndarray:
    """A cluster's working position: its wrist detection's point if any (exact camera, near top-down), else the
    mean of its single-view points."""
    w = [d.X for d in cl if d.cam == "wrist"]
    return np.mean(w if w else [d.X for d in cl], axis=0)


def _peaks(P: np.ndarray, thr: float) -> list[tuple[int, int]]:
    """3x3 local maxima above thr, (y, x)."""
    m = P >= thr
    if not m.any():
        return []
    pad = np.pad(P, 1, mode="constant", constant_values=-1.0)
    h, w = P.shape
    mx = np.max(np.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), axis=0)
    ys, xs = np.nonzero(m & (P >= mx))
    return list(zip(ys.tolist(), xs.tolist()))


_KIND_IDX = {"bolt": 0, "nut": 1, "washer": 2}
_KIND_OF = np.array([_KIND_IDX[G.PARTS[p]["kind"]] for p in G.PART_IDS])


def _kind_vec(cls: np.ndarray) -> np.ndarray:
    v = np.zeros(3)
    np.add.at(v, _KIND_OF, cls)
    return v


def _rigid2d(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """Weighted 2D rigid transform dst ~ R(yaw) src + t, as a fixture pose (x, y, yaw)."""
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    S = ((src - ms) * w[:, None]).T @ (dst - md)
    yaw = math.atan2(S[0, 1] - S[1, 0], S[0, 0] + S[1, 1])
    c, s = math.cos(yaw), math.sin(yaw)
    t = md - np.array([c * ms[0] - s * ms[1], s * ms[0] + c * ms[1]])
    return float(t[0]), float(t[1]), float(yaw)
