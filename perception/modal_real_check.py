# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-2a5e2de1ea1b.
"""Sim-to-real sanity check: run the estimator on the first frame of real episodes (w3joe/reality-check-dataset,
arm at HOME, fixture at its fixed real pose) and compare the fixture estimate with cell.json's scanned pose.

    ~/.venvs/rc-modal/bin/python -m modal run perception/modal_real_check.py --perception export/kp-r34 --episodes 30

Writes overlays (estimated fixture keypoints + parts) to rc-perception:real_check/<name>/ and prints a table.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path("/vol")


def _snapshot(src: Path, name: str) -> str:
    if not modal.is_local():
        return str(src)
    staging = Path(tempfile.mkdtemp(prefix=f"rc-{name}-")) / name
    shutil.copytree(src, staging, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*", "*.pkl"))
    return str(staging)


def _policy_snapshot() -> str:
    if not modal.is_local():
        return "/root/policy"
    staging = Path(tempfile.mkdtemp(prefix="rc-policy-")) / "policy"
    shutil.copytree(REPO / "policy" / "perception", staging / "perception",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    (staging / "__init__.py").write_text("")
    return str(staging)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lerobot[dataset]==0.7.0", "timm==1.0.31", "numpy<2.3", "pillow", "scipy", "mujoco==4.0.1", "av")
    .env({"PYTHONPATH": "/root", "PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf"})
    .add_local_dir(_snapshot(HERE, "perception"), remote_path="/root/perception")
    .add_local_dir(_policy_snapshot(), remote_path="/root/policy")
)
app = modal.App("rc-perception-real", image=image)
volume = modal.Volume.from_name("rc-perception", create_if_missing=True)

SCAN_POSE = (0.5944, 0.0087, -90.73)  # cell.json fixture.scan_pose (base frame xy = world xy), deg


@app.function(cpu=8.0, memory=32768, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def check(perception: str, episodes: int, name: str) -> str:
    # botanical-mews fingerprint bm-179eb7f80b64 (all rights reserved; see LICENSE)
    import math

    import numpy as np
    from PIL import Image, ImageDraw

    sys.path.insert(0, "/root")
    from lerobot.datasets import LeRobotDataset

    from policy.perception import geometry as G
    from policy.perception import load_estimator

    est = load_estimator(DATA / perception, device="cpu")
    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", video_backend="pyav")
    out = DATA / "real_check" / name
    out.mkdir(parents=True, exist_ok=True)
    eps = ds.meta.episodes
    n = min(episodes, len(eps))
    lines = []
    errs = []
    for e in range(0, len(eps), max(1, len(eps) // n))[:n]:
        idx = int(eps[e]["dataset_from_index"])
        item = ds[idx]
        imgs = {}
        for cam in ("wrist", "left", "right"):
            t = item[f"observation.images.{cam}"]
            imgs[cam] = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        q = item["observation.state"][:6].numpy().astype(float)
        task = item.get("task", "")
        est._mode_episode = None
        scene = est.estimate(imgs, {"joint_pos": q}, {"episode_id": f"real-{e}"})
        fx = scene.fixture
        mode = f"real_mode={int(est.real_mode)} p_real={ {k: round(v, 3) for k, v in est.last_real_probs.items()} }"
        lines.append("   " + mode)
        saved_mode, est.real_mode = est.real_mode, False
        est._mode_episode = "probe"  # keep the probes below in sim mode
        fw = est.estimate({"wrist": imgs["wrist"]}, {"joint_pos": q}).fixture
        fs = est.estimate({"left": imgs["left"], "right": imgs["right"]}, {"joint_pos": q}, solve_cams=False).fixture
        fl = est.estimate({"left": imgs["left"]}, {"joint_pos": q}, solve_cams=False).fixture
        fr = est.estimate({"right": imgs["right"]}, {"joint_pos": q}, solve_cams=False).fixture
        est.real_mode, est._mode_episode = saved_mode, None
        lines.append("   wrist-only ({:.4f}, {:.4f}, {:.2f})  sides-nominal ({:.4f}, {:.4f}, {:.2f})  left-nominal ({:.4f}, "
                     "{:.4f}, {:.2f})  right-nominal ({:.4f}, {:.4f}, {:.2f})".format(
                         fw[0], fw[1], math.degrees(fw[2]), fs[0], fs[1], math.degrees(fs[2]),
                         fl[0], fl[1], math.degrees(fl[2]), fr[0], fr[1], math.degrees(fr[2])))
        dxy = 1000 * math.hypot(fx[0] - SCAN_POSE[0], fx[1] - SCAN_POSE[1])
        dyaw = math.degrees(G.wrap(fx[2] - math.radians(SCAN_POSE[2])))
        errs.append((dxy, dyaw))
        parts = ", ".join(f"{p.part_id}({p.state},{p.confidence:.2f},{'+'.join(v[0] for v in p.views)})" for p in scene.parts)
        lines.append(f"ep {e:3d} q_dev_home {np.abs(q - np.array(G.HOME_Q)).max():.3f} fixture "
                     f"({fx[0]:.4f}, {fx[1]:.4f}, {math.degrees(fx[2]):.2f}) vs scan d={dxy:.1f}mm dyaw={dyaw:.2f} "
                     f"reproj={scene.timing.get('fixture_reproj_px', float('nan')):.2f}px | {task!r} | {parts}")
        # robot points from FK (UR kinematics are accurate) projected with the NOMINAL side cameras and the
        # FK wrist camera: if they land on the real robot, those camera models are right
        from policy.perception.estimator import SIDE_NOMINAL
        kin = est.kin
        kin.tcp(q)
        names = ["upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0"]
        rpts = np.array([kin.d.xpos[kin.m.body(nm).id] for nm in names] + [kin.d.site_xpos[kin.site]])
        for cam in ("left", "right"):
            pos, R = SIDE_NOMINAL[cam]
            im = Image.fromarray(imgs[cam])
            dr = ImageDraw.Draw(im)
            uv, _ = G.project(rpts, pos, R, G.SIDE_FOVY)
            for (u, v), nm in zip(uv, names + ["tcp"]):
                dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(255, 255, 0), width=2)
                dr.text((u + 6, v), nm, fill=(255, 255, 0))
            # fixture at the scan pose, nominal cameras
            kps, _ = G.project(G.fixture_keypoints_world((SCAN_POSE[0], SCAN_POSE[1], math.radians(SCAN_POSE[2]))),
                               pos, R, G.SIDE_FOVY)
            for (u, v) in kps:
                dr.rectangle([u - 3, v - 3, u + 3, v + 3], outline=(255, 0, 255))
            im.save(out / f"robot_ep{e:03d}_{cam}.jpg")
        kp = G.fixture_keypoints_world(fx)
        for cam, img in imgs.items():
            c = scene.cameras[cam]
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            uv, _ = G.project(kp, c.pos, c.R, c.fovy)
            for (u, v) in uv:
                dr.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(255, 0, 0), width=2)
            for p in scene.parts:
                pu, _ = G.project(p.position[None], c.pos, c.R, c.fovy)
                dr.ellipse([pu[0, 0] - 5, pu[0, 1] - 5, pu[0, 0] + 5, pu[0, 1] + 5], outline=(0, 255, 0), width=2)
                dr.text((pu[0, 0] + 6, pu[0, 1]), p.part_id, fill=(0, 255, 0))
            im.save(out / f"ep{e:03d}_{cam}.jpg")
    a = np.array(errs)
    lines.append(f"fixture vs scan pose over {len(a)} real first frames: xy median {np.median(a[:, 0]):.1f}mm "
                 f"max {a[:, 0].max():.1f}mm; yaw median {np.median(np.abs(a[:, 1])):.2f} max {np.abs(a[:, 1]).max():.2f} deg")
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    volume.commit()
    return txt


@app.function(cpu=8.0, memory=32768, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def grasp_check(perception: str, episodes: int, name: str) -> str:
    # botanical-mews fingerprint bm-9e443c2c91d1 (all rights reserved; see LICENSE)
    """Ground truth from the robot itself: in each real episode, the TCP (FK of the recorded joints) at the moment
    the gripper closes on the part is where that part was. Compare it with the step-0 estimate (real mode and
    sim mode), and check the real-vs-sim gate on step-0 and mid-episode HOME-like frames."""
    import math

    import numpy as np

    sys.path.insert(0, "/root")
    from lerobot.datasets import LeRobotDataset

    from policy.perception import geometry as G
    from policy.perception import load_estimator

    est = load_estimator(DATA / perception, device="cpu")
    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", video_backend="pyav")
    eps = ds.meta.episodes
    n = min(episodes, len(eps))
    lines, rows = [], []
    gate_frames = {"step0": [0, 0], "mid": [0, 0]}

    def frame(idx):
        item = ds[idx]
        imgs = {c: (item[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                for c in ("wrist", "left", "right")}
        return item, imgs

    for e in range(0, len(eps), max(1, len(eps) // n))[:n]:
        a, b = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        st_all = np.stack([ds.hf_dataset[i]["observation.state"] for i in range(a, b)]) if hasattr(ds, "hf_dataset") else None
        acts = np.stack([ds.hf_dataset[i]["action"] for i in range(a, b)])
        grip_cmd = acts[:, 6]
        # first close: the command drops below half after being open for a while
        close = next((i for i in range(5, len(grip_cmd)) if grip_cmd[i] < 0.5 <= grip_cmd[i - 1]), None)
        item0, imgs0 = frame(a)
        q0 = item0["observation.state"][:6].numpy().astype(float)
        est._mode_episode = None
        sc_real = est.estimate(imgs0, {"joint_pos": q0}, {"episode_id": f"real-{e}"})
        probs = dict(est.last_real_probs)
        gate_frames["step0"][0] += int(est.real_mode); gate_frames["step0"][1] += 1
        # sim-mode estimate of the same frame (what the policy would do without the gate)
        saved, est.real_mode, est._mode_episode = est.real_mode, False, "probe"
        sc_sim = est.estimate(imgs0, {"joint_pos": q0})
        est.real_mode, est._mode_episode = saved, None
        task = item0.get("task", "")
        if close is None or st_all is None:
            lines.append(f"ep {e}: no gripper close found | {task!r}")
            continue
        qg = st_all[close + 3][:6].astype(float)  # a few steps after the close command: fingers on the part
        tcp, R = est.kin.tcp(qg)
        gt = tcp[:2]
        def near(sc):
            if not sc.parts:
                return None, None
            p = min(sc.parts, key=lambda p: np.linalg.norm(p.position[:2] - gt))
            return p, 1000 * float(np.linalg.norm(p.position[:2] - gt))
        pr, dr = near(sc_real)
        ps, ds_ = near(sc_sim)
        rows.append((dr, ds_))
        lines.append(f"ep {e:3d} close@{close} tcp_xy ({gt[0]:.3f},{gt[1]:.3f}) z {tcp[2]:.3f} | REAL mode={int(saved)} "
                     f"p={ {k: round(v, 2) for k, v in probs.items()} } nearest {pr.part_id if pr else None} "
                     f"{'+'.join(pr.views) if pr else ''} d={dr if dr is None else round(dr)}mm | SIM nearest "
                     f"{ps.part_id if ps else None} d={ds_ if ds_ is None else round(ds_)}mm | {task!r}")
        # mid-episode frames where the arm is back near HOME (re-plan looks): gate check
        for i in range(a + 20, b, 40):
            q = np.array(ds.hf_dataset[i]["observation.state"][:6], float)
            if np.abs(q - np.array(G.HOME_Q)).max() < 0.05:
                _, imgs = frame(i)
                est._mode_episode = None
                est.estimate(imgs, {"joint_pos": q}, {"episode_id": f"mid-{e}-{i}"})
                gate_frames["mid"][0] += int(est.real_mode); gate_frames["mid"][1] += 1
    dr = np.array([r[0] for r in rows if r[0] is not None]); dsm = np.array([r[1] for r in rows if r[1] is not None])
    lines.append(f"REAL-mode nearest part to the grasp TCP: n={len(dr)} median {np.median(dr):.0f} mm, p75 "
                 f"{np.percentile(dr, 75):.0f}, max {dr.max():.0f}; SIM-mode: median {np.median(dsm):.0f} mm, max {dsm.max():.0f}")
    lines.append(f"gate fired: step0 {gate_frames['step0'][0]}/{gate_frames['step0'][1]}, mid-episode HOME frames "
                 f"{gate_frames['mid'][0]}/{gate_frames['mid'][1]}")
    txt = "\n".join(lines)
    (DATA / "real_check").mkdir(exist_ok=True)
    (DATA / "real_check" / f"grasp_{name}.txt").write_text(txt)
    volume.commit()
    return txt


@app.function(cpu=8.0, memory=32768, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def calib_check(perception: str, episodes: int) -> str:
    # botanical-mews fingerprint bm-093b03fe7e78 (all rights reserved; see LICENSE)
    """Real frames: native frame size; per side camera, the detected fixture keypoints against the NOMINAL fixture
    projected with the NOMINAL (cell.json) camera; then a per-camera fit of 6-DoF + focal scale to the keypoints."""
    import math

    import numpy as np
    from scipy.optimize import least_squares

    sys.path.insert(0, "/root")
    from lerobot.datasets import LeRobotDataset

    from policy.perception import geometry as G
    from policy.perception import load_estimator
    from policy.perception.estimator import SIDE_NOMINAL, _rodrigues

    est = load_estimator(DATA / perception, device="cpu")
    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", video_backend="pyav")
    eps = ds.meta.episodes
    shapes = set()
    kp_nom = G.fixture_keypoints_world(G.FIXTURE_NOMINAL)
    per_cam = {"left": [], "right": []}
    fits = {"left": [], "right": []}
    for e in range(0, len(eps), max(1, len(eps) // episodes))[:episodes]:
        item = ds[int(eps[e]["dataset_from_index"])]
        for cam in ("left", "right"):
            t = item[f"observation.images.{cam}"]
            shapes.add(tuple(t.shape))
            img = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            hm, reg = est._infer([img])
            c = est.cameras(np.array(G.HOME_Q))[cam]
            fix, _ = est._decode(hm[0], reg[0], c)
            uv_nom, _ = G.project(kp_nom, c.pos, c.R, c.fovy)
            res = [(k, uv - uv_nom[k], s) for k, uv, s in fix]
            per_cam[cam] += [float(np.linalg.norm(r)) for _, r, _ in res]
            if len(fix) >= 6:
                pos0, R0 = SIDE_NOMINAL[cam]

                def resid(p, fix=fix, pos0=pos0, R0=R0):
                    pos, R = pos0 + p[:3], R0 @ _rodrigues(p[3:6])
                    fovy = math.degrees(2 * math.atan(math.tan(math.radians(G.SIDE_FOVY) / 2) / p[6]))
                    out = []
                    for k, uv, s in fix:
                        pr, _ = G.project(kp_nom[k:k + 1], pos, R, fovy)
                        out.extend(((pr[0] - uv) * math.sqrt(s)).tolist())
                    return np.array(out + [p[6] * 0.0])

                sol = least_squares(resid, np.r_[np.zeros(6), 1.0], loss="soft_l1", f_scale=2.0)
                p = sol.x
                rms = float(np.sqrt(np.mean(sol.fun[:-1] ** 2)))
                fits[cam].append((1000 * p[:3], np.degrees(p[3:6]), p[6], rms, len(fix)))
    lines = [f"frame shapes seen: {sorted(shapes)}"]
    for cam in ("left", "right"):
        r = np.array(per_cam[cam])
        lines.append(f"{cam}: detected fixture keypoints vs nominal fixture through nominal camera: n={len(r)} "
                     f"median {np.median(r):.1f}px p90 {np.percentile(r, 90):.1f}px")
        if fits[cam]:
            dp = np.array([f[0] for f in fits[cam]]); dr = np.array([f[1] for f in fits[cam]])
            sc = np.array([f[2] for f in fits[cam]]); rm = np.array([f[3] for f in fits[cam]])
            lines.append(f"   fit 6-DoF + focal scale over {len(sc)} frames: dpos mm median {np.round(np.median(dp, 0), 1).tolist()} "
                         f"drot deg median {np.round(np.median(dr, 0), 2).tolist()} focal scale median {np.median(sc):.3f} "
                         f"(p10 {np.percentile(sc, 10):.3f}, p90 {np.percentile(sc, 90):.3f}) residual rms {np.median(rm):.1f}px")
    return "\n".join(lines)


@app.function(cpu=8.0, memory=32768, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def seat_labels(perception: str, episodes: int, tag: str, env_vars: dict | None = None) -> str:
    # botanical-mews fingerprint bm-1d97f41a6e4e (all rights reserved; see LICENSE)
    """Real episodes labelled by the robot itself: the part is where the TCP was when the gripper closed, its size
    is the seat (nominal fixture) the TCP was over when the gripper re-opened. Compares the real-mode step-0
    estimate's part_id with that label, and counts extra (unlabelled) single-camera detections."""
    import collections
    import os

    import numpy as np

    sys.path.insert(0, "/root")
    for k, v in (env_vars or {}).items():
        os.environ[k] = str(v)
    from lerobot.datasets import LeRobotDataset

    from policy.perception import geometry as G
    from policy.perception import load_estimator

    est = load_estimator(DATA / perception, device="cpu")
    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", video_backend="pyav")
    eps = ds.meta.episodes
    seats = G.seats_world(G.FIXTURE_NOMINAL)
    seat_part = {sid: s["part"] for sid, s in seats.items() if "part" in s}
    conf = collections.Counter()
    lines, n_lab, n_ok, n_ghost, n_eps = [], 0, 0, 0, 0
    offs = []
    for e in range(0, len(eps), max(1, len(eps) // episodes))[:episodes]:
        a, b = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        st_all = np.stack([np.asarray(ds.hf_dataset[i]["observation.state"], float) for i in range(a, b)])
        acts = np.stack([np.asarray(ds.hf_dataset[i]["action"], float) for i in range(a, b)])
        g = acts[:, 6]
        close = next((i for i in range(5, len(g)) if g[i] < 0.5 <= g[i - 1]), None)
        if close is None:
            continue
        rel = next((i for i in range(close + 5, len(g)) if g[i] >= 0.5 > g[i - 1]), None)
        grasp_xy = est.kin.tcp(st_all[min(close + 3, len(g) - 1)][:6])[0][:2]
        label = None
        if rel is not None:
            rxy = est.kin.tcp(st_all[rel][:6])[0][:2]
            sid, d = min(((sid, float(np.hypot(*(np.array(s["xy"]) - rxy)))) for sid, s in seats.items()
                          if sid != "tray"), key=lambda t: t[1])
            if d < 0.03:
                label = seat_part.get(sid)
        item = ds[a]
        imgs = {c: (item[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                for c in ("wrist", "left", "right")}
        est._mode_episode = None
        sc = est.estimate(imgs, {"joint_pos": st_all[0][:6]}, {"episode_id": f"lab-{e}"})
        n_eps += 1
        allp = sorted(sc.parts, key=lambda p: np.linalg.norm(p.position[:2] - grasp_xy))
        if allp:
            off = allp[0].position[:2] - grasp_xy
            offs.append(off)
        near = [p for p in sc.parts if np.linalg.norm(p.position[:2] - grasp_xy) < 0.06]
        pred = max(near, key=lambda p: p.confidence) if near else None
        ghosts = [p for p in sc.parts if p is not pred and all(np.linalg.norm(p.position[:2] - q.position[:2]) > 0.06 for q in near)]
        n_ghost += int(len(ghosts) > 0)
        if label is not None:
            n_lab += 1
            ok = pred is not None and pred.part_id == label
            n_ok += int(ok)
            conf[(label, pred.part_id if pred else None)] += 1
        lines.append(f"ep {e:3d} real={int(est.real_mode)} label {label} pred {pred.part_id if pred else None} "
                     f"({pred.confidence:.2f} {'+'.join(pred.views)} {pred.state})" if pred else
                     f"ep {e:3d} real={int(est.real_mode)} label {label} pred None")
        if ghosts:
            lines[-1] += " | extra: " + ", ".join(f"{p.part_id}({p.confidence:.2f},{'+'.join(p.views)})" for p in ghosts)
    o = np.array(offs)
    if len(o):
        lines.append(f"[{tag}] nearest estimate minus grasp TCP (xy, mm): median {np.round(1000 * np.median(o, 0), 1).tolist()} "
                     f"MAD {np.round(1000 * np.median(np.abs(o - np.median(o, 0)), 0), 1).tolist()} |d| median "
                     f"{1000 * np.median(np.linalg.norm(o, axis=1)):.0f} mm; after removing the median offset |d| median "
                     f"{1000 * np.median(np.linalg.norm(o - np.median(o, 0), axis=1)):.0f} mm")
    lines.append(f"[{tag}] size accuracy on seat-labelled episodes: {n_ok}/{n_lab}; episodes with extra detections: "
                 f"{n_ghost}/{n_eps}; confusion (label, pred): {dict(conf)}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(perception: str = "export/kp-r34", episodes: int = 30, name: str = "r34", grasp: bool = False,
         calib: bool = False, labels: bool = False, env: str = "") -> None:
    # botanical-mews fingerprint bm-0a071e638153 (all rights reserved; see LICENSE)
    if labels:
        ev = dict(kv.split("=", 1) for kv in env.split(",") if kv)
        print(seat_labels.remote(perception, episodes, name, ev))
        return
    if calib:
        print(calib_check.remote(perception, episodes))
        return
    if grasp:
        print(grasp_check.remote(perception, episodes, name))
        return
    print(check.remote(perception, episodes, name))
