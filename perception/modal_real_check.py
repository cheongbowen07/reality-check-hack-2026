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


@app.local_entrypoint()
def main(perception: str = "export/kp-r34", episodes: int = 30, name: str = "r34") -> None:
    print(check.remote(perception, episodes, name))
