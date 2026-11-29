# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-8ee5ee8a2471.
"""Render labelled perception training data from the engine (privileged labels, no expert needed).

One process = one task (an env holds ~1.1 GB per variant and never frees it). For every seed:

  * step-0 views: env.reset(seed, options), then the three policy cameras at HOME (wrist, left, right);
  * hover views: the arm teleported (IK, no physics) to TCP poses above parts / seats / random table points,
    top-down with a random finger yaw and a little tilt, and the wrist camera rendered. With some
    probability goal parts are first teleported into their seats (mid-episode scenes).

Images are stored as the judge sends them: JPEG quality 90, 4:4:4. Labels per view: the camera's world
pose and fovy, the joint angles, and every part in play (task parts + active clutter) with its world pose,
part_id, state and visible pixel count (segmentation render); per scene the fixture pose.

Output: one pickle per shard: {"meta": {...}, "scenes": [scene, ...]}.

Local test (one env, few seeds, writes overlays to check the projection):
    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=egl \
    ~/.venvs/rc-lerobot/bin/python -m perception.gen_data --task bolt_and_nut_to_fixture --seeds 3 \
        --out /tmp/pt.pkl --overlay-dir /tmp/pt-overlay
"""
from __future__ import annotations

import argparse
import io
import math
import os
import pickle
import random
import sys
import time
import traceback
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_ENGINE = Path(os.environ.get("RC_ENGINE_DIR", REPO / "pack" / "reality-check-practice" / "engine"))
for _p in (REPO, _ENGINE):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

PERCEPTION_DIR = Path(__file__).resolve().parent  # holds profiles/eval.json (our wide profile)
ROOM_WEIGHTS = {"real_cell": 0.4, "workshop": 0.2, "office": 0.2, "industrial_bay": 0.2}
JPEG_QUALITY = 90


def jpeg(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=False,
                              progressive=False)
    return buf.getvalue()


def make_env(task_id: str):
    from datagen.tasks import task_catalog
    from rc_engine.tasks.tabletop import TabletopEnv

    task = task_catalog()[task_id]
    for attempt in range(3):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            env = TabletopEnv(task)
        if not any("rooms do not compile" in str(w.message) for w in caught):
            env.render = False  # we render ourselves (skips the goal pictures)
            return env
        env.close()
        time.sleep(2.0)
    raise RuntimeError(f"rooms do not compile for {task_id}")


def camera_pose(env, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    m, d = env.model, env.data
    cid = m.camera(name).id
    return d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy(), float(m.cam_fovy[cid])


def render(env, cam: str) -> np.ndarray:
    return env._grab(env.data, cam, (640, 360))


def seg_counts(env, cam: str) -> dict[str, int]:
    """Visible pixels per part (segmentation render)."""
    r = env._renderer(640, 360)
    r.update_scene(env.data, camera=cam)
    r.enable_segmentation_rendering()
    try:
        seg = r.render()
    finally:
        r.disable_segmentation_rendering()
    ids = seg[..., 0]
    types = seg[..., 1]
    geom = ids[types == int(mujoco.mjtObj.mjOBJ_GEOM)]
    counts: dict[str, int] = {}
    if geom.size:
        uniq, cnt = np.unique(geom, return_counts=True)
        for g, c in zip(uniq.tolist(), cnt.tolist()):
            name = env._geom_part.get(int(g))
            if name is not None:
                counts[name] = counts.get(name, 0) + int(c)
    return counts


def parts_in_play(env) -> list[str]:
    return [tp.name for tp in env.task.parts] + list(env.active_clutter)


def part_labels(env) -> list[dict]:
    from policy.perception.geometry import part_state

    task_names = {tp.name for tp in env.task.parts}
    out = []
    for name in parts_in_play(env):
        pos, rot = env.part_pose(name)
        pid = env._parts[name].part.part_id
        out.append(dict(name=name, part_id=pid, pos=pos.astype(np.float32), rot=rot.astype(np.float32),
                        state=part_state(pid, rot), in_task=name in task_names))
    return out


def view_record(env, cam: str, kind: str, parts: list[dict]) -> dict:
    img = render(env, cam)
    pos, R, fovy = camera_pose(env, cam)
    vis = seg_counts(env, cam)
    return dict(cam=cam, kind=kind, jpeg=jpeg(img), cam_pos=pos.astype(np.float64), cam_R=R.astype(np.float64),
                fovy=fovy, q=env.data.qpos[:6].copy(), grip=float(env.data.qpos[env.grip_qadr]),
                vis={p["name"]: vis.get(p["name"], 0) for p in parts}, parts=parts)


# ----------------------------------------------------------------------------- hover views

def hover_targets(env, rng: np.random.Generator) -> list[np.ndarray]:
    """Candidate points of interest: part centres, seat centres, fixture centre."""
    pts = []
    for name in parts_in_play(env):
        pos, _ = env.part_pose(name)
        if pos[2] > -0.05:  # not fallen off the table
            pts.append(("part", pos.copy()))
    for sid, seat in env.seats.items():
        pts.append(("seat", np.array([seat.xy[0], seat.xy[1], seat.top_z])))
    fp = env.fixture_pose
    pts.append(("fixture", np.array([fp.x, fp.y, 0.115])))
    return pts


def sample_hover(env, ik, rng: np.random.Generator, targets) -> np.ndarray | None:
    from datagen.expert import rot_axis, topdown

    for _ in range(8):
        r = rng.random()
        if r < 0.85 and targets:
            kind, p = targets[int(rng.integers(len(targets)))]
            xy = p[:2] + np.clip(rng.normal(0.0, 0.02, 2), -0.05, 0.05)
            top = max(float(p[2]), 0.0)
        else:  # anywhere over the work area
            xy = np.array([rng.uniform(0.40, 0.95), rng.uniform(-0.45, 0.30)])
            top = 0.0
        # TCP height above the target's top: pre-grasp hovers are ~0.17-0.25 m above the part centre.
        z = top + rng.uniform(0.13, 0.36)
        yaw = rng.uniform(-math.pi, math.pi)
        R = topdown(np.array([math.cos(yaw), math.sin(yaw), 0.0]))
        tilt = math.radians(rng.uniform(0, 12))
        ax = rng.uniform(-math.pi, math.pi)
        R = rot_axis(np.array([math.cos(ax), math.sin(ax), 0.0]), tilt) @ R
        pos = np.array([xy[0], xy[1], z])
        for q0 in (env.data.qpos[:6].copy(), np.array(env.target, float)):
            q, ok = ik.solve(q0, pos, R, iters=150)
            if ok:
                return q
    return None


SCATTER = False  # --scatter: parts anywhere on the reachable table (incl. the +y side the real demos use)
SCATTER_X, SCATTER_Y, SCATTER_REACH = (0.42, 0.95), (-0.50, 0.34), 1.0


def scatter_parts(env, rng: np.random.Generator) -> None:
    # botanical-mews fingerprint bm-932ef732505e (all rights reserved; see LICENSE)
    """Every part in play to a random free spot on the table, in its start pose kind (a leaning bolt becomes
    lying or standing), then 40 physics steps to settle. The task pads only cover the -y side of the fixture,
    and the size classifier was unreliable elsewhere (real demos put parts at y > 0)."""
    from rc_engine.tasks.tabletop import _yaw_quat

    names = parts_in_play(env)
    placed: list[tuple[np.ndarray, float]] = []
    fp = env.fixture_pose
    for name in names:
        tp = env._parts[name]
        part = tp.part
        pos, rot = env.part_pose(name)
        from policy.perception.geometry import part_state
        st = part_state(part.part_id, rot)
        if part.shape == "bolt":
            pose = "standing" if (st == 1 or (st == 2 and rng.random() < 0.5)) else "lying"
        elif part.shape == "nut":
            pose = "on_edge" if st == 1 else "lying"
        else:
            pose = "lying"
        r = part.footprint
        for _ in range(60):
            xy = np.array([rng.uniform(*SCATTER_X), rng.uniform(*SCATTER_Y)])
            if math.hypot(*xy) > SCATTER_REACH - r or fp.distance(xy) < r + 0.02:
                continue
            if any(np.linalg.norm(xy - q) < r + rq + 0.012 for q, rq in placed):
                continue
            break
        else:
            continue
        yaw = float(rng.uniform(-math.pi, math.pi))
        try:
            start = env._start(tp, pose, xy, yaw, fp)
        except Exception:
            continue
        env._set_part(env.data, name, start.pos, start.quat)
        placed.append((xy, r))
    mujoco.mj_forward(env.model, env.data)
    for _ in range(40):
        mujoco.mj_step(env.model, env.data)
    mujoco.mj_forward(env.model, env.data)


SEAT_JITTER = False  # --seat-jitter: seated parts off their exact goal pose (as a real placement lands)


def seat_goal_parts(env, rng: np.random.Generator) -> None:
    # botanical-mews fingerprint bm-133189000531 (all rights reserved; see LICENSE)
    """Teleport a random subset of goal parts into their goal poses (no physics). With SEAT_JITTER, a washer
    over a hole lands up to 12 mm off the bore centre at any yaw, tray parts anywhere in their slot area, and
    bolts / nuts in their seats within about a millimetre: otherwise every seated washer the net ever saw was
    exactly centred, and it learned to pull off-centre washers toward the bore (25% of the offset)."""
    goals = list(env.task.goals)
    if not goals:
        return
    slots = env._tray_slots()
    k = int(rng.integers(1, len(goals) + 1))
    for gi in rng.permutation(len(goals))[:k]:
        g = goals[int(gi)]
        try:
            pos, quat = env.seated_pose(g, *slots.get(g.part, (0, 1)))
        except Exception:
            continue
        if SEAT_JITTER:
            part = env._parts[g.part].part
            seat = env.seats.get(g.seat) if g.seat else None
            pos = np.array(pos, float)
            if seat is not None and seat.kind == "hole_vertical" and part.shape == "washer":
                r, a = rng.uniform(0.0, 0.012), rng.uniform(-math.pi, math.pi)
                pos[:2] += r * np.array([math.cos(a), math.sin(a)])
                yaw = rng.uniform(-math.pi, math.pi)
                quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            elif seat is not None and seat.kind == "tray":
                c, s_ = math.cos(seat.yaw), math.sin(seat.yaw)
                du, dv = rng.uniform(-0.25, 0.25) * seat.half[0], rng.uniform(-0.15, 0.15) * seat.half[1]
                pos[:2] += np.array([c * du - s_ * dv, s_ * du + c * dv])
            elif seat is not None:
                pos[:2] += np.clip(rng.normal(0.0, 0.0008, 2), -0.0015, 0.0015)
        env._set_part(env.data, g.part, pos, quat)
    mujoco.mj_forward(env.model, env.data)


_IK: dict = {}


def get_ik(env):
    from datagen.expert import IK

    key = id(env.model)
    if key not in _IK:
        _IK[key] = IK(env.model, env.tip)
    return _IK[key]


def gen_scene(env, task_id: str, seed: int, variation_name: str, room: str | None,
              rng: np.random.Generator, n_hover: int, p_seated: float) -> dict:
    # botanical-mews fingerprint bm-ddc7c5905258 (all rights reserved; see LICENSE)
    options = {"profile": "eval"} if variation_name == "wide" else {"profile": "public", "room": room}
    env.reset(seed, options)
    mujoco.mj_forward(env.model, env.data)
    if SCATTER and rng.random() < 0.85:
        scatter_parts(env, rng)
    ik = get_ik(env)
    parts0 = part_labels(env)
    fp = env.fixture_pose
    scene = dict(task_id=task_id, seed=int(seed), variation=variation_name,
                 room=env.episode.room_option or env.episode.room, instruction=env.episode.instruction,
                 fixture=np.array([fp.x, fp.y, fp.yaw]), views=[])
    for cam in ("wrist", "left", "right"):
        scene["views"].append(view_record(env, cam, "step0", parts0))
    if n_hover <= 0:
        return scene
    seated = rng.random() < p_seated
    if seated:
        seat_goal_parts(env, rng)
        if SEAT_JITTER:  # the same placed scene from HOME, all three cameras (a re-plan look)
            for v in home_views(env, "home_mid"):
                v["step"] = -1
                scene["views"].append(v)
    parts_h = part_labels(env) if seated else parts0
    targets = hover_targets(env, rng)
    qpos0 = env.data.qpos.copy()
    for _ in range(n_hover):
        q = sample_hover(env, ik, rng, targets)
        if q is None:
            continue
        env.data.qpos[:6] = q
        mujoco.mj_forward(env.model, env.data)
        scene["views"].append(view_record(env, "wrist", "hover_seated" if seated else "hover", parts_h))
    env.data.qpos[:] = qpos0
    mujoco.mj_forward(env.model, env.data)
    return scene


def home_views(env, kind: str) -> list[dict]:
    """The arm teleported to HOME (gripper as it is), the three cameras rendered, the state restored: the
    views a policy gets when it goes home and looks again mid-episode."""
    from rc_engine.embodiment import HOME_Q

    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    env.data.qpos[:6] = HOME_Q
    mujoco.mj_forward(env.model, env.data)
    parts = part_labels(env)
    out = [view_record(env, cam, kind, parts) for cam in ("wrist", "left", "right")]
    env.data.qpos[:], env.data.qvel[:] = qpos, qvel
    mujoco.mj_forward(env.model, env.data)
    return out


def _settled_open(env) -> bool:
    d = env.data
    grip = (d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q)
    if grip < 0.8:
        return False
    for name in parts_in_play(env):
        b = env.part_body[name]
        if d.xpos[b][2] > 0.16 or np.linalg.norm(d.cvel[b][3:]) > 0.05:
            return False
    return True


def gen_expert_scene(env, task_id: str, seed: int, variation_name: str, room: str | None,
                     rng: np.random.Generator, max_views: int, max_steps: int = 1200, n_home: int = 0) -> dict:
    # botanical-mews fingerprint bm-fc180156c0d3 (all rights reserved; see LICENSE)
    """Step-0 views, then the scripted expert runs the episode and the wrist camera is sampled every
    15-50 steps (pre-grasp hovers, carrying, placing, seated parts: the views a mid-episode refinement sees)."""
    from datagen.expert import Expert

    options = {"profile": "eval"} if variation_name == "wide" else {"profile": "public", "room": room}
    env.reset(seed, options)
    mujoco.mj_forward(env.model, env.data)
    parts0 = part_labels(env)
    fp = env.fixture_pose
    scene = dict(task_id=task_id, seed=int(seed), variation=variation_name,
                 room=env.episode.room_option or env.episode.room, instruction=env.episode.instruction,
                 fixture=np.array([fp.x, fp.y, fp.yaw]), views=[])
    for cam in ("wrist", "left", "right"):
        scene["views"].append(view_record(env, cam, "step0", parts0))
    expert = Expert(env, rng=np.random.default_rng(seed))
    expert.reset()
    nxt = int(rng.integers(10, 40))
    nxt_home = int(rng.integers(60, 200))
    steps, n, nh = 0, 0, 0
    while steps < max_steps and (n < max_views or nh < n_home):
        a = expert.act()
        if a is None:
            break
        res = env.step(a)
        steps += 1
        if n < max_views and steps >= nxt:
            v = view_record(env, "wrist", "expert", part_labels(env))
            v["step"] = steps
            scene["views"].append(v)
            n += 1
            nxt = steps + int(rng.integers(15, 50))
        if nh < n_home - 1 and steps >= nxt_home and _settled_open(env):
            for v in home_views(env, "home_mid"):
                v["step"] = steps
                scene["views"].append(v)
            nh += 1
            nxt_home = steps + int(rng.integers(80, 250))
        if res.done:
            break
    if n_home > 0:  # and once at the end (finished, failed or out of time): parts placed, dropped, knocked
        for _ in range(30):  # let a just-released part come to rest
            if _settled_open(env):
                break
            mujoco.mj_step(env.model, env.data)
        for v in home_views(env, "home_mid"):
            v["step"] = steps
            scene["views"].append(v)
    scene["expert"] = dict(steps=steps, success=bool(env.last_eval is not None and env.hold > 0),
                           failed=expert.failed, reason=expert.reason)
    return scene


def pick_variation(seed: int, p_wide: float) -> tuple[str, str | None]:
    r = random.Random(f"perc:{seed}")
    if r.random() < p_wide:
        return "wide", None
    rooms = sorted(ROOM_WEIGHTS)
    return "public", r.choices(rooms, weights=[ROOM_WEIGHTS[k] for k in rooms])[0]


def generate(task_id: str, seeds: list[int], out: str, n_hover: int = 4, p_seated: float = 0.3,
             p_wide: float = 0.5, overlay_dir: str | None = None, log_prefix: str = "",
             expert_views: int = 0, profile_dir: str | None = None, home_views_n: int = 0) -> dict:
    # botanical-mews fingerprint bm-631d8a972160 (all rights reserved; see LICENSE)
    from rc_engine.tasks import variation

    if variation.eval_profile() is None:
        variation.load_eval_profile(profile_dir or PERCEPTION_DIR)
    t0 = time.time()
    env = make_env(task_id)
    print(f"{log_prefix}env {task_id} built in {time.time() - t0:.1f}s", flush=True)
    scenes, errors = [], 0
    for i, seed in enumerate(seeds):
        var, room = pick_variation(seed, p_wide)
        rng = np.random.default_rng(seed * 7919 + 17)
        try:
            t1 = time.time()
            if expert_views > 0 or home_views_n > 0:
                sc = gen_expert_scene(env, task_id, seed, var, room, rng, expert_views, n_home=home_views_n)
            else:
                sc = gen_scene(env, task_id, seed, var, room, rng, n_hover, p_seated)
            scenes.append(sc)
            if i < 3 or i % 25 == 0:
                print(f"{log_prefix}[{i + 1}/{len(seeds)}] {task_id} seed={seed} {var} room={sc['room']} "
                      f"views={len(sc['views'])} {time.time() - t1:.2f}s", flush=True)
            if overlay_dir:
                write_overlays(sc, overlay_dir)
        except Exception:
            errors += 1
            traceback.print_exc()
            if errors > max(5, len(seeds) // 5):
                raise
    meta = dict(task_id=task_id, n=len(scenes), errors=errors, seconds=time.time() - t0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"meta": meta, "scenes": scenes}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)
    print(f"{log_prefix}done {task_id}: {meta}", flush=True)
    return meta


# ----------------------------------------------------------------------------- debugging

def write_overlays(scene: dict, out_dir: str) -> None:
    # botanical-mews fingerprint bm-1884b3a249d0 (all rights reserved; see LICENSE)
    from PIL import ImageDraw

    from policy.perception.geometry import (PARTS, bolt_head_x, bolt_tip_x, fixture_keypoints_world,
                                            project)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    kp = fixture_keypoints_world(scene["fixture"])
    for vi, v in enumerate(scene["views"]):
        img = Image.open(io.BytesIO(v["jpeg"])).convert("RGB")
        dr = ImageDraw.Draw(img)
        uv, _ = project(kp, v["cam_pos"], v["cam_R"], v["fovy"])
        for (u, w) in uv:
            dr.ellipse([u - 3, w - 3, u + 3, w + 3], outline=(255, 0, 0))
        for p in v["parts"]:
            pts = [p["pos"]]
            if PARTS[p["part_id"]]["kind"] == "bolt":
                pts += [p["pos"] + p["rot"][:, 0] * bolt_head_x(p["part_id"]),
                        p["pos"] + p["rot"][:, 0] * bolt_tip_x(p["part_id"])]
            uvp, _ = project(np.array(pts), v["cam_pos"], v["cam_R"], v["fovy"])
            for j, (u, w) in enumerate(uvp):
                col = [(0, 255, 0), (255, 255, 0), (255, 0, 255)][j]
                dr.ellipse([u - 4, w - 4, u + 4, w + 4], outline=col)
            dr.text((uvp[0][0] + 5, uvp[0][1]), f"{p['part_id']} s{p['state']} v{v['vis'][p['name']]}",
                    fill=(255, 255, 255))
        img.save(Path(out_dir) / f"{scene['task_id']}_{scene['seed']}_{vi}_{v['cam']}_{v['kind']}.jpg")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seeds", type=int, default=3, help="number of seeds")
    p.add_argument("--seed-start", type=int, default=500_000)
    p.add_argument("--out", required=True)
    p.add_argument("--n-hover", type=int, default=4)
    p.add_argument("--p-seated", type=float, default=0.3)
    p.add_argument("--p-wide", type=float, default=0.5)
    p.add_argument("--overlay-dir")
    p.add_argument("--log-prefix", default="")
    p.add_argument("--expert-views", type=int, default=0, help="run the scripted expert, sample this many wrist views")
    p.add_argument("--profile-dir", default=None, help="folder holding profiles/eval.json (default perception/)")
    p.add_argument("--seat-jitter", action="store_true", help="seated parts off their exact goal pose")
    p.add_argument("--scatter", action="store_true", help="parts anywhere on the reachable table")
    p.add_argument("--home-views", type=int, default=0,
                   help="with the expert: up to this many mid-episode HOME looks (3 cameras each), the last at the end")
    a = p.parse_args(argv)
    global SEAT_JITTER, SCATTER
    SEAT_JITTER = a.seat_jitter
    SCATTER = a.scatter
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    generate(a.task, seeds, a.out, a.n_hover, a.p_seated, a.p_wide, a.overlay_dir, a.log_prefix, a.expert_views,
             a.profile_dir, a.home_views)


if __name__ == "__main__":
    main()
