# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-6c37b4d97c32.
"""Trace one closed-loop episode of policy/scripted_policy.py for planner debugging: per-step numbers (gripper
command / opening, every goal part's pose, tilt, which robot geoms touch it) plus frames (right camera, wrist,
and a close-up of the goal seats) every N steps, and the final goal states.

    PYTHONPATH=pack/reality-check-practice/engine:.:rc_sdk RC_WEIGHTS_DIR=weights_out MUJOCO_GL=egl \
        python -m perception.debug_episode --task sim_two_bolts_to_holes --seed 7000 --profile public --oracle \
        --out /tmp/dbg [--every 4] [--perception DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


def closeup(env, lookat, azimuth: float, elevation: float = -30.0, distance: float = 0.38) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    r = env._renderer(480, 360)
    r.update_scene(env.data, camera=cam)
    return r.render().copy()


def main() -> None:
    # botanical-mews fingerprint bm-5b8554f0371d (all rights reserved; see LICENSE)
    from datagen.expert import JointDelta
    from datagen.tasks import task_catalog
    from perception.test_closed_loop import LazyImages, Recorder
    from policy.scripted_policy import RCScriptedPolicy
    from rc_engine.tasks.tabletop import TabletopEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--perception", default="")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.profile == "wide":
        from rc_engine.tasks import variation
        variation.load_eval_profile(Path(__file__).resolve().parent)
        options = {"profile": "eval"}
    else:
        options = {"profile": "public"}
    env = TabletopEnv(task_catalog()[a.task])
    env.render = False
    pol = RCScriptedPolicy()
    if a.oracle:
        from datagen.test_scripted_policy import Oracle
        pol.estimator = Oracle(env)
    else:
        from policy.perception import load_estimator
        pol.estimator = Recorder(load_estimator(a.perception, device=a.device), env)
    pol.load()
    raw = env.reset(a.seed, options)
    goals = list(env.task.goals)
    gparts = sorted({g.part for g in goals})
    seat_pts = [np.array([*env.seats[g.seat].xy, 0.11]) for g in goals if g.seat and g.seat != "tray"]
    look = np.mean(seat_pts, axis=0) if seat_pts else np.array([env.fixture_pose.x, env.fixture_pose.y, 0.08])
    gname = {g: env.model.geom(g).name or f"geom{g}" for g in range(env.model.ngeom)}
    log, step, done = [], 0, False
    print(f"task {a.task} seed {a.seed} {a.profile}: {env.episode.instruction!r} goals "
          f"{[(g.part, env._parts[g.part].part.part_id, g.seat, g.on) for g in goals]}", flush=True)
    while step < 1200 and not done:
        obs = {"episode_id": f"{a.task}-{a.seed}", "step": step, "task_id": a.task,
               "instruction": env.episode.instruction, "images": LazyImages(env),
               "proprio": {"joint_pos": list(raw.joint_pos), "joint_vel": list(raw.joint_vel),
                           "gripper": float(raw.gripper), "ee_pos": list(raw.ee_pos), "ee_quat": list(raw.ee_quat)}}
        res_out = pol.act(obs)
        acts = res_out["actions"] if res_out["type"] == "action_chunk" else [res_out]
        for act in acts:
            res = env.step(JointDelta(tuple(act["values"]), act["gripper"]))
            raw = res.obs
            step += 1
            touch: dict[str, list[str]] = {}
            d = env.data
            for c in d.contact[:d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                for gr, gp in ((g1, g2), (g2, g1)):
                    if env._robot_geom[gr] and gp in env._geom_part and env._geom_part[gp] in gparts:
                        touch.setdefault(env._geom_part[gp], []).append(gname[gr])
            rec = {"step": step, "grip_cmd": round(float(act["gripper"]), 3), "grip": round(float(raw.gripper), 3),
                   "tcp": [round(float(v), 4) for v in d.site_xpos[env.tip]]}
            for n in gparts:
                pos, rot = env.part_pose(n)
                part = env._parts[n].part
                rec[n] = {"pos": [round(float(v), 4) for v in pos],
                          "axis_z": round(float(rot[2, 0] if part.shape == "bolt" else rot[2, 2]), 3),
                          "touch": sorted(set(touch.get(n, [])))}
            log.append(rec)
            if step % a.every == 0:
                Image.fromarray(env._grab(d, "right", (640, 360))).resize((320, 180)).save(out / f"r_{step:04d}.jpg")
                Image.fromarray(closeup(env, look, 120.0)).save(out / f"c_{step:04d}.jpg")
                Image.fromarray(env._grab(d, "wrist", (640, 360))).resize((320, 180)).save(out / f"w_{step:04d}.jpg")
            if res.done:
                done = True
                break
        if pol._done and step > 0 and not done:
            # the policy gave up: let physics settle a few steps with zero actions, then stop
            for _ in range(20):
                res = env.step(JointDelta((0.0,) * 6, float(getattr(pol.expert, "grip", 1.0))))
                raw = res.obs
                step += 1
            break
    ev = env.last_eval
    final = []
    if ev is not None:
        for g in ev.goals:
            final.append({"part": g.goal.part, "part_id": env._parts[g.goal.part].part.part_id, "seat": g.goal.seat,
                          "met": g.met, "pose_ok": g.pose_ok, "released": g.released, "at_rest": g.at_rest,
                          "dist_mm": round(1000 * g.distance, 1), "quality_limit": g.quality_limit})
            if g.goal.seat and env.seats[g.goal.seat].kind == "hole_vertical":
                ms = env.goal_measures(g.goal)
                final[-1]["measures"] = [(m.label, round(m.err * (1000 if "tilt" not in m.label else 57.3), 2),
                                          round(m.tol * (1000 if "tilt" not in m.label else 57.3), 2)) for m in (ms or [])]
    for f in ("r", "c", "w"):
        Image.fromarray(env._grab(env.data, "right", (640, 360)) if f == "r" else
                        closeup(env, look, 120.0) if f == "c" else env._grab(env.data, "wrist", (640, 360))).save(out / f"{f}_final.jpg")
    summary = {"task": a.task, "seed": a.seed, "profile": a.profile, "steps": step,
               "success": bool(env.hold > 0 and ev is not None and ev.success_now), "reason": pol.expert.reason,
               "final": final, "protective_stop": env.protective_stop}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "log.json").write_text(json.dumps(log))
    print(json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
