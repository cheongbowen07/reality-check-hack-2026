"""Per-frame body and camera poses of recorded expert episodes, for re-rendering them in Isaac Sim.

The engine is deterministic (same seed + same actions -> same state), and so is the planner expert
(including its DART noise, seeded by the episode seed). So a successful episode of a LeRobot shard is
re-run here without rendering, and at each recorded frame (the observation an action was chosen from)
we save every body's world pose and the three policy cameras' poses. Frame t of the npz lines up
with frame t of the shard's episode.

    <shard>/isaac_poses/episode_000012.npz:
        body_names [B] str, xpos [T,B,3] f32, xquat [T,B,4] f32 (w,x,y,z),
        cam_names [3] str (wrist, left, right), cam_pos [T,3,3] f32, cam_mat [T,3,9] f32, cam_fovy [3] f32,
        meta: json string {task, seed, profile, noise, parts {body: part_id}, instruction, frames}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CAMS = ("wrist", "left", "right")


def dump_episode(task_id: str, seed: int, profile: str, noise: float, *, env=None) -> dict:
    import mujoco
    from rc_engine.tasks import tabletop as tt

    from datagen.mujoco_record import use_profile
    from expert.planner.rc_scene import PlannerExpert
    from expert.planner.variants import task as lookup

    env = env or tt.TabletopEnv(lookup(task_id))
    env.render = False
    use_profile(env, profile)
    m = env.model
    xpos, xquat, cpos, cmat = [], [], [], []
    cam_ids = None

    def rec(obs, dq, grip):
        nonlocal cam_ids
        d = env.data
        if cam_ids is None:
            cam_ids = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in CAMS]
        xpos.append(d.xpos.astype(np.float32).copy())
        xquat.append(d.xquat.astype(np.float32).copy())
        cpos.append(d.cam_xpos[cam_ids].astype(np.float32).copy())
        cmat.append(d.cam_xmat[cam_ids].astype(np.float32).copy())

    r = PlannerExpert(env, noise=noise).run(seed, recorder=rec)
    m = env.model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    meta = {"task": task_id, "seed": seed, "profile": profile, "noise": noise, "success": bool(r["success"]),
            "parts": {f"part_{n}": env._parts[n].part.part_id for n in env._parts},
            "instruction": env.spec.sentence(), "frames": len(xpos)}
    return {"body_names": np.array(names), "xpos": np.stack(xpos), "xquat": np.stack(xquat),
            "cam_names": np.array(CAMS), "cam_pos": np.stack(cpos), "cam_mat": np.stack(cmat),
            "cam_fovy": np.array([m.cam_fovy[i] for i in cam_ids], dtype=np.float32), "meta": json.dumps(meta)}


def dump_shard(shard: Path, log=print) -> dict:
    """Write <shard>/isaac_poses/episode_XXXXXX.npz for every kept episode; checks frame counts."""
    from rc_engine.tasks import tabletop as tt

    from expert.planner.variants import task as lookup

    rows = [json.loads(line) for line in (shard / "meta" / "episodes_extra.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("episode_index") is not None]
    info = json.loads((shard / "meta" / "info.json").read_text())
    out = shard / "isaac_poses"
    out.mkdir(exist_ok=True)
    env, done, mismatched = None, 0, []
    for r in rows:
        if env is None:
            env = tt.TabletopEnv(lookup(r["task"]))
        d = dump_episode(r["task"], r["seed"], r["profile"], float(r.get("noise") or 0.0), env=env)
        meta = json.loads(str(d["meta"]))
        if meta["frames"] != r["steps"] or not meta["success"]:
            mismatched.append((r["episode_index"], meta["frames"], r["steps"], meta["success"]))
        np.savez_compressed(out / f"episode_{r['episode_index']:06d}.npz", **d)
        done += 1
    res = {"shard": shard.name, "episodes": done, "mismatched": mismatched, "total_episodes": info["total_episodes"]}
    log(json.dumps(res))
    return res
