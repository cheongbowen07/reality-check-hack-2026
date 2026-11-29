# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-e4c70787c114.
"""Is the washer estimate pulled toward the bore centre when the washer lies on the fixture top off-centre?
(Training only ever showed seated washers exactly centred.) Renders washers over bore_m30 at known offsets,
arm at HOME, and reports the estimate's error and its component toward the bore centre.

    python -m perception.bias_check --perception DIR [--seeds 4] [--device cpu]
"""
from __future__ import annotations

import argparse
import math

import mujoco
import numpy as np


def main() -> None:
    # botanical-mews fingerprint bm-5cac5dd3a0ac (all rights reserved; see LICENSE)
    from datagen.tasks import task_catalog
    from perception.test_closed_loop import jpeg_roundtrip
    from policy.perception import load_estimator
    from rc_engine.tasks.tabletop import TabletopEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--perception", required=True)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--task", default="sim_washer_over_hole")
    a = ap.parse_args()
    est = load_estimator(a.perception, device=a.device)
    env = TabletopEnv(task_catalog()[a.task])
    env.render = False
    rows = []
    for seed in range(9100, 9100 + a.seeds):
        env.reset(seed, {"profile": "public"})
        goal = [g for g in env.task.goals if g.seat == "bore_m30"][0]
        pos0, quat0 = env.seated_pose(goal)
        bore = np.array(env.seats["bore_m30"].xy)
        for r_mm in (0, 3, 5, 7, 10):
            for ang in ((0, 90, 180, 270) if r_mm else (0,)):
                d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]) * r_mm / 1000
                p = pos0.copy()
                p[:2] = bore + d
                env._set_part(env.data, goal.part, p, quat0)
                mujoco.mj_forward(env.model, env.data)
                imgs = {c: jpeg_roundtrip(env._grab(env.data, c, (640, 360))) for c in ("wrist", "left", "right")}
                true = env.part_pose(goal.part)[0]
                for variant, names in (("all", ("wrist", "left", "right")), ("wrist", ("wrist",)),
                                       ("sides", ("left", "right"))):
                    est._mode_episode = None
                    est.real_mode = False
                    est._mode_episode = "probe"
                    scene = est.estimate({n: imgs[n] for n in names}, {"joint_pos": env.data.qpos[:6].copy()})
                    ws = [q for q in scene.parts if q.kind == "washer"]
                    if not ws:
                        rows.append((variant, seed, r_mm, ang, None, None, None))
                        continue
                    w = min(ws, key=lambda q: np.linalg.norm(q.position[:2] - true[:2]))
                    err = w.position[:2] - true[:2]
                    toward = float(-err @ (d / np.linalg.norm(d))) if r_mm else 0.0  # + = pulled toward the bore
                    est_r = 1000 * float(np.linalg.norm(w.position[:2] - bore))
                    rows.append((variant, seed, r_mm, ang, 1000 * float(np.linalg.norm(err)), 1000 * toward, est_r))
    for variant in ("all", "wrist", "sides"):
        print(f"[{variant}] offset_mm  n  err_mm(mean,max)  pulled_toward_bore_mm(mean)  estimated_offset_mm(mean)")
        for r_mm in (0, 3, 5, 7, 10):
            sel = [r for r in rows if r[0] == variant and r[2] == r_mm and r[4] is not None]
            miss = sum(1 for r in rows if r[0] == variant and r[2] == r_mm and r[4] is None)
            if sel:
                e = np.array([r[4] for r in sel]); t = np.array([r[5] for r in sel]); o = np.array([r[6] for r in sel])
                print(f"   {r_mm:9d} {len(sel):2d}  {e.mean():5.2f} {e.max():5.2f}   {t.mean():6.2f}   {o.mean():6.2f}  missed {miss}")


if __name__ == "__main__":
    main()
