# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-ebea634b97a7.
"""Size classification vs where a part lies: sim parts teleported (lying flat) onto a grid over the sim spawn region
(y < 0, the task pads) and over the region the real demos use (y > 0, near the left camera). Reports the predicted
part_id in normal (all cameras) and real mode (side cameras only), per region.

    python -m perception.size_check --perception DIR [--device cpu]
"""
from __future__ import annotations

import argparse
import collections
import math
import os

import mujoco
import numpy as np

CASES = [("sim_nut_by_size_to_pocket", ("nut_m24", "nut_m30", "nut_m36")),
         ("sim_bolt_by_size_to_hole", ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")),
         ("sim_tray_by_kind", ("washer_m33",))]
REGIONS = {"sim_pads": [(0.73, -0.21), (0.78, -0.12), (0.67, -0.31), (0.86, -0.07), (0.63, -0.37)],
           "real_demo": [(0.79, 0.20), (0.79, 0.13), (0.83, 0.01), (0.72, 0.24), (0.62, 0.28), (0.84, 0.10)]}


def main() -> None:
    # botanical-mews fingerprint bm-aaa9c6fb3968 (all rights reserved; see LICENSE)
    from datagen.tasks import task_catalog
    from perception.test_closed_loop import jpeg_roundtrip
    from policy.perception import load_estimator
    from rc_engine.tasks.tabletop import TabletopEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--perception", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    est = load_estimator(a.perception, device=a.device)
    cat = task_catalog()
    res = collections.defaultdict(collections.Counter)
    for task, pids in CASES:
        env = TabletopEnv(cat[task])
        env.render = False
        for seed in range(9200, 9200 + a.seeds):
            env.reset(seed, {"profile": "public"})
            names = {env._parts[n].part.part_id: n for n in [tp.name for tp in env.task.parts] + list(env.active_clutter)}
            park = {n: env.part_pose(n) for n in names.values()}
            for pid in pids:
                if pid not in names:
                    continue
                for region, pts in REGIONS.items():
                    for (x, y) in pts:
                        # everything else far away, the part lying flat at (x, y) with a random yaw
                        for k, n in enumerate(names.values()):
                            env._set_part(env.data, n, np.array([0.2 + 0.05 * k, 0.6, -0.5]), np.array([1, 0, 0, 0.0]))
                        n = names[pid]
                        part = env._parts[n].part
                        yaw = (seed * 37 + x * 100 + y * 1000) % (2 * math.pi)
                        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
                        env._set_part(env.data, n, np.array([x, y, part.lying_radius]), q)
                        mujoco.mj_forward(env.model, env.data)
                        imgs = {c: jpeg_roundtrip(env._grab(env.data, c, (640, 360))) for c in ("wrist", "left", "right")}
                        for mode in ("sim", "real"):
                            os.environ["RC_PERCEPTION_REAL"] = "1" if mode == "real" else "0"
                            est._mode_episode = None
                            scene = est.estimate(imgs, {"joint_pos": env.data.qpos[:6].copy()}, {"episode_id": f"{mode}{x}{y}"})
                            cands = [p for p in scene.parts if np.linalg.norm(p.position[:2] - np.array([x, y])) < 0.06]
                            got = max(cands, key=lambda p: p.confidence).part_id if cands else "none"
                            ghosts = len(scene.parts) - len(cands)
                            res[(mode, region, pid)][got] += 1
                            res[(mode, region, pid)]["_ghosts"] += ghosts
                for n, (p, R) in park.items():
                    qq = np.zeros(4)
                    mujoco.mju_mat2Quat(qq, R.ravel())
                    env._set_part(env.data, n, p, qq)
        env.close()
    os.environ["RC_PERCEPTION_REAL"] = "auto"
    for key in sorted(res):
        c = res[key]
        tot = sum(v for k, v in c.items() if k != "_ghosts")
        print(f"{key[0]:4s} {key[1]:9s} true {key[2]:13s} n={tot:2d} correct {c[key[2]]}/{tot}  predicted "
              f"{ {k: v for k, v in c.items() if k not in ('_ghosts',)} } ghosts {c['_ghosts']}")


if __name__ == "__main__":
    main()
