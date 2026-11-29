# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-c7a8e2e80627.
"""Print one episode's step-0 estimate next to the ground truth (parts, heads/tips, confidences, views).

    python -m perception.step0_dump --perception DIR --task sim_all_bolts_to_holes --seed 7007 --profile wide
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    # botanical-mews fingerprint bm-5748e84fd8ae (all rights reserved; see LICENSE)
    from datagen.tasks import task_catalog
    from perception.test_closed_loop import jpeg_roundtrip
    from policy.perception import load_estimator
    from rc_engine.tasks.tabletop import TabletopEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--perception", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.profile == "wide":
        from rc_engine.tasks import variation
        variation.load_eval_profile(Path(__file__).resolve().parent)
        options = {"profile": "eval"}
    else:
        options = {"profile": "public"}
    est = load_estimator(a.perception, device=a.device)
    env = TabletopEnv(task_catalog()[a.task])
    env.render = False
    env.reset(a.seed, options)
    imgs = {c: jpeg_roundtrip(env._grab(env.data, c, (640, 360))) for c in ("wrist", "left", "right")}
    scene = est.estimate(imgs, {"joint_pos": env.data.qpos[:6].copy()}, {"episode_id": "dump"})
    print(f"instruction: {env.episode.instruction!r}")
    print("GROUND TRUTH:")
    for n in [tp.name for tp in env.task.parts] + list(env.active_clutter):
        pos, rot = env.part_pose(n)
        part = env._parts[n].part
        az = rot[2, 0] if part.shape == "bolt" else rot[2, 2]
        print(f"  {n:10s} {part.part_id:14s} pos {np.round(pos, 4).tolist()} axis_z {az:+.2f}")
    print("ESTIMATE:")
    for p in scene.parts:
        ht = (f" head {np.round(p.head, 3).tolist()} tip {np.round(p.tip, 3).tolist()} ht_ok {p.ht_ok}"
              if p.head is not None else f" ht_ok {p.ht_ok}")
        print(f"  {p.name:18s} {p.part_id:14s} pos {np.round(p.position, 4).tolist()} state {p.state} "
              f"conf {p.confidence:.2f} views {'+'.join(p.views)} probs {p.class_probs}{ht}")
        for d in p.detections:
            print(f"      det {d.cam:5s} score {d.score:.2f} X {np.round(d.X, 3).tolist()}")


if __name__ == "__main__":
    main()
