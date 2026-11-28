"""Watch our policy run in the simulator: saves an MP4 (overview + left + right + wrist cameras).

    cd <repo root>
    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=egl \
    PYTHONPATH=pack/reality-check-practice/engine:.:rc_sdk RC_WEIGHTS_DIR=weights_out/scripted-v2 \
    ~/.venvs/rc-lerobot/bin/python scripts/watch_policy.py --task bolt_and_nut_to_fixture --seed 3

Options:
    --task        public task id (bolt_to_tray, bolt_and_nut_to_fixture) or a datagen/tasks.py name
                  (e.g. sim_bolt_by_size_to_hole); --seed N; --profile public|wide; --room real_cell
    --oracle      feed the planner ground-truth poses instead of running perception
    --policy      entry point to run (default policy.scripted_policy:RCScriptedPolicy)
    --out DIR     where to write the video (default videos/); --every N renders every Nth frame
    --live        also show the frames in a window while it runs (needs a GUI OpenCV build)

The policy sees exactly what the judge sends (three 640x360 JPEGs at quality 90 + proprio), and gets
the same chunked step loop. Rendering on the laptop GPU runs at ~12 steps/s, so a 700-step episode
takes about a minute. The two Mesa variables route WSL's EGL to the NVIDIA GPU (without them it
falls back to CPU rendering at ~4 steps/s). Uses one sim process (~3 GB RAM).
"""
from __future__ import annotations

import argparse
import base64
import importlib
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def jpeg_b64(img: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def grid(views: dict[str, np.ndarray], status: list[str]) -> np.ndarray:
    def tile(name):
        img = views.get(name)
        if img is None:
            img = np.zeros((360, 640, 3), np.uint8)
        img = cv2.resize(img, (640, 360))
        return label(img, name)
    top = np.hstack([tile("overview"), tile("left")])
    bottom = np.hstack([tile("right"), tile("wrist")])
    frame = np.vstack([top, bottom])
    bar = np.zeros((26 * len(status) + 8, frame.shape[1], 3), np.uint8)
    for i, line in enumerate(status):
        cv2.putText(bar, line[:160], (8, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([frame, bar])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="public", choices=["public", "wide"])
    ap.add_argument("--room", default=None)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--policy", default="policy.scripted_policy:RCScriptedPolicy")
    ap.add_argument("--out", default="videos")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--max-steps", type=int, default=1200)
    args = ap.parse_args()

    os.environ["RC_AUDIENCE_CAMERAS"] = "1"  # the engine's extra overview views (booth/side)
    from rc_engine.tasks.tabletop import TabletopEnv
    if args.profile == "wide":
        from rc_engine.tasks import variation
        variation.load_eval_profile(str(ROOT / "datagen"))
    from datagen.expert import JointDelta

    task = args.task
    try:
        from datagen.tasks import task_catalog
        task = task_catalog().get(args.task, args.task)
    except Exception:
        pass
    env = TabletopEnv(task)
    env.render = True
    options = {"profile": "eval" if args.profile == "wide" else "public"}
    if args.room and args.profile == "public":
        options["room"] = args.room

    module, attr = args.policy.split(":")
    policy = getattr(importlib.import_module(module), attr)()
    if args.oracle:
        from datagen.test_scripted_policy import Oracle
        policy.estimator = Oracle(env)
    policy.load()

    raw = env.reset(args.seed, options)
    instruction = env.episode.instruction
    print(f"task {args.task} seed {args.seed} room {env.episode.room}: {instruction}", flush=True)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.task}_s{args.seed}_{'oracle' if args.oracle else 'perception'}.mp4"
    writer = None
    live = args.live
    step, result, t0 = 0, None, time.time()
    while step < args.max_steps:
        images = {k: v for k, v in raw.images.items()}
        obs = {"schema_version": 3, "episode_id": f"watch-{args.seed}", "step": step, "task_id": args.task,
               "instruction": instruction,
               "images": {k: jpeg_b64(v) for k, v in images.items()},
               "proprio": {"joint_pos": list(raw.joint_pos), "joint_vel": list(raw.joint_vel),
                           "gripper": float(raw.gripper), "ee_pos": list(raw.ee_pos), "ee_quat": list(raw.ee_quat)}}
        out = policy.act(obs)
        acts = out["actions"] if out["type"] == "action_chunk" else [out]
        for a in acts:
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            raw = res.obs
            step += 1
            if step % args.every == 0 or res.done:
                views = {k: v for k, v in raw.images.items()}
                overview = env.audience_images.get("booth") if env.audience_images else None
                if overview is None and env.audience_images:
                    overview = next(iter(env.audience_images.values()))
                views["overview"] = overview
                goals = getattr(policy, "goals", [])
                status = [f"{args.task} seed {args.seed} | step {step}/{args.max_steps} | gripper {raw.gripper:.2f}",
                          f"instruction: {instruction}",
                          "goals: " + ", ".join(f"{g.part}->{g.seat or 'on ' + g.on}" for g in goals)]
                if res.done:
                    stop = (res.limits or {}).get("protective_stop")
                    status[0] += (f" | SUCCESS score {res.score:.1f}" if res.success else
                                  f" | ENDED {'protective stop ' + str(stop) if stop else 'no success'}")
                frame = cv2.cvtColor(grid(views, status), cv2.COLOR_RGB2BGR)
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0 / args.every, (w, h))
                writer.write(frame)
                if live:
                    try:
                        cv2.imshow("policy", cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2)))
                        cv2.waitKey(1)
                    except cv2.error:
                        print("[watch] this OpenCV build has no GUI; writing the video only", flush=True)
                        live = False
            if res.done:
                result = res
                break
        if result is not None:
            break
        if step % 100 < len(acts):
            print(f"  step {step} ({step / max(time.time() - t0, 1e-6):.1f} steps/s)", flush=True)
    if writer is not None:
        for _ in range(20):  # hold the last frame for a second
            writer.write(frame)
        writer.release()
    ok = bool(result is not None and result.success)
    print(f"{'SUCCESS' if ok else 'NO SUCCESS'} after {step} steps, score "
          f"{(result.score if result is not None else 0.0):.1f}; video: {path}", flush=True)


if __name__ == "__main__":
    main()
