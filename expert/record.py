"""Record scripted-expert episodes as a LeRobot v3 dataset, in the same schema as w3joe/reality-check-dataset.

Only successful episodes are kept. Every frame is the observation the action was chosen from:
- observation.state: 6 joint positions (rad) + gripper opening (0 closed, 1 open)
- action: absolute joint positions (state + the joint step the expert sent) + the gripper command, the
  same layout as the real dataset's "next absolute joint positions"

The policy API wants per-step deltas: delta = action[:6] - state[:6] is exactly the step the expert sent
(always within the 0.05 rad clamp). Recording the lagging commanded target instead would teach steps that
get clamped.

Run from anywhere with the repo venv (it needs lerobot, mujoco and the kit's engine source):
    MUJOCO_GL=cgl .venv/bin/python expert/record.py --task bolt_to_tray --seeds 1000-1099 --out data/expert_tray
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

KIT_ENGINE = Path(os.environ.get("RC_KIT_ENGINE", Path.home() / "Downloads/reality-check-practice/engine"))
sys.path.insert(0, str(KIT_ENGINE))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from scripted import Expert, TabletopEnv, parse_seeds  # noqa: E402

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
CAMS = ["wrist", "left", "right"]


def features() -> dict:
    f = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
        "observation.velocity": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    }
    for cam in CAMS:
        f[f"observation.images.{cam}"] = {"dtype": "video", "shape": (360, 640, 3),
                                          "names": ["height", "width", "channels"]}
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="1000-1009")
    ap.add_argument("--out", required=True, help="new local dataset folder (must not exist)")
    ap.add_argument("--repo-id", default="local/rc-expert")
    ap.add_argument("--expert", choices=["scripted", "planner"], default="scripted",
                    help="scripted = expert/scripted.py; planner = expert/planner (same recorder interface)")
    args = ap.parse_args()

    env = TabletopEnv(args.task)
    env.render = True
    if args.expert == "planner":
        from planner.rc_scene import PlannerExpert
        ex = PlannerExpert(env)
    else:
        ex = Expert(env)
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=20, features=features(), root=args.out,
                               robot_type="ur12e_robotiq_2f140", use_videos=True)
    kept = 0
    for seed in parse_seeds(args.seeds):
        t0 = time.time()
        frames: list[dict] = []

        def rec(obs, dq, grip):
            frames.append({
                "observation.state": np.concatenate([obs.joint_pos, [obs.gripper]]).astype(np.float32),
                "observation.velocity": np.asarray(obs.joint_vel, dtype=np.float32),
                "action": np.concatenate([obs.joint_pos + dq, [grip]]).astype(np.float32),
                **{f"observation.images.{c}": obs.images[c] for c in CAMS},
            })

        r = ex.run(seed, recorder=rec)
        if not r["success"]:
            print(f"seed {seed}: failed ({r['start']}), dropped", flush=True)
            continue
        task = env.spec.sentence()
        for i, fr in enumerate(frames):
            fr["next.done"] = np.array([i == len(frames) - 1])
            fr["task"] = task
            ds.add_frame(fr)
        ds.save_episode()
        kept += 1
        print(f"seed {seed}: kept, {len(frames)} frames, {r['score']} pts, {time.time() - t0:.0f}s, "
              f"'{task}'", flush=True)
    ds.finalize()
    print(f"DONE {args.task}: kept {kept} episodes in {args.out}", flush=True)


if __name__ == "__main__":
    main()
