"""Render an expert episode from the judge's cameras into a contact sheet (debugging aid).

  PACK=reality-check-contestant-pack/reality-check-practice/engine
  MUJOCO_GL=egl PYTHONPATH=$PACK:. $PACK/.venv/bin/python -m expert.planner.contact_sheet \
      --task bolt_and_nut_to_fixture --seed 4 --camera right --every 12 --out /tmp/sheet.png
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw
from rc_engine.schema import JointDelta
from rc_engine.tasks import tabletop as tt

from .kinematics import Arm
from .motion import Tracker
from .rc_scene import RcScene
from .skills import goal_script


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="bolt_and_nut_to_fixture")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera", default="right")
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from .variants import task as lookup
    env = tt.TabletopEnv(lookup(args.task))
    obs = env.reset(args.seed)
    tracker = Tracker(Arm(env.model), obs.joint_pos)
    script = goal_script(RcScene(env), tracker, [(g.part, g.seat) for g in env.task.goals])
    frames = []
    for step in range(1, args.steps + 1):
        cmd = next(script)
        env.render = step >= args.start and step % args.every == 0
        result = env.step(JointDelta(tuple(float(x) for x in cmd.delta), float(cmd.gripper)))
        tracker.observe(result.obs.joint_pos, env.target)
        if env.render:
            img = Image.fromarray(result.obs.images[args.camera]).resize((320, 180))
            ImageDraw.Draw(img).text((4, 4), f"{step} {cmd.phase}", fill=(255, 255, 0))
            frames.append(np.asarray(img))
        if result.done:
            break
    rows = [frames[i:i + args.cols] for i in range(0, len(frames), args.cols)]
    blank = np.zeros_like(frames[0])
    sheet = np.concatenate([np.concatenate(r + [blank] * (args.cols - len(r)), axis=1) for r in rows], axis=0)
    Image.fromarray(sheet).save(args.out)
    print(args.out, len(frames), "frames; success", bool(result.success), "steps", env.step_count)


if __name__ == "__main__":
    main()
