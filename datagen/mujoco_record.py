"""Record planner-expert demos in the judge's engine (rc_engine, MuJoCo 4.0.1) as a LeRobot v3 dataset.

Same features as expert/record.py and w3joe/reality-check-dataset, plus what the frames look like to a
judged policy: every camera frame goes through the engine's own policy JPEG encoding (quality 90, 4:4:4)
and back, so training sees the same compression artefacts as /act.

- observation.state: 6 joints + measured gripper opening (0 closed, 1 open)
- action: absolute joint target + gripper command (measured- or commanded-target mode)
- action.target: the engine's commanded target after the step + gripper command (Isaac-only extra in
  the dataset contract; lets training pick either action convention)

Only successful episodes are kept. A side file `episodes_extra.jsonl` lists every attempted seed with its
task, seed, profile, success, steps, score, start kinds and instruction.

    PYTHONPATH=$PACK:. MUJOCO_GL=egl $PACK/.venv/bin/python -m datagen.mujoco_record \\
        --task var_bolt_m24_hole --seeds 0-9 --out /tmp/shard --profile public
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
CAMS = ["wrist", "left", "right"]
JOINT_LIMIT = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319])
JPEG_QUALITY = 90  # rc_engine's default --jpeg-quality; policy images are 4:4:4 (subsampling 0)

# Our own widened data-generation ranges, loaded through the engine's eval-profile hook (the only way to
# give it a non-public profile). This is not the organisers' eval profile; we never see that one.
WIDE_PROFILE = {
    "profile": "eval",
    "light": {"azimuth_deg": 60, "elevation_deg": [45, 85], "intensity": [0.7, 1.3], "kelvin": [4000, 7500],
              "ambient": [0.8, 1.2]},
    "table_tint": 0.10,
    "fixture_shade": 0.10,
    "part_shade": 0.08,
    "camera_jitter": {"pos_m": 0.025, "rot_deg": 2.5},
    "sky_rotation": True,
    "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
    "fixture_pose": {"xy_m": 0.05, "yaw_deg": 18},
    "clutter": {"max": 2, "touching": False},
    "notes": "Team data-generation profile: the public ranges widened (judged runs vary some scenes more).",
}


def features() -> dict:
    f = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
        "observation.velocity": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
        "action.target": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    }
    for cam in CAMS:
        f[f"observation.images.{cam}"] = {"dtype": "video", "shape": (360, 640, 3),
                                          "names": ["height", "width", "channels"]}
    return f


def jpeg_roundtrip(frame: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=False,
                                progressive=False)
    buf.seek(0)
    with Image.open(buf) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def use_profile(env, profile: str) -> None:
    from rc_engine.tasks import variation

    if profile == "wide":
        root = Path(tempfile.mkdtemp(prefix="rc_wide_"))
        (root / "profiles").mkdir()
        (root / "profiles" / "eval.json").write_text(json.dumps(WIDE_PROFILE))
        variation.load_eval_profile(root)
        env.profile = "eval"
    else:
        env.profile = profile


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def record(task_id: str, seeds: list[int], out: Path, *, profile: str = "public", repo_id: str = "local/rc-mujoco",
           noise: float = 0.0, action: str = "step", log=print) -> dict:
    if action not in {"step", "target"}:
        raise ValueError("action must be 'step' or 'target'")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from rc_engine.tasks import tabletop as tt

    from expert.planner.rc_scene import PlannerExpert
    from expert.planner.variants import task as lookup

    env = tt.TabletopEnv(lookup(task_id))
    env.render = True
    use_profile(env, profile)
    expert = PlannerExpert(env, noise=noise)
    ds = LeRobotDataset.create(repo_id=repo_id, fps=20, features=features(), root=str(out),
                               robot_type="ur12e_robotiq_2f140", use_videos=True)
    extra, kept, frames_total = [], 0, 0
    for seed in seeds:
        t0 = time.time()
        frames: list[dict] = []

        def rec(obs, dq, grip):
            T = np.clip(env.target + np.clip(dq, -0.05, 0.05), -JOINT_LIMIT, JOINT_LIMIT)
            target = np.concatenate([T, [grip]]).astype(np.float32)
            frames.append({
                "observation.state": np.concatenate([obs.joint_pos, [obs.gripper]]).astype(np.float32),
                "observation.velocity": np.asarray(obs.joint_vel, dtype=np.float32),
                "action": target if action == "target" else np.concatenate([obs.joint_pos + dq, [grip]]).astype(np.float32),
                "action.target": target.copy(),
                **{f"observation.images.{c}": jpeg_roundtrip(obs.images[c]) for c in CAMS},
            })

        try:
            r = expert.run(seed, recorder=rec)
        except Exception as exc:  # noqa: BLE001 - one bad seed must not lose the shard
            r = {"success": False, "error": f"{type(exc).__name__}: {exc}"[:300], "start": "", "steps": 0, "score": 0.0}
        instruction = env.spec.sentence()
        row = {"task": task_id, "seed": seed, "profile": profile, "noise": noise, "success": bool(r["success"]),
               "steps": r.get("steps"), "score": r.get("score"), "start": r.get("start"),
               "instruction": instruction, "error": r.get("error"), "episode_index": None}
        if r["success"]:
            for i, fr in enumerate(frames):
                fr["next.done"] = np.array([i == len(frames) - 1])
                fr["task"] = instruction
                ds.add_frame(fr)
            ds.save_episode()
            row["episode_index"] = kept
            kept += 1
            frames_total += len(frames)
        extra.append(row)
        log(json.dumps({**row, "wall_s": round(time.time() - t0, 1)}))
    ds.finalize()
    (out / "meta" / "episodes_extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra))
    return {"task": task_id, "profile": profile, "noise": noise, "seeds": len(seeds), "kept": kept, "frames": frames_total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True, help="new dataset folder (must not exist)")
    ap.add_argument("--profile", choices=["public", "wide", "nominal"], default="public")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--action", choices=["step", "target"], default="step")
    args = ap.parse_args()
    print(json.dumps(record(args.task, parse_seeds(args.seeds), Path(args.out), profile=args.profile, noise=args.noise,
                            action=args.action)))


if __name__ == "__main__":
    main()
