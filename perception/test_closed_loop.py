"""End-to-end: policy/scripted_policy.py with the REAL scene estimator (images rendered, JPEG q90 round
trip as the judge sends them) in the simulator. Compare with datagen/test_scripted_policy.py (oracle).

    PYTHONPATH=pack/reality-check-practice/engine:.:rc_sdk RC_WEIGHTS_DIR=weights_out MUJOCO_GL=egl \
        python -m perception.test_closed_loop --tasks bolt_to_tray --seeds 0-9 --perception DIR [--profile public]

DIR holds config.json + model.pt (or a perception/ subfolder); RC_WEIGHTS_DIR must hold planner/.
Also reports the step-0 estimate's errors against the engine's ground truth for every episode.
"""
from __future__ import annotations

import argparse
import collections
import io
import math
import time

import numpy as np
from PIL import Image


def jpeg_roundtrip(img: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90, subsampling=0)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


class Recorder:
    """Wraps the estimator: logs step-0 errors against the env's ground truth."""

    def __init__(self, est, env) -> None:
        self.est, self.env, self.log = est, env, []
        for name in ("estimate_part", "refine_part", "refine_fixture"):
            if hasattr(est, name):
                setattr(self, name, getattr(est, name))

    def estimate(self, images, proprio, obs=None):
        scene = self.est.estimate(images, proprio, obs)
        env = self.env
        fp = env.fixture_pose
        rec = {"fix_mm": 1000 * math.hypot(scene.fixture[0] - fp.x, scene.fixture[1] - fp.y),
               "fix_deg": math.degrees(abs((scene.fixture[2] - fp.yaw + math.pi) % (2 * math.pi) - math.pi)),
               "parts": []}
        for name in [tp.name for tp in env.task.parts] + list(env.active_clutter):
            pos, _ = env.part_pose(name)
            pid = env._parts[name].part.part_id
            best = min(scene.parts, key=lambda p: np.linalg.norm(p.position[:2] - pos[:2]), default=None)
            d = 1000 * np.linalg.norm(best.position[:2] - pos[:2]) if best is not None else 1e9
            rec["parts"].append((pid, best.part_id if best is not None and d < 40 else None, round(float(d), 1)))
        rec["n_est"] = len(scene.parts)
        self.log.append(rec)
        return scene


def run_episode(env, policy, task_id: str, seed: int, options: dict, max_steps: int = 1200) -> dict:
    from datagen.expert import JointDelta

    raw = env.reset(seed, options)
    step, success, score = 0, False, 0.0
    t_policy = 0.0
    while step < max_steps:
        imgs = {k: jpeg_roundtrip(v) for k, v in raw.images.items()}
        obs = {"episode_id": f"{task_id}-{seed}", "step": step, "task_id": task_id,
               "instruction": env.episode.instruction, "images": imgs,
               "proprio": {"joint_pos": list(raw.joint_pos), "joint_vel": list(raw.joint_vel),
                           "gripper": float(raw.gripper), "ee_pos": list(raw.ee_pos), "ee_quat": list(raw.ee_quat)}}
        t0 = time.perf_counter()
        out = policy.act(obs)
        t_policy += time.perf_counter() - t0
        acts = out["actions"] if out["type"] == "action_chunk" else [out]
        done = False
        for a in acts:
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            raw = res.obs
            step += 1
            if res.done or step >= max_steps:
                success, score, done = bool(res.success), float(res.score), True
                break
        if done:
            break
    return {"seed": seed, "success": success, "score": score, "steps": step, "policy_s": round(t_policy, 2),
            "reason": policy.expert.reason}


def main() -> None:
    from datagen.eval_expert import parse_seeds
    from policy.perception import load_estimator
    from policy.scripted_policy import RCScriptedPolicy
    from rc_engine.tasks.tabletop import TabletopEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--perception", required=True)
    ap.add_argument("--profile", default="public", help="public | wide (perception/profiles/eval.json)")
    ap.add_argument("--room", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.profile == "wide":
        from pathlib import Path

        from rc_engine.tasks import variation
        variation.load_eval_profile(Path(__file__).resolve().parent)
        options = {"profile": "eval"}
    else:
        options = {"profile": "public"} | ({"room": args.room} if args.room else {})
    catalog = {}
    try:
        from datagen.tasks import task_catalog
        catalog = task_catalog()
    except Exception:
        pass
    est = load_estimator(args.perception)
    for task_id in args.tasks.split(","):
        env = TabletopEnv(catalog.get(task_id, task_id))
        env.render = True
        pol = RCScriptedPolicy()
        rec = Recorder(est, env)
        pol.estimator = rec
        pol.load()
        res = [run_episode(env, pol, task_id, s, options) for s in parse_seeds(args.seeds)]
        ok = [r for r in res if r["success"]]
        print(f"{task_id}: {len(ok)}/{len(res)} success, mean score {np.mean([r['score'] for r in res]):.1f}, "
              f"mean steps {np.mean([r['steps'] for r in ok]) if ok else 0:.0f}, "
              f"policy time/ep {np.mean([r['policy_s'] for r in res]):.2f}s, "
              f"fixture err mm {np.mean([r['fix_mm'] for r in rec.log]):.1f} deg {np.mean([r['fix_deg'] for r in rec.log]):.2f}",
              flush=True)
        for reason, n in collections.Counter(r["reason"] for r in res if not r["success"]).most_common():
            print(f"    {n} x {reason or 'no success'}")
        if args.verbose:
            for r, l in zip(res, rec.log):
                print("   ", r, l)
        env.close()


if __name__ == "__main__":
    main()
