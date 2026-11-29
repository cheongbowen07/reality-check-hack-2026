# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-f10aba0bf62c.
"""End-to-end: policy/scripted_policy.py with the REAL scene estimator in the simulator. Images are rendered
lazily (only when the policy reads them: step 0, refinement, re-observation) and JPEG q90 round-tripped as
the judge sends them. Compare with datagen/test_scripted_policy.py (oracle).

    PYTHONPATH=pack/reality-check-practice/engine:.:rc_sdk RC_WEIGHTS_DIR=weights_out MUJOCO_GL=egl \
        python -m perception.test_closed_loop --tasks bolt_to_tray --seeds 0-9 --perception DIR [--profile public]

DIR holds config.json + model.pt (or a perception/ subfolder); RC_WEIGHTS_DIR must hold planner/.
Prints one JSON line per episode ("EPISODE {...}") with the outcome and a failure diagnosis:
perception (a goal part missed / misclassified at step 0), goals (the parsed goals do not match the task's),
plan (the expert's failure reason: IK, grasp missed, ...), placement (plan finished, a goal not met).
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import time
from collections.abc import Mapping

import numpy as np
from PIL import Image


def jpeg_roundtrip(img: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90, subsampling=0)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


class LazyImages(Mapping):
    """The three camera images of the env's CURRENT state, rendered on first access."""

    def __init__(self, env) -> None:
        self.env, self._imgs = env, None
        self.rendered = 0

    def _load(self) -> dict:
        if self._imgs is None:
            self._imgs = {c: jpeg_roundtrip(self.env._grab(self.env.data, c, (640, 360))) for c in ("wrist", "left", "right")}
            LazyImages.renders = getattr(LazyImages, "renders", 0) + 1
        return self._imgs

    def __getitem__(self, k):
        return self._load()[k]

    def __iter__(self):
        return iter(("wrist", "left", "right"))

    def __len__(self) -> int:
        return 3


class Recorder:
    """Wraps the estimator: keeps the step-0 scene and its errors against the env's ground truth."""

    def __init__(self, est, env) -> None:
        self.est, self.env = est, env
        self.calls = collections.Counter()
        self.reset()

    def reset(self) -> None:
        self.step0 = None
        self.snapshots: list[dict] = []
        self.calls = collections.Counter()
        self.notes: list[str] = []
        self.looks: list[dict] = []
        self.last_push = None

    def estimate(self, images, proprio, obs=None):
        # botanical-mews fingerprint bm-6126170982f9 (all rights reserved; see LICENSE)
        self.calls["estimate"] += 1
        scene = self.est.estimate(dict(images.items()), proprio, obs)
        env = self.env
        fp = env.fixture_pose
        gt = {name: (env._parts[name].part.part_id, env.part_pose(name)[0])
              for name in [tp.name for tp in env.task.parts] + list(env.active_clutter)}
        est_to_gt = {}
        for p in scene.parts:
            name, d = min(((n, float(np.linalg.norm(p.position[:2] - pos[:2]))) for n, (_, pos) in gt.items()),
                          key=lambda t: t[1], default=(None, 9.0))
            est_to_gt[p.name] = name if d < 0.04 else None
        gt_found = {}
        for n, (pid, pos) in gt.items():
            m = [p for p in scene.parts if est_to_gt.get(p.name) == n]
            gt_found[n] = (pid, m[0].part_id if m else None,
                           round(1000 * float(np.linalg.norm(m[0].position[:2] - pos[:2])), 1) if m else None)
        snap = dict(step=(obs or {}).get("step"),
                    fix_mm=1000 * math.hypot(scene.fixture[0] - fp.x, scene.fixture[1] - fp.y),
                    fix_deg=math.degrees(abs((scene.fixture[2] - fp.yaw + math.pi) % (2 * math.pi) - math.pi)),
                    est_to_gt=est_to_gt, gt_found=gt_found, n_est=len(scene.parts),
                    est=[(p.name, p.part_id) for p in scene.parts])
        self.snapshots.append(snap)
        if self.step0 is None:
            self.step0 = snap
        return scene

    def estimate_part(self, images, proprio, part_id, prior, **kw):
        self.calls["estimate_part"] += 1
        return self.est.estimate_part(dict(images.items()), proprio, part_id, prior, **kw)

    def refine_part(self, images, proprio, part_id, prior_position, prior_rotation=None, **kw):
        # botanical-mews fingerprint bm-15a62fee9449 (all rights reserved; see LICENSE)
        self.calls["refine_part"] += 1
        imgs = dict(images.items())
        r = self.est.refine_part(imgs, proprio, part_id, prior_position, prior_rotation, **kw)
        env = self.env
        names = [n for n in [tp.name for tp in env.task.parts] + list(env.active_clutter)
                 if env._parts[n].part.part_id == part_id]
        gt = min((env.part_pose(n)[0] for n in names), key=lambda p: np.linalg.norm(p[:2] - np.asarray(prior_position)[:2]),
                 default=None)
        prior_err = 1000 * float(np.linalg.norm(gt[:2] - np.asarray(prior_position)[:2])) if gt is not None else -1
        import os
        if os.environ.get("RC_PERC_SAVE_DIR"):
            k = self.calls["refine_part"]
            Image.fromarray(imgs["wrist"]).save(os.path.join(os.environ["RC_PERC_SAVE_DIR"],
                                                             f"refine_{part_id}_{k}_{'none' if r is None else 'ok'}.jpg"))
        look = kw.get("max_dist", 0.04) >= 0.08  # the planner's wrist look after a topple / push
        if look:
            after_push = self.last_push == part_id
            self.looks.append({"part_id": part_id, "after_push": after_push, "prior_mm": round(prior_err, 1),
                               "refined_mm": (round(1000 * float(np.linalg.norm(gt[:2] - r[0][:2])), 1)
                                              if (r is not None and gt is not None) else None)})
            self.last_push = None
        if r is None:
            self.calls["refine_part_none"] += 1
            _, dets, cam = self.est.observe_wrist(imgs["wrist"], proprio["joint_pos"])
            from policy.perception import geometry as G
            seen = [(G.PART_IDS[int(np.argmax(d.cls))], round(d.score, 2),
                     round(1000 * float(np.linalg.norm(d.X[:2] - np.asarray(prior_position)[:2])))) for d in dets]
            self.notes.append(f"refine_part({part_id}) None: prior off by {prior_err:.0f}mm; wrist sees {seen}")
        else:
            err = 1000 * float(np.linalg.norm(gt[:2] - r[0][:2])) if gt is not None else -1
            self.notes.append(f"refine_part({part_id}): prior off {prior_err:.1f}mm -> {err:.1f}mm")
        return r

    def refine_fixture(self, images, proprio, prior_fixture, **kw):
        # botanical-mews fingerprint bm-d989956cee75 (all rights reserved; see LICENSE)
        self.calls["refine_fixture"] += 1
        r = self.est.refine_fixture(dict(images.items()), proprio, prior_fixture, **kw)
        if r is None:
            self.calls["refine_fixture_none"] += 1
        fp = self.env.fixture_pose
        pe = 1000 * math.hypot(prior_fixture[0] - fp.x, prior_fixture[1] - fp.y)
        if r is not None:
            self.notes.append(f"refine_fixture: prior off {pe:.1f}mm -> {1000 * math.hypot(r[0] - fp.x, r[1] - fp.y):.1f}mm")
        else:
            self.notes.append(f"refine_fixture None (prior off {pe:.1f}mm)")
        return r


def diagnose(env, pol, rec: Recorder, res: dict) -> str:
    # botanical-mews fingerprint bm-6a9544aadb6b (all rights reserved; see LICENSE)
    if res["success"]:
        return ""
    stop = getattr(env, "protective_stop", None)
    if stop:
        return f"protective_stop: {stop}"
    s0 = rec.step0 or {}
    goal_parts = {g.part for g in env.task.goals} | {g.on for g in env.task.goals if g.on}
    for n in (goal_parts if rec.step0 else ()):
        pid, found, _ = s0.get("gt_found", {}).get(n, (None, None, None))
        if found is None:
            return f"perception: goal part {pid} not detected at step 0"
        if found != pid:
            return f"perception: goal part {pid} classified as {found}"
    m = s0.get("est_to_gt", {})
    want = sorted(((g.part, g.seat, g.on) for g in env.task.goals), key=str)
    got = sorted(((m.get(a), b, m.get(c) if c else "") for a, b, c in res.get("first_goals", [])), key=str)
    if rec.step0 and want != got:
        def ids(t):
            return [(env._parts[a].part.part_id if a in env._parts else a, b, c) for a, b, c in t]
        return f"goals: task {ids(want)} vs planned {ids(got)}"
    if len(rec.snapshots) > 1:
        for snap in rec.snapshots[1:]:
            missing = [snap["gt_found"][n][0] for n in goal_parts if snap["gt_found"].get(n, (0, None))[1] is None]
            if missing:
                tag = f" (re-plan at step {snap['step']} missed {missing})"
                break
        else:
            tag = f" (re-planned {len(rec.snapshots) - 1}x)"
    else:
        tag = ""
    if res["reason"]:
        r = res["reason"] + tag
        kind = "IK" if "IK" in r or "reachable" in r else "grasp" if ("grasp" in r or "slipped" in r) else "plan"
        return f"{kind}: {r}"
    ev = env.last_eval
    if ev is not None:
        bad = [g for g in ev.goals if not g.met]
        if bad:
            g = bad[0]
            return (f"placement: {env._parts[g.goal.part].part.part_id}->{g.goal.seat or 'on ' + g.goal.on} "
                    f"pose_ok={g.pose_ok} released={g.released} at_rest={g.at_rest} wrong_seat={g.wrong_seat} "
                    f"dist={1000 * g.distance:.0f}mm{tag}")
        if not ev.decoys_clear:
            return f"placement: decoy in a seat {ev.violations}"
    return "timeout / hold not reached" + tag


def run_episode(env, policy, task_id: str, seed: int, options: dict, max_steps: int = 1200) -> dict:
    # botanical-mews fingerprint bm-1e61c159ad16 (all rights reserved; see LICENSE)
    from datagen.expert import JointDelta

    raw = env.reset(seed, options)
    step, success, score = 0, False, 0.0
    t_policy = 0.0
    while step < max_steps:
        obs = {"episode_id": f"{task_id}-{seed}", "step": step, "task_id": task_id,
               "instruction": env.episode.instruction, "images": LazyImages(env),
               "proprio": {"joint_pos": list(raw.joint_pos), "joint_vel": list(raw.joint_vel),
                           "gripper": float(raw.gripper), "ee_pos": list(raw.ee_pos), "ee_quat": list(raw.ee_quat)}}
        t0 = time.perf_counter()
        out = policy.act(obs)
        t_policy += time.perf_counter() - t0
        if step == 0:
            first_goals = [(g.part, g.seat, g.on or "") for g in getattr(policy, "goals", [])]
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
    goals_q = []
    ev = env.last_eval
    if ev is not None:
        for g in ev.goals:
            seat = env.seats.get(g.goal.seat) if g.goal.seat else None
            goals_q.append({"part_id": env._parts[g.goal.part].part.part_id, "seat": g.goal.seat or f"on:{g.goal.on}",
                            "kind": seat.kind if seat is not None else "on", "met": bool(g.met),
                            "quality": round(float(g.quality), 4), "limit": g.quality_limit})
    hold_q = {"hold_quality": round(float(getattr(env, "hold_quality", 0.0)), 4),
              "hold_limit": getattr(env, "hold_quality_limit", None)}
    return {"goals_q": goals_q, **hold_q, "first_goals": first_goals, "task": task_id, "seed": seed, "success": success, "score": round(score, 2), "steps": step,
            "policy_s": round(t_policy, 2), "reason": policy.expert.reason, "instruction": env.episode.instruction,
            "room": env.episode.room_option or env.episode.room}


def main() -> None:
    # botanical-mews fingerprint bm-f408df49fa54 (all rights reserved; see LICENSE)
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
    ap.add_argument("--device", default=None)
    ap.add_argument("--oracle", action="store_true", help="ground-truth poses instead of the estimator (reference)")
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
    est = None if args.oracle else load_estimator(args.perception, device=args.device)
    for task_id in args.tasks.split(","):
        env = TabletopEnv(catalog.get(task_id, task_id))
        env.render = False  # LazyImages renders what the policy reads
        pol = RCScriptedPolicy()
        if args.oracle:
            from datagen.test_scripted_policy import Oracle
            rec = Recorder(None, env)
            pol.estimator = Oracle(env)
        else:
            rec = Recorder(est, env)
            pol.estimator = rec
        pol.load()
        exp = getattr(pol, "expert", None)
        if exp is not None and hasattr(exp, "_push_over"):
            orig_push = exp._push_over

            def counted_push(name, plan, _orig=orig_push, _rec=rec, _pol=pol):
                _rec.calls["push_over"] += 1
                try:
                    _rec.last_push = _pol.world._parts[name].part.part_id
                except Exception:
                    _rec.last_push = None
                yield from _orig(name, plan)

            exp._push_over = counted_push
        results = []
        for s in parse_seeds(args.seeds):
            rec.reset()
            r = run_episode(env, pol, task_id, s, options)
            r["profile"] = args.profile + ("-oracle" if args.oracle else "")
            r["diagnosis"] = diagnose(env, pol, rec, r)
            r["step0"] = {k: rec.step0[k] for k in ("fix_mm", "fix_deg", "n_est")} if rec.step0 else None
            r["calls"] = dict(rec.calls)
            r["notes"] = rec.notes[:12]
            r["looks"] = rec.looks
            results.append(r)
            print("EPISODE " + json.dumps(r, default=str), flush=True)
        ok = [r for r in results if r["success"]]
        print(f"{task_id} [{args.profile}]: {len(ok)}/{len(results)} success, "
              f"mean score {np.mean([r['score'] for r in results]):.1f}", flush=True)
        for reason, n in collections.Counter(r["diagnosis"] for r in results if not r["success"]).most_common():
            print(f"    {n} x {reason}")
        env.close()


if __name__ == "__main__":
    main()
