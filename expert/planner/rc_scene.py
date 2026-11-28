"""Scene adapter and episode runner for the judge's rc_engine (MuJoCo 4.0.1), headless.

Run from the repo root with the kit engine's venv (PACK = the practice kit's engine folder):
  PYTHONPATH=$PACK:. $PACK/.venv/bin/python -m expert.planner.rc_scene --task bolt_to_tray --seeds 0-19
Record demos through the team recorder with:  expert/record.py --expert planner ...
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from rc_engine.schema import JointDelta
from rc_engine.tasks import tabletop as tt

from .kinematics import Arm
from .motion import Tracker
from .skills import goal_script


class RcScene:
    def __init__(self, env: tt.TabletopEnv) -> None:
        self.env = env

    def part_pose(self, name):
        return self.env.part_pose(name)

    def part_info(self, name):
        return self.env._parts[name].part

    def part_com(self, name):
        return self.env.data.xipos[self.env.part_body[name]].copy()

    def part_points(self, name):
        info = self.part_info(name)
        pos, rot = self.part_pose(name)
        if info.shape == "bolt":
            pts = self.env.bolt_points(name)
            radius = 0.5 * info.across_flats / np.cos(np.pi / 6)
            ends = [pts["head"], pts["tip"]]
            pts["lowest"] = min(ends, key=lambda p: p[2]) - np.array([0, 0, radius * np.linalg.norm(pts["axis"][:2])])
            pts["centre"] = 0.5 * (pts["head"] + pts["tip"])
            return pts
        half = 0.5 * info.thickness
        return {"centre": pos, "lowest": pos - np.array([0.0, 0.0, half + 0.5 * info.outer_diameter
                                                         * np.linalg.norm(rot[:2, 2])])}

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def fixture_xy(self):
        pose = self.env.seats["tray"].pose
        return np.array([pose.x, pose.y])

    def fixture_yaw(self):
        return float(self.env.seats["tray"].pose.yaw)

    def fixture_distance(self, xy):
        return float(self.env.seats["tray"].pose.distance(xy))

    def part_names(self):
        return list(self.env._parts)

    def goal_met(self, goal):
        return bool(self.env._goal_ok(goal))

    def head_sink(self, name, seat_id):
        return self.env.head_sink(self.part_info(name), self.env.seats[seat_id])


def _start_kinds(env: tt.TabletopEnv, goals) -> str:
    kinds = []
    for g in goals:
        name = g.part
        info = env._parts[name].part
        _, rot = env.part_pose(name)
        if info.shape == "bolt":
            z = abs(float(env.bolt_points(name)["axis"][2]))
            kinds.append(f"{name}:{'lying' if z < 0.45 else 'upright' if z > 0.95 else 'leaning'}")
        else:
            kinds.append(f"{name}:{'flat' if abs(float(rot[2, 2])) > 0.7 else 'on_edge'}")
    return ",".join(kinds)


# Free-space phases where executed steps may be perturbed (DART-style): the expert re-tracks its reference
# from wherever the arm ends up, so the recorded labels are recoveries. Contact phases stay clean.
NOISE_PHASES = {"approach", "raise", "transfer", "lift", "retreat", "reorient", "laydown_lift", "laydown_up",
                "topple_approach", "topple_up", "regrasp_up"}


class PlannerExpert:
    """Drop-in for expert/scripted.py's `Expert`: `run(seed, recorder=fn)` calls fn(obs, dq, grip) with the
    observation each action was chosen from, then steps the env. Leaves `env.render` as the caller set it."""

    def __init__(self, env: tt.TabletopEnv, noise: float = 0.0) -> None:
        self.env = env
        self.noise = noise

    def run(self, seed: int, max_steps: int = 1200, verbose: bool = False, recorder=None) -> dict:
        return run_episode(self.env.task_def.task_id, seed, env=self.env, recorder=recorder,
                           render=self.env.render, max_steps=max_steps, noise=self.noise)


def run_episode(task, seed: int, *, record: bool = False, env: tt.TabletopEnv | None = None,
                recorder=None, render: bool = False, max_steps: int | None = None, noise: float = 0.0) -> dict:
    """`noise` > 0: an Ornstein-Uhlenbeck offset (increment std `noise` rad, decay 0.85) is added to the
    executed joint step in NOISE_PHASES; the recorder still sees the expert's clean step."""
    if env is None:
        from .variants import task as lookup
        env = tt.TabletopEnv(lookup(task) if isinstance(task, str) else task)
    task = env.task_def.task_id
    env.render = render
    obs = env.reset(seed)
    scene = RcScene(env)
    tracker = Tracker(Arm(env.model), obs.joint_pos, gripper=1.0)
    goals = list(env.task.goals)
    start = _start_kinds(env, goals)
    script = goal_script(scene, tracker, goals)
    steps, phases, result = [], [], None
    rng = np.random.default_rng([int(seed), 0x6E6F])
    ou = np.zeros(6)
    for _ in range(min(env.spec.episode_length, max_steps or env.spec.episode_length)):
        cmd = next(script)
        if recorder is not None:
            recorder(obs, cmd.delta.copy(), float(cmd.gripper))
        executed = cmd.delta
        if noise > 0.0:
            ou = 0.85 * ou + rng.normal(0.0, noise, 6)
            if cmd.phase in NOISE_PHASES:
                executed = np.clip(cmd.delta + ou, -0.05, 0.05)
        result = env.step(JointDelta(tuple(float(x) for x in executed), float(cmd.gripper)))
        obs = result.obs
        tracker.observe(result.obs.joint_pos, env.target)
        phases.append(cmd.phase)
        if record:
            steps.append({"q": result.obs.joint_pos.tolist(), "g": result.obs.gripper,
                          "d": cmd.delta.tolist(), "gc": cmd.gripper, "phase": cmd.phase})
        if result.done:
            break
    peaks = (result.limits or {}).get("safety_peaks", {})
    ev = env.evaluate()
    out = {"task": task, "seed": seed, "start": start, "parts": [env._parts[g.part].part.part_id for g in goals],
           "goals_met": [bool(g.met) for g in ev.goals], "violations": list(ev.violations), "success": bool(result.success),
           "steps": env.step_count, "score": round(float(result.score), 2), "last_phase": phases[-1],
           "phase_steps": {p: phases.count(p) for p in dict.fromkeys(phases)},
           "safety_peaks": {k: round(float(v), 1) for k, v in peaks.items()},
           "protective_stop": getattr(env, "protective_stop", None),
           "limited": {f"{k}:{p}": n for (k, p), n in tracker.limited.items()}}
    if record:
        out["trajectory"] = steps
    return out


def _seeds(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="bolt_to_tray")
    parser.add_argument("--seeds", default="0-9")
    args = parser.parse_args()
    from .variants import task as lookup
    env = tt.TabletopEnv(lookup(args.task))
    results = []
    for seed in _seeds(args.seeds):
        t0 = time.time()
        r = run_episode(args.task, seed, env=env)
        r["wall_s"] = round(time.time() - t0, 1)
        results.append(r)
        print(json.dumps(r), flush=True)
    ok = [r for r in results if r["success"]]
    print(f"success {len(ok)}/{len(results)}; mean steps {np.mean([r['steps'] for r in ok]) if ok else float('nan'):.0f}; "
          f"mean score {np.mean([r['score'] for r in results]):.1f}")


if __name__ == "__main__":
    main()
