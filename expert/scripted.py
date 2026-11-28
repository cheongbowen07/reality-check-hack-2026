"""Scripted expert for the Reality Check tasks, run in-process against the practice simulator.

The planning lives in `policy/controller.py` and reads only a `SceneState`. Here that state is the
simulator's *true* state (`policy/scene.py: scene_from_env`), which a judged policy never sees. Uses:
measuring the controller, and generating demonstrations (`record.py`).

Run from the kit's engine folder so `rc_engine` imports:
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "<repo>/expert/scripted.py" --task bolt_to_tray --seeds 0-7
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_engine import cell  # noqa: E402
from rc_engine.embodiment import GRIPPERFRAME, robot_spec  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

from policy import controller  # noqa: E402
from policy.scene import SceneState, scene_from_env  # noqa: E402

_ARM = None


def arm_model():
    """The arm + gripper alone, compiled from the engine's own spec (same world frame as the full scene)."""
    global _ARM
    if _ARM is None:
        spec = robot_spec()
        spec.body("base_link").pos = [0.0, 0.0, cell.BASE_Z]  # as the scene build does (table top = world z 0)
        _ARM = spec.compile()
    return _ARM


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class SimWorld:
    """`controller.Expert`'s world backed by a live TabletopEnv and its true state."""

    def __init__(self, env: TabletopEnv) -> None:
        self.env = env
        self.model = arm_model()
        self.tip = self.model.site(GRIPPERFRAME).id

    def reset(self, seed: int, max_steps: int, recorder=None) -> None:
        self.obs = self.env.reset(seed)
        self.last = None
        self.steps, self.max_steps, self.recorder = 0, max_steps, recorder
        self._scene: SceneState | None = None

    @property
    def target(self) -> np.ndarray:
        return np.array(self.env.target)

    @property
    def q(self) -> np.ndarray:
        return np.array(self.env.data.qpos[:controller.NJ])

    @property
    def gripper(self) -> float:
        return float(self.obs.gripper)

    @property
    def scene(self) -> SceneState:
        if self._scene is None or self._scene.step != self.env.step_count:
            self._scene = scene_from_env(self.env)
        return self._scene

    def step(self, dq: np.ndarray, grip: float) -> bool:
        before = self.obs
        self.last = self.env.step(JointDelta(tuple(float(v) for v in dq), grip))
        self.obs = self.last.obs
        self.steps += 1
        if self.recorder is not None:  # (observation the action was chosen from, joint step sent, gripper)
            self.recorder(before, np.asarray(dq, dtype=float), grip)
        return not (self.last.done or self.steps >= self.max_steps)


class Expert:
    """Runs the controller on one seed at a time and summarises the result."""

    def __init__(self, env: TabletopEnv) -> None:
        self.env = env
        self.world = SimWorld(env)

    def run(self, seed: int, max_steps: int = 1200, verbose: bool = False, recorder=None) -> dict:
        self.world.reset(seed, max_steps, recorder)
        kinds = controller.Expert(self.world).run(verbose=verbose)
        r, env = self.world.last, self.env
        return {"seed": seed, "start": "+".join(kinds), "steps": self.world.steps, "success": bool(r.success),
                "score": round(float(r.score), 2), "quality": round(float(r.quality), 2),
                "limit": r.quality_limit,
                "placed": "".join("Y" if env._goal_ok(g) else "n" for g in env.task.goals)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--render", action="store_true", help="render camera images (slower)")
    args = ap.parse_args()
    env = TabletopEnv(args.task)
    env.render = args.render
    ex = Expert(env)
    rows = []
    for seed in parse_seeds(args.seeds):
        t = time.time()
        r = ex.run(seed, verbose=args.verbose)
        r["wall_s"] = round(time.time() - t, 1)
        rows.append(r)
        print(r, flush=True)
    ok = sum(r["success"] for r in rows)
    print(f"SUMMARY {args.task}: {ok}/{len(rows)} success, mean score "
          f"{np.mean([r['score'] for r in rows]):.2f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
