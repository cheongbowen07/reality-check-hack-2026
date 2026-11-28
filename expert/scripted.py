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
import math
import sys
import time
from dataclasses import dataclass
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


@dataclass
class Noise:
    """Perception-like error added to the true scene: a fixed error per part and per episode (a bias, as a
    vision model's would be), and one rigid shift and turn of the whole fixture."""

    part_mm: float = 0.0      # part position error, horizontal magnitude (z gets a third of it)
    part_deg: float = 0.0     # part yaw error (about world z)
    fixture_mm: float = 0.0   # fixture position error, horizontal magnitude
    fixture_deg: float = 0.0  # fixture yaw error

    def any(self) -> bool:
        return any((self.part_mm, self.part_deg, self.fixture_mm, self.fixture_deg))

    def draw(self, seed: int, names) -> dict:
        rng = np.random.default_rng(10_000 + seed)
        def vec(mm):
            a = rng.uniform(0, 2 * math.pi)
            return np.array([math.cos(a), math.sin(a), rng.choice([-1, 1]) / 3]) * mm / 1000
        return {"parts": {n: (vec(self.part_mm), math.radians(self.part_deg) * rng.choice([-1, 1]))
                          for n in sorted(names)},
                "fixture": (vec(self.fixture_mm)[:2], math.radians(self.fixture_deg) * rng.choice([-1, 1]))}

    @staticmethod
    def apply(scene: SceneState, draw: dict) -> SceneState:
        for n, p in scene.parts.items():
            dp, dyaw = draw["parts"].get(n, (np.zeros(3), 0.0))
            p.pos = p.pos + dp
            p.R = controller.axis_rot(np.array([0.0, 0.0, 1.0]), dyaw) @ p.R
        shift, dyaw = draw["fixture"]
        centre = np.mean([s.xy for s in scene.seats.values()], axis=0)
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        for seat in scene.seats.values():
            d = np.array(seat.xy) - centre
            xy = centre + np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]]) + shift
            seat.xy = (float(xy[0]), float(xy[1]))
            seat.yaw += dyaw
            seat.flat_normal_yaw += dyaw
        return scene


class SimWorld:
    """`controller.Expert`'s world backed by a live TabletopEnv and its true state (plus optional noise)."""

    def __init__(self, env: TabletopEnv, noise: Noise | None = None) -> None:
        self.env = env
        self.model = arm_model()
        self.tip = self.model.site(GRIPPERFRAME).id
        self.noise = noise or Noise()

    def reset(self, seed: int, max_steps: int, recorder=None) -> None:
        self.obs = self.env.reset(seed)
        self.last = None
        self.steps, self.max_steps, self.recorder = 0, max_steps, recorder
        self._scene: SceneState | None = None
        self._draw = self.noise.draw(seed, self.env._parts) if self.noise.any() else None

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
            if self._draw is not None:
                self._scene = Noise.apply(self._scene, self._draw)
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

    def __init__(self, env: TabletopEnv, noise: Noise | None = None) -> None:
        self.env = env
        self.world = SimWorld(env, noise)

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
    ap.add_argument("--noise-part-mm", type=float, default=0.0, help="per-part position error (bias)")
    ap.add_argument("--noise-part-deg", type=float, default=0.0, help="per-part yaw error (bias)")
    ap.add_argument("--noise-fixture-mm", type=float, default=0.0, help="fixture position error")
    ap.add_argument("--noise-fixture-deg", type=float, default=0.0, help="fixture yaw error")
    ap.add_argument("--quiet", action="store_true", help="only the summary line")
    args = ap.parse_args()
    env = TabletopEnv(args.task)
    env.render = args.render
    noise = Noise(args.noise_part_mm, args.noise_part_deg, args.noise_fixture_mm, args.noise_fixture_deg)
    ex = Expert(env, noise)
    rows = []
    for seed in parse_seeds(args.seeds):
        t = time.time()
        r = ex.run(seed, verbose=args.verbose)
        r["wall_s"] = round(time.time() - t, 1)
        rows.append(r)
        if not args.quiet:
            print(r, flush=True)
    ok = sum(r["success"] for r in rows)
    tag = f" noise={noise}" if noise.any() else ""
    print(f"SUMMARY {args.task}: {ok}/{len(rows)} success, mean score "
          f"{np.mean([r['score'] for r in rows]):.2f}{tag}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
