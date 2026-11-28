"""Perception + scripted planner policy.

manifest.json entry point: "policy.scripted_policy:RCScriptedPolicy"

At step 0 the scene estimator (policy/perception, weights in /weights/perception) turns the three
camera images into a fixture pose and a list of parts with poses; the instruction parser
(policy/planner/instructions.py) turns the instruction into goals over those parts; the same
scripted expert that generated our training demos (datagen/expert.py) then plans the grasps and
placements on a policy-side world model (policy/planner/world.py) and emits 20 Hz joint deltas,
returned as action chunks that end early wherever the plan needs a fresh observation.

/weights layout it expects:
    planner/      robot.mjb, fixture_v3.json, kit.json, cell.json (scripts/export_planner_assets.py)
    perception/   the scene estimator's weights (see policy/perception)
"""
from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from rc_sdk.policy import Policy

CHUNK = int(os.environ.get("RC_CHUNK", "16"))
MAX_RETRIES = int(os.environ.get("RC_RETRIES", "2"))


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def decode_jpeg(payload: str) -> np.ndarray:
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
        return np.asarray(im.convert("RGB"))


def part_size(part_id: str) -> int:
    return int(part_id.split("_m")[1].split("x")[0])


_ORDER_WORDS = re.compile(r"\b(then|first|before|after|afterwards|finally|followed|next|last|order|"
                          r"start|begin|finish|ending|second|third|largest to|smallest to|descending|ascending)\b")


def _bolts_first(goals, world, instruction: str):
    """When the instruction sets no order, put bolts into holes before the other placements. A bolt is
    pressed upright after it drops into its hole, and that press only counts if it happens before the
    task's 6-step success hold, i.e. before the last placement. Washers a bolt goes through stay first."""
    if _ORDER_WORDS.search(instruction.lower()):
        return goals
    def key(g):
        part = world._parts.get(g.part)
        shape = getattr(getattr(part, "part", None), "shape", "")
        if any(o.on == g.part for o in goals):
            return 0  # something rests on it (a washer under a bolt): first
        if shape == "bolt" and g.seat.startswith("bore"):
            return 1
        return 2
    return sorted(goals, key=key)


class RCScriptedPolicy(Policy):
    estimator: Any = None  # tests may inject one before load()

    def load(self) -> None:
        from datagen.expert import Expert
        from policy.planner.world import PolicyWorld

        root = weights_dir()
        self.world = PolicyWorld(root / "planner")
        if self.estimator is None:
            from policy.perception import load_estimator  # provided by the perception module
            self.estimator = load_estimator(root / "perception")
        if hasattr(self.estimator, "estimate_part"):
            self.world.reobserve = self._reobserve
        if hasattr(self.estimator, "refine_part") and os.environ.get("RC_REFINE", "1") == "1":
            self.world.refine_part = self._refine_part
        if hasattr(self.estimator, "refine_fixture") and os.environ.get("RC_REFINE", "1") == "1":
            self.world.refine_fixture = self._refine_fixture
        from policy.safety import SafetyLimits
        self.safety = SafetyLimits()  # last line of defence against protective stops (SAFETY.md)
        self.expert = Expert(self.world, vary=False, speed=float(os.environ.get("RC_SPEED", "1.0")),
                             fast=os.environ.get("RC_FAST", "1") == "1")  # fast transits on by default
        self.chunk = max(1, min(16, CHUNK))
        self._episode: Any = None
        self._last_obs: dict | None = None
        self._done = False
        print(f"[rc-scripted] ready, up to {self.chunk} actions per call", flush=True)

    # ------------------------------------------------------------------ episode start

    def _images(self, obs: dict) -> dict[str, np.ndarray]:
        imgs = obs.get("images") or {}
        return {k: (decode_jpeg(v) if isinstance(v, str) else np.asarray(v)) for k, v in imgs.items()}

    def _start(self, obs: dict) -> None:

        w = self.world
        proprio = obs["proprio"]
        w.reset_episode(proprio["joint_pos"], int(obs["step"]), seed=0)
        w.update(proprio)
        self.retries = 0
        self._phase = "plan"
        self._plan_scene(obs)
        self.expert.reset()
        self._done = False

    def _plan_scene(self, obs: dict, only_unmet: bool = False) -> None:
        """Estimate the scene from obs's images, parse the instruction into goals over it."""
        from policy.planner.instructions import ScenePart, parse

        w = self.world
        proprio = obs["proprio"]
        scene = self.estimator.estimate(self._images(obs), proprio, obs)
        w.set_fixture(*scene.fixture)
        parts = [(p.name, p.part_id, p.position, p.rotation) for p in scene.parts]
        w.set_parts(parts)
        scene_parts = [ScenePart(p.name, p.part_id.split("_")[0], part_size(p.part_id),
                                 (float(p.position[0]), float(p.position[1]))) for p in scene.parts]
        goals = parse(obs.get("instruction", ""), scene_parts, w.seats["tray"].xy)
        # (bolts-first reordering removed: an ordered hidden task phrased without our order words would count no
        # placements; official run #119 lost a hidden-task rep after it went in)
        if only_unmet:
            goals = [g for g in goals if not self._satisfied(g)]
        w.task.goals = goals
        self.goals = goals
        print(f"[rc-scripted] episode {obs['episode_id']} step {obs['step']}: {len(scene.parts)} parts, goals "
              f"{[(g.part, g.seat, g.on) for g in goals]}", flush=True)

    def _satisfied(self, g) -> bool:
        """Does the estimated scene already show this goal met? (Used when re-planning.)"""
        w = self.world
        try:
            pos, R = w.part_pose(g.part)
            part = w._parts[g.part].part
            if not g.seat:
                c = w.bolt_points(g.on)["centre"]
                return float(np.hypot(*(pos[:2] - c[:2]))) < 0.008
            seat = w.seats[g.seat]
            d = float(np.hypot(pos[0] - seat.xy[0], pos[1] - seat.xy[1]))
            if seat.kind == "tray":
                u, v = seat.local(pos)
                return abs(u) < seat.half[0] and abs(v) < seat.half[1] and pos[2] < seat.top_z + 0.05
            if seat.kind == "hole_vertical":
                if part.shape == "washer":
                    # engine tolerance is 5 mm; perception reads seated washers ~25% toward the bore, so retry past 3 mm
                    return d < 0.003 and abs(pos[2] - (seat.top_z + 0.5 * part.thickness)) < 0.01
                return d < 0.005 and R[2, 0] > 0.9
            if seat.kind == "hex_pocket":
                return d < 0.005 and abs(R[2, 2]) > 0.9 and pos[2] < seat.top_z + 0.01
        except Exception:
            return False
        return False

    def _reobserve(self, name: str) -> bool:
        if self._last_obs is None:
            return False
        part = self.world._parts[name].part
        est = self.estimator.estimate_part(self._images(self._last_obs), self._last_obs["proprio"],
                                           part.part_id, self.world.part_pose(name)[0])
        if est is None:
            return False
        self.world.set_pose(name, est[0], est[1])
        return True

    def _refine_part(self, name: str, max_dist: float = 0.04) -> bool:
        """Wrist-camera look at a part (pre-grasp hover, or over a toppled part); updates its pose if found."""
        if self._last_obs is None:
            return False
        part = self.world._parts[name].part
        pos, R = self.world.part_pose(name)
        try:
            est = self.estimator.refine_part(self._images(self._last_obs), self._last_obs["proprio"],
                                             part.part_id, pos, R, max_dist=max_dist)
        except Exception as exc:  # never let perception kill the plan
            print(f"[rc-scripted] refine_part failed: {exc}", flush=True)
            return False
        if est is None:
            return False
        self.world.set_pose(name, est[0], est[1])
        return True

    def _refine_fixture(self):
        """Wrist-camera look at the fixture from above a seat; returns (old, new) fixture poses."""
        if self._last_obs is None:
            return None
        fp = self.world.fixture_pose
        old = (fp.x, fp.y, fp.yaw)
        try:
            new = self.estimator.refine_fixture(self._images(self._last_obs), self._last_obs["proprio"], old)
        except Exception as exc:
            print(f"[rc-scripted] refine_fixture failed: {exc}", flush=True)
            return None
        if new is None:
            return None
        self.world.set_fixture(*new)
        return old, tuple(float(v) for v in new)

    # ------------------------------------------------------------------ act

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        from datagen.expert import Sync

        if obs["episode_id"] != self._episode:
            self._episode = obs["episode_id"]
            self._last_obs = obs
            self._start(obs)
        self._last_obs = obs
        self.world.update(obs["proprio"])
        self.world.step_count = int(obs.get("step", 0))  # the planner skips optional extras late in the episode
        actions: list[dict] = []
        while len(actions) < self.chunk and not self._done:
            a = self.expert.act(sync=True)
            if a is None:
                if self._phase == "recover":  # back home: look again and plan what is left
                    self._phase = "plan"
                    try:
                        self._plan_scene(self._last_obs, only_unmet=True)
                    except Exception as exc:
                        print(f"[rc-scripted] re-plan failed: {exc}", flush=True)
                        self._done = True
                        break
                    if not self.world.task.goals:
                        self._done = True
                        break
                    self.expert.reset()
                    continue
                why = self.expert.reason if self.expert.failed else "plan finished but the episode goes on"
                if self.retries < MAX_RETRIES:
                    self.retries += 1
                    print(f"[rc-scripted] retry {self.retries}: {why}", flush=True)
                    self.world.held = None
                    self.expert.start_recovery()
                    self._phase = "recover"
                    continue
                print(f"[rc-scripted] giving up: {why}", flush=True)
                self._done = True
                break
            if isinstance(a, Sync):
                if actions:
                    break  # the next call brings fresh proprio
                continue
            # The planner already limits flange speed and stays inside the box; this guard only bites if
            # it ever would not. A shrunk step makes the plan lag, and the expert's next delta (always
            # computed against the tracked target) catches up.
            values = self.safety.safe_step(self.world.target, np.asarray(a.values, float))
            self.world.apply(values)
            actions.append({"type": "joint_delta", "values": [float(v) for v in values],
                            "gripper": float(a.gripper)})
        if not actions:
            grip = float(getattr(self.expert, "grip", 1.0))
            actions.append({"type": "joint_delta", "values": [0.0] * 6, "gripper": grip})
        return actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
