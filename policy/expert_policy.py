"""Policy that runs the scripted controller (`policy/controller.py`) behind the /act API.

The controller is a blocking loop ("move here, then check, then move there"). It runs in its own thread
per episode, against `_PolicyWorld`: each `world.step()` hands one action to the waiting /act call and then
blocks until the next observation arrives. So the planning code needs no changes to run as a policy.

Where the scene comes from (`SceneSource`):
  - oracle (local practice only): RC_ORACLE_URL=http://127.0.0.1:8091 reads the true scene from
    tools/oracle_engine.py. Judging has no such channel.
  - perception: not written yet.

Weights: RC_WEIGHTS_DIR (judged: /weights) must hold arm/arm.mjb (tools/export_arm.py).
manifest.json entry point: "policy.expert_policy:ExpertPolicy".
"""
from __future__ import annotations

import json
import os
import queue
import threading
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from rc_sdk.policy import Policy

from . import controller
from .scene import SceneState

ACTION_TIMEOUT_S = 30.0
_STOP = object()


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class OracleSource:
    """True scene from the local side channel. Retries until its step matches the observation's."""

    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/") + "/state"

    def __call__(self, obs: dict) -> SceneState:
        last = None
        for _ in range(50):
            with urllib.request.urlopen(self.url, timeout=5) as r:
                d = json.load(r)
            last = d
            if d["step"] == obs["step"]:
                return SceneState.from_dict(d["scene"])
        raise RuntimeError(f"oracle at step {last and last['step']}, observation at step {obs['step']}")


class _PolicyWorld:
    """`controller.Expert`'s world inside the policy: joint state from the observation, commanded target
    tracked from the deltas we send (the engine integrates them the same way), scene from `source`."""

    def __init__(self, model, tip: int, source, first_obs: dict) -> None:
        self.model, self.tip, self.source = model, tip, source
        self.lo, self.hi = model.actuator_ctrlrange[:controller.NJ].T.copy()
        self.obs = first_obs
        q = np.array(first_obs["proprio"]["joint_pos"], float)
        # The engine starts its target at the home pose; mid-episode, the measured joints are the best guess.
        self.target = (controller.HOME_Q.copy() if np.abs(q - controller.HOME_Q).max() < 0.02 else q)
        self.obs_q: queue.Queue = queue.Queue()
        self.act_q: queue.Queue = queue.Queue()
        self._scene: SceneState | None = None
        self._scene_step = -1

    @property
    def q(self) -> np.ndarray:
        return np.array(self.obs["proprio"]["joint_pos"], float)

    @property
    def gripper(self) -> float:
        return float(self.obs["proprio"]["gripper"])

    @property
    def scene(self) -> SceneState:
        if self._scene_step != self.obs["step"]:
            self._scene = self.source(self.obs)
            self._scene.step = int(self.obs["step"])
            self._scene_step = self.obs["step"]
        return self._scene

    def step(self, dq: np.ndarray, grip: float) -> bool:
        dq = np.clip(np.asarray(dq, float), -controller.STEP_CLAMP, controller.STEP_CLAMP)
        self.target = np.clip(self.target + dq, self.lo, self.hi)
        self.act_q.put((dq, float(grip)))
        nxt = self.obs_q.get()
        if nxt is _STOP:
            raise controller.EpisodeOver
        self.obs = nxt
        return True


class _Episode:
    def __init__(self, model, tip, source, obs: dict) -> None:
        self.id = obs["episode_id"]
        self.world = _PolicyWorld(model, tip, source, obs)
        self.done = False
        self.hold_grip = controller.OPEN
        self.cache: dict[int, dict] = {}
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"expert-{self.id}")
        self.thread.start()

    def _run(self) -> None:
        ex = controller.Expert(self.world)
        try:
            ex.run()
        except Exception:  # never kill the server: hold still for the rest of the episode
            traceback.print_exc()
        self.hold_grip = ex.free_g
        self.done = True
        self.world.act_q.put(None)  # wake a waiting /act

    def next_action(self, obs: dict) -> tuple[np.ndarray, float]:
        if obs["step"] != self.world.obs["step"] and not self.done:
            self.world.obs_q.put(obs)
        if not self.done:
            got = self.world.act_q.get(timeout=ACTION_TIMEOUT_S)
            if got is not None:
                return got
        return np.zeros(controller.NJ), self.hold_grip

    def stop(self) -> None:
        self.world.obs_q.put(_STOP)


class ExpertPolicy(Policy):
    def load(self) -> None:
        import mujoco

        path = weights_dir() / "arm" / "arm.mjb"
        if not path.is_file():
            raise RuntimeError(f"{path} is missing: run tools/export_arm.py into the weights folder")
        self.model = mujoco.MjModel.from_binary_path(str(path))
        self.tip = self.model.site("gripperframe").id
        url = os.environ.get("RC_ORACLE_URL")
        if not url:
            raise RuntimeError("no scene source: set RC_ORACLE_URL (local oracle); perception is not built yet")
        self.source = OracleSource(url)
        self.episode: _Episode | None = None
        self.lock = threading.Lock()
        # Warm up the IK once so the first /act is not slow.
        controller.Kinematics(self.model, self.tip).ik(controller.HOME_Q, np.array([0.6, 0.0, 0.2]),
                                                       controller.rot_down(0.0))
        print(f"[expert_policy] loaded {path}; scene source: oracle {url}", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        with self.lock:  # one episode at a time; requests are sequential in practice
            ep = self.episode
            if ep is None or ep.id != obs["episode_id"]:
                if ep is not None:
                    ep.stop()
                ep = self.episode = _Episode(self.model, self.tip, self.source, obs)
            step = int(obs["step"])
            if step in ep.cache:  # a retried request: same answer
                return ep.cache[step]
            dq, grip = ep.next_action(obs)
            action = {"type": "joint_delta", "values": [float(v) for v in dq], "gripper": float(grip)}
            ep.cache[step] = action
            return action
