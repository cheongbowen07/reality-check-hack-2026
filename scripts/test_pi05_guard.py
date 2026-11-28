"""Run with the participant engine's Python plus CPU torch:

PYTHONPATH=.:rc_sdk:/path/to/bundle/engine python scripts/test_pi05_guard.py
"""

from contextlib import closing
from time import perf_counter
from types import SimpleNamespace
import threading
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from policy.pi05_guard import HOME_Q, MAX_TOOL_LEAD, MAX_TOOL_STEP, body_origins, guard_chunk
from policy.pi05_rc import CHUNK, Policy
from rc_engine.arm_limits import box_margin, joint_violation
from rc_engine.schema import parse_action
from rc_engine.tasks.tabletop import TabletopEnv

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def engine_origins(env, q, data):
    data.qpos[env._box.qadr] = q
    mujoco.mj_kinematics(env.model, data)
    return env._box.points(data)


def fk_and_random_targets(env):
    rng = np.random.default_rng(637)
    data = mujoco.MjData(env.model)
    np.testing.assert_allclose(env.model.body("base_link").pos, (0, 0, 0.187))
    lo, hi = env.ctrl_range[:6].T
    fk_error = 0.0
    for q in rng.uniform(lo, hi, size=(200, 6)):
        error = np.linalg.norm(body_origins(q) - engine_origins(env, q, data), axis=1)
        fk_error = max(fk_error, max(error))
    print(f"200 FK configs × 7 bodies: max error {fk_error * 1000:.8f} mm", flush=True)
    assert fk_error < 0.002

    j1 = HOME_Q[0] + np.deg2rad([-85, 85])
    j3 = np.deg2rad([-156, -34])
    timings = []
    requested_count = 0
    for i in range(63):
        target = reachable_pose(rng)
        measured = target + rng.uniform(-0.01, 0.01, size=6)
        actions = np.column_stack((rng.uniform(lo, hi, size=(16, 6)), rng.random(16)))
        start = perf_counter()
        guarded = guard_chunk(actions, target, measured)
        timings.append(1000 * (perf_counter() - start))
        tool = engine_origins(env, measured, data)[-1]
        prev = engine_origins(env, target, data)[-1]
        np.testing.assert_array_equal(guarded[:, 6], actions[:, 6])
        for q in guarded[:8 if i == 62 else 16, :6]:
            points = engine_origins(env, q, data)
            assert joint_violation(q) is None and j1[0] <= q[0] <= j1[1] and j3[0] <= q[2] <= j3[1]
            assert box_margin(points) >= 0.025 - 1e-9
            assert np.linalg.norm(points[-1] - prev) <= MAX_TOOL_STEP + 1e-9
            assert np.linalg.norm(points[-1] - tool) <= MAX_TOOL_LEAD + 1e-9
            assert np.max(np.abs(q - target)) <= 0.05 + 1e-9
            requested_count += 1
            prev, target = points[-1], q
    print(f"{requested_count} random guarded targets: zero violations; "
          f"guard per 16-step chunk median {np.median(timings):.3f} ms, max {max(timings):.3f} ms", flush=True)
    assert requested_count == 1000 and max(timings) < 20


def reachable_pose(rng):
    while True:
        q = HOME_Q + rng.uniform(-1.6, 1.6, size=6)
        j1, j3 = np.rad2deg([q[0] - HOME_Q[0], q[2]])
        if abs(j1) < 85 and -156 < j3 < -34 and box_margin(body_origins(q)) > 0.025:
            return q


def edge_cases():
    target, measured = HOME_Q.copy(), HOME_Q.copy()
    measured[0] += 0.02
    requested = measured.copy()
    requested[0] += 0.01
    action = np.r_[requested, 0.21].reshape(1, 7)
    np.testing.assert_array_equal(guard_chunk(action, target, measured)[0], np.r_[measured, 0.21])
    np.testing.assert_array_equal(guard_chunk(action[:0], target, measured), action[:0])
    impossible = target.copy()
    impossible[0] += 0.3
    np.testing.assert_array_equal(guard_chunk(action, target, impossible)[0], np.r_[target, 0.21])
    print("Re-anchor, empty chunk, and infeasible-step hold: PASS", flush=True)


class JumpModel:
    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.calls = self.resets = 0
        self.output = None

    def reset(self):
        self.resets += 1

    def predict_action_chunk(self, _frame):
        self.calls += 1
        if self.output is not None:
            return self.output
        if self.calls % 2:
            poses = np.repeat(reachable_pose(self.rng)[None, :], CHUNK, axis=0)
        else:
            poses = np.array([reachable_pose(self.rng) for _ in range(CHUNK)])
        return torch.tensor(np.column_stack((poses, self.rng.random(CHUNK))), dtype=torch.float32)


def identity(x):
    return x


def stub_policy():
    policy = Policy()
    policy.policy = JumpModel()
    policy._episode = policy._memo = None
    policy._target = HOME_Q.copy()
    policy._lock = threading.Lock()
    policy.views = {}
    policy.pre = policy.post = identity
    return policy


def closed_loop(env, task):
    env.render, env.max_steps = False, 600
    policy = stub_policy()
    task_peak = 0.0
    for seed in range(3):
        raw = env.reset(seed)
        policy.policy.rng = np.random.default_rng(seed + 160)
        peak = 0.0
        original_check = env._check_box

        def track_speed(data):
            nonlocal peak
            peak = max(peak, env._box.speed(data))
            original_check(data)

        with patch.object(env, "_check_box", side_effect=track_speed):
            for step in range(0, 600, CHUNK):
                obs = {"episode_id": str(seed), "step": step, "instruction": task,
                       "proprio": {"joint_pos": raw.joint_pos, "gripper": raw.gripper}}
                action = policy.act(obs)
                assert policy.act(obs) is action
                for move in parse_action(action)[:600 - step]:
                    result = env.step(move)
                    assert env.protective_stop is None, (task, seed, env.protective_stop, peak)
                    assert not result.done or env.step_count == 600, (task, seed, env.step_count)
                    raw = result.obs
                if env.step_count < 600:
                    np.testing.assert_allclose(policy._target, env.target, atol=1e-12, rtol=0)
        assert env.step_count == 600
        task_peak = max(task_peak, peak)
        print(f"{task} seed {seed}: 600 steps, zero protective stops, peak tool0 {peak:.6f} m/s", flush=True)
    assert policy.policy.resets == 3 and task_peak < 0.6
    policy.policy.output = torch.empty((0, 7))
    try:
        policy.act({"episode_id": "bad", "step": 0, "instruction": task,
                    "proprio": {"joint_pos": HOME_Q, "gripper": 1.0}})
    except ValueError as error:
        assert "nonempty finite" in str(error)
    else:
        raise AssertionError("empty model output was accepted")
    print(f"{task}: 3 × 600 steps, zero protective stops; peak tool0 {task_peak:.6f} m/s", flush=True)


def main():
    print(f"MuJoCo {mujoco.__version__}, chunk size {CHUNK}", flush=True)
    edge_cases()
    for task in TASKS:
        with closing(TabletopEnv(task)) as env:
            if task == TASKS[0]:
                fk_and_random_targets(env)
            closed_loop(env, task)


if __name__ == "__main__":
    main()
