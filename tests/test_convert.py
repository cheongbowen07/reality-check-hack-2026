import base64
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rc_sdk"))

from rcpolicy.convert import HOME_Q, JOINT_LIMIT, MAX_STEP, TargetTracker, apply_step, convert_chunk  # noqa: E402


def chunk_from(joints, grip=1.0):
    joints = np.asarray(joints, dtype=float)
    return np.concatenate([joints, np.full((len(joints), 1), grip)], axis=1)


def values(actions):
    return np.array([a["values"] for a in actions])


def check_schema(actions):
    for a in actions:
        assert set(a) == {"type", "values", "gripper"} and a["type"] == "joint_delta"
        assert len(a["values"]) == 6 and all(type(v) is float for v in a["values"])
        assert type(a["gripper"]) is float and 0.0 <= a["gripper"] <= 1.0
        assert np.all(np.abs(a["values"]) <= MAX_STEP + 1e-12)


def test_target_mode_reaches_reachable_targets_exactly():
    offsets = np.linspace(0.01, 0.16, 16)[:, None] * np.array([1, -1, 0.5, 0, 0.2, -0.3])
    pred = chunk_from(HOME_Q + offsets)
    actions, targets = convert_chunk(pred, HOME_Q, HOME_Q, mode="target")
    check_schema(actions)
    assert len(actions) == 16
    np.testing.assert_allclose(targets[-1], pred[-1, :6], atol=1e-12)
    np.testing.assert_allclose(HOME_Q + values(actions).sum(0), targets[-1], atol=1e-12)


def test_target_mode_clamps_each_step():
    pred = chunk_from(np.tile(HOME_Q + 1.0, (4, 1)))
    actions, targets = convert_chunk(pred, HOME_Q, HOME_Q, mode="target")
    np.testing.assert_allclose(values(actions), MAX_STEP)
    np.testing.assert_allclose(targets[-1], HOME_Q + 4 * MAX_STEP)


def test_measured_mode_leads_the_prediction():
    ramp = HOME_Q + np.arange(1, 17)[:, None] * 0.01
    pred = chunk_from(ramp)
    for lead in (0, 1, 2):
        _, targets = convert_chunk(pred, HOME_Q, HOME_Q, mode="measured", lead=lead)
        for k in range(16):
            np.testing.assert_allclose(targets[k], ramp[min(k + lead, 15)], atol=1e-12)
    a0, _ = convert_chunk(pred, HOME_Q, HOME_Q, mode="measured", lead=0)
    at, _ = convert_chunk(pred, HOME_Q, HOME_Q, mode="target")
    assert a0 == at


def test_state_plus_delta_mode():
    q = HOME_Q + 0.02  # measured lags T
    pred = chunk_from(q + np.array([[0.01], [0.03], [0.2], [0.21]]) * np.ones(6))
    actions, targets = convert_chunk(pred, HOME_Q, q, mode="state_plus_delta")
    np.testing.assert_allclose(values(actions)[:, 0], [0.01, 0.02, 0.05, 0.01], atol=1e-12)
    np.testing.assert_allclose(targets[-1], HOME_Q + 0.09, atol=1e-12)


def test_elbow_and_joint_limits():
    T = HOME_Q.copy()
    T[2] = -JOINT_LIMIT[2] + 0.02
    T[0] = -6.28319 + 0.01
    pred = chunk_from(np.tile(T - 1.0, (3, 1)))
    actions, targets = convert_chunk(pred, T, T, mode="target")
    v = values(actions)
    np.testing.assert_allclose(v[:, 2], [-0.02, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(v[:, 0], [-0.01, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(v[:, 1], -MAX_STEP)
    assert targets[-1][2] == pytest.approx(-JOINT_LIMIT[2])
    # emitted values are exactly what the engine adds
    Te = T.copy()
    for a in actions:
        Te = apply_step(Te, np.array(a["values"]))
    np.testing.assert_allclose(Te, targets[-1], atol=1e-12)


def test_gripper_clip_and_chunk_length():
    pred = chunk_from(np.tile(HOME_Q, (16, 1)))
    pred[:, 6] = np.linspace(-0.5, 1.5, 16)
    actions, _ = convert_chunk(pred, HOME_Q, HOME_Q, mode="target", n=8)
    assert len(actions) == 8
    assert actions[0]["gripper"] == 0.0
    check_schema(actions)
    pred[:, 6] = 2.0
    actions, _ = convert_chunk(pred, HOME_Q, HOME_Q, mode="target")
    assert actions[-1]["gripper"] == 1.0


def test_bad_inputs():
    pred = chunk_from(np.tile(HOME_Q, (4, 1)))
    with pytest.raises(ValueError):
        convert_chunk(pred, HOME_Q, HOME_Q, mode="nope")
    with pytest.raises(ValueError):
        convert_chunk(pred, HOME_Q, HOME_Q, lead=3)
    with pytest.raises(ValueError):
        convert_chunk(pred[:, :6], HOME_Q, HOME_Q)


def test_tracker_carries_target_across_chunks():
    tr = TargetTracker(mode="target", log=lambda m: None)
    pred = chunk_from(np.tile(HOME_Q + 0.5, (4, 1)))
    a = tr.convert(0, pred, HOME_Q)
    np.testing.assert_allclose(tr.targets[4], HOME_Q + 0.2)
    lagging = HOME_Q + 0.15  # joint_pos lags T, within tolerance
    b = tr.convert(4, pred, lagging)
    np.testing.assert_allclose(values(a + b).sum(0), 0.4)
    np.testing.assert_allclose(tr.targets[8], HOME_Q + 0.4)


def test_tracker_resync():
    logs = []
    tr = TargetTracker(mode="target", resync_tol=0.5, log=logs.append)
    pred = chunk_from(np.tile(HOME_Q, (4, 1)))
    far = HOME_Q.copy()
    far[1] += 0.6
    tr.convert(0, pred, far)
    assert any("resync" in m for m in logs)
    np.testing.assert_allclose(tr.targets[1][1], far[1] - MAX_STEP)
    # within tolerance: no resync
    logs.clear()
    tr2 = TargetTracker(mode="target", resync_tol=0.5, log=logs.append)
    near = HOME_Q + 0.4
    tr2.convert(0, pred, near)
    assert not logs
    np.testing.assert_allclose(tr2.targets[1], HOME_Q)


def test_tracker_unknown_step_starts_from_joint_pos():
    logs = []
    tr = TargetTracker(mode="target", log=logs.append)
    q = HOME_Q + 0.1
    tr.convert(37, chunk_from(np.tile(q, (2, 1))), q)
    assert logs and np.allclose(tr.targets[38], q)


# --- FluxPolicy with the stub model: memo determinism and episode handling -------------------

def sample_obs(step=0, episode_id="ep", joint_pos=None):
    obs_dir = ROOT / "scripts" / "sample_obs"
    jpeg = lambda name: base64.b64encode((obs_dir / f"{name}.jpg").read_bytes()).decode()  # noqa: E731
    return {
        "schema_version": 3, "episode_id": episode_id, "step": step, "task_id": "bolt_to_tray",
        "instruction": "Move the bolt to the tray.",
        "images": {v: jpeg(v) for v in ("wrist", "left", "right")},
        "goal": {v: jpeg(f"goal-{v}") for v in ("wrist", "left", "right")},
        "proprio": {"joint_pos": list(joint_pos if joint_pos is not None else HOME_Q), "joint_vel": [0.0] * 6,
                    "gripper": 1.0, "ee_pos": [0.5, 0.0, 0.4], "ee_quat": [1.0, 0.0, 0.0, 0.0]},
    }


@pytest.fixture
def stub_policy(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    (tmp_path / "rc_policy.json").write_text(json.dumps({"model": "stub", "device": "cpu", "mode": "target"}))
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    from rcpolicy.flux_policy import FluxPolicy

    policy = FluxPolicy()
    policy.load()
    return policy


def test_memo_determinism(stub_policy):
    off_home = HOME_Q + 0.3
    first = stub_policy.act(sample_obs(0, "ep-a", off_home))
    assert first["type"] == "action_chunk" and len(first["actions"]) == 16
    check_schema(first["actions"])
    json.dumps(first)
    second_call = stub_policy.act(sample_obs(16, "ep-a", off_home))
    first["actions"][0]["values"][0] = 123.0  # caller mutation must not leak into the memo
    again = stub_policy.act(sample_obs(0, "ep-a", off_home))
    assert again["actions"][0]["values"][0] != 123.0
    assert again == stub_policy.act(sample_obs(0, "ep-a", off_home))
    assert stub_policy.act(sample_obs(16, "ep-a", off_home)) == second_call


def test_new_episode_resets_tracker(stub_policy):
    q = HOME_Q - 0.2
    a = stub_policy.act(sample_obs(0, "ep-1", q))
    b = stub_policy.act(sample_obs(0, "ep-2", q))
    assert a == b
    assert stub_policy._episodes["ep-2"]["tracker"].targets[0] is not None


def test_stub_moves_toward_home(stub_policy):
    q = HOME_Q.copy()
    q[0] += 0.3
    reply = stub_policy.act(sample_obs(0, "ep-home", q))
    # The stub ramps from q toward HOME_Q by 0.01 rad/step; T (from HOME_Q) ends on its last command.
    v = values(reply["actions"])
    assert v[:, 0].sum() == pytest.approx(0.3 - 0.16, abs=1e-5)
    np.testing.assert_allclose(v[:, 1:], 0.0, atol=1e-6)
    assert np.allclose([a["gripper"] for a in reply["actions"]], 1.0)


def test_rc_flux_stub_env_forces_stub(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    (tmp_path / "rc_policy.json").write_text(json.dumps({"model": "flux", "device": "cpu"}))
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("RC_FLUX_STUB", "1")
    from rcpolicy.flux_policy import FluxPolicy
    from rcpolicy.stub import StubModel

    policy = FluxPolicy()
    policy.load()
    assert isinstance(policy.model, StubModel)
    assert "flux_action" not in sys.modules
