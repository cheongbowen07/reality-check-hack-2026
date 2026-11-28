from types import SimpleNamespace

import pytest

from eval import pi05_grader
from eval.checkpoints import REQUIRED_FILES, checkpoint_path, checkpoint_run_id, latest_ungraded
from eval.pi05_grader import summarize
from eval.plan import ALL_TASKS, PUBLIC_TASKS, estimate, jobs
from expert.planner.variants import VARIANTS, task


def test_default_task_coverage_and_seeds():
    plan = dict(jobs())
    assert set(plan) == set(ALL_TASKS)
    for name in PUBLIC_TASKS:
        assert plan[name] == [20000, 20001, 20002, 20003]
    for name in VARIANTS:
        assert plan[name] == [20000, 20001]
        assert task(name).wire_id in {"1", "2", "3", "4"}


def test_cli_overrides():
    assert jobs("bolt_to_tray,var_bolt_m16_hole", reps=1) == [
        ("bolt_to_tray", [20000]), ("var_bolt_m16_hole", [20000]),
    ]
    with pytest.raises(ValueError):
        jobs("no-such-task")


def test_estimate_weights_public_and_variant_means():
    rows = [{"task": PUBLIC_TASKS[0], "mean_score": 10}, {"task": PUBLIC_TASKS[1], "mean_score": 30}]
    assert estimate(rows) is None
    rows.extend({"task": name, "mean_score": (i + 1) * 2} for i, name in enumerate(VARIANTS))
    assert estimate(rows) == (40 + 6 * (len(VARIANTS) + 1)) / 8


def test_latency_is_weighted_by_calls():
    rows = [
        {"score": 100, "success": True, "act_calls": 1, "act_seconds": 0.5,
         "end_reason": "success", "protective_stop": None, "tcp_force_notice": True},
        {"score": 2, "success": False, "act_calls": 9, "act_seconds": 0.5,
         "end_reason": "protective_stop", "protective_stop": {"limit": "speed:tcp", "value": 0.72, "step": 139},
         "tcp_force_notice": False},
    ]
    assert summarize(rows) == {
        "mean_score": 51, "success_rate": 0.5, "mean_act_ms": 100,
        "end_reason_counts": {"success": 1, "steps": 0, "act_budget": 0, "protective_stop": 1},
        "protective_stop_by_limit": {"speed:tcp": 1},
        "tcp_force_notice_count": 1,
    }


def test_checkpoint_path_is_relative_to_training_volume():
    path = checkpoint_path("rc-train:/ckpt/runs/job/checkpoints/000050/pretrained_model")
    assert str(path) == "/ckpt/runs/job/checkpoints/000050/pretrained_model"
    assert checkpoint_path("rc-train:/runs/job/checkpoints/000050/pretrained_model") == path
    for invalid in ("other:/ckpt/job", "rc-train:/ckpt/../../tmp", "rc-train:/ckpt"):
        with pytest.raises(ValueError):
            checkpoint_path(invalid)


def test_latest_ungraded_numeric_complete_checkpoints(tmp_path):
    train, results = tmp_path / "train", tmp_path / "results"
    results.mkdir()
    for parent, step in (("job", "99"), ("runs/job", "100"), ("runs/job", "200")):
        path = train / parent / "checkpoints" / step / "pretrained_model"
        (path / "tokenizer").mkdir(parents=True)
        if step != "200":
            for name in REQUIRED_FILES:
                (path / name).touch()
    (train / "runs/job/checkpoints/last").symlink_to("100", target_is_directory=True)

    for expected in ("rc-train:/ckpt/runs/job/checkpoints/100/pretrained_model",
                     "rc-train:/ckpt/job/checkpoints/99/pretrained_model"):
        assert latest_ungraded("job", train, results) == expected
        (results / f"{checkpoint_run_id(expected)}.json").touch()
    assert latest_ungraded("job", train, results) is None
    assert latest_ungraded("missing", train, results) is None


@pytest.mark.parametrize(("peaks", "expected_peak", "notice"), [
    ({}, None, False), ({"tcp_force_n": 150.0}, 150.0, False), ({"tcp_force_n": 150.01}, 150.01, True),
])
def test_repetition_records_official_force_notice(monkeypatch, peaks, expected_peak, notice):
    def run_episode(**kwargs):
        assert kwargs["episode_options"] == {"profile": "public", "room": "real_cell"}
        return SimpleNamespace(score=0, success=True, end_reason=None, failure_code=None, steps=1, safety_peaks=peaks)

    monkeypatch.setattr(pi05_grader, "run_episode", run_episode)
    spec = SimpleNamespace(policy_task_id=lambda: "bolt_to_tray", control_hz=20, episode_length=1200)
    engine = SimpleNamespace(env=SimpleNamespace(spec=spec), manager=SimpleNamespace(last_payload=None))
    row = pi05_grader.repetition(engine, pi05_grader.LocalPolicy(None), "bolt_to_tray", 0, 1, "public", "real_cell")
    assert row["tcp_force_peak_n"] == expected_peak
    assert row["tcp_force_notice"] is notice
