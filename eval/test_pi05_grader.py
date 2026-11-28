import pytest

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
        {"score": 100, "success": True, "act_calls": 1, "act_seconds": 0.5},
        {"score": 2, "success": False, "act_calls": 9, "act_seconds": 0.5},
    ]
    assert summarize(rows) == {"mean_score": 51, "success_rate": 0.5, "mean_act_ms": 100}
