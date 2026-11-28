"""Task selection and weighting for the public and hidden-proxy runs."""

from statistics import mean

from expert.planner.variants import VARIANTS

PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ALL_TASKS = (*PUBLIC_TASKS, *VARIANTS)


def jobs(tasks="", reps=0):
    selected = tuple(part.strip() for part in tasks.split(",")) if tasks else ALL_TASKS
    if len(set(selected)) != len(selected) or set(selected) - set(ALL_TASKS):
        raise ValueError("tasks must be unique, comma-separated public or planner variant IDs")
    if reps < 0:
        raise ValueError("reps must be positive (0 uses the per-task defaults)")
    return [(name, list(range(20000, 20000 + (reps or (4 if name in PUBLIC_TASKS else 2)))))
            for name in selected]


def estimate(results):
    by_task = {r["task"]: r["mean_score"] for r in results}
    if set(by_task) != set(ALL_TASKS):
        return None
    h = mean(by_task[name] for name in VARIANTS)
    return (sum(by_task[name] for name in PUBLIC_TASKS) + 1.5 * 4 * h) / 8
