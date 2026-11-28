"""Task selection and weighting for the public and hidden-proxy runs."""

from collections import Counter
from statistics import mean

from expert.planner.variants import VARIANTS

PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ALL_TASKS = (*PUBLIC_TASKS, *VARIANTS)
END_REASONS = ("success", "steps", "act_budget", "protective_stop")


def jobs(tasks="", reps=0):
    selected = tuple(part.strip() for part in tasks.split(",")) if tasks else ALL_TASKS
    if len(set(selected)) != len(selected) or set(selected) - set(ALL_TASKS):
        raise ValueError("tasks must be unique, comma-separated public or planner variant IDs")
    if reps < 0:
        raise ValueError("reps must be positive (0 uses the per-task defaults)")
    return [(name, list(range(20000, 20000 + (reps or (4 if name in PUBLIC_TASKS else 2)))))
            for name in selected]


def worker_jobs(plan, parallel):
    for task, seeds in plan:
        if parallel:
            for i, seed in enumerate(seeds):
                yield task, [seed], i
        else:
            yield task, seeds, 0


def summarize(rows):
    calls = sum(r["act_calls"] for r in rows)
    reasons = Counter(row["end_reason"] for row in rows)
    stop_limits = Counter(row["protective_stop"]["limit"] for row in rows
                          if row["end_reason"] == "protective_stop")
    return {
        "mean_score": mean(r["score"] for r in rows),
        "success_rate": mean(r["success"] for r in rows),
        "mean_act_ms": 1000 * sum(r["act_seconds"] for r in rows) / calls if calls else None,
        "end_reason_counts": {**dict.fromkeys(END_REASONS, 0), **reasons},
        "protective_stop_by_limit": dict(stop_limits),
        "tcp_force_notice_count": sum(r["tcp_force_notice"] for r in rows),
    }


def group_task_results(workers):
    grouped = {}
    for worker in workers:
        grouped.setdefault(worker["task"], []).append(worker)
    results = []
    for task, runs in grouped.items():
        episodes = [row for run in runs for row in run["episodes"]]
        metadata = ("revision", "worker_seconds", "queue_startup_seconds", "weight_setup_seconds",
                    "model_load_seconds", "gpu")
        details = [{key: run[key] for key in metadata} for run in runs]
        results.append({"task": task, "episodes": episodes, "workers": details,
                        **(details[0] if len(details) == 1 else {}), **summarize(episodes)})
    return results


def estimate(results):
    by_task = {r["task"]: r["mean_score"] for r in results}
    if set(by_task) != set(ALL_TASKS):
        return None
    h = mean(by_task[name] for name in VARIANTS)
    return (sum(by_task[name] for name in PUBLIC_TASKS) + 1.5 * 4 * h) / 8
