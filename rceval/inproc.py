"""Closed-loop policy evaluation inside the judge's engine, in one process (no HTTP).

The policy sees exactly what /act would carry: `rc_engine.schema.encode_obs` (JPEG q90 images, goal
views, instruction, proprio) plus `episode_id`. Each returned action (or every element of an
action_chunk) is one 20 Hz engine step, as the runner applies them. The /act budget (90 s cumulative)
is timed on `policy.act` alone. Works for public tasks and our variant tasks (expert/planner/variants.py).

    from rceval.inproc import evaluate
    rows = evaluate(policy, ["bolt_to_tray", "var_bolt_m24_hole"], seeds=[0, 1, 2, 3])
"""

from __future__ import annotations

import json
import time

ACT_BUDGET_S = 90.0


def run_episode(policy, task_id: str, seed: int, *, profile: str = "public", env=None, log=print) -> dict:
    from rc_engine.schema import JointDelta, encode_obs
    from rc_engine.tasks import tabletop as tt

    from datagen.mujoco_record import use_profile
    from expert.planner.variants import task as lookup

    env = env or tt.TabletopEnv(lookup(task_id))
    env.render = True
    use_profile(env, profile)
    raw = env.reset(seed)
    episode_id = f"eval-{task_id}-{seed}-{profile}"
    step, act_s, calls, worst, result = 0, 0.0, 0, 0.0, None
    while True:
        obs = encode_obs(env.spec, step, raw, 90)
        obs["episode_id"] = episode_id
        t0 = time.perf_counter()
        reply = policy.act(obs)
        dt = time.perf_counter() - t0
        act_s, calls, worst = act_s + dt, calls + 1, max(worst, dt)
        actions = reply["actions"] if reply.get("type") == "action_chunk" else [reply]
        for a in actions:
            result = env.step(JointDelta(tuple(float(v) for v in a["values"]), float(a["gripper"])))
            raw, step = result.obs, step + 1
            if result.done:
                break
        if result.done or act_s > ACT_BUDGET_S:
            break
    ev = env.evaluate()
    row = {"task": task_id, "seed": seed, "profile": profile, "success": bool(result.success),
           "score": round(float(result.score), 2), "steps": env.step_count,
           "goals_met": [bool(g.met) for g in ev.goals], "violations": list(ev.violations),
           "act_s": round(act_s, 1), "calls": calls, "act_max_s": round(worst, 3),
           "over_budget": act_s > ACT_BUDGET_S, "instruction": env.spec.sentence()}
    log(json.dumps(row))
    return row


def evaluate(policy, tasks, seeds, *, profile: str = "public", log=print) -> list[dict]:
    from rc_engine.tasks import tabletop as tt

    from expert.planner.variants import task as lookup

    rows = []
    for task_id in tasks:
        env = tt.TabletopEnv(lookup(task_id))
        for seed in seeds:
            rows.append(run_episode(policy, task_id, seed, profile=profile, env=env, log=log))
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for t, rs in by_task.items():
        log(f"{t}: success {sum(r['success'] for r in rs)}/{len(rs)}, mean {sum(r['score'] for r in rs) / len(rs):.1f} pts, "
            f"act {max(r['act_s'] for r in rs):.1f}s max/rep")
    return rows
