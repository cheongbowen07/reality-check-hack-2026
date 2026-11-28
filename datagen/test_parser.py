"""Check policy/planner/instructions.parse against the engine's own goals for every task and seed.

    PYTHONPATH=pack/reality-check-practice/engine:. ~/.venvs/rc-engine/bin/python -m datagen.test_parser [--seeds 0-23]

One subprocess per task, one after another (each env costs ~1.2 GB; never build them all in one process).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def scene_parts(env):
    from policy.planner.instructions import ScenePart
    parts = []
    names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
    for name in names:
        part = env._parts[name].part
        size = int(part.part_id.split("_m")[1].split("x")[0])
        pos, _ = env.part_pose(name)
        parts.append(ScenePart(name, part.shape, size, (float(pos[0]), float(pos[1]))))
    return parts


def one(task_id: str, seeds: list[int]) -> dict:
    from rc_engine.tasks.tabletop import TabletopEnv
    from datagen.tasks import task_catalog
    from policy.planner.instructions import parse
    env = TabletopEnv(task_catalog()[task_id])
    env.render = False
    bad = []
    for s in seeds:
        env.reset(s, {"profile": "public"})
        parts = scene_parts(env)
        tray = env.seats["tray"].xy
        got = parse(env.episode.instruction, parts, tray)
        want = {(g.part, g.seat, g.on) for g in env.task.goals}
        have = {(g.part, g.seat, g.on) for g in got}
        if want != have:
            bad.append({"seed": s, "instruction": env.episode.instruction, "want": sorted(want), "got": sorted(have),
                        "parts": [(p.name, p.kind, p.size) for p in parts]})
    return {"task": task_id, "n": len(seeds), "bad": bad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-23")
    ap.add_argument("--one", default="")
    ap.add_argument("--tasks", default="")
    args = ap.parse_args()
    a, b = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(a, b + 1))
    if args.one:
        print(json.dumps(one(args.one, seeds)))
        return
    from datagen.tasks import task_catalog
    tasks = args.tasks.split(",") if args.tasks else list(task_catalog())
    total = wrong = 0
    for t in tasks:
        r = subprocess.run([sys.executable, "-m", "datagen.test_parser", "--one", t, "--seeds", args.seeds],
                           capture_output=True, text=True, env=os.environ)
        try:
            res = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            print(f"{t}: ERROR\n{r.stderr[-1500:]}")
            continue
        total += res["n"]
        wrong += len(res["bad"])
        print(f"{t}: {res['n'] - len(res['bad'])}/{res['n']}")
        for x in res["bad"][:3]:
            print(f"    seed {x['seed']}: {x['instruction']!r}\n      want {x['want']}\n      got  {x['got']}")
    print(f"TOTAL {total - wrong}/{total}")


if __name__ == "__main__":
    main()
