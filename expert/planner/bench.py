"""Per-variant success of the planner expert, in parallel over seeds (no rendering).

    PYTHONPATH=$PACK:. $PACK/.venv/bin/python -m expert.planner.bench --seeds 0-39 --out bench.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from rc_engine.tasks import tabletop as tt

from .rc_scene import _seeds, run_episode
from .variants import VARIANTS

_ENVS: dict = {}


def _one(job: tuple[str, int]) -> dict:
    task_id, seed = job
    from .variants import task as lookup
    if task_id not in _ENVS:
        _ENVS.clear()  # one env per worker: each holds ~1 GB of scene assets
        import gc; gc.collect()
        _ENVS[task_id] = tt.TabletopEnv(lookup(task_id))
    try:
        r = run_episode(task_id, seed, env=_ENVS[task_id])
        r["protective_stop"] = getattr(_ENVS[task_id], "protective_stop", None)
    except Exception as exc:  # noqa: BLE001 - a crash is a failed seed
        r = {"task": task_id, "seed": seed, "success": False, "error": repr(exc)}
    return r


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="", help="comma-separated; default: public tasks + every variant")
    parser.add_argument("--seeds", default="0-39")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    tasks = args.tasks.split(",") if args.tasks else ["bolt_to_tray", "bolt_and_nut_to_fixture", *VARIANTS]
    jobs = [(t, s) for t in tasks for s in _seeds(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_one, jobs, chunksize=8))
    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    for t in tasks:
        rs = [r for r in results if r["task"] == t]
        ok = sum(r["success"] for r in rs)
        fails = Counter(r.get("last_phase", r.get("error", "?"))[:40] for r in rs if not r["success"])
        stops = Counter(r["protective_stop"]["limit"] for r in rs if r.get("protective_stop"))
        print(f"{t:34s} {ok:3d}/{len(rs):<3d} stops={sum(stops.values())} {dict(stops) if stops else ''} "
              f"{dict(fails) if fails else ''}", flush=True)


if __name__ == "__main__":
    main()
