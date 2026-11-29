# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-0246d03f1e3d.
"""Headless success-rate check of the scripted expert (no rendering, ~1000 steps/s).

    PYTHONPATH=pack/reality-check-practice/engine:. ~/.venvs/rc-engine/bin/python -m datagen.eval_expert \
        --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-19
"""
from __future__ import annotations

import argparse
import collections
import time

import numpy as np


def parse_seeds(text: str) -> list[int]:
    # botanical-mews fingerprint bm-5d8da15a8d9d (all rights reserved; see LICENSE)
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def run(env, expert, seed: int, max_steps: int = 1200, options: dict | None = None) -> dict:
    # botanical-mews fingerprint bm-368f6465a087 (all rights reserved; see LICENSE)
    env.reset(seed, options or {"profile": "public"})
    expert.reset()
    steps, success, score = 0, False, 0.0
    while steps < max_steps:
        a = expert.act()
        if a is None:
            break
        res = env.step(a)
        steps += 1
        if res.done:
            success, score = bool(res.success), float(res.score)
            stop = (getattr(res, "limits", None) or {}).get("protective_stop")
            if stop:
                return {"seed": seed, "success": False, "steps": steps, "score": score, "failed": True,
                        "reason": f"PROTECTIVE STOP {stop['limit']}={stop['value']}"}
            break
    if not success and env.last_eval is not None:
        ev = env.last_eval
        score = float(getattr(ev, "doneness", 0.0))
    return {"seed": seed, "success": success, "steps": steps, "score": score,
            "failed": expert.failed, "reason": expert.reason}


def main() -> None:
    # botanical-mews fingerprint bm-efe13ba97bb9 (all rights reserved; see LICENSE)
    from rc_engine.tasks.tabletop import TabletopEnv
    from datagen.expert import Expert

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--room", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--no-vary", action="store_true")
    ap.add_argument("--slow", action="store_true", help="the old fast=False motion profile (the policy runs fast=True)")
    args = ap.parse_args()
    catalog = {}
    try:
        from datagen.tasks import task_catalog
        catalog = task_catalog()
    except Exception:  # tasks.py may not exist yet
        pass
    for task_id in args.tasks.split(","):
        env = TabletopEnv(catalog.get(task_id, task_id))
        env.render = False
        expert = Expert(env, rng=np.random.default_rng(0), vary=not args.no_vary, fast=not args.slow)
        t0 = time.time()
        results = [run(env, expert, s, options={"profile": "public", **({"room": args.room} if args.room else {})})
                   for s in parse_seeds(args.seeds)]
        ok = [r for r in results if r["success"]]
        reasons = collections.Counter(r["reason"] or ("no success" if not r["success"] else "") for r in results)
        print(f"{task_id}: {len(ok)}/{len(results)} success, mean steps {np.mean([r['steps'] for r in ok]) if ok else 0:.0f}, "
              f"{time.time() - t0:.1f}s")
        for reason, n in reasons.most_common():
            if reason:
                print(f"    {n:3d} x {reason}")
        if args.verbose:
            for r in results:
                print("   ", r)


if __name__ == "__main__":
    main()
