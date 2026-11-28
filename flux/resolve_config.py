"""Resolve flux/ur12e_train.json for one run: paths under the Volume, smoke-run schedule scaling, epoch size.

Pure Python (no flux_action / modal imports) so the Modal app and the tests share it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEDULE_FIELDS = ("frozen_steps", "trunk_warmup_steps", "heads_warmup_steps", "cooldown_start")
# Updates per loader epoch we aim for: every epoch restarts the loader workers, so epochs of one update
# would pay that cost every step.
UPDATES_PER_EPOCH = 50


def run_paths(run: str, root: str = "/flux", tag: str = "") -> dict[str, str]:
    name = f"{run}-{tag}" if tag else run
    return {
        "source_root": f"{root}/datasets/{run}",
        "index_dir": f"{root}/index/{run}",
        "output_dir": f"{root}/runs/{name}",
    }


def scale_schedule(config: dict, steps: int) -> dict:
    """Shrink the LR schedule proportionally to ``steps`` (embodiments.md: the phase lengths must fit the run).

    Warmups stay >= 1 (the scheduler rejects 0) and the cooldown ends exactly at ``steps``.
    """
    config = dict(config)
    base = int(config["steps"])
    if steps < 2:
        raise ValueError("steps must be at least 2")
    f = steps / base
    config["steps"] = steps
    config["frozen_steps"] = max(0, round(config["frozen_steps"] * f))
    config["trunk_warmup_steps"] = max(1, round(config["trunk_warmup_steps"] * f))
    config["heads_warmup_steps"] = max(1, round(config["heads_warmup_steps"] * f))
    if config.get("cooldown_start") is not None:
        start = min(steps - 1, max(1, round(config["cooldown_start"] * f)))
        config["cooldown_start"], config["cooldown_steps"] = start, steps - start
    config["checkpoint_every"] = min(int(config["checkpoint_every"]), steps)
    return config


def visits_for(config: dict, n_train_episodes: int, world_size: int) -> int:
    """``visits_per_epoch`` so one epoch holds about UPDATES_PER_EPOCH updates.

    The loader needs world_size x num_workers x windows_per_rank windows per group of batches
    (training/data.py), more than our episode count, so a single visit per episode cannot fill an update.
    """
    per_update = world_size * config["num_workers"] * config["windows_per_rank"] * config["grad_accumulation"]
    return max(int(config.get("visits_per_epoch", 1)), math.ceil(UPDATES_PER_EPOCH * per_update / n_train_episodes))


def resolve(config: dict, run: str, *, root: str = "/flux", steps: int | None = None, tag: str = "",
            n_train_episodes: int | None = None, world_size: int = 8) -> dict:
    config = {**config, **run_paths(run, root, tag)}
    if steps is not None and steps != config["steps"]:
        config = scale_schedule(config, steps)
    if n_train_episodes is not None:
        config["visits_per_epoch"] = visits_for(config, n_train_episodes, world_size)
    return config


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
