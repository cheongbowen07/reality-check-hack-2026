"""Reality Check dataset fixes applied on top of LeRobot's training pipeline.

Two things are wrong (for us) with the raw dataset as LeRobot loads it:

1. Task strings. The real dataset stores three fixed task sentences that differ from the
   simulator's instruction pools. We replace each sample's task with a random sentence from
   the matching public pool so the model learns the phrasings it will see when judged. Only
   those three exact real-dataset labels are remapped; every other task string (for example
   the simulated demos, whose tasks are already final instruction sentences) is left as is.
2. Joint 6 (wrist 3) offset. About 20 early recordings have J6 shifted by +2*pi. We wrap J6
   back next to the home pose in the state and the action chunk, and recompute the
   normalisation stats for those two features so the offset does not inflate them.

This lives in its own module (not the training entry script) so that DataLoader workers,
which LeRobot starts with the "spawn" method, can import the patched dataset class.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch

HOME_J6 = 0.615173307  # wrist 3 at the simulator's home pose
J6_INDEX = 5
TWO_PI = 2.0 * math.pi

# Public instruction pools (pack/reality-check-practice/contestants/RULES.md).
TRAY_BOLT = [
    "Pick up the bolt and place it in the tray.",
    "Put the bolt in the tray.",
    "Drop the bolt into the tray.",
    "Move the bolt to the tray.",
    "Place the bolt in the tray.",
    "Pick up the bolt and put it in the tray.",
    "Set the bolt down in the tray.",
    "Carry the bolt over to the tray.",
]
FIXTURE_FULL = [
    "Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
    "Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.",
    "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.",
    "Insert the smaller bolt into its hole and seat the nut in its hex pocket.",
    "Place the nut in the hex pocket that matches its size and the smaller bolt in the hole that matches its size.",
    "Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.",
    "Insert the shorter bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
    "Seat the nut in its hex pocket and the smaller bolt in its hole.",
]
# Sub-skill phrasings for the single-part fixture recordings.
FIXTURE_BOLT = [
    "Insert the smaller bolt into the hole that matches its size.",
    "Put the smaller bolt in the hole that matches its size.",
    "Seat the smaller bolt in its matching hole.",
    "Insert the smaller bolt into its hole.",
    "Insert the shorter bolt into the hole that matches its size.",
    "Put the smaller of the two bolts in its matching hole.",
]
FIXTURE_NUT = [
    "Seat the nut in the hex pocket that matches its size.",
    "Place the nut in the hex pocket that matches its size.",
    "Seat the nut in its matching hex pocket.",
    "Seat the nut in its hex pocket.",
    "Put the nut in its matching hex pocket.",
]
# Chance that a single-part fixture sample gets the full two-part instruction instead,
# because the judged task always sends the full one.
FULL_INSTRUCTION_PROB = 0.5


# The real dataset's task labels (w3joe/reality-check-dataset, v3.0), exactly as stored.
# Only these are remapped; any other task string passes through unchanged.
REAL_TASK_LABELS = {
    "Move the object from the table into the tray.": "tray",
    "Pick the hex nut and seat it in the matching hexagonal pocket on the fixture.": "nut",
    "Pick the bolt and insert it into the matching round hole on the fixture.": "bolt",
}


def task_kind(task: str) -> str | None:
    """'tray', 'nut' or 'bolt' for a real-dataset label, None for anything else."""
    return REAL_TASK_LABELS.get(task.strip())


def instruction_for(task: str, rng: random.Random = random) -> str:
    kind = task_kind(task)
    if kind == "tray":
        return rng.choice(TRAY_BOLT)
    if kind in ("bolt", "nut"):
        if rng.random() < FULL_INSTRUCTION_PROB:
            return rng.choice(FIXTURE_FULL)
        return rng.choice(FIXTURE_BOLT if kind == "bolt" else FIXTURE_NUT)
    return task  # unknown label: leave it alone


def wrap_j6(x: torch.Tensor | np.ndarray):
    """Shift J6 by -2*pi where it sits more than pi above the home pose (last dim = 7)."""
    j6 = x[..., J6_INDEX]
    shifted = j6 - TWO_PI
    if isinstance(x, torch.Tensor):
        x = x.clone()
        x[..., J6_INDEX] = torch.where(j6 > HOME_J6 + math.pi, shifted, j6)
    else:
        x = x.copy()
        x[..., J6_INDEX] = np.where(j6 > HOME_J6 + math.pi, shifted, j6)
    return x


def fix_item(item: dict[str, Any]) -> dict[str, Any]:
    if "task" in item and isinstance(item["task"], str):
        item["task"] = instruction_for(item["task"])
    for key in ("observation.state", "action"):
        if key in item and isinstance(item[key], torch.Tensor) and item[key].shape[-1] == 7:
            item[key] = wrap_j6(item[key])
    return item


def _like(new: np.ndarray, old: Any):
    if isinstance(old, torch.Tensor):
        return torch.as_tensor(new, dtype=old.dtype)
    return np.asarray(new, dtype=np.asarray(old).dtype)


# Quantile stats pi05 normalises with (QUANTILES mode needs q01/q99); added when missing,
# e.g. after merging datasets whose stats files do not all carry them.
QUANTILE_NAMES = ("q01", "q10", "q50", "q90", "q99")


def recompute_stats(dataset) -> None:
    """Recompute stats for observation.state and action after the J6 wrap.

    Computed over every frame the dataset holds, so for a merged real+sim dataset these are
    exact stats of the combined data.
    """
    stats = dataset.meta.stats
    if stats is None:
        return
    hf = dataset.hf_dataset
    for key in ("observation.state", "action"):
        if key not in stats or key not in hf.column_names:
            continue
        values = wrap_j6(np.asarray(hf[key], dtype=np.float64))
        old = dict(stats[key])
        for q in QUANTILE_NAMES:
            old.setdefault(q, old["mean"])  # placeholder with the right type/shape; recomputed below
        new: dict[str, Any] = {}
        for name, prev in old.items():
            if name == "mean":
                arr = values.mean(axis=0)
            elif name == "std":
                arr = values.std(axis=0)
            elif name == "min":
                arr = values.min(axis=0)
            elif name == "max":
                arr = values.max(axis=0)
            elif name.startswith("q") and name[1:].isdigit():
                arr = np.quantile(values, int(name[1:]) / 100.0, axis=0)
            else:
                new[name] = prev  # count and anything else: keep
                continue
            new[name] = _like(arr.reshape(np.asarray(prev).shape), prev)
        stats[key] = new
    print(f"[rc_dataset] recomputed state/action stats over {len(hf)} frames with J6 wrapped; J6 mean now "
          f"{float(np.asarray(stats['action']['mean'])[J6_INDEX]):.3f}", flush=True)


from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


# A direct subclass (no mixin) so `obj.__class__ = RCLeRobotDataset` is allowed, defined at
# module level so spawned DataLoader workers can unpickle it.
class RCLeRobotDataset(LeRobotDataset):
    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        if isinstance(out, list):
            return [fix_item(x) for x in out]
        return fix_item(out)

    def __getitems__(self, indices):
        return [fix_item(x) for x in super().__getitems__(indices)]


def apply(dataset) -> None:
    """Patch one LeRobotDataset in place: new class, fixed stats."""
    if dataset is None:
        return
    if type(dataset) is not LeRobotDataset:
        raise TypeError(f"expected a LeRobotDataset, got {type(dataset).__name__} (streaming is not supported here)")
    dataset.__class__ = RCLeRobotDataset
    try:
        tasks = list(dataset.meta.tasks.index) if hasattr(dataset.meta.tasks, "index") else dataset.meta.tasks
        print(f"[rc_dataset] dataset has {len(tasks)} task labels", flush=True)
        for t in tasks:
            if task_kind(str(t)) is None:
                print(f"[rc_dataset]   {t!r} (kept as is)", flush=True)
            else:
                print(f"[rc_dataset]   {t!r} -> e.g. {instruction_for(str(t))!r}", flush=True)
    except Exception as exc:  # informational only
        print(f"[rc_dataset] could not list tasks: {exc}", flush=True)
    recompute_stats(dataset)
