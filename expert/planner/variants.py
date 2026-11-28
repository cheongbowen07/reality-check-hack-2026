"""Variant tasks for data generation: the kit's other parts and seats, phrased like the public pools.

Hidden tasks use only kit parts ("including parts no public task uses") and name parts by kind, size
or position. These variants cover single placements of every main part in every seat it fits, the
two-placement fixture combinations, and parts in the tray. They are built with the engine's own task
parser (`TableTask.from_json`), so every spawn region and goal passes the same checks as a hidden task.

    from expert.planner.variants import VARIANTS, task
    env = TabletopEnv(task("var_bolt_m24_hole"))
"""

from __future__ import annotations

import json
from functools import lru_cache

from rc_engine.tasks import tabletop as tt

# Spawn regions copied from the public tasks (layout coordinates, before LAYOUT_SHIFT).
NEAR = {"xy": [0.70, -0.15], "jitter": [0.045, 0.028]}  # off the fixture's -y face, near the tray
FAR = {"xy": [0.70, -0.34], "jitter": [0.045, 0.028]}  # further out along -y
CORNER = {"xy": [0.87, -0.07], "jitter": [0.03, 0.04]}  # past the fixture's far -y corner
OPEN = {"xy": [0.72, -0.22], "jitter": [0.06, 0.06]}  # bolt_to_tray's 12x12 cm square
# Tighter regions for pairs with the 100 mm bolt, so the parts never spawn touching.
NEAR_T = {"xy": [0.70, -0.15], "jitter": [0.03, 0.015]}
FAR_T = {"xy": [0.70, -0.34], "jitter": [0.03, 0.015]}

BOLTS = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}
NUTS = {"nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
WASHER_CLUTTER = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
NUT_CLUTTER = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
BOLT_POSES = {"lying": 6, "leaning": 2, "standing": 2}
NUT_POSES = {"lying": 7, "on_edge": 3}


def _spawn(region: dict, yaw_jitter: float = 30.0, pose=None) -> dict:
    out = dict(region, yaw_deg=0, yaw_jitter_deg=yaw_jitter)
    if pose:
        out["pose"] = pose
    return out


def _hole_phrases(ref: str) -> list[str]:
    return [f"Insert {ref} into the hole that matches its size.",
            f"Put {ref} in the hole that matches its size.",
            f"Seat {ref} in its matching hole.",
            f"Insert {ref} into its hole.",
            f"Stand {ref} head-up in the hole that fits it.",
            f"Place {ref} in its matching hole."]


def _pocket_phrases(ref: str) -> list[str]:
    return [f"Seat {ref} in the hex pocket that matches its size.",
            f"Put {ref} in its matching hex pocket.",
            f"Place {ref} flat in the hex pocket that fits it.",
            f"Seat {ref} in its hex pocket.",
            f"Drop {ref} into the hex pocket that matches its size."]


def _tray_phrases(ref: str) -> list[str]:
    return [f"Pick up {ref} and place it in the tray.", f"Put {ref} in the tray.",
            f"Move {ref} to the tray.", f"Place {ref} in the tray.", f"Set {ref} down in the tray.",
            f"Carry {ref} over to the tray."]


def _single(task_id: str, part_id: str, seat: str, region: dict, pose, phrases, clutter) -> dict:
    name = part_id.split("_")[0]
    return {"task_id": task_id, "kind": "tabletop", "visibility": "hidden", "wire_id": "3", "instructions": phrases,
            "clutter": clutter, "ordered": False,
            "parts": [{"id": name, "part": part_id, "spawn": _spawn(region, pose=pose)}],
            "goals": [{"part": name, "seat": seat}]}


def _specs() -> list[dict]:
    specs = []
    for bolt, bore in BOLTS.items():
        specs.append(_single(f"var_{bolt[:8]}_hole", bolt, bore, NEAR, BOLT_POSES,
                             _hole_phrases("the bolt"), WASHER_CLUTTER))
        specs.append(_single(f"var_{bolt[:8]}_tray", bolt, "tray", OPEN, BOLT_POSES,
                             _tray_phrases("the bolt"), NUT_CLUTTER))
    for nut, pocket in NUTS.items():
        specs.append(_single(f"var_{nut}_pocket", nut, pocket, CORNER, NUT_POSES,
                             _pocket_phrases("the nut"), WASHER_CLUTTER))
        specs.append(_single(f"var_{nut}_tray", nut, "tray", OPEN, NUT_POSES,
                             _tray_phrases("the nut"), WASHER_CLUTTER))
    # Two bolts, one goal: the other is a decoy in any hole ("the larger bolt" / "the smaller bolt").
    for small, large, which in (("bolt_m16x50", "bolt_m24x70", "large"), ("bolt_m24x70", "bolt_m30x100", "small"),
                                ("bolt_m16x50", "bolt_m30x100", "large")):
        target = large if which == "large" else small
        other = small if which == "large" else large
        ref = "the larger bolt" if which == "large" else "the smaller bolt"
        specs.append({
            "task_id": f"var_{which}_of_{small[5:8]}_{large[5:8]}_hole", "kind": "tabletop",
            "visibility": "hidden", "wire_id": "3", "instructions": _hole_phrases(ref), "clutter": WASHER_CLUTTER,
            "ordered": False, "spawn_swap": True,
            "parts": [{"id": "target", "part": target,
                       "spawn": _spawn(NEAR_T if "m30" in large else NEAR, pose={"lying": 7, "leaning": 3})},
                      {"id": "other", "part": other, "spawn": _spawn(FAR_T if "m30" in large else FAR)}],
            "goals": [{"part": "target", "seat": BOLTS[target]}],
            "decoys": [{"part": "other", "not_in": list(BOLTS.values())}]})
    # Bolt + nut to the fixture, every pairing the public task does not use.
    for bolt, bore in BOLTS.items():
        for nut, pocket in NUTS.items():
            if (bolt, nut) == ("bolt_m16x50", "nut_m30"):
                continue
            specs.append({
                "task_id": f"var_{bolt[:8]}_{nut}_fixture", "kind": "tabletop", "visibility": "hidden", "wire_id": "3",
                "instructions": [
                    "Insert the bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
                    "Put the bolt in the hole that matches its size and the nut in the hex pocket that matches its size.",
                    "Seat the bolt in its matching hole and the nut in its matching hex pocket.",
                    "Place the nut in the hex pocket that matches its size and the bolt in the hole that matches its size.",
                    "Seat the nut in its hex pocket and the bolt in its hole."],
                "clutter": WASHER_CLUTTER, "ordered": False,
                "parts": [{"id": "bolt", "part": bolt,
                           "spawn": _spawn(NEAR_T if "m30" in bolt else NEAR, pose={"lying": 7, "leaning": 3})},
                          {"id": "nut", "part": nut, "spawn": _spawn(CORNER, pose=NUT_POSES)}],
                "goals": [{"part": "bolt", "seat": bore}, {"part": "nut", "seat": pocket}]})
    # Two nuts, two pockets.
    for a, b in (("nut_m24", "nut_m36"), ("nut_m24", "nut_m30"), ("nut_m30", "nut_m36")):
        specs.append({
            "task_id": f"var_{a}_{b}_pockets", "kind": "tabletop", "visibility": "hidden", "wire_id": "3",
            "instructions": ["Seat both nuts in the hex pockets that match their sizes.",
                             "Put each nut in its matching hex pocket.",
                             "Seat the smaller nut in its hex pocket, then the larger nut in its hex pocket.",
                             "Place the two nuts in the hex pockets that fit them."],
            "clutter": WASHER_CLUTTER, "ordered": False, "spawn_swap": True,
            "parts": [{"id": "small_nut", "part": a, "spawn": _spawn(CORNER, pose=NUT_POSES)},
                      {"id": "large_nut", "part": b, "spawn": _spawn(NEAR)}],
            "goals": [{"part": "small_nut", "seat": NUTS[a]}, {"part": "large_nut", "seat": NUTS[b]}]})
    # Washer over a hole (lying flat on the top face, centred on the hole's mouth).
    for bore in ("bore_m30", "bore_m24"):
        size = bore.split("_")[1].upper()
        specs.append(_single(f"var_washer_over_{bore}", "washer_m33", bore, OPEN, None,
                             [f"Place the washer flat over the {size} hole.", f"Put the washer over the {size} hole.",
                              f"Lay the washer on the {size} hole, centred.", f"Cover the {size} hole with the washer."],
                             NUT_CLUTTER))
    # A bolt standing on its head in the tray (goal pose "standing").
    for bolt in BOLTS:
        spec = _single(f"var_{bolt[:8]}_tray_standing", bolt, "tray", OPEN, BOLT_POSES,
                       ["Stand the bolt on its head in the tray.", "Put the bolt in the tray, standing on its head.",
                        "Set the bolt upright on its head in the tray.", "Place the bolt head-down in the tray.",
                        "Stand the bolt up in the tray, head down."], NUT_CLUTTER)
        spec["goals"][0]["pose"] = "standing"
        specs.append(spec)
    # The washer around the shank of the M30 bolt standing on its head.
    specs.append({
        "task_id": "var_washer_on_bolt", "kind": "tabletop", "visibility": "hidden", "wire_id": "3",
        "instructions": ["Put the washer on the bolt.", "Slide the washer over the bolt.",
                         "Drop the washer onto the standing bolt.", "Thread the washer onto the bolt.",
                         "Place the washer over the bolt so it rests on the head."],
        "clutter": NUT_CLUTTER, "ordered": False,
        "parts": [{"id": "bolt", "part": "bolt_m30x100", "spawn": _spawn(NEAR_T, pose={"standing": 1})},
                  {"id": "washer", "part": "washer_m33", "spawn": _spawn(FAR_T)}],
        "goals": [{"part": "washer", "on": "bolt"}]})
    # The washer over the M30 hole, then the bolt through it into the hole.
    specs.append({
        "task_id": "var_bolt_through_washer", "kind": "tabletop", "visibility": "hidden", "wire_id": "3",
        "instructions": ["Place the washer over the hole that fits the bolt, then insert the bolt through the washer.",
                         "Put the washer on the bolt's hole and the bolt through it.",
                         "Lay the washer over the matching hole, then seat the bolt through it.",
                         "Insert the bolt through the washer into the hole that matches its size."],
        "clutter": NUT_CLUTTER, "ordered": True,
        "parts": [{"id": "bolt", "part": "bolt_m30x100", "spawn": _spawn(NEAR_T, pose={"lying": 7, "leaning": 3})},
                  {"id": "washer", "part": "washer_m33", "spawn": _spawn(FAR_T)}],
        "goals": [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}]})
    # The same two stacks with the M24 bolt: the M33 washer also fits its shank under the head.
    for base in ("var_washer_on_bolt", "var_bolt_through_washer"):
        m30 = next(s for s in specs if s["task_id"] == base)
        m24 = json.loads(json.dumps(m30).replace("bolt_m30x100", "bolt_m24x70").replace("bore_m30", "bore_m24"))
        m24["task_id"] = f"{base}_m24"
        specs.append(m24)
    # The large washer over the M16 hole, and the M30/M24 stacks with the spawn regions swapped.
    specs.append(_single("var_washer_over_bore_m16", "washer_m33", "bore_m16", OPEN, None,
                         ["Place the washer flat over the M16 hole.", "Put the washer over the M16 hole.",
                          "Lay the washer on the M16 hole, centred.", "Cover the M16 hole with the washer."],
                         NUT_CLUTTER))
    for base in ("var_bolt_through_washer", "var_bolt_through_washer_m24"):
        swap = json.loads(json.dumps(next(s for s in specs if s["task_id"] == base)))
        swap["task_id"] = f"{base}_swap"
        swap["spawn_swap"] = True
        specs.append(swap)
    return specs


SPECS: dict[str, dict] = {s["task_id"]: s for s in _specs()}


@lru_cache(maxsize=None)
def task(task_id: str) -> tt.TableTask:
    """A public task id or a variant id, as a TableTask the env accepts."""
    if task_id in tt.TASKS:
        return tt.TASKS[task_id]
    return tt.TableTask.from_json(SPECS[task_id], default_visibility="hidden")


VARIANTS: tuple[str, ...] = tuple(SPECS)


if __name__ == "__main__":
    bad = []
    for tid in VARIANTS:
        try:
            t = task(tid)
            print(f"ok   {tid}: {[(g.part, g.seat or g.on) for g in t.goals]}")
        except ValueError as exc:
            bad.append(tid)
            print(f"FAIL {tid}: {exc}")
    print(f"{len(VARIANTS) - len(bad)}/{len(VARIANTS)} variants valid")
