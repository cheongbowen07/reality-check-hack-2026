# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-5a763d0b06c5.
"""Simulated fastener task family for demonstration data, in the engine's own tabletop task JSON.

The two public tasks are one bolt or washer to the tray, and the M16 bolt plus M30 nut to their seats
with an M24 bolt decoy. The four hidden tasks (75% of the score) use the same kit, "including parts no
public task uses", phrase parts by kind, size or position (never colour) and "may distinguish parts by
size alone"; RULES.md says a task has 1 or 2 placements. So this file defines a broad family around
that: every main part to the tray, every bolt to its hole, every nut to its pocket, the washer over the
M30 hole (and the bolt through it), singly, picked by size among same-kind parts (the others are
decoys, as in the public fixture task), in pairs, a few triples, and mixed tray + fixture pairs.

    from datagen.tasks import task_catalog, TASK_WEIGHTS
    catalog = task_catalog()               # task_id -> rc_engine TableTask (incl. the 2 public tasks)
    env = TabletopEnv(catalog[task_id])

Validate: every task in its own subprocess, one after another (an env holds ~1.1 GB per variant and
the engine never frees it; never validate several tasks in one process or in parallel). Each builds the
env, resets 20 seeds, checks the start state and instruction counts; `--expert N` also runs the
scripted expert on N seeds, `--views` renders the side cameras and reports parts hard to see (EGL):

    PYTHONPATH=pack/reality-check-practice/engine:. ~/.venvs/rc-engine/bin/python -m datagen.tasks [--expert 6] [--views]
    ... -m datagen.tasks --one sim_tray_nut        # one task in this process

Spawn layout. Task coordinates are the engine's reference frame (fixture at (0.66, 0.15); the engine
shifts everything with the fixture's nominal pose). Both side cameras look from the far (+x) side of the
table: the left one (low, at +y) loses the table behind the fixture block at small x, the right one
loses large x at its bottom edge, so the band both see runs diagonally on the parts' (-y) side, about
x in [0.71, 0.92] at y = -0.07 down to x in [0.49, 0.78] at y = -0.38 (nominal fixture). Every pad below
sits in it, like the public pads (0.70,-0.15), (0.70,-0.34), (0.87,-0.07) and (0.72,-0.22).

Clutter (0-2 small nuts/washers per episode from the pool) never shares a kind with a part the
instruction names by kind or relative size: "the nut" or "the smaller nut" with small clutter nuts
would be ambiguous, so such tasks get washer clutter, washer tasks get nut clutter, and tasks naming
both a nut and the washer get none.

Scripted-expert coverage (datagen/expert.py, 6 seeds per task on 28 Nov): every task 4/6-6/6 except the
washer on a standing bolt (0/6, a goal without a seat is not scripted), listed in EXPERIMENTAL with
weight 0. Nuts going to pockets start mostly flat and bolts going to holes mostly lying, since on-edge
nut -> pocket is not scripted.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

_ENGINE = Path(__file__).resolve().parents[1] / "pack" / "reality-check-practice" / "engine"
if _ENGINE.is_dir() and str(_ENGINE) not in sys.path:
    sys.path.append(str(_ENGINE))  # PYTHONPATH wins; this is only a fallback

# ------------------------------------------------------------------------------------------ the kit

B16, B24, B30 = "bolt_m16x50", "bolt_m24x70", "bolt_m30x100"
N24, N30, N36 = "nut_m24", "nut_m30", "nut_m36"
W33 = "washer_m33"
KIND = {B16: "bolt", B24: "bolt", B30: "bolt", N24: "nut", N30: "nut", N36: "nut", W33: "washer"}
SIZE = {B16: 16, B24: 24, B30: 30, N24: 24, N30: 30, N36: 36, W33: 33}
HOLE = {B16: "bore_m16", B24: "bore_m24", B30: "bore_m30"}
POCKET = {N24: "hex_m24", N30: "hex_m30", N36: "hex_m36"}
ALL_HOLES = ["bore_m16", "bore_m24", "bore_m30"]
ALL_POCKETS = ["hex_m24", "hex_m30", "hex_m36"]

NUT_CLUTTER = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
WASHER_CLUTTER = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
MIXED_CLUTTER = [{"part": "nut_m12"}, {"part": "washer_m16"}, {"part": "nut_m20"}, {"part": "washer_m20"}]

# Start-pose weights (tabletop.START_POSES).
BOLT_ANY = {"lying": 2, "standing": 1, "leaning": 1}  # as public bolt_to_tray
BOLT_TO_HOLE = {"lying": 6, "standing": 1, "leaning": 1}  # the expert lays an upright bolt down first
BOLT_DECOY = {"lying": 4, "standing": 1}
BOLT_UPRIGHT = {"standing": 1, "leaning": 1}
NUT_ANY = {"lying": 7, "on_edge": 3}  # as public bolt_and_nut_to_fixture
NUT_TO_POCKET = {"lying": 9, "on_edge": 1}  # on-edge nut -> pocket is not scripted yet

# Spawn pads (reference frame, see the module docstring): (centre xy, jitter xy), metres.
SLOTS = {
    "solo": ((0.73, -0.21), (0.05, 0.045)),  # one part
    "a": ((0.78, -0.12), (0.035, 0.025)),  # two parts: near the fixture's far -y corner ...
    "b": ((0.67, -0.31), (0.035, 0.025)),  # ... and further out, 22 cm apart
    "s1": ((0.86, -0.07), (0.02, 0.015)),  # three parts along the band (s1 best for a small part)
    "s2": ((0.75, -0.21), (0.025, 0.02)),
    "s3": ((0.63, -0.37), (0.025, 0.02)),
    "q1": ((0.86, -0.07), (0.02, 0.015)),  # four parts: nuts/washer at q1 and q4, bolts at q2 and q3
    "q2": ((0.75, -0.21), (0.025, 0.02)),
    "q3": ((0.56, -0.38), (0.02, 0.015)),
    "q4": ((0.72, -0.38), (0.02, 0.015)),
}


def part(pid: str, kit: str, slot: str, pose: dict | str | None = None, yaw: float = 0.0,
         yaw_jitter: float = 30.0) -> dict:
    (x, y), (jx, jy) = SLOTS[slot]
    spawn = {"xy": [x, y], "jitter": [jx, jy], "yaw_deg": yaw, "yaw_jitter_deg": yaw_jitter}
    if pose is not None:
        spawn["pose"] = pose
    return {"id": pid, "part": kit, "spawn": spawn}


def tray(pid: str, **extra) -> dict:
    return {"part": pid, "seat": "tray", **extra}


def seat(pid: str, kit: str) -> dict:
    """A bolt to its hole, a nut to its pocket."""
    return {"part": pid, "seat": HOLE.get(kit) or POCKET[kit]}


# ------------------------------------------------------------------------------------ phrasing

def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def names(kit: str, scene: list[str]) -> list[str]:
    # botanical-mews fingerprint bm-58ef1355cfd0 (all rights reserved; see LICENSE)
    """Ways to name `kit` among the task parts `scene` (kit ids): by kind when it is the only one of its
    kind, else by relative size."""
    kind = KIND[kit]
    same = sorted({k for k in scene if KIND[k] == kind}, key=SIZE.get)
    if len(same) == 1:
        return [f"the {kind}"]
    i, long_ = same.index(kit), kind == "bolt"
    if len(same) == 2:
        if i == 0:
            return [f"the smaller {kind}"] + (["the shorter bolt"] if long_ else []) + [f"the smaller of the two {kind}s"]
        return [f"the larger {kind}"] + (["the longer bolt"] if long_ else []) + [f"the bigger {kind}",
                                                                                f"the larger of the two {kind}s"]
    if i == 0:
        return [f"the smallest {kind}"] + (["the shortest bolt"] if long_ else []) + [f"the smallest of the three {kind}s"]
    if i == 2:
        return [f"the largest {kind}"] + (["the longest bolt"] if long_ else []) + [f"the biggest {kind}"]
    return [f"the medium-sized {kind}", f"the middle-sized {kind}",
            f"the {kind} that is neither the largest nor the smallest"]


def metric_name(kit: str, scene: list[str]) -> str | None:
    """'the M24 nut': at most one phrasing per pool names the metric size, and only when the part has
    same-kind rivals (the public pools never do; hidden ones might)."""
    if sum(1 for k in scene if KIND[k] == KIND[kit]) < 2:
        return None
    return f"the M{SIZE[kit]} {KIND[kit]}"


def near_name(kit: str, scene: list[str]) -> str | None:
    """'the bolt nearer/nearest the tray', for a `when: nearest:<id>:tray` phrasing (2+ of the kind)."""
    n = sum(1 for k in scene if KIND[k] == KIND[kit])
    if n < 2:
        return None
    return f"the {KIND[kit]} {'nearer' if n == 2 else 'nearest'} the tray"


# One-goal templates, {p} = the part's name.
T_TRAY = [
    "Put {p} in the tray.",
    "Pick up {p} and place it in the tray.",
    "Move {p} to the tray.",
    "Drop {p} into the tray.",
    "Place {p} in the tray.",
    "Set {p} down in the tray.",
    "Pick up {p} and put it in the tray.",
    "Carry {p} over to the tray.",
]
T_HOLE = [
    "Insert {p} into the hole that matches its size.",
    "Put {p} in its matching hole.",
    "Seat {p} in the hole that matches its size.",
    "Insert {p} into its hole.",
    "Stand {p} head-up in the hole that fits it.",
    "Place {p} in the matching hole on the fixture.",
    "Put {p} into the hole that matches its size.",
]
T_POCKET = [
    "Seat {p} in the hex pocket that matches its size.",
    "Put {p} in its matching hex pocket.",
    "Place {p} flat in the hex pocket that fits it.",
    "Seat {p} in its hex pocket.",
    "Put {p} into the hex pocket that matches its size.",
    "Drop {p} into its matching hex pocket with the flats lined up.",
    "Insert {p} into the hex pocket that matches its size.",
]
T_WASHER_HOLE = [  # the M33 washer over bore_m30 (the hole the M30 bolt goes through it into)
    "Lay {p} flat over the largest hole.",
    "Place {p} flat on top of the largest hole.",
    "Put {p} over the biggest hole on the fixture.",
    "Set {p} down flat over the largest hole.",
    "Cover the largest hole with {p}, lying flat.",
    "Lay {p} flat across the widest hole.",
]
TEMPLATES = {"tray": T_TRAY, "hole": T_HOLE, "pocket": T_POCKET, "washer_hole": T_WASHER_HOLE}

# Clauses for two-goal phrasings: (imperatives, short "X in Y" form for "Put A and B.").
CLAUSES = {
    "tray": (["put {p} in the tray", "drop {p} into the tray", "set {p} down in the tray"], "{p} in the tray"),
    "hole": (["insert {p} into the hole that matches its size", "seat {p} in its matching hole",
              "put {p} in the hole that fits it"], "{p} in its matching hole"),
    "pocket": (["seat {p} in the hex pocket that matches its size", "put {p} in its matching hex pocket",
                "place {p} flat in the hex pocket that fits it"], "{p} in its matching hex pocket"),
    "washer_hole": (["lay {p} flat over the largest hole", "place {p} flat on top of the largest hole",
                     "put {p} over the biggest hole"], "{p} flat over the largest hole"),
}
# Two (or three) goals of one kind and seat type, {g} = "both nuts", "the two smaller bolts", ...
GROUP = {
    "tray": ["Put {g} in the tray.", "Move {g} to the tray.", "Pick up {g} and place them in the tray.",
             "Drop {g} into the tray.", "Place {g} in the tray, one after the other."],
    "hole": ["Insert {g} into the holes that match their sizes.", "Put {g} in their matching holes.",
             "Stand {g} head-up in the holes that fit them.", "Seat {g} in their holes on the fixture."],
    "pocket": ["Seat {g} in the hex pockets that match their sizes.", "Put {g} in their matching hex pockets.",
               "Place {g} flat in the hex pockets that fit them.", "Seat {g} in their hex pockets."],
}


def _goal_type(goal: dict, kit: str) -> str:
    s = goal.get("seat", "")
    if s == "tray":
        return "tray"
    if s.startswith("bore"):
        return "washer_hole" if KIND[kit] == "washer" else "hole"
    return "pocket"


def pool_one(gtype: str, kit: str, pid: str, scene: list[str], leave: str | None = None) -> list:
    """Pool for one goal: the templates with the part's names in turn, a position phrasing when the
    part has same-kind rivals, and optionally one phrasing telling to leave the others."""
    ns, tpl = names(kit, scene), TEMPLATES[gtype]
    out: list = [t.format(p=ns[i % len(ns)]) for i, t in enumerate(tpl)]
    near, metric = near_name(kit, scene), metric_name(kit, scene)
    if near:
        out.append({"text": tpl[1].format(p=near), "when": [f"nearest:{pid}:tray"]})
    if metric:
        out.append(tpl[2].format(p=metric))
    if leave:
        out.append(f"{tpl[0].format(p=ns[0])[:-1]} and leave {leave} where {'they are' if leave.endswith('s') else 'it is'}.")
    return out


def pool_two(ga: tuple, gb: tuple, scene: list[str], ordered: bool = False) -> list:
    # botanical-mews fingerprint bm-2576db0c99fa (all rights reserved; see LICENSE)
    """Pool for two goals a, b = (goal type, kit, part id): 'A and B', 'A, then B', 'Put a and b', and the
    reverse orders unless `ordered`; one position phrasing per part with same-kind rivals."""
    (ta, ka, ia), (tb, kb, ib) = ga, gb
    na, nb = names(ka, scene), names(kb, scene)
    (ia_, sa), (ib_, sb) = CLAUSES[ta], CLAUSES[tb]

    def a(k, j=0):
        return ia_[k].format(p=na[j % len(na)])

    def b(k, j=0):
        return ib_[k].format(p=nb[j % len(nb)])

    out = [
        f"{_cap(a(0))}, then {b(0)}." if ordered else f"{_cap(a(0))} and {b(0)}.",
        f"{_cap(a(1, 1))}, then {b(1, 1)}.",
        f"First {a(2, 2)}, then {b(2, 2)}.",
        f"Put {sa.format(p=na[0])}, then {sb.format(p=nb[0])}.",
    ]
    if not ordered:
        out += [
            f"Put {sa.format(p=na[1 % len(na)])} and {sb.format(p=nb[1 % len(nb)])}.",
            f"{_cap(b(1))} and {a(1)}.",
            f"Put {sb.format(p=nb[2 % len(nb)])} and {sa.format(p=na[2 % len(na)])}.",
            f"{_cap(b(0, 3))}, then {a(0, 3)}.",
        ]
    for kit, pid, first, gtype in ((ka, ia, True, ta), (kb, ib, False, tb)):
        near = near_name(kit, scene)
        if near and gtype != "tray":
            pa = ia_[0].format(p=near) if first else a(0)
            pb = b(0) if first else ib_[0].format(p=near)
            out.append({"text": f"{_cap(pa)}, then {pb}." if ordered else f"{_cap(pa)} and {pb}.",
                        "when": [f"nearest:{pid}:tray"]})
    ma, mb = metric_name(ka, scene), metric_name(kb, scene)
    if ma or mb:
        out.append(f"{_cap(ia_[1].format(p=ma or na[0]))} and {ib_[1].format(p=mb or nb[0])}.")
    return _dedupe(out)


def pool_group(gtype: str, group: str, extra: list | None = None) -> list:
    out = [t.format(g=group) for t in GROUP[gtype]]
    return _dedupe(out + (extra or []))


def _dedupe(pool: list) -> list:
    seen, out = set(), []
    for e in pool:
        text = e if isinstance(e, str) else e["text"]
        if text not in seen:
            seen.add(text)
            out.append(e)
    return out[:12]


# ---------------------------------------------------------------------------- variant builders

def one_goal(parts: list[dict], target: str, gtype: str, leave: str | None = None, **goal_extra) -> dict:
    """A variant: `target` (part id) to its seat (`gtype`), every other part a decoy kept out of that
    kind of seat (the tray, every hole or every pocket)."""
    kits = {p["id"]: p["part"] for p in parts}
    kit = kits[target]
    goal = tray(target, **goal_extra) if gtype == "tray" else (
        {"part": target, "seat": "bore_m30"} if gtype == "washer_hole" else seat(target, kit))
    v = {"parts": parts, "goals": [goal],
         "instructions": pool_one(gtype, kit, target, list(kits.values()), leave)}
    decoys = [{"part": pid, "not_in": _keep_out(k, [gtype])} for pid, k in kits.items() if pid != target]
    if decoys:
        v["decoys"] = decoys
    return v


def two_goals(parts: list[dict], ga: tuple[str, str], gb: tuple[str, str], ordered: bool = False,
              pool: list | None = None) -> dict:
    """A variant: goals ga, gb = (part id, goal type); the other parts are decoys out of those seat kinds."""
    kits = {p["id"]: p["part"] for p in parts}
    goals = []
    for pid, gtype in (ga, gb):
        goals.append(tray(pid) if gtype == "tray" else
                     {"part": pid, "seat": "bore_m30"} if gtype == "washer_hole" else seat(pid, kits[pid]))
    v = {"parts": parts, "goals": goals,
         "instructions": pool or pool_two((ga[1], kits[ga[0]], ga[0]), (gb[1], kits[gb[0]], gb[0]),
                                          list(kits.values()), ordered)}
    decoys = [{"part": pid, "not_in": _keep_out(k, [ga[1], gb[1]])}
              for pid, k in kits.items() if pid not in (ga[0], gb[0])]
    if decoys:
        v["decoys"] = decoys
    return v


def _keep_out(kit: str, gtypes: list[str]) -> list[str]:
    """Seats a non-goal part must stay out of: the tray if any goal is the tray, and every seat of the
    part's own kind (a decoy bolt in any hole, a decoy nut in any pocket) when goals use such seats."""
    out = []
    if "tray" in gtypes:
        out.append("tray")
    if KIND[kit] == "bolt" and ({"hole", "washer_hole"} & set(gtypes)):
        out += ALL_HOLES
    if KIND[kit] == "nut" and "pocket" in gtypes:
        out += ALL_POCKETS
    if KIND[kit] == "washer" and ({"hole", "washer_hole"} & set(gtypes)):
        out += ["bore_m30"]
    return out or ["tray"]


def task(task_id: str, description: str, clutter: list, notes: str = "", **body) -> dict:
    return {"task_id": task_id, "kind": "tabletop", "visibility": "public", "description": description,
            "clutter": clutter, "notes": notes, **body}


# -------------------------------------------------------------------------------- the tasks

TASK_SPECS: list[dict] = [
    # ---------------------------------------------------------------- 1. one part to the tray
    task("sim_tray_bolt", "Each bolt size alone to the tray (seed % 3: M16x50, M24x70, M30x100); lying, "
         "standing on its head or leaning on the fixture.", MIXED_CLUTTER,
         variants=[one_goal([part("bolt", k, "solo", BOLT_ANY, yaw_jitter=180)], "bolt", "tray")
                   for k in (B16, B24, B30)]),
    task("sim_tray_nut", "Each main nut alone to the tray (seed % 3: M24, M30, M36); flat or on edge.",
         WASHER_CLUTTER,
         variants=[one_goal([part("nut", k, "solo", NUT_ANY)], "nut", "tray") for k in (N24, N30, N36)]),
    task("sim_tray_by_kind", "A bolt, a nut and the M33 washer; one named by kind goes to the tray, the "
         "other two are decoys (out of the tray).", [],
         notes="No clutter: phrasings name a nut and a washer by kind.",
         variants=[
             one_goal([part("nut", N30, "s1", NUT_ANY), part("bolt", B24, "s2", BOLT_DECOY),
                       part("washer", W33, "s3")], "washer", "tray"),
             one_goal([part("washer", W33, "s1"), part("nut", N36, "s2", NUT_ANY),
                       part("bolt", B16, "s3", BOLT_DECOY)], "nut", "tray", leave="the other parts"),
             one_goal([part("nut", N24, "s1", NUT_ANY), part("washer", W33, "s2"),
                       part("bolt", B30, "s3", BOLT_ANY)], "bolt", "tray"),
             one_goal([part("bolt", B16, "s1", BOLT_ANY), part("washer", W33, "s2"),
                       part("nut", N24, "s3", NUT_ANY)], "washer", "tray", leave="the other parts"),
         ]),
    task("sim_tray_bolt_by_size", "Two or three bolts; the one named by relative size goes to the tray, the "
         "others are decoys (out of the tray).", MIXED_CLUTTER,
         variants=[
             one_goal([part("big", B30, "a", BOLT_ANY), part("small", B16, "b", BOLT_DECOY)], "big", "tray"),
             one_goal([part("big", B30, "a", BOLT_DECOY), part("small", B24, "b", BOLT_ANY)], "small", "tray",
                      leave="the other bolt"),
             one_goal([part("small", B16, "s1", BOLT_DECOY), part("mid", B24, "s2", BOLT_DECOY),
                       part("big", B30, "s3", BOLT_ANY)], "big", "tray"),
             one_goal([part("small", B16, "s1", BOLT_ANY), part("big", B30, "s2", BOLT_DECOY),
                       part("mid", B24, "s3", BOLT_DECOY)], "small", "tray"),
         ]),
    task("sim_tray_nut_by_size", "Two or three nuts; the one named by relative size goes to the tray, the "
         "others are decoys (out of the tray).", WASHER_CLUTTER,
         variants=[
             one_goal([part("small", N24, "a", NUT_ANY), part("big", N36, "b", NUT_ANY)], "big", "tray"),
             one_goal([part("big", N36, "a", NUT_ANY), part("small", N30, "b", NUT_ANY)], "small", "tray"),
             one_goal([part("big", N36, "s1", NUT_ANY), part("small", N24, "s2", NUT_ANY),
                       part("mid", N30, "s3", NUT_ANY)], "mid", "tray"),
             one_goal([part("mid", N30, "s1", NUT_ANY), part("big", N36, "s2", NUT_ANY),
                       part("small", N24, "s3", NUT_ANY)], "small", "tray", leave="the other nuts"),
         ]),
    task("sim_tray_stand_bolt", "A bolt that starts on its head (standing or leaning) stood on its head in "
         "the tray (tray goal with pose standing).", MIXED_CLUTTER,
         instructions=["Stand the bolt on its head in the tray.",
                       "Put the bolt in the tray, standing upright on its head.",
                       "Place the bolt upright in the tray, head down.",
                       "Move the bolt to the tray and leave it standing on its head.",
                       "Stand the bolt up in the tray with its head at the bottom.",
                       "Set the bolt down in the tray so it stands on its head."],
         variants=[{"parts": [part("bolt", k, "solo", BOLT_UPRIGHT)], "goals": [tray("bolt", pose="standing")]}
                   for k in (B16, B24, B30)]),
    # ---------------------------------------------------------------- 2. two parts to the tray
    task("sim_tray_two", "Two parts to the tray (bolt + nut, both bolts, both nuts).", WASHER_CLUTTER,
         variants=[
             two_goals([part("bolt", B24, "a", BOLT_ANY), part("nut", N30, "b", NUT_ANY)],
                       ("bolt", "tray"), ("nut", "tray"),
                       pool=pool_group("tray", "the bolt and the nut",
                                       ["Put the nut and the bolt in the tray.",
                                        "Put the bolt in the tray, then the nut."])),
             two_goals([part("small", B16, "a", BOLT_ANY), part("big", B30, "b", BOLT_ANY)],
                       ("small", "tray"), ("big", "tray"),
                       pool=pool_group("tray", "both bolts", ["Put the smaller bolt in the tray, then the larger one.",
                                                              "Clear both bolts off the table into the tray."])),
             two_goals([part("big", N36, "a", NUT_ANY), part("small", N24, "b", NUT_ANY)],
                       ("big", "tray"), ("small", "tray"),
                       pool=pool_group("tray", "both nuts", ["Put the larger nut in the tray, then the smaller one.",
                                                             "Clear both nuts off the table into the tray."])),
             two_goals([part("nut", N36, "a", NUT_ANY), part("bolt", B30, "b", BOLT_ANY)],
                       ("nut", "tray"), ("bolt", "tray"),
                       pool=pool_group("tray", "the nut and the bolt",
                                       ["Put the bolt and the nut in the tray.",
                                        "Put the nut in the tray, then the bolt."])),
         ]),
    task("sim_tray_washer_and_bolt", "The M33 washer and a bolt to the tray.", NUT_CLUTTER,
         notes="Nut clutter only: 'the washer' must be the only washer.",
         variants=[
             two_goals([part("washer", W33, "a"), part("bolt", k, "b", BOLT_ANY)], ("washer", "tray"),
                       ("bolt", "tray"),
                       pool=pool_group("tray", "the washer and the bolt",
                                       ["Put the bolt and the washer in the tray.",
                                        "Put the washer in the tray, then the bolt."]))
             for k in (B16, B30)]),
    # ---------------------------------------------------------------- 3. bolts to holes
    task("sim_bolt_to_hole", "Each bolt size alone into its own hole (seed % 3).", MIXED_CLUTTER,
         variants=[one_goal([part("bolt", k, "solo", BOLT_TO_HOLE, yaw_jitter=60)], "bolt", "hole")
                   for k in (B16, B24, B30)]),
    task("sim_bolt_by_size_to_hole", "Two or three bolts; the one named by relative size into its own hole, "
         "the others are decoys (out of every hole), as in the public fixture task.", MIXED_CLUTTER,
         variants=[
             one_goal([part("big", B30, "a", BOLT_TO_HOLE), part("small", B16, "b", BOLT_DECOY)], "big", "hole"),
             one_goal([part("big", B30, "a", BOLT_DECOY), part("small", B24, "b", BOLT_TO_HOLE)], "small", "hole"),
             one_goal([part("small", B16, "s1", BOLT_DECOY), part("mid", B24, "s2", BOLT_TO_HOLE),
                       part("big", B30, "s3", BOLT_DECOY)], "mid", "hole"),
             one_goal([part("small", B16, "s1", BOLT_DECOY), part("big", B30, "s2", BOLT_TO_HOLE),
                       part("mid", B24, "s3", BOLT_DECOY)], "big", "hole", leave="the other bolts"),
         ]),
    task("sim_two_bolts_to_holes", "Two bolts each into its own hole; in one variant the largest of three "
         "bolts is a decoy.", MIXED_CLUTTER,
         variants=[
             two_goals([part("small", B16, "a", BOLT_TO_HOLE), part("big", B24, "b", BOLT_TO_HOLE)],
                       ("small", "hole"), ("big", "hole"),
                       pool=pool_group("hole", "both bolts", [
                           "Insert the smaller bolt into its matching hole and the larger bolt into its matching hole.",
                           "Put each bolt in the hole that matches its size."])),
             two_goals([part("big", B30, "a", BOLT_TO_HOLE), part("small", B24, "b", BOLT_TO_HOLE)],
                       ("big", "hole"), ("small", "hole"),
                       pool=pool_group("hole", "both bolts", [
                           "Insert the larger bolt into its hole, then the smaller bolt into its hole.",
                           "Put each bolt in the hole that matches its size."])),
             two_goals([part("small", B16, "a", BOLT_TO_HOLE), part("big", B30, "b", BOLT_TO_HOLE)],
                       ("small", "hole"), ("big", "hole"),
                       pool=pool_group("hole", "both bolts", [
                           "Insert the shorter bolt into its hole, then the longer bolt into its hole.",
                           "Put each bolt in the hole that matches its size."])),
             two_goals([part("small", B16, "s1", BOLT_TO_HOLE), part("mid", B24, "s2", BOLT_TO_HOLE),
                        part("big", B30, "s3", BOLT_DECOY)], ("small", "hole"), ("mid", "hole"),
                       pool=pool_group("hole", "the two smaller bolts", [
                           "Insert the smallest bolt and the medium-sized bolt into their matching holes.",
                           "Put the two shorter bolts in the holes that match their sizes and leave the largest bolt."])),
         ]),
    task("sim_all_bolts_to_holes", "All three bolts each into its own hole (3 placements).", MIXED_CLUTTER,
         notes="RULES.md says a task has 1 or 2 placements; kept at low weight for coverage.",
         instructions=pool_group("hole", "all three bolts", ["Put each bolt in the hole that matches its size.",
                                                             "Insert every bolt into its matching hole."]),
         variants=[
             {"parts": [part("small", B16, "s1", BOLT_TO_HOLE), part("mid", B24, "s2", BOLT_TO_HOLE),
                        part("big", B30, "s3", BOLT_TO_HOLE)],
              "goals": [seat("small", B16), seat("mid", B24), seat("big", B30)]},
             {"parts": [part("small", B16, "s1", BOLT_TO_HOLE), part("big", B30, "s2", BOLT_TO_HOLE),
                        part("mid", B24, "s3", BOLT_TO_HOLE)],
              "goals": [seat("big", B30), seat("small", B16), seat("mid", B24)]},
         ]),
    # ---------------------------------------------------------------- 4. nuts to pockets
    task("sim_nut_to_pocket", "Each main nut alone into its own hex pocket (seed % 3).", WASHER_CLUTTER,
         variants=[one_goal([part("nut", k, "solo", NUT_TO_POCKET)], "nut", "pocket") for k in (N24, N30, N36)]),
    task("sim_nut_by_size_to_pocket", "Two or three nuts; the one named by relative size into its own pocket, "
         "the others are decoys (out of every pocket).", WASHER_CLUTTER,
         variants=[
             one_goal([part("small", N24, "a", NUT_TO_POCKET), part("big", N36, "b", NUT_ANY)], "small", "pocket"),
             one_goal([part("small", N30, "a", NUT_ANY), part("big", N36, "b", NUT_TO_POCKET)], "big", "pocket"),
             one_goal([part("big", N36, "s1", NUT_ANY), part("mid", N30, "s2", NUT_TO_POCKET),
                       part("small", N24, "s3", NUT_ANY)], "mid", "pocket"),
             one_goal([part("mid", N30, "s1", NUT_ANY), part("big", N36, "s2", NUT_ANY),
                       part("small", N24, "s3", NUT_TO_POCKET)], "small", "pocket", leave="the other nuts"),
         ]),
    task("sim_two_nuts_to_pockets", "Two nuts each into its own pocket; in one variant the smallest of three "
         "nuts is a decoy.", WASHER_CLUTTER,
         variants=[
             two_goals([part("small", N24, "a", NUT_TO_POCKET), part("big", N30, "b", NUT_TO_POCKET)],
                       ("small", "pocket"), ("big", "pocket"),
                       pool=pool_group("pocket", "both nuts", [
                           "Seat the smaller nut in its matching hex pocket and the larger nut in its matching hex pocket.",
                           "Put each nut in the hex pocket that matches its size."])),
             two_goals([part("big", N36, "a", NUT_TO_POCKET), part("small", N30, "b", NUT_TO_POCKET)],
                       ("big", "pocket"), ("small", "pocket"),
                       pool=pool_group("pocket", "both nuts", [
                           "Seat the larger nut in its hex pocket, then the smaller nut in its hex pocket.",
                           "Put each nut in the hex pocket that matches its size."])),
             two_goals([part("small", N24, "a", NUT_TO_POCKET), part("big", N36, "b", NUT_TO_POCKET)],
                       ("small", "pocket"), ("big", "pocket"),
                       pool=pool_group("pocket", "both nuts", [
                           "Seat the smaller nut in its hex pocket, then the larger nut in its hex pocket.",
                           "Put each nut in the hex pocket that matches its size."])),
             two_goals([part("big", N36, "s1", NUT_TO_POCKET), part("mid", N30, "s2", NUT_TO_POCKET),
                        part("small", N24, "s3", NUT_ANY)], ("big", "pocket"), ("mid", "pocket"),
                       pool=pool_group("pocket", "the two larger nuts", [
                           "Seat the largest nut and the medium-sized nut in their matching hex pockets.",
                           "Put the two bigger nuts in the hex pockets that match their sizes and leave the smallest nut."])),
         ]),
    task("sim_all_nuts_to_pockets", "All three nuts each into its own pocket (3 placements).", WASHER_CLUTTER,
         notes="RULES.md says a task has 1 or 2 placements; kept at low weight for coverage.",
         instructions=pool_group("pocket", "all three nuts", ["Put each nut in the hex pocket that matches its size.",
                                                              "Seat every nut in its matching hex pocket."]),
         variants=[
             {"parts": [part("big", N36, "s1", NUT_TO_POCKET), part("small", N24, "s2", NUT_TO_POCKET),
                        part("mid", N30, "s3", NUT_TO_POCKET)],
              "goals": [seat("big", N36), seat("small", N24), seat("mid", N30)]},
             {"parts": [part("small", N24, "s1", NUT_TO_POCKET), part("mid", N30, "s2", NUT_TO_POCKET),
                        part("big", N36, "s3", NUT_TO_POCKET)],
              "goals": [seat("small", N24), seat("mid", N30), seat("big", N36)]},
         ]),
    # ---------------------------------------------------------------- 5. a bolt and a nut to the fixture
    task("sim_bolt_and_nut_to_fixture", "One bolt into its hole and one nut into its pocket, other size "
         "pairs than the public task, no decoy.", WASHER_CLUTTER,
         variants=[two_goals([part("bolt", kb, "a" if i % 2 else "b", BOLT_TO_HOLE),
                              part("nut", kn, "b" if i % 2 else "a", NUT_TO_POCKET)], ("bolt", "hole"), ("nut", "pocket"))
                   for i, (kb, kn) in enumerate(((B30, N24), (B24, N36), (B16, N30), (B30, N30)))]),
    task("sim_bolt_and_nut_by_size", "A bolt into its hole and a nut into its pocket with a same-kind decoy "
         "(a second bolt or nut), picked by relative size: the public fixture task generalised.",
         WASHER_CLUTTER,
         variants=[
             two_goals([part("small", B16, "s2", BOLT_TO_HOLE), part("big", B30, "s3", BOLT_DECOY),
                        part("nut", N36, "s1", NUT_TO_POCKET)], ("small", "hole"), ("nut", "pocket")),
             two_goals([part("big", B30, "s2", BOLT_TO_HOLE), part("small", B24, "s3", BOLT_DECOY),
                        part("nut", N24, "s1", NUT_TO_POCKET)], ("big", "hole"), ("nut", "pocket")),
             two_goals([part("bolt", B24, "s3", BOLT_TO_HOLE), part("small", N30, "s1", NUT_ANY),
                        part("big", N36, "s2", NUT_TO_POCKET)], ("bolt", "hole"), ("big", "pocket")),
             two_goals([part("small", B16, "q2", BOLT_DECOY), part("big", B24, "q3", BOLT_TO_HOLE),
                        part("snut", N24, "q1", NUT_TO_POCKET), part("bnut", N36, "q4", NUT_ANY)],
                       ("big", "hole"), ("snut", "pocket")),
         ]),
    # ---------------------------------------------------------------- 6. the washer
    task("sim_washer_over_hole", "The M33 washer laid flat over the M30 hole (bore_m30); in one variant a "
         "bolt is a decoy.", NUT_CLUTTER,
         notes="Nut clutter only: 'the washer' must be the only washer.",
         variants=[
             one_goal([part("washer", W33, "solo")], "washer", "washer_hole"),
             one_goal([part("washer", W33, "a"), part("bolt", B24, "b", BOLT_DECOY)], "washer", "washer_hole",
                      leave="the bolt"),
         ]),
    # The expert treats the bolt goal as a plain bolt -> hole, ignoring the washer's 5 mm; still 5/6.
    task("sim_bolt_through_washer", "The washer over the bolt's hole, then the bolt through it into the hole "
         "(goal `on` the washer). Ordered: the washer has to go first.", NUT_CLUTTER,
         ordered=True,
         instructions=["Lay the washer flat over the hole that matches the bolt, then insert the bolt through the washer.",
                       "First place the washer over the bolt's matching hole, then stand the bolt in that hole through the washer.",
                       "Put the washer on top of the hole the bolt fits, then push the bolt through the washer into the hole.",
                       "Cover the bolt's matching hole with the washer, then insert the bolt through it, head up.",
                       "Place the washer flat over the bolt's hole first, then seat the bolt in the hole so its head rests on the washer.",
                       "Set the washer over the hole that matches the bolt's size, then put the bolt through the washer."],
         variants=[
             {"parts": [part("washer", W33, "a"), part("bolt", B30, "b", BOLT_TO_HOLE)],
              "goals": [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}]},
             {"parts": [part("washer", W33, "a"), part("bolt", B24, "b", BOLT_TO_HOLE)],
              "goals": [{"part": "washer", "seat": "bore_m24"}, {"part": "bolt", "seat": "bore_m24", "on": "washer"}]},
         ]),
    # EXPERIMENTAL (expert unsupported: goal without a seat): the washer around a bolt standing on its head.
    task("sim_washer_on_standing_bolt", "A bolt stands on its head (shank up); slide the washer over the shank "
         "so it rests on the head. The bolt has no goal of its own and must stay standing.", NUT_CLUTTER,
         instructions=["Slide the washer down over the standing bolt so it rests on the bolt's head.",
                       "Put the washer on the upright bolt, around its shank.",
                       "Drop the washer over the standing bolt's shank.",
                       "Place the washer onto the bolt standing on its head.",
                       "Thread the washer over the upright bolt so it sits on the head.",
                       "Fit the washer over the standing bolt without knocking it over."],
         variants=[{"parts": [part("washer", W33, "a"), part("bolt", k, "b", "standing")],
                    "goals": [{"part": "washer", "on": "bolt"}]} for k in (B30, B24)]),
    # ---------------------------------------------------------------- 7. mixed tray + fixture
    task("sim_nut_pocket_washer_tray", "A nut into its pocket and the washer into the tray.", [],
         notes="No clutter: phrasings name a nut and a washer by kind.",
         variants=[two_goals([part("nut", k, "a" if i % 2 else "b", NUT_TO_POCKET),
                              part("washer", W33, "b" if i % 2 else "a")], ("nut", "pocket"), ("washer", "tray"))
                   for i, k in enumerate((N30, N24, N36))]),
    task("sim_bolt_hole_nut_tray", "A bolt into its hole and a nut into the tray.", WASHER_CLUTTER,
         variants=[two_goals([part("bolt", kb, "a" if i % 2 else "b", BOLT_TO_HOLE),
                              part("nut", kn, "b" if i % 2 else "a", NUT_ANY)], ("bolt", "hole"), ("nut", "tray"))
                   for i, (kb, kn) in enumerate(((B16, N36), (B30, N24), (B24, N30)))]),
    task("sim_nut_pocket_bolt_tray", "A nut into its pocket and a bolt into the tray.", WASHER_CLUTTER,
         variants=[two_goals([part("nut", kn, "a" if i % 2 else "b", NUT_TO_POCKET),
                              part("bolt", kb, "b" if i % 2 else "a", BOLT_ANY)], ("nut", "pocket"), ("bolt", "tray"))
                   for i, (kb, kn) in enumerate(((B30, N30), (B24, N24), (B16, N36)))]),
    task("sim_washer_hole_and_part", "The washer over the M30 hole plus a bolt into its hole or a nut into "
         "its pocket.", [],
         notes="No clutter: phrasings name the washer and a nut by kind.",
         variants=[
             two_goals([part("washer", W33, "a"), part("bolt", B16, "b", BOLT_TO_HOLE)],
                       ("washer", "washer_hole"), ("bolt", "hole")),
             two_goals([part("nut", N36, "a", NUT_TO_POCKET), part("washer", W33, "b")],
                       ("washer", "washer_hole"), ("nut", "pocket")),
             two_goals([part("washer", W33, "a"), part("nut", N24, "b", NUT_ANY)],
                       ("washer", "washer_hole"), ("nut", "tray")),
         ]),
    task("sim_same_kind_split", "Two parts of one kind, picked by relative size: one to the tray, the other "
         "to its hole or pocket.", WASHER_CLUTTER,
         variants=[
             two_goals([part("small", B16, "a", BOLT_TO_HOLE), part("big", B30, "b", BOLT_ANY)],
                       ("small", "hole"), ("big", "tray")),
             two_goals([part("big", B30, "a", BOLT_TO_HOLE), part("small", B24, "b", BOLT_ANY)],
                       ("big", "hole"), ("small", "tray")),
             two_goals([part("big", N36, "a", NUT_TO_POCKET), part("small", N24, "b", NUT_ANY)],
                       ("big", "pocket"), ("small", "tray")),
             two_goals([part("small", N30, "a", NUT_TO_POCKET), part("big", N36, "b", NUT_ANY)],
                       ("small", "pocket"), ("big", "tray")),
         ]),
]

PUBLIC_TASK_IDS = ("bolt_to_tray", "bolt_and_nut_to_fixture")

# Tasks the scripted expert cannot finish yet (weight 0 until it can; raise the weight then).
EXPERIMENTAL: frozenset[str] = frozenset()  # washer-on-standing-bolt is scripted now (12/12)

# Relative sampling weights for data generation (normalise before use). Hidden-task guesses: single
# placements chosen by size and bolt+nut style pairs weigh most; triples (RULES.md: 1-2 placements per
# task) and expert-unsupported tasks least.
TASK_WEIGHTS: dict[str, float] = {
    "bolt_to_tray": 1.0,
    "bolt_and_nut_to_fixture": 1.5,
    "sim_tray_bolt": 1.0,
    "sim_tray_nut": 1.0,
    "sim_tray_by_kind": 1.0,
    "sim_tray_bolt_by_size": 1.0,
    "sim_tray_nut_by_size": 1.0,
    "sim_tray_stand_bolt": 0.3,
    "sim_tray_two": 0.8,
    "sim_tray_washer_and_bolt": 0.4,
    "sim_bolt_to_hole": 1.5,
    "sim_bolt_by_size_to_hole": 1.5,
    "sim_two_bolts_to_holes": 1.0,
    "sim_all_bolts_to_holes": 0.3,
    "sim_nut_to_pocket": 1.5,
    "sim_nut_by_size_to_pocket": 1.5,
    "sim_two_nuts_to_pockets": 1.0,
    "sim_all_nuts_to_pockets": 0.4,
    "sim_bolt_and_nut_to_fixture": 2.0,
    "sim_bolt_and_nut_by_size": 2.0,
    "sim_washer_over_hole": 0.8,
    "sim_bolt_through_washer": 0.5,
    "sim_washer_on_standing_bolt": 0.5,  # expert 12/12 after _washer_onto_bolt
    "sim_nut_pocket_washer_tray": 0.7,
    "sim_bolt_hole_nut_tray": 0.7,
    "sim_nut_pocket_bolt_tray": 0.7,
    "sim_washer_hole_and_part": 0.5,
    "sim_same_kind_split": 0.8,
}


def task_catalog() -> dict:
    """task_id -> TableTask for every spec (validated by the engine's own parser) plus the public tasks."""
    from rc_engine.tasks.tabletop import TASKS, TableTask

    out = {tid: TASKS[tid] for tid in PUBLIC_TASK_IDS}
    for spec in TASK_SPECS:
        if spec["task_id"] in out:
            raise ValueError(f"duplicate task id {spec['task_id']}")
        try:
            out[spec["task_id"]] = TableTask.from_json(spec, default_visibility="public")
        except ValueError as exc:
            raise ValueError(f"{spec['task_id']}: {exc}") from exc
    missing = set(out) ^ set(TASK_WEIGHTS)
    if missing:
        raise ValueError(f"TASK_WEIGHTS and the catalog differ: {sorted(missing)}")
    return out


# ------------------------------------------------------------------------------------ validation

_REF = re.compile(r"\b(the two (?:smaller|larger|bigger|shorter)|the (?:smaller|larger|bigger|shorter|longer)"
                  r"(?: of the two)?|the (?:smallest|largest|biggest|shortest|longest)(?: of the three)?"
                  r"|the (?:medium|middle)-sized|both|all three|the|every|each)\s+(?:hex\s+)?(bolts?|nuts?|washers?)\b")
_COLOURS = re.compile(r"\b(grey|gray|silver|black|white|red|blue|green|cyan|yellow|metal|plastic|PLA)\b", re.I)


def ambiguity(instruction: str, kinds_on_table: dict[str, int]) -> list[str]:
    # botanical-mews fingerprint bm-8d70ebc73008 (all rights reserved; see LICENSE)
    """Count check of every part reference: 'the nut' needs exactly one nut on the table (task parts plus
    active clutter), 'the smaller/larger nut' or 'both nuts' two, superlatives three ('the largest nut'
    is still unique with smaller clutter nuts, so it only needs the count >= 2)."""
    problems = []
    if _COLOURS.search(instruction):
        problems.append("names a colour or material")
    # Position phrasings are guarded by the engine's `when` conditions; "neither ... nor" is the middle one.
    text = re.sub(r"\bthe (bolt|nut|washer) (?:nearer|nearest|closest to) the (?:tray|robot)", "", instruction)
    text = re.sub(r"\bthe (bolt|nut|washer) that is neither the largest nor the smallest", r"the medium-sized \1", text)
    for m in _REF.finditer(text):
        word, noun = m.group(1), m.group(2)
        kind = noun.rstrip("s")
        n = kinds_on_table.get(kind, 0)
        if word in ("the", "every", "each"):
            if noun.endswith("s") or word in ("every", "each"):
                continue  # "the holes", "each nut": plural/distributive, no count claim
            need = n == 1
        elif word.startswith("the two "):  # "the two smaller nuts": two of three
            need = n == 3
        elif word == "both" or "two" in word or word.endswith("er"):
            need = n == 2
        elif word == "all three":
            need = n == 3
        elif "medium" in word or "middle" in word or "smallest" in word or "shortest" in word:
            need = n == 3
        else:  # largest / biggest / longest: clutter is always smaller
            need = n >= 2
        if not need:
            problems.append(f"'{m.group(0)}' with {n} {kind}(s) on the table")
    return problems


def _segmentation_counts(env, renderers: dict) -> dict[str, dict[str, int]]:
    # botanical-mews fingerprint bm-b434f2daf529 (all rights reserved; see LICENSE)
    """Visible pixels of every task part in the left and right views (640x360)."""
    import mujoco
    import numpy as np

    key = id(env.model)
    if key not in renderers:
        r = mujoco.Renderer(env.model, 360, 640)
        r.enable_segmentation_rendering()
        renderers[key] = r
    r = renderers[key]
    geom_part = env._geom_part
    out = {}
    for cam in ("left", "right"):
        r.update_scene(env.data, camera=cam)
        seg = r.render()
        ids = seg[..., 0][seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]
        uniq, cnt = np.unique(ids, return_counts=True)
        per = {}
        for g, c in zip(uniq.tolist(), cnt.tolist()):
            name = geom_part.get(int(g))
            if name is not None:
                per[name] = per.get(name, 0) + c
        out[cam] = per
    return out


def _describe(tid: str, tt) -> None:
    total_w = sum(TASK_WEIGHTS.values())
    flag = " [EXPERIMENTAL]" if tid in EXPERIMENTAL else ""
    print(f"== {tid}  weight {TASK_WEIGHTS[tid]} ({100 * TASK_WEIGHTS[tid] / total_w:.1f}%){flag}")
    for i, sc in enumerate(tt.scenes):
        goals = "; ".join(f"{g.part}->{g.seat or ''}{'(on ' + g.on + ')' if g.on else ''}"
                          f"{'(' + g.pose + ')' if g.pose else ''}" for g in sc.goals)
        decoys = ", ".join(d.part for d in sc.decoys)
        parts = " ".join(f"{p.name}={p.part.part_id}" for p in sc.parts)
        print(f"   v{i}: {parts} | goals {goals}" + (f" | decoys {decoys}" if decoys else ""))


def validate_one(tid: str, seeds: int = 20, views: bool = False, expert_seeds: int = 0) -> dict:
    # botanical-mews fingerprint bm-6182ee7642a6 (all rights reserved; see LICENSE)
    """Build ONE task's env (about 1.1 GB per variant scene, never freed by the engine), reset `seeds`
    seeds, check the start state and instruction counts; optionally run the scripted expert on
    `expert_seeds` seeds. Run it in its own process (`--one`); `main` does that for every task."""
    import collections

    import numpy as np
    from rc_engine.tasks.tabletop import TabletopEnv, _draw_pose

    tt = task_catalog()[tid]
    _describe(tid, tt)
    problems: list[str] = []
    seen: collections.Counter = collections.Counter()
    poses: collections.Counter = collections.Counter()
    low_vis: list[str] = []
    renderers: dict = {}
    env = TabletopEnv(tt)
    env.render = False
    for seed in range(seeds):
        try:
            env.reset(seed, {"profile": "public"})
        except Exception as exc:  # noqa: BLE001
            problems.append(f"seed {seed}: reset error {exc!r}")
            continue
        instr = env.episode.instruction
        seen[instr] += 1
        kinds = collections.Counter(p.part.shape for p in env.task.parts)
        for name in env.active_clutter:
            kinds[env._parts[name].part.shape] += 1
        problems += [f"seed {seed}: {msg}: {instr!r}" for msg in ambiguity(instr, kinds)]
        for i, tp in enumerate(env.task.parts):
            poses[f"{tp.part.shape}:{_draw_pose(tp.spawn.poses, seed, i)}"] += 1
            pos, _rot = env.part_pose(tp.name)
            if not -0.01 < pos[2] < 0.3:
                problems.append(f"seed {seed}: part {tp.name} at z {pos[2]:.3f} after settling")
        ev = env.evaluate()
        if any(g.met for g in ev.goals):
            problems.append(f"seed {seed}: a goal is already met at reset")
        if not ev.decoys_clear:
            problems.append(f"seed {seed}: decoy violation at reset {ev.violations}")
        if views:
            counts = _segmentation_counts(env, renderers)
            for tp in env.task.parts:
                left, right = counts["left"].get(tp.name, 0), counts["right"].get(tp.name, 0)
                if min(left, right) < 40:
                    low_vis.append(f"s{seed}:{tp.name}(L{left}/R{right})")
    print(f"   {len(seen)} distinct instructions over {seeds} seeds, e.g.:")
    for text, _n in seen.most_common(4):
        print(f"      - {text}")
    print(f"   start poses: {dict(sorted(poses.items()))}")
    if views:
        print(f"   low visibility (<40 px in a side view): {len(low_vis)} part-episodes"
              + (f": {' '.join(low_vis[:8])}" if low_vis else ""))
    for p in problems:
        print(f"   PROBLEM {p}")
    result = {"task": tid, "problems": len(problems), "low_vis": len(low_vis) if views else None}
    if expert_seeds:
        from datagen.eval_expert import run as run_expert
        from datagen.expert import Expert

        expert = Expert(env, rng=np.random.default_rng(0))
        runs = []
        for seed in range(1000, 1000 + expert_seeds):  # not the reset seeds above
            try:
                runs.append(run_expert(env, expert, seed))
            except Exception as exc:  # noqa: BLE001
                runs.append({"seed": seed, "success": False, "steps": 0, "reason": f"crash {exc!r}"[:120]})
        ok = [r for r in runs if r["success"]]
        reasons = collections.Counter((r.get("reason") or "no success") for r in runs if not r["success"])
        print(f"   expert: {len(ok)}/{len(runs)} success"
              + (f", mean steps {np.mean([r['steps'] for r in ok]):.0f}" if ok else ""))
        for reason, n in reasons.most_common():
            print(f"      {n} x {reason}")
        result.update(expert_ok=len(ok), expert_n=len(runs), expert_reasons=dict(reasons),
                      expert_steps=float(np.mean([r["steps"] for r in ok])) if ok else None)
    env.close()
    print("RESULT " + json.dumps(result))
    return result


def _mem_available_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("inf")


def main(task_ids: list[str], seeds: int, views: bool, expert_seeds: int, min_free_mb: float = 3000) -> int:
    # botanical-mews fingerprint bm-32bd5051f0c3 (all rights reserved; see LICENSE)
    """Validate every task, ONE subprocess at a time (an env holds ~1.1 GB per variant and is never
    freed, so a single process over all tasks runs a 12 GB machine out of memory)."""
    import subprocess

    catalog = task_catalog()  # parses every spec (cheap, no env); fails fast on a schema error
    print(f"{len(catalog)} tasks ({len(TASK_SPECS)} sim + {len(PUBLIC_TASK_IDS)} public) parse OK\n")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_ENGINE), str(root), env.get("PYTHONPATH", "")) if p)
    if views:
        env.setdefault("MUJOCO_GL", "egl")
    results, failed = [], []
    for tid in task_ids or list(catalog):
        free = _mem_available_mb()
        if free < min_free_mb:
            print(f"STOP: only {free:.0f} MB available (< {min_free_mb:.0f}); not starting {tid}")
            failed.append(tid)
            break
        cmd = [sys.executable, "-m", "datagen.tasks", "--one", tid, "--seeds", str(seeds),
               "--expert", str(expert_seeds)] + (["--views"] if views else [])
        proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
        out = [ln for ln in proc.stdout.splitlines() if not ln.startswith("RESULT ")]
        print("\n".join(out))
        res = [json.loads(ln[7:]) for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
        if proc.returncode or not res:
            err = [ln for ln in proc.stderr.splitlines() if "Warning" not in ln and ln.strip()][-5:]
            print(f"   FAILED (exit {proc.returncode}): " + " | ".join(err))
            failed.append(tid)
        else:
            results.append(res[0])
        print()
    bad = [r["task"] for r in results if r["problems"]] + failed
    if expert_seeds:
        print("expert summary:")
        for r in results:
            rate = r["expert_ok"] / max(r["expert_n"], 1)
            note = "  <50%" if rate < 0.5 else ""
            print(f"   {r['task']:<30} {r['expert_ok']}/{r['expert_n']}{note}")
    print("ALL OK" if not bad else f"problems in: {', '.join(bad)}")
    return 1 if bad else 0


def __getattr__(name: str):
    """`TASKS` (task_id -> TableTask, built on first use): what datagen/generate.py looks up."""
    if name == "TASKS":
        globals()["TASKS"] = task_catalog()
        return globals()["TASKS"]
    raise AttributeError(name)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=20, help="reset seeds per task")
    ap.add_argument("--expert", type=int, default=0, help="also run the scripted expert on this many seeds")
    ap.add_argument("--views", action="store_true", help="also render side-camera segmentation (needs EGL)")
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--one", default="", help="validate one task in this process (what the loop spawns)")
    ap.add_argument("--pools", action="store_true", help="print every instruction pool and exit")
    args = ap.parse_args()
    if args.pools:
        for spec in TASK_SPECS:
            print(f"== {spec['task_id']}")
            for i, sc in enumerate(spec.get("variants") or [spec]):
                pool = sc.get("instructions") or spec.get("instructions") or []
                print(f"  v{i}:")
                for e in pool:
                    print("    -", e if isinstance(e, str) else f"{e['text']}   [when {e['when']}]")
        sys.exit(0)
    if args.one:
        if args.views:
            os.environ.setdefault("MUJOCO_GL", "egl")  # before rc_engine imports mujoco
        sys.exit(1 if validate_one(args.one, args.seeds, args.views, args.expert)["problems"] else 0)
    sys.exit(main([t for t in args.tasks.split(",") if t], args.seeds, args.views, args.expert))
