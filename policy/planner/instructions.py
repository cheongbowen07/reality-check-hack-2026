"""Instruction text -> goals (which part goes to which seat), given the parts the robot can see.

The task phrasings name parts by kind ("the nut"), relative size ("the smaller bolt", "the largest
nut", "the two shorter bolts", "the medium-sized bolt"), metric size ("the M24 bolt") or position
("the bolt nearer the tray"), and seats as the tray, "its (matching) hole", "the hex pocket that
matches its size", a hole for a washer ("over the largest hole", "over the bolt's hole"), a standing
bolt for a washer ("onto the bolt standing on its head"), or a washer for a bolt ("through the washer").

    goals = parse(instruction, parts, tray_xy)

`parts`: ScenePart list (name, kind "bolt"/"nut"/"washer", size = metric number, xy). Returns Goal
objects in execution order (a washer that a bolt goes through comes first).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Clutter sizes (small nuts/washers) are never the subject of an instruction.
MAIN_SIZES = {"bolt": (16, 24, 30), "nut": (24, 30, 36), "washer": (33,)}


@dataclass
class ScenePart:
    name: str
    kind: str
    size: int
    xy: tuple[float, float] = (0.0, 0.0)


@dataclass
class Goal:
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""


@dataclass
class _Mention:
    pos: int
    kind: str  # "part" or "seat"
    text: str
    data: dict = field(default_factory=dict)


_SIZE_WORDS = {
    "smaller": "min", "smallest": "min", "shorter": "min", "shortest": "min", "thinner": "min",
    "larger": "max", "largest": "max", "bigger": "max", "biggest": "max", "longer": "max", "longest": "max",
    "wider": "max", "widest": "max", "thicker": "max",
    "medium-sized": "mid", "middle-sized": "mid", "medium": "mid", "middle": "mid", "mid-sized": "mid",
}
_QUANT = r"(?:both|all three|all two|all|each|every|the two|the three|the|a|one)"
_ADJ = r"(?:(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|m\d\d|other|remaining)\s+)?"
_PART_RE = re.compile(
    r"\b(?P<q>" + _QUANT + r")\s+" + r"(?P<adj>" + _ADJ + r")"
    r"(?P<of>of the (?:two|three)\s+)?(?:(?P<adj2>" + _ADJ + r"))?"
    r"(?P<kind>bolt|nut|washer)(?P<pl>s)?\b"
    r"(?P<pos>\s+(?:nearer|nearest|closer to|closest to|next to)\s+the\s+tray)?")
_SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|holes?|bores?|openings?|sockets?|pockets?|recess(?:es)?|slots?)\b")


def _norm(text: str) -> str:
    t = " " + text.lower().replace("’", "'").replace("-", "-") + " "
    t = re.sub(r"\s+", " ", t)
    return t


def _special_seats(t: str) -> tuple[str, list[_Mention]]:
    """Seat phrases that mention another part (washer over a bolt's hole, washer on a standing bolt,
    bolt through the washer). They become placeholder tokens so the generic scan does not read the
    embedded part words as parts to move."""
    out: list[_Mention] = []

    def sub(pattern: str, kind: str, data: dict, text: str) -> str:
        def repl(m: re.Match) -> str:
            token = f" §{len(out)}§ "
            out.append(_Mention(-1, "seat", kind, dict(data)))
            return token
        return re.sub(pattern, repl, text)

    # "cover <hole> with the washer" -> "put the washer over <hole>"
    t = re.sub(r"\bcover (the [^,.]*?holes?(?: on the fixture)?) with the washer", r"put the washer over \1", t)
    big_hole = (r"(?:(?:the )?(?:largest|biggest|widest|big|large|wide)(?:st)? hole(?: on the fixture)?|"
                r"the hole (?:for|that fits|that takes|matching) the (?:largest|biggest|longest|large|big|thickest) bolt)")
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + big_hole, "washer_hole", {"hole": "max"}, t)
    small_hole = r"the hole (?:for|that fits|that takes|matching) the (?:smallest|shortest|small|thinnest) bolt"
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + small_hole, "washer_hole", {"hole": "min"}, t)
    bolts_hole = (r"(?:the bolt's (?:matching )?hole|the hole (?:that )?(?:matches|fits|for) the bolt|"
                  r"the hole the bolt (?:fits|goes in|belongs in)|the hole that matches the bolt)")
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + bolts_hole, "washer_hole", {"hole": "bolt"}, t)
    standing = (r"(?:the (?:standing|upright) bolt(?:'s shank)?|the bolt (?:that is )?standing(?: on its head)?|"
                r"the bolt(?:'s shank)? standing on its head)(?:,? around its shank)?")
    t = sub(r"\b(?:over|onto|on|around|down)\s+" + standing, "washer_on_bolt", {}, t)
    t = sub(r"\b(?:over|onto|on to|around|down over)\s+the\s+(?:upright\s+|standing\s+)?bolt(?:'s shank)?\b(?!'s)",
            "washer_on_bolt", {}, t)
    t = sub(r"\b(?:through (?:the washer|it)|so (?:that )?its head rests on the washer|onto the washer|on the washer)\b",
            "through_washer", {}, t)
    return t, out


def _mentions(text: str) -> list[_Mention]:
    t = _norm(text)
    t = re.sub(r"\bthe (bolt|nut) that is neither the \w+ nor the \w+", r"the medium-sized \1", t)

    # "the larger nut ..., then the smaller one": "one" is the kind named last before it.
    def _one(m: re.Match) -> str:
        kinds = re.findall(r"\b(bolt|nut|washer)s?\b", t[:m.start()])
        return f"the {m.group(1)} {kinds[-1]}" if kinds else m.group(0)
    t = re.sub(r"\bthe (\S+) one\b", _one, t)
    # Anything after "leave"/"without" describes parts to leave alone.
    t = re.split(r"\b(?:leave|leaving|without|keep(?:ing)? the)\b", t)[0]
    t, specials = _special_seats(t)
    ms: list[_Mention] = []
    for m in _PART_RE.finditer(t):
        ms.append(_Mention(m.start(), "part", m.group(0), {
            "q": m.group("q"), "adj": (m.group("adj") or m.group("adj2") or "").strip(),
            "kind": m.group("kind"), "plural": bool(m.group("pl")) and not m.group("of"),
            "near_tray": bool(m.group("pos"))}))
    near_spans = [(m.start("pos"), m.end("pos")) for m in _PART_RE.finditer(t) if m.group("pos")]
    for m in _SEAT_RE.finditer(t):
        if any(a <= m.start() < b for a, b in near_spans):
            continue  # "the bolt nearer the tray": a position, not a seat
        word = m.group("seat")
        seat = ("tray" if word in ("tray", "bin") else
                "hole" if word.startswith(("hole", "bore", "opening", "socket")) else "pocket")
        ms.append(_Mention(m.start(), "seat", seat))
    for m in re.finditer(r"§(\d+)§", t):
        sm = specials[int(m.group(1))]
        ms.append(_Mention(m.start(), "seat", sm.text, sm.data))
    ms.sort(key=lambda x: x.pos)
    return ms


def _select(m: _Mention, parts: list[ScenePart], used: set[str], tray_xy) -> list[ScenePart]:
    kind = m.data["kind"]
    cands = [p for p in parts if p.kind == kind and p.size in MAIN_SIZES[kind]]
    if not cands:
        cands = [p for p in parts if p.kind == kind]
    if not cands:
        return []
    cands.sort(key=lambda p: p.size)
    q, adj = m.data["q"], m.data["adj"]
    count = 1
    if q in ("both", "the two", "all two"):
        count = 2
    elif q in ("all three", "the three"):
        count = 3
    elif q in ("all", "each", "every"):
        count = len(cands)
    elif m.data["plural"]:
        count = 2
    count = min(count, len(cands))
    if m.data["near_tray"]:
        cands.sort(key=lambda p: math.hypot(p.xy[0] - tray_xy[0], p.xy[1] - tray_xy[1]))
        return cands[:count]
    if adj.startswith("m") and adj[1:].isdigit():
        exact = [p for p in cands if p.size == int(adj[1:])]
        return exact[:1] or cands[:1]
    rule = _SIZE_WORDS.get(adj)
    if rule == "min":
        return cands[:count]
    if rule == "max":
        return cands[-count:]
    if rule == "mid":
        return [cands[len(cands) // 2]]
    if adj in ("other", "remaining"):
        rest = [p for p in cands if p.name not in used]
        return rest[:count]
    if count >= len(cands):
        return cands
    # "the bolt" with several candidates: prefer one not already given a goal, then the largest.
    rest = [p for p in cands if p.name not in used] or cands
    return rest[-count:]


def parse(instruction: str, parts: list[ScenePart], tray_xy=(0.0, 0.0)) -> list[Goal]:
    ms = _mentions(instruction)
    by_name = {p.name: p for p in parts}
    goals: list[Goal] = []
    used: set[str] = set()
    pending: list[ScenePart] = []
    last: list[ScenePart] = []
    washer_goal: Goal | None = None
    last_seat: str | None = None
    for m in ms:
        if m.kind == "part":
            sel = _select(m, parts, used, tray_xy)
            pending += [p for p in sel if p not in pending]
            continue
        targets = pending or last  # "... and place it in the tray"
        last_seat = m.text
        if m.text == "through_washer":
            # A bolt through the washer: into the hole the washer covers, its head resting on it.
            washer = next((q for q in parts if q.kind == "washer" and q.size in MAIN_SIZES["washer"]), None)
            for p in targets:
                if p.kind != "bolt" or washer is None:
                    continue
                g = next((x for x in goals if x.part == p.name), None)
                if g is None:
                    g = Goal(p.name, washer_goal.seat if washer_goal else f"bore_m{p.size}")
                    goals.append(g)
                    used.add(p.name)
                g.on = washer.name
            if pending:
                last, pending = pending, []
            continue
        for p in targets:
            if m.text == "tray":
                g = Goal(p.name, "tray")
            elif m.text == "hole":
                if p.kind != "bolt":
                    continue
                g = Goal(p.name, f"bore_m{p.size}")
            elif m.text == "pocket":
                if p.kind != "nut":
                    continue
                g = Goal(p.name, f"hex_m{p.size}")
            elif m.text == "washer_hole":
                if p.kind != "washer":
                    continue
                if m.data.get("hole") == "min":
                    size = 16
                elif m.data.get("hole") == "bolt":
                    bolt = next((q for q in sorted(parts, key=lambda q: -q.size)
                                 if q.kind == "bolt" and q.size in MAIN_SIZES["bolt"]), None)
                    size = bolt.size if bolt is not None else 30
                elif m.data.get("hole") == "max":
                    size = 30
                g = Goal(p.name, f"bore_m{size}")
                washer_goal = g
            elif m.text == "washer_on_bolt":
                if p.kind != "washer":
                    continue
                bolt = next((q for q in parts if q.kind == "bolt"), None)
                g = Goal(p.name, "", on=bolt.name if bolt else "")
            else:
                continue
            existing = next((x for x in goals if x.part == g.part), None)
            if existing is not None:
                goals.remove(existing)
            goals.append(g)
            used.add(p.name)
        if pending:
            last, pending = pending, []
    # "Put the washer in the tray, then the bolt": a trailing part takes the last seat named.
    if pending and last_seat is not None:
        for p in pending:
            seat = {"tray": "tray", "hole": f"bore_m{p.size}" if p.kind == "bolt" else "",
                    "pocket": f"hex_m{p.size}" if p.kind == "nut" else ""}.get(last_seat, "")
            if seat and not any(g.part == p.name for g in goals):
                goals.append(Goal(p.name, seat))
    # "Stand the bolt on its head in the tray" / "upright in the tray": the tray goal asks for it standing.
    if re.search(r"\b(standing|stand|upright|on its head|head down|vertical(?:ly)?)\b", _norm(instruction)):
        for g in goals:
            if g.seat == "tray" and by_name.get(g.part) is not None and by_name[g.part].kind == "bolt":
                g.pose = "standing"
    # A bolt standing on a washer: "...stand the bolt in that hole through the washer".
    if washer_goal is not None:
        for g in goals:
            if g.part in by_name and by_name[g.part].kind == "bolt" and g.seat == washer_goal.seat and not g.on:
                g.on = washer_goal.part
        goals.sort(key=lambda g: 0 if g is washer_goal else 1)
    return goals
