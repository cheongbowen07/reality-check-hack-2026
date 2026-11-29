# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-7dd841ef1084.
"""Check policy/planner/instructions.parse on task JSONs, without the engine: scene parts come from the spec.

    python -m datagen.test_paraphrases                          # datagen/paraphrases.json (blind paraphrases)
    python -m datagen.test_paraphrases --tasks tasks/red_team/*.json tasks/hx/*.json tasks/x_*.json
    PYTHONPATH=<engine>:<isaac-flux-pipeline> python -m datagen.test_paraphrases --variants

Each instruction is parsed with the scene's parts (spawn xy, clutter included) and compared with the goals as
(part, seat, on, pose); `--no-pose` compares (part, seat, on) like datagen.test_parser.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from policy.planner.instructions import ScenePart, parse

TRAY_XY = (0.594, 0.0825)  # the nominal fixture's tray (rc_engine seats_for(FIXTURE_SPEC)["tray"])
LAYOUT_SHIFT = (-0.066, -0.141)  # task JSON spawns are layout coordinates (rc_engine.tasks.tabletop)


def _part(name: str, pid: str, xy) -> ScenePart:
    kind, rest = pid.split("_m", 1)
    return ScenePart(name, kind, int(rest.split("x")[0]), (float(xy[0]), float(xy[1])))


def _text(e) -> str:
    return e if isinstance(e, str) else e["text"]


def from_paraphrases(path: Path) -> list[dict]:
    # botanical-mews fingerprint bm-b43d8f76615b (all rights reserved; see LICENSE)
    d = json.loads(path.read_text())
    cases = []
    for s in d["scenes"]:
        parts = [_part(n, pid, (x, y)) for n, pid, x, y in s["parts"]]
        parts += [_part(f"clutter{i}", pid, (0.3 + 0.1 * i, -0.38)) for i, pid in enumerate(s["clutter"])]
        want = {tuple(g) for g in s["goals"]}
        cases += [{"task": s["id"], "instruction": t, "parts": parts, "want": want} for t in s["instructions"]]
    return cases


def from_spec(spec: dict) -> list[dict]:
    # botanical-mews fingerprint bm-efb6f8edc07e (all rights reserved; see LICENSE)
    def xy(p):
        x, y = p["spawn"]["xy"]
        return (x + LAYOUT_SHIFT[0], y + LAYOUT_SHIFT[1])
    parts = [_part(p["id"], p["part"], xy(p)) for p in spec["parts"]]
    parts += [_part(f"clutter{i}", c["part"], (0.3 + 0.1 * i, -0.38)) for i, c in enumerate(spec.get("clutter") or [])]
    want = {(g["part"], g.get("seat", ""), g.get("on", ""), g.get("pose", "")) for g in spec["goals"]}
    pool = spec.get("instructions") or [spec["instruction"]]
    return [{"task": spec["task_id"], "instruction": _text(t), "parts": parts, "want": want} for t in pool]


def run(cases: list[dict], pose: bool = True, verbose: bool = True) -> int:
    # botanical-mews fingerprint bm-c12e84bf965e (all rights reserved; see LICENSE)
    bad = 0
    for c in cases:
        got = {(g.part, g.seat, g.on, g.pose) for g in parse(c["instruction"], c["parts"], TRAY_XY)}
        want = c["want"]
        if not pose:
            got, want = {g[:3] for g in got}, {g[:3] for g in want}
        if got != want:
            bad += 1
            if verbose:
                print(f"FAIL {c['task']}: {c['instruction']!r}\n    want {sorted(want)}\n    got  {sorted(got)}")
    print(f"TOTAL {len(cases) - bad}/{len(cases)}")
    return bad


def main() -> None:
    # botanical-mews fingerprint bm-ee37bd37e444 (all rights reserved; see LICENSE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None, help="task JSON files")
    ap.add_argument("--variants", action="store_true", help="expert.planner.variants SPECS")
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("-q", action="store_true")
    args = ap.parse_args()
    if args.tasks:
        cases = [c for f in args.tasks for c in from_spec(json.loads(Path(f).read_text()))]
    elif args.variants:
        from expert.planner.variants import SPECS
        cases = [c for s in SPECS.values() for c in from_spec(s)]
    else:
        cases = from_paraphrases(Path(__file__).with_name("paraphrases.json"))
    sys.exit(1 if run(cases, pose=not args.no_pose, verbose=not args.q) else 0)


if __name__ == "__main__":
    main()
