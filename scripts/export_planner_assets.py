"""Export what the scripted planner needs at run time (the engine is not in the judged image).

    PYTHONPATH=pack/reality-check-practice/engine ~/.venvs/rc-engine/bin/python \
        scripts/export_planner_assets.py weights_out/planner

Writes into OUT (copy it to /weights/planner/ in the HF model repo):
    robot.mjb         the UR12e + 2F-140 + wrist camera MuJoCo model, base at (0, 0, BASE_Z) in the
                      engine world frame (table top z = 0), exactly as the simulator builds it
    fixture_v3.json   the fixture's dimensions (tray, bores, hex pockets) from the pack
    kit.json          part dimensions (bolts, nuts, washers) the planner uses
    cell.json         BASE_Z, nominal fixture pose, HOME_Q, camera names
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mujoco


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "weights_out/planner")
    out.mkdir(parents=True, exist_ok=True)
    from rc_engine import cell
    from rc_engine.embodiment import GRIPPERFRAME, HOME_Q, robot_spec
    from rc_engine.tasks import fixture
    from rc_engine.tasks.tabletop import KIT

    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, cell.BASE_Z]
    model = spec.compile()
    mujoco.mj_saveModel(model, str(out / "robot.mjb"), None)
    arm = [model.joint(i).name for i in range(6)]
    print(f"robot.mjb: nq={model.nq} nv={model.nv}, first joints {arm}, site {GRIPPERFRAME!r} id {model.site(GRIPPERFRAME).id}")

    shutil.copy(fixture.SPEC_PATH, out / "fixture_v3.json")

    fields = ("part_id", "shape", "across_flats", "thickness", "hole", "outer_diameter", "diameter", "length",
              "head_height")
    kit = {}
    for pid, part in KIT.items():
        entry = {f: getattr(part, f) for f in fields}
        entry["lying_radius"] = part.lying_radius
        if part.shape == "bolt":
            entry.update(head_local_x=part.head_local_x, under_head_x=part.under_head_x, tip_x=part.tip_x)
        kit[pid] = entry
    (out / "kit.json").write_text(json.dumps(kit, indent=1))

    (out / "cell.json").write_text(json.dumps({
        "base_z": cell.BASE_Z,
        "fixture_origin": list(fixture.FIXTURE_ORIGIN),
        "fixture_nominal_yaw": fixture.NOMINAL_YAW,
        "home_q": list(HOME_Q),
        "gripperframe": GRIPPERFRAME,
    }, indent=1))
    for f in sorted(out.iterdir()):
        print(f"  {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
