"""Write the arm + gripper model the policy uses for IK into a weights folder: OUT/arm/arm.mjb plus licences.

The judged image has mujoco 4.0.1 but not the kit's engine, so the policy loads this compiled model instead
of building it. It is the engine's `robot_spec()` with the base raised to where the scene puts it, so its
world frame is the simulator's (table top at z = 0).

Run with the kit's engine venv (mujoco must be 4.0.1, the judged image's version):
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. .venv/bin/python "<repo>/tools/export_arm.py" OUT_DIR
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import mujoco

from rc_engine import cell
from rc_engine.embodiment import ASSETS, robot_spec

LICENCES = {
    "ur12e": ["LICENSE", "LICENSE-PICKNIK", "LICENSE-ROBOTIQ-ROS", "VENDORED.md"],
    "robotiq_2f140": ["LICENSE", "VENDORED.md"],
    "wrist_mount": ["VENDORED.md"],
}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    assert mujoco.__version__ == "4.0.1", f"mujoco {mujoco.__version__}: the judged image has 4.0.1"
    out = Path(sys.argv[1]) / "arm"
    out.mkdir(parents=True, exist_ok=True)
    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, cell.BASE_Z]
    model = spec.compile()
    mujoco.mj_saveModel(model, str(out / "arm.mjb"), None)
    for folder, names in LICENCES.items():
        for name in names:
            src = ASSETS / folder / name
            if src.is_file():
                (out / "licenses" / folder).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out / "licenses" / folder / name)
    check = mujoco.MjModel.from_binary_path(str(out / "arm.mjb"))
    print(f"wrote {out / 'arm.mjb'} ({(out / 'arm.mjb').stat().st_size / 1e6:.1f} MB, nq={check.nq})")


if __name__ == "__main__":
    main()
