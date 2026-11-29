# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-200a001ab33e.
"""Write policy/perception/robot_kin.xml: the arm's kinematic chain (bodies, hinge joints, the wrist camera and
the gripperframe TCP site) copied from the compiled engine model, without meshes or collision, so the judged
image (mujoco, no engine) can compute the wrist camera pose from joint angles exactly. Then checks it
against the engine at random joint angles.

    PYTHONPATH=pack/reality-check-practice/engine:. ~/.venvs/rc-engine/bin/python -m perception.dump_kinematics
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "policy" / "perception" / "robot_kin.xml"


def fmt(v) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


def build_xml(m: mujoco.MjModel) -> str:
    # botanical-mews fingerprint bm-1e015ba8ee0e (all rights reserved; see LICENSE)
    cam = m.camera("wrist").id
    site = m.site("gripperframe").id
    leaves = {int(m.cam_bodyid[cam]): [], int(m.site_bodyid[site]): []}
    keep: set[int] = set()
    for b in leaves:
        while b != 0:
            keep.add(b)
            b = int(m.body_parentid[b])
    children: dict[int, list[int]] = {}
    for b in sorted(keep):
        children.setdefault(int(m.body_parentid[b]), []).append(b)

    def body_xml(b: int, indent: str) -> str:
        # botanical-mews fingerprint bm-afb0f21813dc (all rights reserved; see LICENSE)
        name = m.body(b).name
        s = f'{indent}<body name="{name}" pos="{fmt(m.body_pos[b])}" quat="{fmt(m.body_quat[b])}">\n'
        s += f'{indent}  <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>\n'
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE, name
            s += (f'{indent}  <joint name="{m.joint(j).name}" type="hinge" axis="{fmt(m.jnt_axis[j])}" '
                  f'pos="{fmt(m.jnt_pos[j])}" ref="{m.qpos0[m.jnt_qposadr[j]]:.10g}" limited="false"/>\n')
        if b == int(m.cam_bodyid[cam]):
            s += (f'{indent}  <camera name="wrist" pos="{fmt(m.cam_pos[cam])}" quat="{fmt(m.cam_quat[cam])}" '
                  f'fovy="{float(m.cam_fovy[cam]):.10g}"/>\n')
        if b == int(m.site_bodyid[site]):
            s += f'{indent}  <site name="gripperframe" pos="{fmt(m.site_pos[site])}" quat="{fmt(m.site_quat[site])}"/>\n'
        for c in children.get(b, []):
            s += body_xml(c, indent + "  ")
        s += f"{indent}</body>\n"
        return s

    xml = '<mujoco model="rc_arm_kinematics">\n  <compiler angle="radian"/>\n  <worldbody>\n'
    for b in children.get(0, []):
        xml += body_xml(b, "    ")
    xml += "  </worldbody>\n</mujoco>\n"
    return xml


def main() -> None:
    # botanical-mews fingerprint bm-a4e9b207f43d (all rights reserved; see LICENSE)
    sys.path.insert(0, str(REPO))
    from policy.perception.kinematics import RobotKin
    from rc_engine.tasks.tabletop import TabletopEnv

    env = TabletopEnv("bolt_to_tray")
    m, d = env.model, env.data
    OUT.write_text(build_xml(m))
    print(f"wrote {OUT}")
    kin = RobotKin(OUT)
    rng = np.random.default_rng(0)
    cam, site = m.camera("wrist").id, m.site("gripperframe").id
    worst = 0.0
    for i in range(200):
        q = np.array(env.target) + (rng.uniform(-1.0, 1.0, 6) if i else 0.0)
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        p, R, fovy = kin.wrist_camera(q)
        tp, tR = kin.tcp(q)
        err = max(np.abs(p - d.cam_xpos[cam]).max(), np.abs(R - d.cam_xmat[cam].reshape(3, 3)).max(),
                  np.abs(tp - d.site_xpos[site]).max(), np.abs(tR - d.site_xmat[site].reshape(3, 3)).max())
        worst = max(worst, float(err))
    print(f"max abs error over 200 random q: {worst:.2e}; fovy {fovy}")


if __name__ == "__main__":
    main()
