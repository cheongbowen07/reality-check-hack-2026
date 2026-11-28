"""Export the judge's MuJoCo cell for a public task as a standalone MJCF (gate G3, step 1).

Rebuilds the scene exactly as rc_engine's `tabletop._build` does (robot + wrist mount + gripper,
table/pedestal, fixture, task parts), without the visual-only rooms, and writes `spec.to_xml()`
plus a copy of every referenced mesh so the folder is self-contained for mujoco-usd-converter.

Run with the pack engine's venv:
  PACK/engine/.venv/bin/python isaac/tools/export_cell_mjcf.py --task bolt_to_tray --out build/cell
"""

import argparse
import shutil
import xml.etree.ElementTree as ET
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "reality-check-contestant-pack/reality-check-practice/engine"
sys.path.insert(0, str(ENGINE))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from rc_engine.tasks import tabletop  # noqa: E402


KIT_COPIES = 2  # instances of each kit part in the "kit" cell (a task uses each part at most twice)


def build_spec(task_id: str) -> mujoco.MjSpec:
    """`task_id` a public task, or "kit": every kit part KIT_COPIES times as bodies part_kit_<part_id>_<k>
    (the Isaac re-render cell; their poses come from recorded episodes)."""
    spec = tabletop.robot_spec()
    spec.option.timestep = tabletop.PHYSICS_DT
    tabletop._room(spec)
    if task_id == "kit":
        tabletop.add_fixture(spec, tabletop.FIXTURE_SPEC, tabletop.BODY_MESH)
        for i, (pid, part) in enumerate(sorted(tabletop.KIT.items())):
            for k in range(KIT_COPIES):
                spawn = tabletop.Spawn((0.40 + 0.05 * i, -0.45 - 0.08 * k), (0.0, 0.0), 0.0, 0.0)
                tabletop._add_part(spec, tabletop.TaskPart(f"kit_{pid}_{k}", part, spawn))
        return spec
    task = tabletop.TASKS[task_id]
    tabletop.add_fixture(spec, task.fixture_spec or tabletop.FIXTURE_SPEC, task.fixture_mesh or tabletop.BODY_MESH)
    for task_part in task.parts:
        tabletop._add_part(spec, task_part)
    return spec


ASSET_ROOT = ENGINE / "rc_engine/assets"


def _resolve(item_name: str, source: str) -> Path | None:
    """Attached sub-models keep paths relative to their own meshdir, so find the file by name,
    preferring the Robotiq folder for gripper/ items and the UR12e folder otherwise."""
    path = Path(source)
    if path.is_absolute() and path.exists():
        return path
    matches = sorted(ASSET_ROOT.rglob(path.name))
    if not matches:
        return None
    preferred = "robotiq_2f140" if item_name.startswith("gripper/") else "ur12e"
    for match in matches:
        if preferred in match.parts:
            return match
    return matches[0]


def localise_assets(spec: mujoco.MjSpec, out: Path) -> int:
    """Copy mesh/texture files next to the XML and point the spec at the copies."""
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    copied = 0
    for collection in (spec.meshes, spec.textures):
        for item in collection:
            source = getattr(item, "file", "")
            if not source:
                continue
            path = _resolve(item.name, source)
            if path is None:
                print(f"warning: missing asset {item.name}: {source}", file=sys.stderr)
                continue
            target = assets / f"{copied:04d}_{path.name}"
            shutil.copyfile(path, target)
            item.file = str(target)
            copied += 1
    spec.meshdir = ""
    spec.texturedir = ""
    return copied


def bake_inline_meshes(spec: mujoco.MjSpec, out: Path) -> int:
    """Write meshes defined by inline vertices (fixture pieces, hex prisms) to OBJ files.

    mujoco-usd-converter only reads file meshes. Faces come from the compiled model (MuJoCo's
    convex hull when none were given); compiled vertices are mapped back to the asset frame with
    v = R(mesh_quat) v_compiled + mesh_pos, checked to ~1e-10 m against the inline vertices.
    """
    inline = [m for m in spec.meshes if not m.file]
    if not inline:
        return 0
    model = spec.compile()
    folder = out / "assets" / "inline"
    folder.mkdir(parents=True, exist_ok=True)
    rot = np.zeros(9)
    for mesh in inline:
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
        v0, nv = model.mesh_vertadr[i], model.mesh_vertnum[i]
        f0, nf = model.mesh_faceadr[i], model.mesh_facenum[i]
        mujoco.mju_quat2Mat(rot, model.mesh_quat[i])
        verts = model.mesh_vert[v0:v0 + nv].astype(float) @ rot.reshape(3, 3).T + model.mesh_pos[i]
        faces = model.mesh_face[f0:f0 + nf]
        lines = [f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in verts]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
        path = folder / f"{mesh.name.replace('/', '_')}.obj"
        path.write_text("\n".join(lines) + "\n")
        mesh.uservert = []
        mesh.userface = []
        mesh.scale = [1.0, 1.0, 1.0]
        mesh.file = str(path)
    return len(inline)


def _floats(text: str | None, default: list[float]) -> np.ndarray:
    return np.array([float(x) for x in text.split()]) if text else np.array(default, dtype=float)


def flatten_nested_frames(xml: str) -> tuple[str, int]:
    """Hoist every <frame> nested in another <frame> to the outer frame's parent, composing poses.

    mujoco-usd-converter drops recursive frames, which would lose the tool mount's Rz(157.5°)
    for everything attached under gripper_mount (the whole 2F-140). Frames here carry only
    pos/quat, so composing them is exact.
    """
    root = ET.fromstring(xml)
    parents = {child: parent for parent in root.iter() for child in parent}
    moved = 0
    changed = True
    while changed:
        changed = False
        for inner in list(root.iter("frame")):
            outer = parents.get(inner)
            if outer is None or outer.tag != "frame":
                continue
            p_out = _floats(outer.get("pos"), [0, 0, 0])
            q_out = _floats(outer.get("quat"), [1, 0, 0, 0])
            p_in = _floats(inner.get("pos"), [0, 0, 0])
            q_in = _floats(inner.get("quat"), [1, 0, 0, 0])
            rotated = np.zeros(3)
            mujoco.mju_rotVecQuat(rotated, p_in, q_out)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, q_out, q_in)
            inner.set("pos", " ".join(f"{x:.9g}" for x in p_out + rotated))
            inner.set("quat", " ".join(f"{x:.9g}" for x in q))
            grand = parents[outer]
            outer.remove(inner)
            grand.insert(list(grand).index(outer) + 1, inner)
            parents[inner] = grand
            moved += 1
            changed = True
    return ET.tostring(root, encoding="unicode"), moved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="bolt_to_tray", choices=sorted(tabletop.TASKS) + ["kit"])
    parser.add_argument("--out", type=Path, default=REPO / "build/cell")
    args = parser.parse_args()

    out = args.out / args.task
    out.mkdir(parents=True, exist_ok=True)
    spec = build_spec(args.task)
    copied = localise_assets(spec, out)
    baked = bake_inline_meshes(spec, out)
    model = spec.compile()
    xml_path = out / "cell.xml"
    # Paths are absolute for compile; make them relative so the folder can move (e.g. to Modal).
    flat, moved = flatten_nested_frames(spec.to_xml().replace(f"{out}/", ""))
    xml_path.write_text(flat)
    reloaded = mujoco.MjModel.from_xml_path(str(xml_path))
    drift = check_same_kinematics(model, reloaded)
    print(f"task={args.task} assets={copied} baked={baked} frames_hoisted={moved} nbody={model.nbody} "
          f"njnt={model.njnt} ngeom={model.ngeom} neq={model.neq} ntendon={model.ntendon} nu={model.nu} "
          f"max_body_pose_drift={drift:.2e} -> {xml_path}")
    if drift > 1e-6:
        raise SystemExit("flattened XML changed body poses")


def check_same_kinematics(a: mujoco.MjModel, b: mujoco.MjModel) -> float:
    """Max difference in world body positions at qpos0 between the original and exported models."""
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    mujoco.mj_kinematics(a, da)
    mujoco.mj_kinematics(b, db)
    worst = 0.0
    for i in range(a.nbody):
        j = mujoco.mj_name2id(b, mujoco.mjtObj.mjOBJ_BODY, a.body(i).name)
        if j >= 0:
            worst = max(worst, float(np.abs(da.xpos[i] - db.xpos[j]).max()), float(np.abs(da.xquat[i] - db.xquat[j]).max()))
    for i in range(a.ngeom):
        name = a.geom(i).name
        j = mujoco.mj_name2id(b, mujoco.mjtObj.mjOBJ_GEOM, name) if name else -1
        if j >= 0:
            worst = max(worst, float(np.abs(da.geom_xpos[i] - db.geom_xpos[j]).max()))
    return worst


if __name__ == "__main__":
    main()
