"""Re-render recorded MuJoCo expert episodes with Isaac Sim's RTX renderer, under randomized lighting.

Physics stays in the judge's MuJoCo: datagen/pose_dump.py saves every body's and camera's world pose per
recorded frame. This script loads only the visual layers (Geometry + Materials, not Physics) of the "kit"
cell (isaac/tools/export_cell_mjcf.py --task kit, converted with mujoco-usd-converter), poses the robot,
fixture and the episode's parts from the dump, hides unused kit parts, and renders the wrist/left/right
cameras at 640x360 with each camera's MuJoCo pose and vertical fov. The labels (states, actions) do not
change, so a re-rendered episode drops into the dataset beside the MuJoCo-rendered original.

Run inside Isaac Sim's python (e.g. /workspace/isaaclab/_isaac_sim/python.sh):
    render_replay.py --usd build/usd/kit/ur12e.usda --poses ep.npz ... --out DIR [--seed 0] [--max-frames N]
Writes DIR/<npz stem>.zip with wrist/00000.jpg ... (JPEG q95) and look.json (the sampled lighting).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np

W, H = 640, 360
H_APERTURE = 20.955  # mm; the vertical aperture follows from the 16:9 image
FLOOR_Z = -0.802
KEY_DIR = np.array([-0.35, 0.15, -1.0])  # the MuJoCo cell's directional light


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", required=True)
    ap.add_argument("--poses", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--subframes", type=int, default=1)
    ap.add_argument("--quality", type=int, default=95)
    return ap.parse_args()


def main() -> None:
    args = parse()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": W, "height": H, "renderer": "RaytracedLighting"})
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    cell = UsdGeom.Xform.Define(stage, "/World/cell").GetPrim()
    payload = Path(args.usd).resolve().parent / "Payload"
    for layer in ("Materials.usda", "Geometry.usda"):  # visuals only: no rigid bodies, nothing simulates
        cell.GetReferences().AddReference(str(payload / layer))
    for _ in range(5):
        app.update()

    # MuJoCo body name -> prim (the converter mangles "gripper/x" into tn__ names but keeps displayName).
    bodies: dict[str, Usd.Prim] = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/cell/Geometry")):
        if prim.GetTypeName() == "Xform":
            bodies[prim.GetMetadata("displayName") or prim.GetName()] = prim
    cache = UsdGeom.XformCache()

    def world_mat(prim) -> np.ndarray:  # column-vector 4x4
        return np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T

    # Static offset between each body's nearest body ancestor and its USD parent (non-body Xforms in between).
    order, anchor = [], {}
    for name, prim in bodies.items():
        parent, anc = prim.GetParent(), None
        p = parent
        while p and p.GetPath() != Sdf.Path("/World"):
            nm = p.GetMetadata("displayName") or p.GetName()
            if nm in bodies and bodies[nm] == p:
                anc = nm
                break
            p = p.GetParent()
        base = world_mat(bodies[anc]) if anc else np.eye(4)
        anchor[name] = (anc, np.linalg.inv(base) @ world_mat(parent))
        order.append((len(prim.GetPath().pathString), name))
    order = [n for _, n in sorted(order)]

    def ops(prim):
        return prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")

    body_ops = {n: ops(p) for n, p in bodies.items()}

    def quat_mat(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def mat_quat(r):
        q = Gf.Matrix3d(*r.T.flatten().tolist()).ExtractRotation().GetQuat()  # Gf is row-vector
        return q.GetReal(), *q.GetImaginary()

    def set_local(name, t, rmat):
        tr, ori = body_ops[name]
        tr.Set(Gf.Vec3d(*map(float, t)))
        w, x, y, z = mat_quat(rmat)
        q = Gf.Quatf if ori.GetTypeName() == "quatf" else Gf.Quatd
        ori.Set(q(float(w), float(x), float(y), float(z)))

    # Cameras, lights, floor.
    cams = {}
    for name in ("wrist", "left", "right"):
        cam = UsdGeom.Camera.Define(stage, f"/World/cams/{name}")
        cam.CreateHorizontalApertureAttr(H_APERTURE)
        cam.CreateVerticalApertureAttr(H_APERTURE * H / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        xf = cam.AddTransformOp()
        cams[name] = (cam, xf)
    floor = UsdGeom.Mesh.Define(stage, "/World/floor")
    floor.CreatePointsAttr([(-6, -6, FLOOR_Z), (6, -6, FLOOR_Z), (6, 6, FLOOR_Z), (-6, 6, FLOOR_Z)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor_mat = UsdShade.Material.Define(stage, "/World/looks/floor")
    floor_sh = UsdShade.Shader.Define(stage, "/World/looks/floor/pbr")
    floor_sh.CreateIdAttr("UsdPreviewSurface")
    floor_col = floor_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    floor_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    floor_mat.CreateSurfaceOutput().ConnectToSource(floor_sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(floor_mat)
    dome = UsdLux.DomeLight.Define(stage, "/World/lights/dome")
    key = UsdLux.DistantLight.Define(stage, "/World/lights/key")
    key_xf = key.AddOrientOp()
    fill = UsdLux.SphereLight.Define(stage, "/World/lights/fill")
    fill.CreateRadiusAttr(0.3)
    fill_xf = fill.AddTranslateOp()

    def sample_look(rng) -> dict:
        d = KEY_DIR / np.linalg.norm(KEY_DIR) + rng.normal(0, 0.25, 3)
        d[2] = -abs(d[2]) - 0.4
        return {"dome_intensity": float(rng.uniform(300, 1400)), "dome_tint": rng.uniform(0.8, 1.0, 3).tolist(),
                "key_intensity": float(rng.uniform(1500, 5000)), "key_dir": (d / np.linalg.norm(d)).tolist(),
                "key_tint": rng.uniform(0.85, 1.0, 3).tolist(),
                "fill_intensity": float(rng.uniform(0, 40000)),
                "fill_pos": [float(rng.uniform(-0.5, 1.8)), float(rng.uniform(-1.5, 1.5)), float(rng.uniform(0.8, 2.5))],
                "floor_rgb": rng.uniform(0.15, 0.7, 3).tolist()}

    def apply_look(look: dict) -> None:
        dome.CreateIntensityAttr().Set(look["dome_intensity"])
        dome.CreateColorAttr().Set(Gf.Vec3f(*look["dome_tint"]))
        key.CreateIntensityAttr().Set(look["key_intensity"])
        key.CreateColorAttr().Set(Gf.Vec3f(*look["key_tint"]))
        # DistantLight shines along its local -Z: rotate -Z onto key_dir.
        rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*look["key_dir"]))
        q = rot.GetQuat()
        key_xf.Set(Gf.Quatf(float(q.GetReal()), *map(float, q.GetImaginary())))
        fill.CreateIntensityAttr().Set(look["fill_intensity"])
        fill_xf.Set(Gf.Vec3d(*look["fill_pos"]))
        floor_col.Set(Gf.Vec3f(*look["floor_rgb"]))

    rps, annots = {}, {}
    for name, (cam, _) in cams.items():
        rps[name] = rep.create.render_product(str(cam.GetPath()), (W, H))
        annots[name] = rep.AnnotatorRegistry.get_annotator("rgb")
        annots[name].attach([rps[name]])
    try:
        rep.orchestrator.set_capture_on_play(False)
    except Exception:
        pass

    def render() -> dict:
        try:
            rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=True)
        except TypeError:
            rep.orchestrator.step(rt_subframes=args.subframes)
        return {n: np.asarray(a.get_data()) for n, a in annots.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kit_parts = sorted(n for n in bodies if n.startswith("part_kit_"))
    for ei, path in enumerate(args.poses):
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        names = [str(n) for n in d["body_names"]]
        rng = np.random.default_rng([args.seed, meta["seed"], ei])
        look = sample_look(rng)
        apply_look(look)
        # Task part body -> a kit instance of the same part.
        used, slot = {}, {}
        for body, pid in meta["parts"].items():
            k = slot.get(pid, 0)
            slot[pid] = k + 1
            used[body] = f"part_kit_{pid}_{k}"
        for n in kit_parts:
            img = UsdGeom.Imageable(bodies[n])
            img.MakeVisible() if n in used.values() else img.MakeInvisible()
        src_of = {}  # stage body -> index in the dump
        for i, n in enumerate(names):
            target = used.get(n, n)
            if target in bodies:
                src_of[target] = i
        frames = len(d["xpos"]) if not args.max_frames else min(args.max_frames, len(d["xpos"]))
        fovy = {str(n): float(f) for n, f in zip(d["cam_names"], d["cam_fovy"])}
        for name, (cam, _) in cams.items():
            va = H_APERTURE * H / W
            cam.CreateFocalLengthAttr().Set(float(0.5 * va / math.tan(math.radians(fovy[name]) / 2)))
        buf = io.BytesIO()
        zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED)
        t0, blank = time.time(), 0
        for t in range(frames + 1):
            ft = min(t, frames - 1)  # t == 0 is rendered twice: the first render warms the new look up
            wmat = {}
            for n in order:
                if n not in src_of:
                    continue
                i = src_of[n]
                m = np.eye(4)
                m[:3, :3] = quat_mat(d["xquat"][ft, i])
                m[:3, 3] = d["xpos"][ft, i]
                wmat[n] = m
                anc, off = anchor[n]
                base = (wmat[anc] if anc in wmat else world_mat(bodies[anc])) if anc else np.eye(4)
                local = np.linalg.inv(base @ off) @ m
                set_local(n, local[:3, 3], local[:3, :3])
            for ci, name in enumerate(d["cam_names"]):
                r = d["cam_mat"][ft, ci].reshape(3, 3).astype(np.float64)
                p = d["cam_pos"][ft, ci].astype(np.float64)
                rows = [[*r[:, 0], 0], [*r[:, 1], 0], [*r[:, 2], 0], [*p, 1]]  # Gf is row-vector
                cams[str(name)][1].Set(Gf.Matrix4d(*[float(v) for row in rows for v in row]))
            imgs = render()
            if t == 0:
                for _ in range(3):
                    imgs = render()
                continue
            for name, img in imgs.items():
                if img.size == 0 or img[..., :3].max() == 0:
                    blank += 1
                jb = io.BytesIO()
                Image.fromarray(img[..., :3].astype(np.uint8)).save(jb, "JPEG", quality=args.quality, subsampling=0)
                zf.writestr(f"{name}/{ft:05d}.jpg", jb.getvalue())
        dt = time.time() - t0
        look.update(frames=frames, render_s=round(dt, 1), fps=round(frames / max(dt, 1e-6), 2), blank=blank,
                    task=meta["task"], seed=meta["seed"])
        zf.writestr("look.json", json.dumps(look))
        zf.close()
        (out / (Path(path).stem + ".zip")).write_bytes(buf.getvalue())
        print(json.dumps({"episode": Path(path).stem, **{k: look[k] for k in ("frames", "render_s", "fps", "blank")}}),
              flush=True)
    app.close()


if __name__ == "__main__":
    main()
