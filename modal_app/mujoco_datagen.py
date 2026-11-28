"""Planner-expert demos in the judge's engine (rc_engine, MuJoCo 4.0.1) on Modal CPU workers.

Each worker records one shard (one task, a run of seeds, one variation profile) with
datagen/mujoco_record.py and copies it to the `rc-datasets` Volume under shards/<run>/<shard>/.
The kit's engine is uploaded from the local pack (it is not in the repo); set RC_PACK_ENGINE if it lives
somewhere else.

    modal run modal_app/mujoco_datagen.py --plan-name smoke --run smoke1
    modal run modal_app/mujoco_datagen.py --plan-name full --run v1
    modal run --detach modal_app/mujoco_datagen.py --plan-name focus --run focus-v1 --action target --max-containers 60
"""

import json
import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
PACK_ENGINE = Path(os.environ.get("RC_PACK_ENGINE", REPO / "reality-check-contestant-pack/reality-check-practice/engine"))
IGNORE = ["**/__pycache__", "**/*.pyc"]
# The planner respects the always-on protective stop of bundle a4979fcf; an older engine has no SafetyBox.
if modal.is_local() and "class SafetyBox" not in (PACK_ENGINE / "rc_engine" / "arm_limits.py").read_text():
    raise SystemExit(f"{PACK_ENGINE} predates the protective stop: point RC_PACK_ENGINE at the a4979fcf bundle's engine")
# Below 30/40 planner successes on seeds 0-39 with that engine: not worth the containers.
DROP = {"var_bolt_m30_tray_standing"}
# The stacks the policy data covers worst: M24/M30 bolts into the hole and standing in the tray, bolt
# through a washer. Kept even where under 30/40 (M30 standing): only successful episodes are recorded.
FOCUS = ["var_bolt_m24_hole", "var_bolt_m30_hole", "var_bolt_m24_tray_standing", "var_bolt_m30_tray_standing",
         "var_bolt_through_washer", "var_bolt_through_washer_m24", "var_bolt_through_washer_swap",
         "var_bolt_through_washer_m24_swap"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6", "ffmpeg")
    .pip_install("mujoco==4.0.1", "lerobot==0.4.4")
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONPATH": "/opt/engine:/opt/repo",
          "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_dir(PACK_ENGINE / "rc_engine", "/opt/engine/rc_engine", ignore=IGNORE)
    .add_local_dir(REPO / "expert", "/opt/repo/expert", ignore=IGNORE)
    .add_local_dir(REPO / "datagen", "/opt/repo/datagen", ignore=IGNORE)
)
volume = modal.Volume.from_name("rc-datasets", create_if_missing=True, version=2)
app = modal.App("rc-mujoco-datagen")


@app.function(image=image, cpu=4.0, memory=8192, timeout=4 * 3600, volumes={"/data": volume}, retries=1,
              max_containers=int(os.environ.get("RC_DATAGEN_MAX", "150")))  # workspace cap is 250 containers
def record_shard(task_id: str, seeds: list, profile: str, run: str, name: str, noise: float = 0.0,
                 action: str = "step") -> dict:
    import shutil
    import time

    from datagen.mujoco_record import record

    t0 = time.time()
    local = Path("/tmp/shards") / name
    if local.exists():
        shutil.rmtree(local)
    dest = Path("/data/shards") / run / name
    if (dest / "meta" / "info.json").exists():
        return {"name": name, "skipped": "exists"}
    res = record(task_id, list(seeds), local, profile=profile, repo_id=f"local/{name}", noise=noise,
                 action=action, log=lambda m: print(m, flush=True))
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local, dest)
    volume.commit()
    res.update(name=name, wall_s=round(time.time() - t0, 1))
    print(json.dumps(res), flush=True)
    return res


@app.function(image=image, cpu=2.0, memory=4096, timeout=2 * 3600, volumes={"/data": volume})
def dump_poses(run: str, name: str) -> dict:
    """Body/camera poses per frame for every kept episode of one shard (datagen/pose_dump.py)."""
    from datagen.pose_dump import dump_shard

    shard = Path("/data/shards") / run / name
    if (shard / "isaac_poses").exists() and any((shard / "isaac_poses").iterdir()):
        return {"shard": name, "skipped": "exists"}
    res = dump_shard(shard, log=lambda m: print(m, flush=True))
    volume.commit()
    return res


@app.function(image=image, cpu=8.0, memory=32768, timeout=3 * 3600, volumes={"/data": volume},
              secrets=[modal.Secret.from_name("huggingface")])
def prepare_real(name: str = "real_v1", washer_source: str = "annotations") -> dict:
    """The real demonstrations, audited and re-encoded with our features (datagen/prepare_real.py), as
    shard /data/shards/real/<name>."""
    import shutil
    import subprocess

    dest = Path("/data/shards/real") / name
    if (dest / "meta" / "info.json").exists():
        return {"skipped": str(dest)}
    local = Path("/tmp/real") / name
    shutil.rmtree(local, ignore_errors=True)
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "-m", "datagen.prepare_real", "--out", str(local), "--washer-source", washer_source,
                    "--cache-dir", "/tmp/hf"], check=True, cwd="/opt/repo")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local, dest)
    volume.commit()
    info = json.loads((dest / "meta" / "info.json").read_text())
    return {k: info[k] for k in ("total_episodes", "total_frames")}


@app.function(image=image, cpu=1.0, volumes={"/data": volume})
def list_shards(run: str) -> list:
    root = Path("/data/shards") / run
    return sorted(p.name for p in root.iterdir() if (p / "meta" / "info.json").exists()) if root.exists() else []


@app.function(image=image, cpu=1.0)
def list_variants() -> list:
    from expert.planner.variants import VARIANTS

    return list(VARIANTS)


def plan(kind: str) -> list[tuple]:
    """(task, seeds, profile, noise) per shard. Seeds start at 10000: 0-199 stay our evaluation seeds.
    `noisy` (run v2): new seeds from 20000, every shard with DART noise 0.006, half of them wide."""
    if kind == "smoke":
        return [("bolt_to_tray", [10000, 10001], "public", 0.0), ("var_bolt_m24_nut_m36_fixture", [10000], "wide", 0.0)]
    if kind == "focus-smoke":
        return [("var_bolt_m30_hole", [30000], "public", 0.0), ("var_bolt_through_washer_m24_swap", [30000], "wide", 0.0)]
    public = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    if kind == "focus":  # seeds from 30000: clear of full/noisy (10000-10479, 20000-20319)
        return [(t, list(range(s0, s0 + 16)), "wide" if i % 3 == 2 else "public", 0.0)
                for t in FOCUS for i, s0 in enumerate(range(30000, 30000 + 112, 16))]
    variants = [v for v in list_variants.remote() if v not in DROP]
    first, noise, wide_every = 10000, 0.0, 3
    if kind == "full":
        per_public, per_variant, shard = 480, 80, 16
    elif kind == "noisy":
        per_public, per_variant, shard = 320, 64, 16
        first, noise, wide_every = 20000, 0.006, 2
    elif kind == "medium":
        per_public, per_variant, shard = 96, 16, 16
    else:
        raise ValueError(kind)
    jobs = []
    for tasks, n in ((public, per_public), (variants, per_variant)):
        for t in tasks:
            for i, s0 in enumerate(range(first, first + n, shard)):
                jobs.append((t, list(range(s0, s0 + shard)), "wide" if i % wide_every == wide_every - 1 else "public", noise))
    return jobs


@app.local_entrypoint()
def main(plan_name: str = "smoke", run: str = "smoke1", poses: bool = False, real: bool = False,
         action: str = "step", max_containers: int = 0):
    if real:  # modal run modal_app/mujoco_datagen.py --real
        print(json.dumps(prepare_real.remote()), flush=True)
        return
    if poses:  # dump Isaac re-render poses for every finished shard of `run`
        names = list_shards.remote(run)
        print(f"{len(names)} shards", flush=True)
        for res in dump_poses.starmap([(run, n) for n in names], return_exceptions=True, order_outputs=False):
            print(json.dumps(res if not isinstance(res, Exception) else {"error": repr(res)[:300]}), flush=True)
        return
    jobs = plan(plan_name)
    args = [(t, seeds, prof, run, f"{t}__{seeds[0]}_{seeds[-1]}__{prof}" +
             (f"__n{noise:g}" if noise else "") + ("__tgt" if action == "target" else ""), noise, action)
            for t, seeds, prof, noise in jobs]
    print(f"{len(args)} shards, {sum(len(a[1]) for a in args)} seeds", flush=True)
    results = []
    fn = record_shard.with_options(max_containers=max_containers) if max_containers > 0 else record_shard
    for res in fn.starmap(args, return_exceptions=True, order_outputs=False):
        if isinstance(res, Exception):
            res = {"error": f"{type(res).__name__}: {res}"[:500]}
        results.append(res)
        print(json.dumps(res), flush=True)
    kept = sum(r.get("kept", 0) for r in results)
    frames = sum(r.get("frames", 0) for r in results)
    print(f"DONE {run}: {len(results)} shards, kept {kept} episodes, {frames} frames", flush=True)
