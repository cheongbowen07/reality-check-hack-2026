"""Isaac Sim re-rendering of recorded expert episodes (isaac/render_replay.py) on Modal L40S.

    # one-off check: render the first frames of a local pose dump, get the zip back
    modal run modal_app/isaac_render.py --test-npz path/to/episode_000000.npz --max-frames 40

    # every kept episode of every shard of a datagen run (poses dumped first: mujoco_datagen --poses)
    modal run modal_app/isaac_render.py --run v1 --limit 40

Output: /data/isaac/<run>/<shard>/episode_XXXXXX.zip on the `rc-datasets` Volume (JPEG frames per camera).
build/usd/kit comes from `isaac/tools/export_cell_mjcf.py --task kit` + mujoco-usd-converter (not in git).
"""

import json
import os
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
TAG = os.environ.get("ISAAC_TAG", "3.0.0-rc1")
PY = "/workspace/isaaclab/_isaac_sim/python.sh"
IGNORE = ["**/__pycache__", "**/*.pyc"]

image = (
    modal.Image.from_registry(f"nvcr.io/nvidia/isaac-lab:{TAG}", add_python="3.11")
    .entrypoint([])
    .env({"ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"})
    .add_local_dir(REPO / "build/usd/kit", "/opt/kit_usd", ignore=IGNORE)
    .add_local_file(REPO / "isaac/render_replay.py", "/opt/repo/isaac/render_replay.py")
)
datasets = modal.Volume.from_name("rc-datasets", create_if_missing=True, version=2)
app = modal.App("rc-isaac-render")


def _render(npzs: list[str], out: str, seed: int, max_frames: int) -> str:
    cmd = [PY, "/opt/repo/isaac/render_replay.py", "--usd", "/opt/kit_usd/ur12e.usda", "--out", out,
           "--seed", str(seed), "--poses", *npzs]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode != 0 and not lines:
        raise RuntimeError(f"render_replay exit {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return "\n".join(lines)


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=45 * 60)
def render_test(npz: bytes, max_frames: int = 40) -> dict:
    Path("/tmp/in").mkdir(exist_ok=True)
    Path("/tmp/in/episode_test.npz").write_bytes(npz)
    log = _render(["/tmp/in/episode_test.npz"], "/tmp/out", 0, max_frames)
    return {"log": log, "zip": Path("/tmp/out/episode_test.zip").read_bytes()}


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=6 * 3600, volumes={"/data": datasets},
              retries=1)
def render_shard(run: str, shard: str, seed: int = 0) -> dict:
    src = Path("/data/shards") / run / shard / "isaac_poses"
    out = Path("/data/isaac") / run / shard
    todo = sorted(str(p) for p in src.glob("episode_*.npz") if not (out / (p.stem + ".zip")).exists())
    if todo:
        log = _render(todo, str(out), seed, 0)
        datasets.commit()
    else:
        log = ""
    return {"shard": shard, "rendered": len(todo), "log": log[-2000:]}


@app.function(image=image, cpu=1.0, volumes={"/data": datasets})
def posed_shards(run: str) -> list:
    root = Path("/data/shards") / run
    return sorted(p.name for p in root.iterdir() if (p / "isaac_poses").is_dir()) if root.exists() else []


@app.local_entrypoint()
def main(test_npz: str = "", max_frames: int = 40, run: str = "", limit: int = 0, seed: int = 0):
    if test_npz:
        res = render_test.remote(Path(test_npz).read_bytes(), max_frames)
        print(res["log"])
        dst = Path(test_npz).with_suffix(".isaac.zip")
        dst.write_bytes(res["zip"])
        print(f"wrote {dst}")
        return
    shards = posed_shards.remote(run)
    shards = shards[:limit] if limit else shards
    print(f"{len(shards)} shards with poses", flush=True)
    for res in render_shard.starmap([(run, s, seed) for s in shards], return_exceptions=True, order_outputs=False):
        print(json.dumps(res if not isinstance(res, Exception) else {"error": repr(res)[:400]})[:600], flush=True)
