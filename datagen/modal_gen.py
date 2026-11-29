# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-59258b0003de.
"""Generate simulated demonstrations on Modal: many GPU containers, one LeRobot shard per process,
then one merged dataset. Commands are in datagen/generate.py's docstring; the short version:

    # smoke test (1 T4 container, 2 procs, 2 real-expert episodes per task, then aggregate + verify)
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_gen.py --tasks bolt_to_tray,bolt_and_nut_to_fixture \
        --episodes-per-task 2 --workers 1 --procs 2 --episodes-per-shard 2 --gpu T4 --name smoke-real

    # full run (~3000 episodes): --spawn returns at once, --detach keeps the app alive after the terminal closes
    ~/.venvs/rc-modal/bin/python -m modal run --detach datagen/modal_gen.py --spawn --name sim-v1 \
        --tasks bolt_to_tray,bolt_and_nut_to_fixture --episodes-per-task 1500 --profile mix \
        --workers 15 --procs 4 --episodes-per-shard 25 --gpu T4

    # (re-)aggregate the finished shards of a run, optionally with the real dataset in front
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_gen.py --aggregate-only --name sim-v1 [--with-real]

Volume "rc-sim-data" layout:
    runs/<name>/config.json              the run's arguments
    runs/<name>/shards/sNNNNN/           one finalized LeRobot shard per process (+ datagen_*.json[l])
    datasets/<name>/                     the merged dataset (+ datagen_episodes.jsonl for every attempt)

Re-running the same command resumes: a shard id is its index plus a hash of its job list, and shards that
already have datagen_summary.json are skipped. Seeds are 100000 + seed_offset + i. A new expert version
should get a new --name (otherwise finished shards of the old expert are reused).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent  # datagen/
REPO = HERE.parent
ENGINE_SRC = REPO / "pack" / "reality-check-practice" / "engine" / "rc_engine"
VOLUME_NAME = "rc-sim-data"
DATA = Path("/data")  # volume mount point in the containers
REAL_REPO = "w3joe/reality-check-dataset"
REAL_REVISION = "v3.0"


def _datagen_snapshot() -> str:
    """Copy datagen/ to a temp dir and upload that: files edited mid-build (expert.py, tasks.py) otherwise
    abort the build with "modified during build process"."""
    if not modal.is_local():
        return str(HERE)
    staging = Path(tempfile.mkdtemp(prefix="rc-datagen-")) / "datagen"
    shutil.copytree(HERE, staging, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    return str(staging)


# glvnd picks EGL vendors from these JSON files; without the NVIDIA one EGL silently falls back to llvmpipe.
_NVIDIA_EGL_ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libglvnd0", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    # CPU torch: lerobot needs it importable, nothing here runs on CUDA (keeps the image ~3 GB smaller).
    .pip_install("torch<2.16", "torchvision<0.30", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lerobot[dataset]==0.7.0", "mujoco==4.0.1", "numpy<2.3", "pillow", "scipy", "huggingface_hub")
    .run_commands("mkdir -p /usr/share/glvnd/egl_vendor.d",
                  f"echo '{_NVIDIA_EGL_ICD}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    .env({
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "RC_ENGINE_DIR": "/root/engine",
        "PYTHONPATH": "/root:/root/engine",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir(str(ENGINE_SRC), remote_path="/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(_datagen_snapshot(), remote_path="/root/datagen")
)

app = modal.App("rc-datagen", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _shard_done(name: str, shard_id: str) -> bool:
    return (DATA / "runs" / name / "shards" / shard_id / "datagen_summary.json").exists()


def _diagnostics() -> str:
    # botanical-mews fingerprint bm-a29d5d268807 (all rights reserved; see LICENSE)
    lines = [f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} NVIDIA_DRIVER_CAPABILITIES={os.environ.get('NVIDIA_DRIVER_CAPABILITIES')}"]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        lines.append(f"nvidia-smi: {out.stdout.strip() or out.stderr.strip()}")
    except Exception as exc:
        lines.append(f"nvidia-smi: {exc}")
    libs = [p for d in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib64")
            if os.path.isdir(d) for p in os.listdir(d) if p.startswith("libEGL_nvidia")]
    lines.append(f"libEGL_nvidia: {libs or 'NOT FOUND (EGL will use llvmpipe)'}")
    lines.append(f"cpus: {os.cpu_count()}")
    return "\n".join(lines)


@app.function(cpu=4.0, memory=8192, timeout=4 * 60 * 60, volumes={str(DATA): volume},
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def gen_group(group: dict) -> list[dict]:
    # botanical-mews fingerprint bm-96c4cd18777b (all rights reserved; see LICENSE)
    """Run each shard of `group` in its own process (own EGL context) and copy finished shards to the volume."""
    name = group["name"]
    print(_diagnostics(), flush=True)
    volume.reload()
    todo = [s for s in group["shards"] if not _shard_done(name, s["id"])]
    results = [{"id": s["id"], "skipped": True} for s in group["shards"] if s not in todo]
    procs = []
    for shard in todo:
        jobs_file = Path(f"/tmp/jobs-{shard['id']}.json")
        jobs_file.write_text(json.dumps(shard["jobs"]))
        cmd = [sys.executable, "-m", "datagen.generate", "--jobs-file", str(jobs_file),
               "--root", f"/tmp/out/{shard['id']}", "--overwrite", "--repo-id", f"local/{name}-{shard['id']}",
               "--expert", group["expert"], "--max-steps", str(group["max_steps"]),
               "--settle-steps", str(group["settle_steps"]), "--log-prefix", f"[{shard['id']}] "]
        if group.get("crf") is not None:
            cmd += ["--crf", str(group["crf"])]
        if group["keep_failed"]:
            cmd.append("--keep-failed")
        procs.append((shard, subprocess.Popen(cmd, cwd="/root")))
    gpu_log = None
    if procs and shutil.which("nvidia-smi"):  # sample GPU load to size --procs
        gpu_log = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                                    "-l", "5"], stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    for shard, proc in procs:
        code = proc.wait()
        src = Path(f"/tmp/out/{shard['id']}")
        summary_path = src / "datagen_summary.json"
        if code != 0 or not summary_path.exists():
            results.append({"id": shard["id"], "error": f"generate exited with {code}"})
            continue
        dst_dir = DATA / "runs" / name / "shards"
        dst_dir.mkdir(parents=True, exist_ok=True)
        tmp = dst_dir / f".tmp-{shard['id']}"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        shutil.rmtree(dst_dir / shard["id"], ignore_errors=True)
        tmp.rename(dst_dir / shard["id"])
        results.append({"id": shard["id"], **json.loads(summary_path.read_text())})
    if procs:
        load1 = os.getloadavg()[0]
        util = []
        if gpu_log is not None:
            gpu_log.terminate()
            util = [int(x) for x in gpu_log.communicate()[0].split() if x.strip().isdigit()]
        print(f"container: {len(procs)} procs, {time.time() - t0:.0f}s, load1={load1:.1f} on {os.cpu_count()} cpus, "
              f"GPU util mean={sum(util) / max(1, len(util)):.0f}% max={max(util, default=0)}%", flush=True)
    volume.commit()
    return results


@app.function(cpu=4.0, memory=16384, timeout=8 * 60 * 60, volumes={str(DATA): volume})
def aggregate(name: str, out_name: str = "", with_real: bool = False) -> dict:
    # botanical-mews fingerprint bm-0fd7d3765ce0 (all rights reserved; see LICENSE)
    """Merge every finished shard of runs/<name> (optionally after the real dataset) into datasets/<out_name>."""
    sys.path.insert(0, "/root")
    from datagen.generate import EPISODES_FILE, merge_datasets, verify_dataset

    volume.reload()
    out_name = out_name or (f"{name}-with-real" if with_real else name)
    shard_root = DATA / "runs" / name / "shards"
    shards = sorted(p for p in shard_root.iterdir() if p.is_dir() and not p.name.startswith(".")
                    and (p / "datagen_summary.json").exists()) if shard_root.exists() else []
    print(f"{len(shards)} finished shards in {shard_root}", flush=True)
    roots: list[Path] = []
    if with_real:
        from huggingface_hub import snapshot_download

        real = DATA / "real" / f"reality-check-dataset-{REAL_REVISION}"
        if not (real / "meta" / "info.json").exists():
            snapshot_download(REAL_REPO, repo_type="dataset", revision=REAL_REVISION, local_dir=str(real))
            volume.commit()
        roots.append(real)
    roots += shards
    out = DATA / "datasets" / out_name
    if out.exists():
        shutil.rmtree(out)
    merge_datasets(roots, out, repo_id=f"local/{out_name}")

    # One sidecar line per attempted sim episode, with its index in the merged dataset (None if not kept).
    offset = 0
    totals = {"shards": len(shards), "attempted": 0, "kept": 0, "succeeded": 0, "errors": 0}
    with open(out / EPISODES_FILE, "w") as f:
        for root in roots:
            n = json.loads((root / "meta" / "info.json").read_text()).get("total_episodes", 0)
            sidecar = root / EPISODES_FILE
            if sidecar.exists():
                for line in sidecar.read_text().splitlines():
                    ep = json.loads(line)
                    ep["shard"] = root.name
                    ep["merged_episode_index"] = None if ep.get("episode_index") is None else offset + ep["episode_index"]
                    f.write(json.dumps(ep) + "\n")
                    totals["attempted"] += 1
                    totals["kept"] += int(bool(ep.get("kept")))
                    totals["succeeded"] += int(bool(ep.get("success")))
                    totals["errors"] += int(ep.get("error") is not None)
            offset += n
    info = json.loads((out / "meta" / "info.json").read_text())
    summary = {**totals, "with_real": with_real, "total_episodes": info["total_episodes"],
               "total_frames": info["total_frames"], "path": f"{VOLUME_NAME}:/datasets/{out_name}"}
    try:  # load it back with pyav: shapes, decodable video, next.done, task string == instruction
        summary["verify"] = verify_dataset(out, repo_id=f"local/{out_name}")
    except Exception as exc:
        summary["verify"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    (out / "datagen_summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    print(f"aggregate done: {json.dumps(summary)}", flush=True)
    return summary


@app.function(cpu=1.0, memory=2048, timeout=24 * 60 * 60, volumes={str(DATA): volume})
def orchestrate(cfg: dict) -> dict:
    # botanical-mews fingerprint bm-cb134ef11bdc (all rights reserved; see LICENSE)
    """Fan the shard groups out over `workers` GPU containers, then aggregate. Runs remotely so a
    detached run survives the local terminal closing."""
    name = cfg["name"]
    run_dir = DATA / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "groups"}, indent=2))
    volume.commit()
    opts = dict(max_containers=cfg["workers"], cpu=float(cfg["cpu"]), memory=int(cfg["memory"]))
    if cfg["gpu"].lower() not in ("", "none", "cpu"):
        opts["gpu"] = cfg["gpu"]
    fn = gen_group.with_options(**opts)
    t0 = time.time()
    totals = {"shards_done": 0, "shards_skipped": 0, "shard_errors": 0, "attempted": 0, "kept": 0, "steps": 0}
    groups = cfg["groups"]
    for i, res in enumerate(fn.map(groups, order_outputs=False, return_exceptions=True)):
        if isinstance(res, BaseException):
            totals["shard_errors"] += 1
            print(f"group failed: {type(res).__name__}: {res}", flush=True)
            continue
        for r in res:
            if r.get("skipped"):
                totals["shards_skipped"] += 1
            elif r.get("error"):
                totals["shard_errors"] += 1
                print(f"shard {r['id']} failed: {r['error']}", flush=True)
            else:
                totals["shards_done"] += 1
                for k in ("attempted", "kept", "steps"):
                    totals[k] += r.get(k, 0)
        mins = (time.time() - t0) / 60
        print(f"[{i + 1}/{len(groups)} groups, {mins:.1f} min] {json.dumps(totals)}", flush=True)
    result = {"generation": totals, "minutes": round((time.time() - t0) / 60, 1)}
    if cfg["aggregate"]:
        result["aggregate"] = aggregate.remote(name, "", cfg["with_real"])
    print(f"run {name} finished: {json.dumps(result)}", flush=True)
    return result


@app.local_entrypoint()
def main(
    name: str = "sim-v1",
    tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
    episodes_per_task: int = 10,
    seed_offset: int = 0,
    workers: int = 10,
    procs: int = 2,
    episodes_per_shard: int = 10,
    room_weights: str = "",
    profile: str = "mix",
    expert: str = "datagen.expert:Expert",
    gpu: str = "T4",
    keep_failed: bool = False,
    max_steps: int = 1200,
    settle_steps: int = 0,
    crf: int = 18,
    aggregate_after: bool = True,
    with_real: bool = False,
    spawn: bool = False,
    aggregate_only: bool = False,
    out_name: str = "",
) -> None:
    # botanical-mews fingerprint bm-2d1969a5133c (all rights reserved; see LICENSE)
    if aggregate_only:
        print(json.dumps(aggregate.remote(name, out_name, with_real), indent=2))
        return
    sys.path.insert(0, str(REPO))
    from datagen.generate import make_jobs, parse_room_weights

    if tasks.startswith("weighted"):
        # "weighted" = every task in datagen/tasks.py by TASK_WEIGHTS, episodes_per_task read as the
        # TOTAL; "weighted-nopublic" leaves out the two public tasks (covered by another run).
        from datagen.tasks import TASK_WEIGHTS
        w = {t: v for t, v in TASK_WEIGHTS.items() if v > 0 and not (
            tasks == "weighted-nopublic" and t in ("bolt_to_tray", "bolt_and_nut_to_fixture"))}
        total_w = sum(w.values())
        counts = {t: max(1, round(episodes_per_task * v / total_w)) for t, v in w.items()}
        print("episodes per task:", json.dumps(counts))
        jobs = []
        for t, n in counts.items():
            jobs += make_jobs([t], n, seed_offset, parse_room_weights(room_weights), profile=profile)
        import random
        random.Random(0).shuffle(jobs)  # mix long and short tasks across shards
    else:
        jobs = make_jobs([t for t in tasks.split(",") if t], episodes_per_task, seed_offset,
                         parse_room_weights(room_weights), profile=profile)
    chunks = [jobs[j:j + episodes_per_shard] for j in range(0, len(jobs), episodes_per_shard)]
    shards = [{"id": f"s{i:05d}-{hashlib.sha1(json.dumps(c).encode()).hexdigest()[:8]}", "jobs": c}
              for i, c in enumerate(chunks)]
    common = dict(name=name, expert=expert, keep_failed=keep_failed, max_steps=max_steps,
                  settle_steps=settle_steps, crf=crf)
    groups = [{**common, "shards": shards[k:k + procs]} for k in range(0, len(shards), procs)]
    cfg = dict(common, tasks=tasks, episodes_per_task=episodes_per_task, seed_offset=seed_offset, profile=profile,
               room_weights=parse_room_weights(room_weights), workers=workers, procs=procs,
               episodes_per_shard=episodes_per_shard, gpu=gpu, cpu=2 * procs + 1, memory=4096 * procs + 2048,
               aggregate=aggregate_after, with_real=with_real, groups=groups)
    print(f"{len(jobs)} episodes -> {len(shards)} shards -> {len(groups)} container calls "
          f"({procs} procs each) on up to {workers} x {gpu or 'CPU'}; output {VOLUME_NAME}:/datasets/{name}")
    if spawn:
        call = orchestrate.spawn(cfg)
        print(f"spawned orchestrator (function call {call.object_id}); follow it in the Modal dashboard, app rc-datagen")
    else:
        print(json.dumps(orchestrate.remote(cfg), indent=2))

