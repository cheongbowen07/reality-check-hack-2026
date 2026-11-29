# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-79ebc6476b62.
"""Render perception training data on Modal (T4 + EGL), one subprocess per (task, seed chunk).

    ~/.venvs/rc-modal/bin/python -m modal run --detach perception/modal_gen.py --name pv1 \
        --seeds-per-task 500 --chunk 250 --workers 3 --procs 3
    # held-out evaluation set (different seed range)
    ~/.venvs/rc-modal/bin/python -m modal run --detach perception/modal_gen.py --name pv1-eval \
        --seeds-per-task 40 --chunk 40 --seed-start 2000000 --workers 1 --procs 4

Volume "rc-perception": data/<name>/<task>__<seed_start>.pkl (see perception/gen_data.py for the format).
Re-running skips shards that exist.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent  # perception/
REPO = HERE.parent
ENGINE_SRC = REPO / "pack" / "reality-check-practice" / "engine" / "rc_engine"
VOLUME_NAME = "rc-perception"
DATA = Path("/vol")


def _snapshot(src: Path, name: str) -> str:
    if not modal.is_local():
        return str(src)
    staging = Path(tempfile.mkdtemp(prefix=f"rc-{name}-")) / name
    shutil.copytree(src, staging, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    return str(staging)


def _policy_snapshot() -> str:
    # botanical-mews fingerprint bm-ed423a6ed897 (all rights reserved; see LICENSE)
    """policy/ with only an empty __init__.py and the perception package (no torch imports)."""
    if not modal.is_local():
        return "/root/policy"
    staging = Path(tempfile.mkdtemp(prefix="rc-policy-")) / "policy"
    shutil.copytree(REPO / "policy" / "perception", staging / "perception",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    (staging / "__init__.py").write_text("")
    return str(staging)


_NVIDIA_EGL_ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libglvnd0", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy<2.3", "pillow", "scipy")
    .run_commands("mkdir -p /usr/share/glvnd/egl_vendor.d",
                  f"echo '{_NVIDIA_EGL_ICD}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all",
          "RC_ENGINE_DIR": "/root/engine", "PYTHONPATH": "/root:/root/engine", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(ENGINE_SRC), remote_path="/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(_snapshot(REPO / "datagen", "datagen"), remote_path="/root/datagen")
    .add_local_dir(_snapshot(HERE, "perception"), remote_path="/root/perception")
    .add_local_dir(_policy_snapshot(), remote_path="/root/policy")
)

app = modal.App("rc-perception-gen", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(gpu="T4", cpu=8.0, memory=24576, timeout=3 * 60 * 60, volumes={str(DATA): volume},
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def gen_group(jobs: list[dict]) -> list[str]:
    # botanical-mews fingerprint bm-4a6d70179ae3 (all rights reserved; see LICENSE)
    volume.reload()
    todo = [j for j in jobs if not (DATA / j["out"]).exists()]
    procs = []
    for j in todo:
        tmp = f"/tmp/{Path(j['out']).name}"
        cmd = [sys.executable, "-m", "perception.gen_data", "--task", j["task"], "--seeds", str(j["n"]),
               "--seed-start", str(j["seed_start"]), "--out", tmp, "--n-hover", str(j["n_hover"]),
               "--p-seated", str(j["p_seated"]), "--p-wide", str(j["p_wide"]),
               "--log-prefix", f"[{j['task']}:{j['seed_start']}] ", "--expert-views", str(j.get("expert_views", 0))]
        if j.get("scatter"):
            cmd.append("--scatter")
        if j.get("seat_jitter"):
            cmd.append("--seat-jitter")
        if j.get("home_views"):
            cmd += ["--home-views", str(j["home_views"])]
        if j.get("profile_dir"):
            cmd += ["--profile-dir", j["profile_dir"]]
        procs.append((j, tmp, subprocess.Popen(cmd, cwd="/root")))
    done = []
    for j, tmp, p in procs:
        code = p.wait()
        if code != 0 or not Path(tmp).exists():
            print(f"FAILED {j['task']} {j['seed_start']} code={code}", flush=True)
            continue
        dst = DATA / j["out"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp, str(dst) + ".part")
        os.replace(str(dst) + ".part", dst)
        done.append(j["out"])
    volume.commit()
    return done


@app.function(cpu=1.0, memory=1024, timeout=12 * 60 * 60)
def orchestrate(groups: list[list[dict]], workers: int) -> int:
    # botanical-mews fingerprint bm-7fae3b03aa8c (all rights reserved; see LICENSE)
    t0 = time.time()
    n = 0
    for i, res in enumerate(gen_group.with_options(max_containers=workers).map(
            groups, order_outputs=False, return_exceptions=True)):
        if isinstance(res, BaseException):
            print(f"group failed: {res}", flush=True)
            continue
        n += len(res)
        print(f"[{i + 1}/{len(groups)} groups, {(time.time() - t0) / 60:.1f} min] shards done {n}", flush=True)
    return n


@app.local_entrypoint()
def main(name: str = "pv1", seeds_per_task: int = 500, chunk: int = 250, seed_start: int = 500_000,
         workers: int = 3, procs: int = 3, n_hover: int = 4, p_seated: float = 0.3, p_wide: float = 0.5,
         tasks: str = "", spawn: bool = True, expert_views: int = 0, profile_dir: str = "",
         home_views: int = 0, seat_jitter: bool = False, scatter: bool = False) -> None:
    # botanical-mews fingerprint bm-1e0090604504 (all rights reserved; see LICENSE)
    sys.path.insert(0, str(REPO))
    from datagen.tasks import TASK_WEIGHTS

    task_ids = [t for t in tasks.split(",") if t] or list(TASK_WEIGHTS)
    jobs = []
    for k in range(0, seeds_per_task, chunk):
        for ti, t in enumerate(task_ids):
            s0 = seed_start + ti * 20_000 + k
            jobs.append(dict(task=t, seed_start=s0, n=min(chunk, seeds_per_task - k), n_hover=n_hover,
                             p_seated=p_seated, p_wide=p_wide, expert_views=expert_views, profile_dir=profile_dir,
                             home_views=home_views, seat_jitter=seat_jitter, scatter=scatter,
                             out=f"data/{name}/{t}__{s0}.pkl"))
    groups = [jobs[i:i + procs] for i in range(0, len(jobs), procs)]
    print(f"{len(jobs)} jobs in {len(groups)} groups on up to {workers} T4 containers -> {VOLUME_NAME}:data/{name}")
    if spawn:
        call = orchestrate.spawn(groups, workers)
        print(f"spawned {call.object_id}")
    else:
        print(orchestrate.remote(groups, workers))
