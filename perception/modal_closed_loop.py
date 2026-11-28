"""Closed-loop end-to-end test on Modal (T4 + EGL): policy/scripted_policy.py with the real scene estimator.

    ~/.venvs/rc-modal/bin/python -m modal run perception/modal_closed_loop.py \
        --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-9 --perception export/kp-r34 [--profile public]

--perception is a folder on volume rc-perception (holding perception/ or config.json + model.pt); the planner
assets are uploaded from weights_out/planner. One container per task (max 3 at a time).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ENGINE_SRC = REPO / "pack" / "reality-check-practice" / "engine" / "rc_engine"
DATA = Path("/vol")
_NVIDIA_EGL_ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'


def _snapshot(src: Path, name: str, ignore=("__pycache__", "*.pyc", ".*", "*.pkl")) -> str:
    if not modal.is_local():
        return str(src)
    staging = Path(tempfile.mkdtemp(prefix=f"rc-{name}-")) / name
    shutil.copytree(src, staging, ignore=shutil.ignore_patterns(*ignore))
    return str(staging)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libglvnd0", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "timm==1.0.31", "numpy<2.3", "pillow", "scipy",
                 "mujoco==4.0.1", "fastapi", "uvicorn", "pydantic")
    .run_commands("mkdir -p /usr/share/glvnd/egl_vendor.d",
                  f"echo '{_NVIDIA_EGL_ICD}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all",
          "PYTHONPATH": "/root:/root/engine:/root/rc_sdk", "PYTHONUNBUFFERED": "1",
          "RC_WEIGHTS_DIR": "/root/weights"})
    .add_local_dir(str(ENGINE_SRC), remote_path="/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(_snapshot(REPO / "datagen", "datagen"), remote_path="/root/datagen")
    .add_local_dir(_snapshot(HERE, "perception"), remote_path="/root/perception")
    .add_local_dir(_snapshot(REPO / "policy", "policy"), remote_path="/root/policy")
    .add_local_dir(_snapshot(REPO / "rc_sdk", "rc_sdk"), remote_path="/root/rc_sdk")
    .add_local_dir(str(REPO / "weights_out" / "planner"), remote_path="/root/weights/planner")
)
app = modal.App("rc-perception-closed-loop", image=image)
volume = modal.Volume.from_name("rc-perception", create_if_missing=True)


@app.function(gpu="T4", cpu=4.0, memory=16384, timeout=3 * 60 * 60, volumes={str(DATA): volume})
def run_task(task: str, seeds: str, perception: str, profile: str, room: str) -> str:
    cmd = [sys.executable, "-m", "perception.test_closed_loop", "--tasks", task, "--seeds", seeds,
           "--perception", str(DATA / perception), "--profile", profile, "-v"]
    if room:
        cmd += ["--room", room]
    out = subprocess.run(cmd, cwd="/root", capture_output=True, text=True)
    lines = [ln for ln in (out.stdout + out.stderr).splitlines()
             if not ln.startswith(("Warning", "  warnings.warn")) and "UserWarning" not in ln]
    return "\n".join(lines[-80:])


@app.local_entrypoint()
def main(tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "0-9",
         perception: str = "export/kp-r34", profile: str = "public", room: str = "") -> None:
    jobs = [(t, seeds, perception, profile, room) for t in tasks.split(",") if t]
    for res in run_task.with_options(max_containers=3).starmap(jobs):
        print(res, flush=True)
