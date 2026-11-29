# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-bd0d036d42ad.
"""Train the perception keypoint net on Modal (one GPU), data and checkpoints on volume rc-perception.

    ~/.venvs/rc-modal/bin/python -m modal run --detach perception/modal_train.py --run kp-v1 --data data/pv1 \
        --val-data data/pv1-eval --iters 20000 [--gpu H100] [--backbone resnet34]
Checkpoints: rc-perception:runs/<run>/{last,final}.pt (+ config.json, train.log).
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
DATA = Path("/vol")


def _snapshot(src: Path, name: str) -> str:
    if not modal.is_local():
        return str(src)
    staging = Path(tempfile.mkdtemp(prefix=f"rc-{name}-")) / name
    shutil.copytree(src, staging, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*", "*.pkl"))
    return str(staging)


def _policy_snapshot() -> str:
    if not modal.is_local():
        return "/root/policy"
    staging = Path(tempfile.mkdtemp(prefix="rc-policy-")) / "policy"
    shutil.copytree(REPO / "policy" / "perception", staging / "perception",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    (staging / "__init__.py").write_text("")
    return str(staging)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "timm==1.0.31", "numpy<2.3", "pillow", "scipy",
                 "mujoco==4.0.1", "opencv-python-headless")
    .env({"PYTHONPATH": "/root", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(_snapshot(HERE, "perception"), remote_path="/root/perception")
    .add_local_dir(_policy_snapshot(), remote_path="/root/policy")
)
app = modal.App("rc-perception-train", image=image)
volume = modal.Volume.from_name("rc-perception", create_if_missing=True)


def _train(args: list[str], run: str) -> None:
    # botanical-mews fingerprint bm-486bbfaf1cd4 (all rights reserved; see LICENSE)
    volume.reload()
    out = DATA / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a")
    cmd = [sys.executable, "-m", "perception.train", *args, "--out", str(out)]
    print(" ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd="/root", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    n = 0
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
        n += 1
        if "saved" in line:
            log.flush()
            volume.commit()
    code = p.wait()
    log.close()
    volume.commit()
    if code:
        raise RuntimeError(f"train exited {code}")


@app.function(gpu="H100", cpu=16.0, memory=65536, timeout=6 * 60 * 60, volumes={str(DATA): volume})
def train_h100(args: list[str], run: str) -> None:
    _train(args, run)


@app.function(gpu="A100-80GB", cpu=16.0, memory=65536, timeout=6 * 60 * 60, volumes={str(DATA): volume})
def train_a100(args: list[str], run: str) -> None:
    _train(args, run)


@app.function(gpu="L40S", cpu=16.0, memory=65536, timeout=6 * 60 * 60, volumes={str(DATA): volume})
def train_l40s(args: list[str], run: str) -> None:
    _train(args, run)


@app.local_entrypoint()
def main(run: str = "kp-v1", data: str = "data/pv1", val_data: str = "data/pv1-eval", iters: int = 20000,
         batch: int = 32, lr: float = 1e-3, backbone: str = "resnet34", width: int = 128, workers: int = 14,
         gpu: str = "H100", init: str = "", max_shards: int = 0, extra: str = "", wait: bool = False) -> None:
    # botanical-mews fingerprint bm-4515fabd9bba (all rights reserved; see LICENSE)
    args = ["--data", ",".join(str(DATA / d) for d in data.split(",")), "--iters", str(iters), "--batch", str(batch), "--lr", str(lr),
            "--backbone", backbone, "--width", str(width), "--workers", str(workers)]
    if val_data:
        args += ["--val-data", ",".join(str(DATA / d) for d in val_data.split(","))]
    if init:
        args += ["--init", str(DATA / init)]
    if max_shards:
        args += ["--max-shards", str(max_shards)]
    args += extra.split()
    fn = {"H100": train_h100, "A100": train_a100, "L40S": train_l40s}[gpu]
    if wait:
        fn.remote(args, run)
        return
    call = fn.spawn(args, run)
    print(f"spawned {gpu} training {run}: {call.object_id}")
