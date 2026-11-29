# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-3eb30a04db1c.
"""Evaluate an exported (or training) checkpoint on the held-out shards on Modal GPUs, in parallel.

    ~/.venvs/rc-modal/bin/python -m modal run perception/modal_evaluate.py --ckpt runs/kp-r34/last.pt \
        --data data/pv1-eval [--limit 0] [--groups 4] [--out-name kp-r34]
Writes rc-perception:eval/<out-name>.json and prints the summary. With --export also writes the runtime
weights layout to rc-perception:export/<out-name>/perception/{model.pt,config.json}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

import shutil
import tempfile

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

app = modal.App("rc-perception-eval", image=image)
volume = modal.Volume.from_name("rc-perception", create_if_missing=True)


def _eval_group(ckpt: str, paths: list[str], limit: int, hover: bool, device: str | None, domain: str = "") -> dict:
    # botanical-mews fingerprint bm-546ed5afe571 (all rights reserved; see LICENSE)
    import tempfile

    sys.path.insert(0, "/root")
    from perception.evaluate import run
    from perception.export import export
    from policy.perception.estimator import SceneEstimator

    if device == "cpu":
        import torch
        torch.set_num_threads(8)
    tmp = tempfile.mkdtemp()
    dst = export(str(DATA / ckpt), tmp, fp16=True)
    if domain:
        for f in ("domain.pt", "domain.json"):
            shutil.copyfile(DATA / domain / f, dst / f)
    est = SceneEstimator.load(tmp, device=device)
    return run(est, [str(DATA / p) for p in paths], limit, hover)


@app.function(gpu="L4", cpu=4.0, memory=16384, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def eval_group(ckpt: str, paths: list[str], limit: int, hover: bool, domain: str = "") -> dict:
    return _eval_group(ckpt, paths, limit, hover, None, domain)


@app.function(cpu=8.0, memory=16384, timeout=3 * 60 * 60, volumes={str(DATA): volume})
def eval_group_cpu(ckpt: str, paths: list[str], limit: int, hover: bool, domain: str = "") -> dict:
    return _eval_group(ckpt, paths, limit, hover, "cpu", domain)


@app.function(cpu=2.0, memory=8192, timeout=3 * 60 * 60, volumes={str(DATA): volume})
def orchestrate(ckpt: str, data: str, limit: int, groups: int, out_name: str, hover: bool, do_export: bool,
                cpu: bool = False, domain: str = "") -> str:
    # botanical-mews fingerprint bm-dfde8b39325b (all rights reserved; see LICENSE)
    sys.path.insert(0, "/root")
    from perception.evaluate import merge, report

    volume.reload()
    paths = []
    for item in data.split(","):
        paths += sorted(str(p.relative_to(DATA)) for p in (DATA / item).glob("*.pkl"))
    if do_export:
        from perception.export import export
        export(str(DATA / ckpt), str(DATA / "export" / out_name), fp16=True)
    chunks = [paths[i::groups] for i in range(groups)]
    fn = eval_group_cpu if cpu else eval_group
    res = list(fn.starmap([(ckpt, c, limit, hover, domain) for c in chunks if c]))
    txt = json.dumps(report(merge(res)), indent=1)
    (DATA / "eval").mkdir(exist_ok=True)
    (DATA / "eval" / f"{out_name}.json").write_text(txt)
    volume.commit()
    return txt


@app.function(cpu=2.0, memory=8192, timeout=600, volumes={str(DATA): volume})
def export_only(ckpt: str, out_name: str) -> str:
    sys.path.insert(0, "/root")
    from perception.export import export

    volume.reload()
    dst = export(str(DATA / ckpt), str(DATA / "export" / out_name), fp16=True)
    volume.commit()
    return str(dst)


@app.local_entrypoint()
def main(ckpt: str = "runs/kp-r34/last.pt", data: str = "data/pv1-eval", limit: int = 0, groups: int = 4,
         out_name: str = "", hover: bool = True, export: bool = False, export_only_: bool = False,
         cpu: bool = False, domain: str = "") -> None:
    out_name = out_name or ckpt.replace("/", "_").replace(".pt", "")
    if export_only_:
        print(export_only.remote(ckpt, out_name))
        return
    print(orchestrate.remote(ckpt, data, limit, groups, out_name, hover, export, cpu, domain))
