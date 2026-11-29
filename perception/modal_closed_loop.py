# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-e477e947eb00.
"""Closed-loop end-to-end test on Modal: policy/scripted_policy.py with the real scene estimator, on CPU
containers (OSMesa rendering, CPU torch; images are only rendered when the policy reads them, so no GPU is
needed and the workspace GPU quota is left alone).

    ~/.venvs/rc-modal/bin/python -m modal run perception/modal_closed_loop.py --tasks all --seeds 7000-7007 \
        --profiles public,wide --perception export/kp-r34 --name cl-r34

--perception is a folder on volume rc-perception (holding perception/ or config.json + model.pt); the planner
assets are uploaded from weights_out/planner. One container per (task, profile). Results:
rc-perception:eval/<name>.jsonl (one line per episode) and a printed per-task table + failure list.
"""
from __future__ import annotations

import os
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
# RC_CL_SNAPSHOT=<dir holding datagen/ and policy/>: test a frozen planner + policy snapshot (so runs launched
# minutes apart compare the same code even while the working tree changes); default: the working tree.
SNAP = Path(os.environ.get("RC_CL_SNAPSHOT", str(REPO)))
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
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
          "PYTHONPATH": "/root:/root/engine:/root/rc_sdk", "PYTHONUNBUFFERED": "1",
          "RC_WEIGHTS_DIR": "/root/weights", "OMP_NUM_THREADS": "4"})
    .add_local_dir(str(ENGINE_SRC), remote_path="/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(_snapshot(SNAP / "datagen", "datagen"), remote_path="/root/datagen")
    .add_local_dir(_snapshot(HERE, "perception"), remote_path="/root/perception")
    .add_local_dir(_snapshot(SNAP / "policy", "policy"), remote_path="/root/policy")
    .add_local_dir(_snapshot(REPO / "rc_sdk", "rc_sdk"), remote_path="/root/rc_sdk")
    .add_local_dir(str(REPO / "weights_out" / "planner"), remote_path="/root/weights/planner")
)
app = modal.App("rc-perception-closed-loop", image=image)
volume = modal.Volume.from_name("rc-perception", create_if_missing=True)


@app.function(cpu=4.0, memory=12288, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def run_task(task: str, seeds: str, perception: str, profile: str, room: str, oracle: bool = False) -> list[dict]:
    # botanical-mews fingerprint bm-0923a5e875c6 (all rights reserved; see LICENSE)
    import json

    cmd = [sys.executable, "-m", "perception.test_closed_loop", "--tasks", task, "--seeds", seeds,
           "--perception", str(DATA / perception), "--profile", profile, "--device", "cpu"]
    if oracle:
        cmd.append("--oracle")
    if room:
        cmd += ["--room", room]
    out = subprocess.run(cmd, cwd="/root", capture_output=True, text=True)
    eps = [json.loads(ln[len("EPISODE "):]) for ln in out.stdout.splitlines() if ln.startswith("EPISODE ")]
    if out.returncode != 0 or not eps:
        tail = "\n".join((out.stdout + out.stderr).splitlines()[-30:])
        eps.append({"task": task, "profile": profile, "error": f"exit {out.returncode}: {tail}"})
    return eps


@app.function(cpu=4.0, memory=12288, timeout=60 * 60, volumes={str(DATA): volume})
def run_debug(task: str, seed: int, profile: str, oracle: bool, perception: str, name: str, every: int) -> str:
    # botanical-mews fingerprint bm-46ae059461f2 (all rights reserved; see LICENSE)
    out = DATA / "debug" / name / f"{task}_{seed}_{profile}"
    cmd = [sys.executable, "-m", "perception.debug_episode", "--task", task, "--seed", str(seed), "--profile", profile,
           "--out", str(out), "--every", str(every), "--device", "cpu"]
    cmd += ["--oracle"] if oracle else ["--perception", str(DATA / perception)]
    res = subprocess.run(cmd, cwd="/root", capture_output=True, text=True)
    volume.commit()
    lines = [ln for ln in (res.stdout + res.stderr).splitlines() if ln.startswith(("{", "task ", "[rc-scripted]", "Trace", "  File"))
             or "Error" in ln]
    return "\n".join(lines[-40:])


@app.function(cpu=8.0, memory=12288, timeout=60 * 60, volumes={str(DATA): volume})
def run_module(module: str, args: list[str]) -> str:
    """Run `python -m <module> <args>` in this image (engine + policy + perception); {VOL} in args -> /vol."""
    args = [x.replace("{VOL}", str(DATA)) for x in args]
    res = subprocess.run([sys.executable, "-m", module, *args], cwd="/root", capture_output=True, text=True)
    lines = [ln for ln in (res.stdout + res.stderr).splitlines() if "Warning" not in ln and "warn(" not in ln]
    return "\n".join(lines[-60:])


@app.function(cpu=1.0, memory=2048, timeout=600, volumes={str(DATA): volume})
def save(name: str, lines: list[str]) -> None:
    (DATA / "eval").mkdir(exist_ok=True)
    (DATA / "eval" / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
    volume.commit()


@app.local_entrypoint()
def main(tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "7000-7007",
         perception: str = "export/kp-r34", profiles: str = "public", room: str = "", name: str = "cl",
         containers: int = 30, oracle: bool = False, debug: str = "", every: int = 4, module: str = "",
         margs: str = "") -> None:
    # botanical-mews fingerprint bm-eba4361b375e (all rights reserved; see LICENSE)
    import collections
    import json

    if module:  # run any module in the image, e.g. --module perception.bias_check --margs "--perception {VOL}/export/x"
        print(run_module.remote(module, margs.split()))
        return

    if debug:  # "task:seed:profile,..." -> per-step traces + frames on rc-perception:debug/<name>/
        jobs = [(t, int(sd), pr, oracle, perception, name, every) for t, sd, pr in (x.split(":") for x in debug.split(","))]
        for r in run_debug.starmap(jobs, order_outputs=False):
            print(r, flush=True)
        return

    if tasks == "all":
        sys.path.insert(0, str(REPO))
        from datagen.tasks import TASK_WEIGHTS
        tasks = ",".join(TASK_WEIGHTS)
    jobs = [(t, seeds, perception, p, room, oracle) for p in profiles.split(",") for t in tasks.split(",") if t]
    print(f"{len(jobs)} jobs on up to {containers} CPU containers", flush=True)
    eps = []
    for res in run_task.with_options(max_containers=containers).starmap(jobs, order_outputs=False):
        eps += res
        for e in res:
            if "error" in e:
                print(f"ERROR {e['task']} [{e['profile']}]: {e['error']}", flush=True)
        eps_ok = [e for e in res if "error" not in e]
        if eps_ok:
            ok = sum(e["success"] for e in eps_ok)
            print(f"{eps_ok[0]['task']:32s} [{eps_ok[0]['profile']}] {ok}/{len(eps_ok)}", flush=True)
    save.remote(name, [json.dumps(e, default=str) for e in eps])
    good = [e for e in eps if "error" not in e]
    table = collections.defaultdict(lambda: collections.Counter())
    for e in good:
        table[e["task"]][e["profile"] + "_n"] += 1
        table[e["task"]][e["profile"] + "_ok"] += int(e["success"])
    profs = sorted({e["profile"] for e in good})
    print("\nTASK".ljust(34) + "".join(f"{p:>12s}" for p in profs))
    for t in sorted(table):
        print(t.ljust(33) + "".join(f"{table[t][p + '_ok']:>6d}/{table[t][p + '_n']:<5d}" for p in profs))
    for p in profs:
        n = sum(table[t][p + "_n"] for t in table)
        k = sum(table[t][p + "_ok"] for t in table)
        print(f"TOTAL {p}: {k}/{n} = {100 * k / max(n, 1):.1f}%  mean score "
              f"{sum(e['score'] for e in good if e['profile'] == p) / max(n, 1):.1f}")
    print("\nFAILURES")
    for e in good:
        if not e["success"]:
            print(f"  {e['task']} seed={e['seed']} [{e['profile']}] room={e.get('room')} steps={e['steps']}: "
                  f"{e['diagnosis']} | step0={e.get('step0')} calls={e.get('calls')} | {e['instruction']!r}")
            for n in e.get("notes", [])[:6]:
                print(f"        {n}")
    kinds = collections.Counter(e["diagnosis"].split(":")[0] for e in good if not e["success"])
    print("\nfailure kinds:", dict(kinds))
