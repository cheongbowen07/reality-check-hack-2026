"""Real-weight replay on the judged v13 amd64 image.

RC_BUNDLE=/path/to/reality-check-practice modal run scripts/modal_eval_pi05.py
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

import modal

REPO = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get("RC_BUNDLE", Path.home() / "bundle2"))
ENGINE_SHA = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
IMAGE = ("ghcr.io/lucasucal/rc-policy@"
         "sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4")
MODEL = "cheongbowen07/pi05-rc-stock"
REVISION = "34229fea338753c91761be27f084fe0b5b83bab6"
CACHE = "/model-cache"
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
GPU = ["L40S", "A100-80GB", "A100"]
ACT_BUDGET = 90.0
MAX_STEPS = 1200

app = modal.App("rc-pi05-guard-real-eval")
volume = modal.Volume.from_name("rc-pi05-guard-eval", create_if_missing=True)
weights_mount = {CACHE: volume}
fetch_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.33.0")
eval_image = (
    modal.Image.from_registry(IMAGE)
    .dockerfile_commands("USER root", "ENTRYPOINT []")
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MUJOCO_GL": "egl",
          "NVIDIA_DRIVER_CAPABILITIES": "all", "RC_SAFETY_STOP": "measure",
          "RC_PI05_CHUNK": "16", "RC_RENDER_OFFSAMPLES": "0", "PYTHONPATH": "/eval-engine"})
    .add_local_dir(BUNDLE / "engine" / "rc_engine", "/eval-engine/rc_engine")
    .add_local_dir(REPO / "policy", "/eval-repo/policy")
    .add_local_dir(REPO / "examples", "/eval-repo/examples")
    .add_local_dir(REPO / "scripts" / "sample_obs", "/eval-repo/scripts/sample_obs")
    .add_local_file(REPO / "manifest.json", "/eval-repo/manifest.json")
    .add_local_file(REPO / "scripts" / "selftest.py", "/eval-repo/scripts/selftest.py")
    .add_local_file(REPO / "scripts" / "make_example_weights.py", "/eval-repo/scripts/make_example_weights.py")
)


@app.function(image=fetch_image, volumes=weights_mount, timeout=1800, cpu=4, memory=4096)
def fetch_snapshot() -> str:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(MODEL, revision=REVISION, cache_dir=CACHE))
    if path.name != REVISION or not (path / "model.safetensors").is_file():
        raise RuntimeError("pinned stock weights are missing")
    volume.commit()
    print(f"Downloaded {MODEL}@{REVISION}", flush=True)
    return str(path)


def runtime_info():
    from importlib.metadata import version

    import torch

    assert version("lerobot") == "0.7.0" and torch.cuda.is_available()
    print(json.dumps({"image": IMAGE, "engine": ENGINE_SHA, "model": MODEL, "revision": REVISION,
                      "gpu": torch.cuda.get_device_name(0), "lerobot": version("lerobot"),
                      "torch": torch.__version__, "mujoco": version("mujoco")}), flush=True)


@contextmanager
def pi05_submission(path: Path, *, selftest: bool):
    source = Path("/eval-repo")
    if selftest:
        shutil.copytree(source, path)
    else:
        shutil.copytree(source / "policy", path / "policy")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["entry_point"] = "policy.pi05_rc:Policy"
    (path / "manifest.json").write_text(json.dumps(manifest))
    yield path


@app.function(image=eval_image, gpu=GPU, volumes=weights_mount, timeout=1800, cpu=6, memory=32768)
def run_selftest(weights: str) -> str:
    runtime_info()
    with tempfile.TemporaryDirectory() as temporary, pi05_submission(Path(temporary) / "repo", selftest=True) as repo:
        result = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", weights],
                                cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(result.stdout, flush=True)
    if result.returncode or result.stdout.splitlines()[-1] != "ALL PASS":
        raise RuntimeError("the real-weight selftest did not reach ALL PASS")
    return result.stdout


def request(port: int, route: str, body: bytes | None = None, headers=None, timeout: float = 5):
    req = Request(f"http://127.0.0.1:{port}{route}", data=body, headers=headers or {})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response), response.headers


@contextmanager
def policy_server(root: Path, weights: str):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "RC_WEIGHTS_DIR": weights, "RC_SCRATCH": str(root.parent / "scratch"),
           "RC_SUBMISSION_DIR": str(root), "RC_POLICY_PORT": str(port), "PYTHONUNBUFFERED": "1"}
    Path(env["RC_SCRATCH"]).mkdir()
    process = subprocess.Popen([sys.executable, "-I", "-m", "rc_runtime",
                                "--submission", str(root), "--port", str(port)], env=env)
    try:
        started = time.monotonic()
        deadline = started + 900
        while process.poll() is None and time.monotonic() < deadline:
            try:
                ready, _ = request(port, "/readyz")
            except OSError:
                pass
            else:
                if ready.get("error"):
                    raise RuntimeError(f"policy startup failed: {ready}")
                if ready.get("ready"):
                    print(f"Policy ready in {time.monotonic() - started:.2f}s", flush=True)
                    break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"policy did not become ready (exit={process.poll()})")
        yield port
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run_episode(manager, port: int, task: str, seed: int) -> dict:
    env = manager.envs[task]
    peak_speed, elapsed = 0.0, 0.0
    samples = []
    original_check = env._check_box

    def check_and_measure(data):
        nonlocal peak_speed
        peak_speed = max(peak_speed, env._box.speed(data))
        original_check(data)

    start = manager.reset({"task_id": task, "seed": seed, "max_steps": MAX_STEPS, "options": {"profile": "public"}})
    env._check_box = check_and_measure
    episode_id = start["episode_id"]
    frame = start
    end_reason = "step_limit"
    print(f"Starting {task} seed={seed}", flush=True)
    try:
        while not frame["done"]:
            step = frame["step"]
            body = json.dumps({**frame["observation"], "episode_id": episode_id},
                              separators=(",", ":")).encode()
            headers = {"Content-Type": "application/json", "X-RC-Episode-Id": episode_id,
                       "X-RC-Step": str(step), "X-RC-Episode-Token": episode_id}
            started = time.monotonic()
            try:
                reply, echoed = request(port, "/act", body, headers, timeout=max(0.001, ACT_BUDGET - elapsed))
            except TimeoutError:
                end_reason = "act_budget_exceeded"
                samples.append(ACT_BUDGET - elapsed)
                elapsed = ACT_BUDGET
                break
            samples.append(time.monotonic() - started)
            elapsed += samples[-1]
            if elapsed >= ACT_BUDGET:
                end_reason = "act_budget_exceeded"
                break
            if (reply.get("episode_id"), reply.get("step")) != (episode_id, step) or (
                echoed.get("X-RC-Episode-Id"), echoed.get("X-RC-Step")
            ) != (episode_id, str(step)):
                raise RuntimeError("policy response did not echo the episode id and step")
            frame = manager.step({"episode_id": episode_id, "step": step, "action": reply["action"]})
            if frame["info"].get("protective_stop"):
                end_reason = "protective_stop"
            elif frame["success"]:
                end_reason = "done"
    finally:
        env._check_box = original_check
    return {"task": task, "seed": seed, "steps": frame["step"], "end_reason": end_reason,
            "protective_stop": frame.get("info", {}).get("protective_stop"),
            "peak_measured_tool0_mps": peak_speed, "act_calls": len(samples), "act_seconds": elapsed,
            "act_p50_seconds": statistics.median(samples), "act_max_seconds": max(samples)}


@app.function(image=eval_image, gpu=GPU, volumes=weights_mount, timeout=1800, cpu=6, memory=32768)
def run_task(weights: str, task: str) -> list[dict]:
    import mujoco
    from rc_engine.episode import EpisodeManager
    from rc_engine.tasks.tabletop import TabletopEnv

    runtime_info()
    assert mujoco.__version__ == "4.0.1"
    results = []
    with tempfile.TemporaryDirectory() as temporary, pi05_submission(Path(temporary) / "submission", selftest=False) as root:
        with policy_server(root, weights) as port, closing(TabletopEnv(task)) as env:
            manager = EpisodeManager({task: env}, jpeg_quality=90)
            for seed in (0, 1):
                result = run_episode(manager, port, task, seed)
                print("RESULT " + json.dumps(result), flush=True)
                results.append(result)
    return results


@app.local_entrypoint()
def main(prepare_only: bool = False):
    if (BUNDLE / "PUBLISHED_FROM").read_text().strip() != ENGINE_SHA:
        raise ValueError(f"RC_BUNDLE must point to the participant bundle published from {ENGINE_SHA}")
    weights = fetch_snapshot.remote()
    if prepare_only:
        return
    selftest_call = run_selftest.spawn(weights)
    calls = [run_task.spawn(weights, task) for task in TASKS]
    for label, call in zip(("selftest", *TASKS), (selftest_call, *calls)):
        print(f"Queued {label}: {call.object_id}", flush=True)
    for call in calls:
        print(json.dumps(call.get()), flush=True)
    selftest_call.get()
