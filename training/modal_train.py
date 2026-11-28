"""Run VLA fine-tuning (SmolVLA by default, or pi0.5) on a Modal GPU, and package checkpoints.

One-time setup (on your machine):
    pip install modal
    modal setup                      # log in; use the team's Modal account with the hackathon credits

Start a run (from the repo root; scripts/train_on_modal.py wraps these):
    modal run --detach training/modal_train.py --job-name smolvla-v1
    modal run --detach training/modal_train.py --job-name pi05-v1 --model pi05
    modal run --detach training/modal_train.py --job-name smolvla-sim1 --sim --sim-path datasets/sim-v1

`--detach` keeps it running after you close the terminal. Watch logs in the Modal dashboard.
Checkpoints land in the Modal volume "rc-smolvla-runs" under <job-name>/checkpoints/<step>/.

--sim mounts the Modal volume "rc-sim-data" (change with --sim-volume) at /simdata and trains on
the dataset at /simdata/<--sim-path> (e.g. datasets/sim-v1). A dataset that already contains the
real data ("...-with-real") is used as is; a sim-only one (or a comma-separated list of them) is
merged with the real dataset first (training/rc_merge.py), cached in rc-smolvla-runs under _datasets/.

Package a checkpoint into the /weights layout on the volume, run the policy self-test and a
latency benchmark on it, and optionally upload it to Hugging Face (needs a Modal secret named
"huggingface" holding HF_TOKEN: `modal secret create huggingface HF_TOKEN=hf_...`):
    modal run training/modal_train.py::package --job-name pi05-v1 --step last
    modal run training/modal_train.py::package --job-name pi05-v1 --step last --upload your-org/rc-pi05

Any other lerobot-train flag can be passed through with --extra, for example:
    modal run --detach training/modal_train.py --job-name t1 --extra "--policy.optimizer_lr=5e-5"
"""

from __future__ import annotations

import shlex
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GPU = "H100"  # A100-80GB also works for both models

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    # Same LeRobot version as the judged image, so the checkpoint format matches.
    .pip_install("lerobot[smolvla,pi,training,av-dep]==0.7.0", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(HERE), remote_path="/root/training", ignore=["logs", "__pycache__"])
    # The policy repo pieces the `package` function needs (self-test + benchmark).
    .add_local_dir(str(ROOT / "policy"), remote_path="/root/repo/policy", ignore=["__pycache__"])
    .add_local_dir(str(ROOT / "rc_sdk"), remote_path="/root/repo/rc_sdk", ignore=["__pycache__"])
    .add_local_dir(str(ROOT / "scripts"), remote_path="/root/repo/scripts", ignore=["__pycache__"])
)

app = modal.App("rc-smolvla", image=image)
runs = modal.Volume.from_name("rc-smolvla-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("rc-hf-cache", create_if_missing=True)
BASE_VOLUMES = {"/runs": runs, "/root/.cache/huggingface": hf_cache}

ENTRY_POINTS = {
    "smolvla": "policy.smolvla_policy:RCSmolVLAPolicy",
    "pi05": "policy.pi05_policy:RCPi05Policy",
}


@app.function(gpu=GPU, timeout=12 * 60 * 60, cpu=16, memory=131072, volumes=BASE_VOLUMES)
def train(job_name: str, steps: int, batch_size: int, save_freq: int, extra: str,
          model: str = "smolvla", sim: bool = False, sim_path: str = "") -> None:
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "/root/training/train_vla.py",
        f"--rc_model={model}",
        f"--output_dir=/runs/{job_name}",
        f"--job_name={job_name}",
    ]
    # 0 = keep the model's default from train_vla.py
    for flag, value in (("--steps", steps), ("--batch_size", batch_size), ("--save_freq", save_freq)):
        if value:
            cmd.append(f"{flag}={value}")
    try:
        if sim:
            sys.path.insert(0, "/root/training")
            import rc_merge

            data_root = rc_merge.resolve(Path("/simdata"), sim_path, Path("/runs/_datasets"))
            runs.commit()
            cmd += [f"--dataset.repo_id=local/{data_root.name}", f"--dataset.root={data_root}"]
        cmd += shlex.split(extra)
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        runs.commit()
        hf_cache.commit()
    print(f"Done. Checkpoints in volume rc-smolvla-runs at {job_name}/checkpoints/", flush=True)


@app.function(gpu=GPU, timeout=2 * 60 * 60, cpu=8, memory=98304, volumes=BASE_VOLUMES)
def package_weights(job_name: str, step: str, upload: str = "", bench_calls: int = 20) -> None:
    """Checkpoint -> /runs/<job>/weights/<step> (the /weights layout), self-test, benchmark, upload."""
    import json
    import os
    import resource
    import shutil
    import statistics
    import subprocess
    import sys
    import time

    ckpt = Path(f"/runs/{job_name}/checkpoints/{step}/pretrained_model")
    if not (ckpt / "config.json").is_file():
        raise SystemExit(f"no checkpoint at {ckpt}")
    kind = json.loads((ckpt / "config.json").read_text())["type"]
    real_step = Path(os.path.realpath(ckpt.parent)).name  # resolves "last"
    out = Path(f"/runs/{job_name}/weights/{real_step}")
    subprocess.run([sys.executable, "/root/repo/scripts/package_weights.py", str(ckpt), str(out)], check=True)
    runs.commit()

    # A writable copy of the policy repo with the matching entry point.
    repo = Path("/tmp/repo")
    shutil.rmtree(repo, ignore_errors=True)
    shutil.copytree("/root/repo", repo)
    (repo / "manifest.json").write_text(json.dumps(
        {"contract": "v0", "schema_version": 3, "entry_point": ENTRY_POINTS[kind]}))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}  # as when judged
    print(f"\n===== selftest ({kind}, {out})", flush=True)
    result = subprocess.run([sys.executable, str(repo / "scripts" / "selftest.py"), "--weights", str(out)],
                            cwd=repo, env=env, capture_output=True, text=True)
    print(result.stdout[-6000:], result.stderr[-3000:], sep="\n", flush=True)
    selftest_ok = result.stdout.strip().endswith("ALL PASS")

    if upload and selftest_ok:
        # in a subprocess: this process is about to go offline for the benchmark
        code = ("import sys; from huggingface_hub import HfApi; api = HfApi(); "
                "api.create_repo(sys.argv[1], repo_type='model', private=False, exist_ok=True); "
                "c = api.upload_folder(repo_id=sys.argv[1], folder_path=sys.argv[2], repo_type='model', "
                "commit_message=sys.argv[3]); "
                "print(f'Uploaded: https://huggingface.co/{sys.argv[1]}  commit {c.oid}'); "
                "print('Submit that commit SHA as the model revision.')")
        subprocess.run([sys.executable, "-c", code, upload, str(out), f"Upload {job_name} step {real_step}"],
                       check=True)
    elif upload:
        print("NOT uploading: the self-test did not end with ALL PASS.", flush=True)

    print(f"\n===== latency benchmark: {bench_calls} /act calls", flush=True)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "RC_WEIGHTS_DIR": str(out)})
    sys.path[:0] = [str(repo), str(repo / "rc_sdk"), str(repo / "scripts")]
    import importlib

    import torch
    from selftest import sample_observation

    module, attr = ENTRY_POINTS[kind].split(":")
    policy = getattr(importlib.import_module(module), attr)()
    t0 = time.monotonic()
    policy.load()
    load_s = time.monotonic() - t0
    times = []
    for i in range(bench_calls):
        obs = sample_observation(step=16 * i, episode_id="bench")
        t0 = time.monotonic()
        action = policy.act(obs)
        times.append(time.monotonic() - t0)
    n_actions = len(action.get("actions", [action]))
    steady = sorted(times[1:]) or times
    p50 = statistics.median(steady)
    p95 = steady[min(len(steady) - 1, int(0.95 * len(steady)))]
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    gpu_name = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    print(f"[bench] {kind} on {gpu_name}: load {load_s:.1f} s; first act {times[0] * 1000:.0f} ms; "
          f"steady p50 {p50 * 1000:.0f} ms, p95 {p95 * 1000:.0f} ms per call, {n_actions} actions per call; "
          f"=> {1200 / n_actions * p50:.1f} s of /act per 1200-step episode (budget 90 s); "
          f"peak RSS {rss_gb:.1f} GB, peak CUDA allocated {gpu_gb:.1f} GB", flush=True)
    print(f"Weights folder: volume rc-smolvla-runs at {job_name}/weights/{real_step}", flush=True)


@app.local_entrypoint()
def main(
    job_name: str = "smolvla-v1",
    model: str = "smolvla",
    steps: int = 0,
    batch_size: int = 0,
    save_freq: int = 0,
    extra: str = "",
    sim: bool = False,
    sim_volume: str = "rc-sim-data",
    sim_path: str = "",
) -> None:
    fn = train
    if sim and not sim_path:
        raise SystemExit(f"--sim needs --sim-path, e.g. datasets/sim-v1 (see: modal volume ls {sim_volume} datasets)")
    if sim:
        fn = train.with_options(volumes={**BASE_VOLUMES, "/simdata": modal.Volume.from_name(sim_volume)})
    # spawn() returns at once; with `modal run --detach` the job keeps running after we exit.
    call = fn.spawn(job_name, steps, batch_size, save_freq, extra, model, sim, sim_path)
    data = f"real + sim (volume {sim_volume}/{sim_path})" if sim else "real"
    print(f"Spawned {model} training job {job_name} on {data} data (function call {call.object_id}).")
    print("Follow it in the Modal dashboard: app 'rc-smolvla'.")


@app.local_entrypoint()
def package(job_name: str, step: str = "last", upload: str = "", bench_calls: int = 20) -> None:
    fn = package_weights
    if upload:
        fn = package_weights.with_options(secrets=[modal.Secret.from_name("huggingface")])
    fn.remote(job_name, step, upload, bench_calls)
