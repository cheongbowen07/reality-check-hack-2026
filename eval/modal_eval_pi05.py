"""Evaluate a pi0.5 checkpoint on the participant engine, one GPU worker per task."""

import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACK_COMMIT = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
PACK = Path(os.environ.get("RC_PRACTICE_PACK", ROOT.parent / "reality-check-practice-a4979fcf"))
ENGINE = PACK / "engine"
RUNNER = PACK / "runner"
TASK_PACK = os.environ.get("RC_EVAL_TASK_PACK")
SCHEDULE_JOB = os.environ.get("RC_EVAL_SCHEDULE_JOB", "")
MOUNT = Path("/results")
TRAIN_PATH = "/ckpt"
CPU, MEMORY_MIB = 8, 24576
GPUS = ["A10G", "L40S"]
CHECKPOINT_CPU, CHECKPOINT_MEMORY_MIB = 16, 32768
CHECKPOINT_GPUS = ["H100", "L40S"]
H100_RATE = 0.001097
GPU_RATES = {"A10G": 0.000306, "L40S": 0.000542, "H100": H100_RATE, "H200": H100_RATE}
HF_CHECKPOINT_REPO = "cheongbowen07/pi05-rc-ft1"
GEMMA_NOTICE = """NOTICE

This checkpoint modifies the pi0.5 weights from https://huggingface.co/lerobot/pi05_base
(Physical Intelligence, ported to LeRobot by Hugging Face) by fine-tuning.
It redistributes the PaliGemma tokenizer from https://huggingface.co/google/paligemma-3b-pt-224.

Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms
Use is also subject to the Gemma Prohibited Use Policy at ai.google.dev/gemma/prohibited_use_policy.
"""
IGNORE = ["**/__pycache__", "**/*.pyc", "**/.venv"]

base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install("mujoco==4.0.1", "pillow==13.0.0", "httpx==0.28.1", "numpy==2.2.6")
    .env({"PYTHONPATH": "/opt/engine:/opt/runner:/opt/repo:/opt/repo/rc_sdk",
          "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "LP_NUM_THREADS": str(CPU),
          "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_TELEMETRY": "1"})
)


def with_sources(image):
    if not modal.is_local():
        return image
    published_from = PACK / "PUBLISHED_FROM"
    if not published_from.is_file() or published_from.read_text().strip() != PACK_COMMIT:
        raise ValueError(f"RC_PRACTICE_PACK must point at participant bundle {PACK_COMMIT[:8]}")
    for local, remote in (
        (ENGINE / "rc_engine", "/opt/engine/rc_engine"),
        (RUNNER / "rc_runner", "/opt/runner/rc_runner"),
        *((ROOT / folder, f"/opt/repo/{folder}") for folder in ("expert", "datagen", "eval", "policy", "rc_sdk")),
    ):
        if not local.is_dir():
            raise ValueError(f"Missing {local}; point RC_PRACTICE_PACK at the extracted participant bundle")
        image = image.add_local_dir(local, remote, ignore=IGNORE)
    if TASK_PACK:
        image = image.add_local_dir(TASK_PACK, "/opt/task-packs", ignore=IGNORE)
    return image


app = modal.App("rc-eval-pi05")
volume = modal.Volume.from_name("rc-eval", create_if_missing=True)
train_volume = modal.Volume.from_name("rc-train").with_mount_options(read_only=True)
policy_image = with_sources(base.pip_install("lerobot[pi]==0.7.0"))


@app.function(image=policy_image,
              gpu=GPUS, cpu=CPU, memory=MEMORY_MIB, timeout=3600, single_use_containers=True,
              secrets=[modal.Secret.from_name("hf-token")], volumes={TRAIN_PATH: train_volume})
def grade_task(task_id, seeds, offset, model, revision, ckpt, room, guard, submitted_at):
    return _grade_task(task_id, seeds, offset, model, revision, ckpt, room, guard, submitted_at)


@app.function(image=policy_image, gpu=CHECKPOINT_GPUS, cpu=CHECKPOINT_CPU, memory=CHECKPOINT_MEMORY_MIB,
              timeout=3600, single_use_containers=True, env={"LP_NUM_THREADS": str(CHECKPOINT_CPU)},
              volumes={TRAIN_PATH: train_volume})
def grade_checkpoint_rep(task_id, seeds, offset, model, revision, ckpt, room, guard, submitted_at):
    return _grade_task(task_id, seeds, offset, model, revision, ckpt, room, guard, submitted_at)


def _grade_task(task_id, seeds, offset, model, revision, ckpt, room, guard, submitted_at):
    start = time.monotonic()
    queue_startup_seconds = max(0, time.time() - submitted_at)
    # Triton's native extension must load before the software renderer's LLVM.
    import_module("triton")

    from eval.pi05_grader import grade
    from torch import cuda

    device = cuda.get_device_name()
    gpu = "A10G" if "A10" in device else next((name for name in GPU_RATES if name in device), device)
    print(f"{task_id} {seeds}: GPU={device}", flush=True)

    if ckpt:
        from eval.checkpoints import checkpoint_path, ready_checkpoint

        snapshot = checkpoint_path(ckpt)
        if not snapshot.resolve().is_relative_to(Path(TRAIN_PATH).resolve()):
            raise ValueError(f"Checkpoint resolves outside the mounted training volume: {ckpt}")
        if not ready_checkpoint(snapshot):
            raise ValueError(f"Checkpoint is missing or incomplete: {ckpt}")
        print(f"{task_id}: using {ckpt}", flush=True)
    else:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(repo_id=model, revision=revision, token=os.environ["HF_TOKEN"]))
        revision = snapshot.name
        print(f"{task_id}: downloaded {model}@{revision} in {time.monotonic() - start:.1f}s", flush=True)
    os.environ["RC_WEIGHTS_DIR"] = str(snapshot)
    weight_setup_seconds = time.monotonic() - start

    def policy_factory():
        from policy.pi05_rc import Policy

        policy = Policy(guard=guard)
        policy.load()
        return policy

    report = grade(task_id, seeds, policy_factory,
                   pack="/opt/task-packs" if Path("/opt/task-packs").exists() else None, room=room, offset=offset)
    return {**report, "revision": revision or None, "worker_seconds": time.monotonic() - start,
            "queue_startup_seconds": queue_startup_seconds, "weight_setup_seconds": weight_setup_seconds, "gpu": gpu}


@app.function(image=with_sources(base.pip_install("lerobot==0.4.4")), cpu=CPU, memory=8192, timeout=2400)
def validate_planner_task(task_id, compare_recorder):
    import_module("triton")

    from eval.pi05_grader import validate_expert

    return validate_expert(task_id, compare_recorder)


@app.function(image=with_sources(base), timeout=2500)
def validate_planner():
    from eval.plan import PUBLIC_TASKS

    results = list(validate_planner_task.starmap((task_id, i == 0) for i, task_id in enumerate(PUBLIC_TASKS)))
    result = {"bundle_commit": PACK_COMMIT, "tasks": results}
    print(f"Results: {save_result.remote(f'expert-{uuid4().hex[:12]}', result)}", flush=True)
    return result


@app.function(volumes={str(MOUNT): volume})
def save_result(run_id, report):
    output = MOUNT / f"{run_id}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    volume.commit()
    return f"rc-eval:/{output.name}"


def run_grade(model="", revision="", tasks="", reps=0, ckpt="", room="", guard=False, sequential=False):
    from eval.checkpoints import TRAIN_PREFIX, checkpoint_path, checkpoint_run_id
    from eval.plan import PUBLIC_TASKS, estimate, group_task_results, jobs, worker_jobs

    if bool(model) == bool(ckpt) or (ckpt and revision):
        raise ValueError("Supply exactly one of --model or --ckpt; --revision only applies to --model")
    if room and room != "real_cell":
        raise ValueError("--room only supports real_cell")
    plan = jobs(tasks, reps)
    start = time.monotonic()
    if model and not revision:
        # Pin one revision for the entire parallel run, even if the model's branch moves mid-run.
        from urllib.parse import quote
        from urllib.request import Request, urlopen

        token = os.environ.get("HF_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with urlopen(Request(f"https://huggingface.co/api/models/{quote(model, safe='/')}", headers=headers),
                     timeout=30) as response:
            revision = json.load(response)["sha"]
    if ckpt:
        ckpt = f"{TRAIN_PREFIX}{checkpoint_path(ckpt)}"
    guard = guard or bool(ckpt)
    parallel = bool(ckpt) and not sequential
    workers_plan = list(worker_jobs(plan, parallel))
    print(f"Running {ckpt or f'{model}@{revision}'}: {len(plan)} tasks, "
          f"{sum(len(seeds) for _, seeds in plan)} repetitions, {len(workers_plan)} workers "
          f"({'guarded' if guard else 'unguarded'})", flush=True)
    run_id = (checkpoint_run_id(ckpt) if ckpt and not tasks and not reps and not room else
              f"pi05-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}")
    submitted_at = time.time()
    worker = grade_checkpoint_rep if parallel else grade_task
    cpu, memory = (CHECKPOINT_CPU, CHECKPOINT_MEMORY_MIB) if parallel else (CPU, MEMORY_MIB)
    workers = list(worker.starmap((task_id, seeds, offset, model, revision, ckpt, room, guard, submitted_at)
                                  for task_id, seeds, offset in workers_plan))
    revisions = {r["revision"] for r in workers}
    if len(revisions) != 1:
        raise RuntimeError(f"workers used different HF revisions: {sorted(revisions)}")
    results = group_task_results(workers)
    score = estimate(results)
    means = {r["task"]: r["mean_score"] for r in results}
    public_mean = sum(means[t] for t in PUBLIC_TASKS) / len(PUBLIC_TASKS) if set(PUBLIC_TASKS) <= means.keys() else None
    elapsed = time.monotonic() - start
    worker_seconds = sum(r["worker_seconds"] for r in workers)
    cpu_memory_rate = cpu * 0.0000131 + (memory / 1024) * 0.00000222
    gpus = {r["gpu"] for r in workers}
    cost = (sum(r["worker_seconds"] * (GPU_RATES[r["gpu"]] + cpu_memory_rate) for r in workers)
            if gpus <= GPU_RATES.keys() else None)
    report = {
        "model": model, "revision": revisions.pop(), "bundle_commit": PACK_COMMIT,
        "scorer": "engine-v2", "estimate": score, "public_mean": public_mean, "guarded": guard,
        "worker_mode": "per_repetition" if parallel else "per_task",
        "wall_seconds": elapsed, "worker_seconds": worker_seconds, "approx_compute_cost_usd": cost,
        "gpus": sorted(gpus), "cpu_cores": cpu, "memory_mib": memory, "tasks": results,
        "room": room or None, "tcp_force_limit_n": 150, "tcp_force_scene_matches_real_cell": room == "real_cell",
    }
    if ckpt:
        report["ckpt"] = ckpt
    path = save_result.remote(run_id, report)
    print(f"\n{'Task':<40} {'Reps':>4} {'Mean score':>10} {'Success':>8} {'Act ms/call':>11} "
          "TCP >150N  End reasons (success/steps/act_budget/protective_stop); stop limits")
    for row in results:
        latency = "—" if row["mean_act_ms"] is None else f"{row['mean_act_ms']:.1f}"
        counts = row["end_reason_counts"]
        endings = "/".join(str(counts[k]) for k in ("success", "steps", "act_budget", "protective_stop"))
        extras = ", ".join(f"{name}={count}" for name, count in counts.items()
                           if name not in ("success", "steps", "act_budget", "protective_stop") and count)
        stops = ", ".join(f"{limit}={count}" for limit, count in sorted(row["protective_stop_by_limit"].items()))
        print(f"{row['task']:<40} {len(row['episodes']):>4} {row['mean_score']:>10.2f} "
              f"{row['success_rate']:>8.1%} {latency:>11} {row['tcp_force_notice_count']:>9}  {endings}; {stops or '—'}"
              f"{f'; other: {extras}' if extras else ''}")
    print(f"Estimated score: {score:.2f}" if score is not None else "Estimated score: not available for a task subset")
    if public_mean is not None:
        print(f"Public mean: {public_mean:.2f}")
    cost_display = f"${cost:.2f}" if cost is not None else "unavailable (unknown GPU rate)"
    print(f"Wall: {elapsed:.1f}s; task compute: {worker_seconds:.1f}s; approximate Modal compute: {cost_display}")
    print("TCP-force notices use official real_cell resets." if room else
          "TCP-force notices use the graded scenes; use --room real_cell to match official practice.")
    print(f"Slowest worker startup/queue: {max(r['queue_startup_seconds'] for r in workers):.1f}s; "
          f"slowest model load: {max(r['model_load_seconds'] for r in workers):.1f}s")
    print(f"Results: {path}")
    return report


@app.local_entrypoint()
def main(model: str = "", revision: str = "", tasks: str = "", reps: int = 0, ckpt: str = "", job: str = "",
         room: str = "", guard: bool = False, sequential: bool = False):
    if job:
        if model or revision or tasks or reps or ckpt or room or guard or sequential:
            raise ValueError("--job runs the full grade and cannot be combined with other options")
        call_id = scan_latest.remote(job)
        if call_id:
            modal.FunctionCall.from_id(call_id).get()
        return
    run_grade(model, revision, tasks, reps, ckpt, room, guard, sequential)


@app.function(image=with_sources(base.pip_install("huggingface-hub==1.33.0")), timeout=3600,
              volumes={TRAIN_PATH: train_volume}, secrets=[modal.Secret.from_name("hf-token")])
def publish_checkpoint(ckpt: str):
    from huggingface_hub import CommitOperationAdd, HfApi

    from eval.checkpoints import TRAIN_PREFIX, checkpoint_path, ready_checkpoint

    path = checkpoint_path(ckpt)
    if not path.resolve().is_relative_to(Path(TRAIN_PATH).resolve()) or not ready_checkpoint(path):
        raise ValueError(f"Checkpoint is missing or incomplete: {ckpt}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(HF_CHECKPOINT_REPO, repo_type="model", private=True, exist_ok=True)
    files = sorted(f for pattern in ("config.json", "model.safetensors", "policy_*processor*", "tokenizer/**/*")
                   for f in path.glob(pattern) if f.is_file() and ".cache" not in f.relative_to(path).parts)
    operations = [CommitOperationAdd(path_in_repo=f.relative_to(path).as_posix(), path_or_fileobj=str(f))
                  for f in files]
    operations.append(CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=GEMMA_NOTICE.encode()))
    commit = api.create_commit(repo_id=HF_CHECKPOINT_REPO, repo_type="model", operations=operations,
                               commit_message=f"Publish checkpoint step {path.parent.name}")
    report = {"repo": HF_CHECKPOINT_REPO, "revision": commit.oid, "ckpt": f"{TRAIN_PREFIX}{path}"}
    print(json.dumps(report), flush=True)
    print(f"Results: {save_result.remote(f'publish-{commit.oid}', report)}", flush=True)
    return report


@app.function(image=with_sources(base), max_containers=1, timeout=7200)
def grade_checkpoint(ckpt):
    return run_grade(ckpt=ckpt)


@app.function(
    image=with_sources(base),
    volumes={TRAIN_PATH: train_volume, str(MOUNT): volume.with_mount_options(read_only=True)},
    schedule=modal.Period(minutes=20) if SCHEDULE_JOB else None,
    env={"RC_EVAL_SCHEDULE_JOB": SCHEDULE_JOB},
    max_containers=1,
)
def scan_latest(job: str = ""):
    from eval.checkpoints import latest_ungraded

    stats = grade_checkpoint.get_current_stats()
    if stats.backlog or stats.num_running_inputs:
        print("previous grade still running; skipping", flush=True)
        return None
    train_volume.reload()
    volume.reload()
    ckpt = latest_ungraded(job or SCHEDULE_JOB, Path(TRAIN_PATH), MOUNT)
    if ckpt is None:
        print("nothing new", flush=True)
        return None
    call = grade_checkpoint.spawn(ckpt)
    print(f"Grading {ckpt}: {call.object_id}", flush=True)
    return call.object_id
