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
MOUNT = Path("/results")
CPU, MEMORY_MIB = 4, 24576
GPU = "L40S"
WORKER_RATE = 0.000542 + CPU * 0.0000131 + (MEMORY_MIB / 1024) * 0.00000222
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


@app.function(image=with_sources(base.pip_install("lerobot[pi]==0.7.0")),
              gpu=GPU, cpu=CPU, memory=MEMORY_MIB, timeout=3600, single_use_containers=True,
              secrets=[modal.Secret.from_name("hf-token")])
def grade_task(task_id, seeds, model, revision):
    # Triton's native extension must load before the software renderer's LLVM.
    import_module("triton")
    from huggingface_hub import snapshot_download

    from eval.pi05_grader import grade

    start = time.monotonic()
    snapshot = snapshot_download(repo_id=model, revision=revision, token=os.environ["HF_TOKEN"])
    os.environ["RC_WEIGHTS_DIR"] = snapshot
    print(f"{task_id}: downloaded {model}@{Path(snapshot).name} in {time.monotonic() - start:.1f}s", flush=True)

    def policy_factory():
        from policy.pi05_rc import Policy

        policy = Policy()
        policy.load()
        return policy

    report = grade(task_id, seeds, policy_factory, pack="/opt/task-packs" if Path("/opt/task-packs").exists() else None)
    return {**report, "revision": Path(snapshot).name, "worker_seconds": time.monotonic() - start}


@app.function(image=with_sources(base.pip_install("lerobot==0.4.4")), cpu=CPU, memory=8192, timeout=1200)
def validate_planner():
    import_module("triton")

    from eval.pi05_grader import validate_expert

    result = {"bundle_commit": PACK_COMMIT, **validate_expert()}
    print(f"Results: {save_result.remote(f'expert-{uuid4().hex[:12]}', result)}", flush=True)
    return result


@app.function(volumes={str(MOUNT): volume})
def save_result(run_id, report):
    output = MOUNT / f"{run_id}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    volume.commit()
    return f"rc-eval:/{output.name}"


def run_grade(model, revision="", tasks="", reps=0):
    from eval.plan import estimate, jobs

    plan = jobs(tasks, reps)
    start = time.monotonic()
    if not revision:
        # Pin one revision for the entire parallel run, even if the model's branch moves mid-run.
        from urllib.parse import quote
        from urllib.request import Request, urlopen

        token = os.environ.get("HF_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with urlopen(Request(f"https://huggingface.co/api/models/{quote(model, safe='/')}", headers=headers),
                     timeout=30) as response:
            revision = json.load(response)["sha"]
    print(f"Running {model}@{revision}: {len(plan)} tasks, {sum(len(seeds) for _, seeds in plan)} repetitions",
          flush=True)
    run_id = f"pi05-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    results = list(grade_task.starmap((task_id, seeds, model, revision) for task_id, seeds in plan))
    revisions = {r["revision"] for r in results}
    if len(revisions) != 1:
        raise RuntimeError(f"workers used different HF revisions: {sorted(revisions)}")
    score = estimate(results)
    elapsed = time.monotonic() - start
    worker_seconds = sum(r["worker_seconds"] for r in results)
    cost = worker_seconds * WORKER_RATE
    report = {
        "model": model, "revision": revisions.pop(), "bundle_commit": PACK_COMMIT,
        "scorer": "engine-v2", "estimate": score,
        "wall_seconds": elapsed, "worker_seconds": worker_seconds, "approx_compute_cost_usd": cost,
        "gpu": GPU, "cpu_cores": CPU, "memory_mib": MEMORY_MIB, "tasks": results,
    }
    path = save_result.remote(run_id, report)
    print(f"\n{'Task':<40} {'Reps':>4} {'Mean score':>10} {'Success':>8} {'Act ms/call':>11} "
          "End reasons (success/steps/act_budget/protective_stop); stop limits")
    for row in results:
        latency = "—" if row["mean_act_ms"] is None else f"{row['mean_act_ms']:.1f}"
        counts = row["end_reason_counts"]
        endings = "/".join(str(counts[k]) for k in ("success", "steps", "act_budget", "protective_stop"))
        extras = ", ".join(f"{name}={count}" for name, count in counts.items()
                           if name not in ("success", "steps", "act_budget", "protective_stop") and count)
        stops = ", ".join(f"{limit}={count}" for limit, count in sorted(row["protective_stop_by_limit"].items()))
        print(f"{row['task']:<40} {len(row['episodes']):>4} {row['mean_score']:>10.2f} "
              f"{row['success_rate']:>8.1%} {latency:>11} {endings}; {stops or '—'}"
              f"{f'; other: {extras}' if extras else ''}")
    print(f"Estimated score: {score:.2f}" if score is not None else "Estimated score: not available for a task subset")
    print(f"Wall: {elapsed:.1f}s; task compute: {worker_seconds:.1f}s; approximate Modal compute: ${cost:.2f}")
    print(f"Results: {path}")
    return report


@app.local_entrypoint()
def main(model: str, revision: str = "", tasks: str = "", reps: int = 0):
    run_grade(model, revision, tasks, reps)


if SCHEDULE_MODEL := os.environ.get("RC_EVAL_SCHEDULE_MODEL"):
    @app.function(
        image=with_sources(base),
        schedule=modal.Period(minutes=20),
        env={"RC_EVAL_SCHEDULE_MODEL": SCHEDULE_MODEL,
             "RC_EVAL_SCHEDULE_REVISION": os.environ.get("RC_EVAL_SCHEDULE_REVISION", "")},
        secrets=[modal.Secret.from_name("hf-token")],
        max_containers=1,
        timeout=7200,
    )
    def grade_every_20_minutes():
        return run_grade(os.environ["RC_EVAL_SCHEDULE_MODEL"], os.environ["RC_EVAL_SCHEDULE_REVISION"])
