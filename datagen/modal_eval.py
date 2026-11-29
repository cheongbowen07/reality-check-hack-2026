# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-b6d2c61e1ad0.
"""Closed-loop evaluation of a policy in the simulator on Modal, to choose between models and checkpoints.

Each GPU container loads the policy once (the repo's policy/ + rc_sdk/, RC_WEIGHTS_DIR set, load()),
then plays its share of (task, seed) episodes. Every step works like the judged runner:
  * the request is the engine's own encode_obs() (schema_version 3, task_id, instruction =
    env.episode.instruction, the three camera JPEGs at the engine's default quality 90 with 4:4:4
    chroma, the episode's staged goal JPEGs, proprio from the RawObs), plus a fresh episode_id and step;
  * policy.act(request) -> a joint_delta or an action_chunk, validated by the engine's parse_action
    (a malformed action becomes one hold step, as the runner does) and applied element by element
    with env.step(); the episode stops at done or --max-steps (1200 = the judged length).
Recorded per episode: success, score (the engine's, = the judge's per-repetition score), steps,
total policy time (judged budget: 90 s per repetition), act calls, clamped steps (joint step over
0.05 rad), speed-scaled steps (TCP/elbow over 1.5 m/s), held steps, act errors.

The summary prints a per-task table and an official-style total: the mean over tasks with weight 1
for public tasks and 1.5 for any other task (e.g. names from datagen/tasks.py), which is exactly
(p1 + p2 + 1.5 * (h1 + h2 + h3 + h4)) / 8 for 2 public + 4 hidden-like tasks. Results go to the
rc-smolvla-runs volume at _evals/<name>/results.json (+ videos/ with the left camera of the first
episode of each task).

Weights (--weights):
    example                         zero weights for policy.example:ExamplePolicy (plumbing test)
    ckpt:<job>/<step>               package /runs/<job>/checkpoints/<step>/pretrained_model on the fly
                                    with scripts/package_weights.py (step may be "last")
    hf:<org>/<repo>[@<revision>]    a public Hugging Face model repo (what the judge downloads)
    <job>/weights/<step>            an already packaged folder on rc-smolvla-runs (training/modal_train.py::package)
--entry-point defaults from policy/config.json "type" (smolvla / pi05, as ENTRY_POINTS in
training/modal_train.py) or policy.example:ExamplePolicy for `example`.

Commands (repo root, Modal client venv):
    # plumbing test with the toy policy
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_eval.py --weights example \
        --episodes-per-task 1 --max-steps 100 --workers 2 --name toy
    # a SmolVLA checkpoint, 2 full-length episodes per public task
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_eval.py --weights ckpt:smolvla-v1b/005000 \
        --episodes-per-task 2 --workers 2 --name smolvla-v1b-005000
    # hidden-like tasks too, the wider variation, more episodes
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_eval.py --weights hf:org/rc-smolvla \
        --tasks bolt_to_tray,bolt_and_nut_to_fixture,sim_bolt_and_nut_by_size --profile wide \
        --episodes-per-task 8 --workers 8 --name hf-wide
    # results
    ~/.venvs/rc-modal/bin/python -m modal volume get rc-smolvla-runs _evals/<name>/results.json .

Seeds are --seed-start + i (default 900000, away from the practice seeds and the datagen seeds at 100000+).
GPU: --gpu T4 (default; SmolVLA ~0.45 s per /act call on it) or L4 / A10G / L40S. The judge's RTX PRO 6000
is much faster, so policy_s here overstates the judged /act time. An L4 request once sat queued for
30+ min while T4s started at once; the workspace also caps concurrent GPUs (~10-12), so evals queue
behind big datagen runs.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent  # datagen/
REPO = HERE.parent
ENGINE_SRC = REPO / "pack" / "reality-check-practice" / "engine" / "rc_engine"
RUNS = Path("/runs")
JPEG_QUALITY = 90  # rc_engine default (--jpeg-quality 90); the runner embeds the engine's JPEGs verbatim
ACT_BUDGET_S = 90.0
MAX_STEPS = 1200
SEED_START = 900_000
# Mirror of ENTRY_POINTS in training/modal_train.py (checkpoint config "type" -> policy class).
ENTRY_POINTS = {
    "smolvla": "policy.smolvla_policy:RCSmolVLAPolicy",
    "pi05": "policy.pi05_policy:RCPi05Policy",
}
EXAMPLE_ENTRY = "policy.example:ExamplePolicy"
PUBLIC_WEIGHT, HIDDEN_WEIGHT = 1.0, 1.5
_NVIDIA_EGL_ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'


def _snapshot() -> str:
    """Copy the repo pieces the container needs to a temp dir: other agents edit them while we build."""
    if not modal.is_local():
        return "/nonexistent"
    stage = Path(tempfile.mkdtemp(prefix="rc-eval-"))
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".*", "logs")
    for name in ("policy", "rc_sdk", "scripts"):
        shutil.copytree(REPO / name, stage / "repo" / name, ignore=ignore)
    shutil.copytree(HERE, stage / "datagen", ignore=ignore)
    return str(stage)


_STAGE = _snapshot()
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0", "libegl1", "libgles2", "libglvnd0",
                 "libglx-mesa0", "libgl1-mesa-dri")
    # Same LeRobot as the judged image and training (torch with CUDA from PyPI).
    .pip_install("lerobot[smolvla,pi,av-dep]==0.7.0", "mujoco==4.0.1", "hf_transfer", "pillow", "scipy")
    .run_commands("mkdir -p /usr/share/glvnd/egl_vendor.d",
                  f"echo '{_NVIDIA_EGL_ICD}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    .env({
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "RC_ENGINE_DIR": "/root/engine",
        "PYTHONPATH": "/root/repo:/root/repo/rc_sdk:/root:/root/engine",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    })
    .add_local_dir(str(ENGINE_SRC), remote_path="/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(f"{_STAGE}/repo", remote_path="/root/repo")
    .add_local_dir(f"{_STAGE}/datagen", remote_path="/root/datagen")
)

app = modal.App("rc-eval", image=image)
runs = modal.Volume.from_name("rc-smolvla-runs", create_if_missing=True)


# ------------------------------------------------------------------ container side

def _resolve_weights(spec: str) -> Path:
    # botanical-mews fingerprint bm-3135d30f079e (all rights reserved; see LICENSE)
    """Materialise --weights as a local /weights-style folder and return it."""
    out = Path("/tmp/weights")
    if spec == "example":
        sys.path.insert(0, "/root/repo/scripts")
        from make_example_weights import write

        write(out)
        return out
    if spec.startswith("ckpt:"):
        job, _, step = spec[5:].partition("/")
        ckpt = RUNS / job / "checkpoints" / (step or "last") / "pretrained_model"
        if not (ckpt / "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint at {ckpt}")
        shutil.rmtree(out, ignore_errors=True)
        subprocess.run([sys.executable, "/root/repo/scripts/package_weights.py", str(ckpt), str(out)], check=True)
        return out
    if spec.startswith("hf:"):
        from huggingface_hub import snapshot_download

        repo, _, rev = spec[3:].partition("@")
        snapshot_download(repo, revision=rev or None, local_dir=str(out))
        return out
    path = Path(spec) if spec.startswith("/") else RUNS / spec
    if not path.is_dir():
        raise FileNotFoundError(f"no weights folder at {path}")
    return path


def _entry_point(weights: Path, spec: str, override: str) -> str:
    if override:
        return override
    if spec == "example":
        return EXAMPLE_ENTRY
    cfg = weights / "policy" / "config.json"
    if cfg.is_file():
        kind = json.loads(cfg.read_text()).get("type")
        if kind in ENTRY_POINTS:
            return ENTRY_POINTS[kind]
    raise ValueError(f"cannot infer the entry point from {weights}; pass --entry-point")


class _Video:
    """Left-camera mp4 of one episode (PyAV, h264)."""

    def __init__(self, path: Path) -> None:
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), mode="w")
        self.stream = self.container.add_stream("h264", rate=20, options={"crf": "23", "preset": "veryfast"})
        self.stream.width, self.stream.height, self.stream.pix_fmt = 640, 360, "yuv420p"

    def add(self, frame) -> None:
        import av

        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def _play(env, policy, task: str, seed: int, options: dict, max_steps: int, enforce_budget: bool,
          video: _Video | None) -> dict:
    # botanical-mews fingerprint bm-6f26e5f1332a (all rights reserved; see LICENSE)
    from rc_engine.schema import JointDelta, ProtocolViolation, encode_obs, parse_action

    t_start = time.time()
    env.render = True  # reset: the goal frames are staged eagerly with a live GL context
    raw = env.reset(seed, options)
    episode_id = f"eval-{uuid.uuid4().hex}"
    rec = {"task": task, "seed": seed, "instruction": env.episode.instruction,
           "room": env.episode.room_option or env.episode.room, "profile": options["profile"],
           "success": False, "score": 0.0, "quality": 0.0, "steps": 0, "done": False,
           "policy_s": 0.0, "act_calls": 0, "max_act_ms": 0.0, "clamped_steps": 0, "speed_scaled_steps": 0,
           "held_steps": 0, "act_errors": 0, "over_budget": False, "error": None}
    if video is not None:
        video.add(raw.images["left"])
    step, gripper, res = 0, 1.0, None
    try:
        while step < max_steps:
            request = encode_obs(env.spec, step, raw, JPEG_QUALITY)
            request.update(episode_id=episode_id, step=step)
            t0 = time.monotonic()
            try:
                action = policy.act(request)
            except Exception as exc:  # the runner holds the arm for a failed /act
                rec["act_errors"] += 1
                if rec["act_errors"] == 1:
                    rec["error"] = f"act: {type(exc).__name__}: {exc}"
                action = None
            dt = time.monotonic() - t0
            rec["policy_s"] += dt
            rec["act_calls"] += 1
            rec["max_act_ms"] = max(rec["max_act_ms"], 1000 * dt)
            try:
                actions = parse_action(action) if action is not None else None
            except ProtocolViolation:
                actions = None
            if actions is None:
                actions = [JointDelta((0.0,) * 6, gripper)]
                rec["held_steps"] += 1
            actions = actions[: max_steps - step]
            for i, a in enumerate(actions):
                # Images are only needed where the policy looks next (and for the video).
                env.render = video is not None or i == len(actions) - 1
                res = env.step(a)
                step += 1
                gripper = float(a.gripper)
                scaled = (res.limits or {}).get("speed_scaled", {})
                rec["clamped_steps"] += int(scaled.get("joint_clamp", 0))
                rec["speed_scaled_steps"] += int(bool(scaled.get("tcp_speed") or scaled.get("elbow_speed")))
                if video is not None:
                    video.add(res.obs.images["left"])
                if res.done:
                    break
            raw = res.obs
            if not raw.images:  # done early inside a chunk without a render: nothing more to ask
                env.render = True
            if res.done:
                break
            if rec["policy_s"] >= ACT_BUDGET_S:
                rec["over_budget"] = True
                if enforce_budget:
                    break
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=8)
    finally:
        env.render = True
    if res is not None:
        rec.update(success=bool(res.success), score=round(float(res.score), 3),
                   quality=round(float(res.quality or 0.0), 3), done=bool(res.done))
    rec.update(steps=step, policy_s=round(rec["policy_s"], 2), max_act_ms=round(rec["max_act_ms"], 1),
               wall_s=round(time.time() - t_start, 1))
    return rec


@app.function(gpu="T4", cpu=4.0, memory=32768, timeout=6 * 60 * 60, volumes={str(RUNS): runs})
def eval_chunk(cfg: dict, jobs: list[dict]) -> list[dict]:
    # botanical-mews fingerprint bm-2752feb1f043 (all rights reserved; see LICENSE)
    """Load the policy once, play `jobs` ([{task, seed, video}]) and return one record per episode."""
    import importlib

    sys.path[:0] = ["/root/repo", "/root/repo/rc_sdk", "/root", "/root/engine"]
    from datagen.generate import gl_renderer, make_env, mount_wide_profile

    if cfg.get("chunk"):
        os.environ["RC_CHUNK"] = str(cfg["chunk"])  # read at policy-module import
    weights = _resolve_weights(cfg["weights"])
    entry = _entry_point(weights, cfg["weights"], cfg.get("entry_point", ""))
    os.environ.update({"RC_WEIGHTS_DIR": str(weights), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    module, attr = entry.split(":")
    policy = getattr(importlib.import_module(module), attr)()
    t0 = time.monotonic()
    policy.load()
    load_s = time.monotonic() - t0
    print(f"[eval] {entry} loaded from {weights} in {load_s:.1f} s", flush=True)

    if cfg["profile"] == "wide":
        mount_wide_profile()  # before any env is built
    envs: dict = {}
    out = []
    for job in jobs:
        task, seed = job["task"], int(job["seed"])
        if task not in envs:
            envs[task] = make_env(task)
            print(f"[eval] GL renderer: {gl_renderer(envs[task])}", flush=True)
        options = {"profile": "eval"} if cfg["profile"] == "wide" else {"profile": "public"}
        if cfg.get("room") and cfg["profile"] != "wide":
            options["room"] = cfg["room"]
        video_path = RUNS / "_evals" / cfg["name"] / "videos" / f"{task}_seed{seed}.mp4" if job.get("video") else None
        video = _Video(video_path) if video_path else None
        try:
            rec = _play(envs[task], policy, task, seed, options, cfg["max_steps"], cfg["enforce_budget"], video)
        finally:
            if video is not None:
                video.close()
        rec.update(entry_point=entry, load_s=round(load_s, 1))
        if video_path:
            rec["video"] = str(video_path.relative_to(RUNS))
        if rec.get("traceback"):
            print(rec["traceback"], flush=True)
            envs.pop(task, None)
        print(f"[eval] {task} seed={seed} success={rec['success']} score={rec['score']} steps={rec['steps']} "
              f"policy={rec['policy_s']}s ({rec['act_calls']} calls) clamped={rec['clamped_steps']} "
              f"wall={rec['wall_s']}s" + (f" ERROR {rec['error']}" if rec["error"] else ""), flush=True)
        out.append(rec)
    runs.commit()
    return out


# ------------------------------------------------------------------ summary (local side)

def summarize(records: list[dict], public_tasks: set[str]) -> dict:
    # botanical-mews fingerprint bm-72c21c96bc2b (all rights reserved; see LICENSE)
    tasks: dict[str, dict] = {}
    for task in dict.fromkeys(r["task"] for r in records):
        rs = [r for r in records if r["task"] == task]
        ok = [r for r in rs if r["success"]]
        tasks[task] = {
            "public": task in public_tasks,
            "episodes": len(rs),
            "success_rate": round(len(ok) / len(rs), 3),
            "mean_score": round(sum(r["score"] for r in rs) / len(rs), 2),
            "mean_steps": round(sum(r["steps"] for r in rs) / len(rs), 1),
            "mean_steps_success": round(sum(r["steps"] for r in ok) / len(ok), 1) if ok else None,
            "mean_policy_s": round(sum(r["policy_s"] for r in rs) / len(rs), 2),
            "max_policy_s": round(max(r["policy_s"] for r in rs), 2),
            "clamped_steps": sum(r["clamped_steps"] for r in rs),
            "speed_scaled_steps": sum(r["speed_scaled_steps"] for r in rs),
            "held_steps": sum(r["held_steps"] for r in rs),
            "act_errors": sum(r["act_errors"] for r in rs),
            "errors": sum(1 for r in rs if r["error"]),
        }
    weights = {t: PUBLIC_WEIGHT if s["public"] else HIDDEN_WEIGHT for t, s in tasks.items()}
    total = sum(weights[t] * s["mean_score"] for t, s in tasks.items()) / sum(weights.values())
    pub = [s["mean_score"] for s in tasks.values() if s["public"]]
    return {"tasks": tasks, "total": round(total, 2),
            "public_mean": round(sum(pub) / len(pub), 2) if pub else None,
            "success_rate": round(sum(r["success"] for r in records) / len(records), 3)}


def print_table(summary: dict) -> None:
    # botanical-mews fingerprint bm-b5bfb05c86e5 (all rights reserved; see LICENSE)
    head = f"{'task':<34} {'n':>3} {'success':>8} {'score':>7} {'steps':>7} {'policy_s':>9} {'clamped':>8} {'errors':>6}"
    print(head)
    print("-" * len(head))
    for task, s in summary["tasks"].items():
        name = task + ("" if s["public"] else " (x1.5)")
        print(f"{name:<34} {s['episodes']:>3} {s['success_rate']:>8.0%} {s['mean_score']:>7.2f} "
              f"{s['mean_steps']:>7.0f} {s['mean_policy_s']:>9.1f} {s['clamped_steps']:>8} "
              f"{s['errors'] + s['act_errors']:>6}")
    print("-" * len(head))
    print(f"official-style total: {summary['total']:.2f}   public mean: {summary['public_mean']}   "
          f"overall success: {summary['success_rate']:.0%}")


@app.local_entrypoint()
def main(
    weights: str = "example",
    entry_point: str = "",
    name: str = "",
    tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
    episodes_per_task: int = 2,
    seed_start: int = SEED_START,
    max_steps: int = MAX_STEPS,
    workers: int = 2,
    gpu: str = "T4",
    profile: str = "public",
    room: str = "",
    chunk: int = 0,
    video: bool = True,
    enforce_budget: bool = False,
) -> None:
    # botanical-mews fingerprint bm-cd8c897faba8 (all rights reserved; see LICENSE)
    if profile not in ("public", "wide"):
        raise SystemExit("--profile must be public or wide")
    name = name or f"{weights.replace(':', '-').replace('/', '-').replace('@', '-')}-{time.strftime('%m%d-%H%M')}"
    task_list = [t for t in tasks.split(",") if t]
    jobs = [{"task": t, "seed": seed_start + i, "video": video and i == 0}
            for i in range(episodes_per_task) for t in task_list]  # interleaved: balanced chunks
    n = max(1, min(workers, len(jobs)))
    chunks = [jobs[k::n] for k in range(n)]
    cfg = dict(weights=weights, entry_point=entry_point, name=name, max_steps=max_steps, profile=profile,
               room=room, chunk=chunk, enforce_budget=enforce_budget)
    print(f"eval {name}: {len(jobs)} episodes ({episodes_per_task} x {task_list}) on {n} x {gpu}, "
          f"weights={weights}, profile={profile}, max_steps={max_steps}")
    fn = eval_chunk.with_options(gpu=gpu, max_containers=n)
    records: list[dict] = []
    t0 = time.time()
    for res in fn.starmap([(cfg, c) for c in chunks], order_outputs=False, return_exceptions=True):
        if isinstance(res, BaseException):
            print(f"worker failed: {type(res).__name__}: {res}")
            continue
        records.extend(res)
    if not records:
        raise SystemExit("no episodes finished")
    order = {(j["task"], j["seed"]): i for i, j in enumerate(jobs)}
    records.sort(key=lambda r: order.get((r["task"], r["seed"]), 0))
    public = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
    summary = summarize(records, public)
    result = {"config": {**cfg, "tasks": task_list, "episodes_per_task": episodes_per_task, "seed_start": seed_start,
                         "workers": n, "gpu": gpu},
              "minutes": round((time.time() - t0) / 60, 1), "summary": summary, "episodes": records}
    print()
    print_table(summary)
    with runs.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(json.dumps(result, indent=2).encode()), f"_evals/{name}/results.json")
    print(f"\nsaved rc-smolvla-runs:_evals/{name}/results.json"
          + (f" (+ videos/ for the first episode of each task)" if video else ""))
