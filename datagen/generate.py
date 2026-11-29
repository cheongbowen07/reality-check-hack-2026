# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-472e388e7503.
"""Record scripted-expert episodes from the simulator into a LeRobot v3.0 dataset shard.

The shard has exactly the features of the real dataset (w3joe/reality-check-dataset), so the two can
be aggregated and trained on by training/train_smolvla.py:

    observation.state     float32 [7]  joint_pos (6) + gripper opening, BEFORE the action
    observation.velocity  float32 [6]  joint_vel
    action                float32 [7]  env.target after the step (absolute commanded joints) + gripper command
    next.done             bool    [1]  True on the last frame of the episode
    observation.images.{left,right,wrist}  h264 video 360x640 (same encoder settings as the real dataset)
    fps 20, robot_type ur12e_robotiq_2f140, task = env.episode.instruction

Only episodes where the env reported success (and the expert did not set `failed`) are kept, unless
--keep-failed. Every attempted episode gets a line in <root>/datagen_episodes.jsonl (task_id, seed,
profile, room, instruction, steps, success, kept, episode_index, ...); <root>/datagen_summary.json is
written last and marks the shard as complete.

Variation (--profile, default mix): `public` = the public ranges with a room drawn by --room-weights
(default real_cell 40%, others 20% each); `wide` = our wider-than-public datagen/profiles/eval.json,
mounted as the engine's "eval" profile (the engine draws the room uniformly; no room option allowed);
`mix` = a seeded 50/50 draw per episode.

Commands (run from the repo root; there is no `python` here, use the venvs)
-------------------------------------------------------------------------
Local venv (engine + lerobot), once:
    uv venv ~/.venvs/rc-lerobot --python 3.12
    VIRTUAL_ENV=~/.venvs/rc-lerobot uv pip install "lerobot[dataset]==0.7.0" mujoco==4.0.1 pillow scipy

Local test (dummy expert never succeeds, so --keep-failed). On WSL, EGL defaults to llvmpipe (CPU,
~4 steps/s); the two Mesa variables route it to the NVIDIA GPU through D3D12 (~18 steps/s):
    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=egl \
    ~/.venvs/rc-lerobot/bin/python -m datagen.generate --expert datagen.dummy_expert:Expert \
        --tasks bolt_to_tray --episodes-per-task 2 --keep-failed \
        --root /tmp/rc-sim/test-shard --overwrite
    ~/.venvs/rc-lerobot/bin/python -m datagen.generate --verify /tmp/rc-sim/test-shard

Modal smoke test (1 T4 worker, 2 real-expert episodes per task, then aggregate + verify; add
--expert datagen.dummy_expert:Expert --keep-failed to test the plumbing without the real expert):
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_gen.py --tasks bolt_to_tray,bolt_and_nut_to_fixture \
        --episodes-per-task 2 --workers 1 --procs 2 --episodes-per-shard 2 --gpu T4 --name smoke-real

Full run (~3000 episodes over both public tasks, real expert). --spawn hands the whole run to a remote
orchestrator and returns; --detach keeps it alive after the terminal closes. Re-running the identical
command resumes (finished shards are skipped). Aggregation + verification run at the end automatically.
Measured on a T4 with 2 procs: ~48 steps/s per process, GPU ~25% busy, so 4 procs per T4:
    ~/.venvs/rc-modal/bin/python -m modal run --detach datagen/modal_gen.py --spawn --name sim-v1 \
        --tasks bolt_to_tray,bolt_and_nut_to_fixture --episodes-per-task 1500 --profile mix \
        --workers 15 --procs 4 --episodes-per-shard 25 --gpu T4

Aggregate only (merge the finished shards of a run into rc-sim-data:/datasets/<name>; --with-real puts
the real dataset w3joe/reality-check-dataset@v3.0 first, output datasets/<name>-with-real):
    ~/.venvs/rc-modal/bin/python -m modal run datagen/modal_gen.py --aggregate-only --name sim-v1 [--with-real]

Download the merged dataset / list a run's shards:
    ~/.venvs/rc-modal/bin/python -m modal volume get rc-sim-data datasets/sim-v1 ./sim-v1
    ~/.venvs/rc-modal/bin/python -m modal volume ls rc-sim-data runs/sim-v1/shards

Train on it: the dataset lives at /datasets/<name> on the volume; LeRobotDataset loads it with
repo_id="local/<name>", root=<that path> (lerobot-train: --dataset.repo_id=local/<name> --dataset.root=...).

Tasks: a public task id (bolt_to_tray, bolt_and_nut_to_fixture), a name found in datagen/tasks.py
(its TASKS dict, or a module attribute), or "package.module:attr" naming a TableTask (or a function
returning one). See resolve_task().
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import shutil
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parent.parent
_ENGINE_DIR = Path(os.environ.get("RC_ENGINE_DIR", REPO / "pack" / "reality-check-practice" / "engine"))
for _p in (REPO, _ENGINE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import numpy as np  # noqa: E402
except ImportError:  # the Modal client venv only builds job lists
    np = None

FPS = 20
ROBOT_TYPE = "ur12e_robotiq_2f140"
MAX_STEPS = 1200  # 60 simulated seconds, the judged episode length
SEED_START = 100_000  # never coincides with the practice seeds
VARIATIONS = ("public", "wide", "mix")  # --profile; jobs carry "public" or "wide"
DATAGEN_DIR = Path(__file__).resolve().parent  # holds profiles/eval.json, our wider-than-public profile
DEFAULT_EXPERT = "datagen.expert:Expert"
DEFAULT_ROOM_WEIGHTS = {"real_cell": 0.4, "workshop": 0.2, "office": 0.2, "industrial_bay": 0.2}
CAMERAS = ("left", "right", "wrist")  # same order as the real dataset's info.json
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
          "wrist_3_joint"]
FEATURES: dict[str, dict] = {
    "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
    "observation.velocity": {"dtype": "float32", "shape": (6,), "names": list(JOINTS)},
    "action": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    **{f"observation.images.{cam}": {"dtype": "video", "shape": (360, 640, 3),
                                     "names": ["height", "width", "channels"]} for cam in CAMERAS},
}
# The real dataset's encoder (meta/info.json): h264, yuv420p, g=2, crf 18, preset veryfast. Matching it
# keeps "video.codec" equal (required to merge) and lets aggregation concatenate mp4s without re-encoding.
VIDEO_ENCODER = {"vcodec": "h264", "pix_fmt": "yuv420p", "g": 2, "crf": 18, "preset": "veryfast"}
EPISODES_FILE = "datagen_episodes.jsonl"
SUMMARY_FILE = "datagen_summary.json"


# ------------------------------------------------------------------ tasks, env, expert

def resolve_task(name: str):
    # botanical-mews fingerprint bm-70ebd17d82e7 (all rights reserved; see LICENSE)
    """Task argument -> what TabletopEnv accepts (a public task id string, or a TableTask)."""
    from rc_engine.tasks.tabletop import TASKS

    if not isinstance(name, str):
        return name  # already a TableTask
    if name in TASKS:
        return name
    if ":" in name:
        module, attr = name.split(":", 1)
        obj = getattr(importlib.import_module(module), attr)
        return obj() if callable(obj) and not hasattr(obj, "task_id") else obj
    try:
        mod = importlib.import_module("datagen.tasks")
    except ImportError as exc:
        raise ValueError(f"unknown task {name!r} (not public, and datagen.tasks failed to import: {exc})")
    table = getattr(mod, "TASKS", None)
    if isinstance(table, dict) and name in table:
        return table[name]
    if hasattr(mod, name):
        obj = getattr(mod, name)
        return obj() if callable(obj) and not hasattr(obj, "task_id") else obj
    raise ValueError(f"unknown task {name!r}: not a public task, not in datagen.tasks")


def make_env(task):
    """The one place an env is built. `task`: public id or TableTask. ~1.6 s, so reuse per task."""
    from rc_engine.tasks.tabletop import TabletopEnv

    resolved = resolve_task(task)
    for attempt in range(3):
        # If an asset read fails (seen with parallel readers on /mnt/c), the engine only warns and silently
        # renders every room as the cube-map backdrop. That would poison the shard, so retry, then fail.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            env = TabletopEnv(resolved)
        if not any("rooms do not compile" in str(w.message) for w in caught):
            env.render = True
            return env
        print(f"make_env({task}): rooms failed to compile (attempt {attempt + 1}), retrying", flush=True)
        env.close()
        time.sleep(2.0)
    raise RuntimeError(f"rooms do not compile for task {task}; refusing to record without rooms")


def load_expert_class(path: str):
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr or "Expert")


# ------------------------------------------------------------------ jobs

def parse_room_weights(spec: str | dict | None) -> dict[str, float]:
    # botanical-mews fingerprint bm-081f2e45ccd7 (all rights reserved; see LICENSE)
    if spec is None or spec == "":
        return dict(DEFAULT_ROOM_WEIGHTS)
    if isinstance(spec, dict):
        weights = {k: float(v) for k, v in spec.items()}
    else:
        weights = {}
        for part in spec.split(","):
            room, _, w = part.partition("=")
            weights[room.strip()] = float(w)
    try:
        from rc_engine.tasks.rooms import ROOM_NAMES
        bad = set(weights) - set(ROOM_NAMES)
        if bad:
            raise ValueError(f"unknown rooms {sorted(bad)}; valid: {ROOM_NAMES}")
    except ImportError:
        pass  # Modal client side: no engine, the workers validate
    if sum(weights.values()) <= 0:
        raise ValueError("room weights must sum to > 0")
    return weights


def pick_room(task: str, seed: int, weights: dict[str, float]) -> str:
    rng = random.Random(f"{task}:{seed}")  # deterministic per (task, seed)
    rooms = sorted(weights)
    return rng.choices(rooms, weights=[weights[r] for r in rooms])[0]


def pick_variation(task: str, seed: int, profile: str) -> str:
    """'public' or 'wide' for one episode; 'mix' is a seeded 50/50 draw."""
    if profile not in VARIATIONS:
        raise ValueError(f"profile must be one of {VARIATIONS}, got {profile!r}")
    if profile != "mix":
        return profile
    return "wide" if random.Random(f"{task}:{seed}:profile").random() < 0.5 else "public"


def make_jobs(tasks: Iterable[str], episodes_per_task: int, seed_offset: int = 0,
              room_weights: dict[str, float] | None = None, seed_start: int = SEED_START,
              profile: str = "mix") -> list[list]:
    """[[task, seed, room, variation], ...], interleaved across tasks so a partial run stays balanced.
    variation 'wide' episodes have room None: the eval profile draws its room itself (uniformly)."""
    weights = room_weights or dict(DEFAULT_ROOM_WEIGHTS)
    tasks = list(tasks)
    jobs = []
    for i in range(episodes_per_task):
        seed = seed_start + seed_offset + i
        for task in tasks:
            var = pick_variation(task, seed, profile)
            jobs.append([task, seed, pick_room(task, seed, weights) if var == "public" else None, var])
    return jobs


def mount_wide_profile() -> None:
    """Mount datagen/profiles/eval.json as the engine's 'eval' profile. Must run before any TabletopEnv
    is built (the env reads the mounted profile's clutter at construction)."""
    from rc_engine.tasks import variation

    if variation.eval_profile() is None and variation.load_eval_profile(DATAGEN_DIR) is None:
        raise FileNotFoundError(f"{DATAGEN_DIR / 'profiles' / 'eval.json'} not found")


def reset_options(variation_name: str, room: str | None) -> dict:
    if variation_name == "wide":
        return {"profile": "eval"}  # the engine rejects a room option with the eval profile
    return {"profile": "public", "room": room}


# ------------------------------------------------------------------ recording

def create_dataset(root: Path, repo_id: str, streaming: bool = True, crf: int | None = None):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    encoder = {**VIDEO_ENCODER, **({"crf": crf} if crf is not None else {})}
    kwargs: dict[str, Any] = dict(
        repo_id=repo_id, fps=FPS, features=FEATURES, root=root, robot_type=ROBOT_TYPE, use_videos=True,
        rgb_encoder=RGBEncoderConfig(**encoder),
    )
    if streaming:
        # Frames go straight to per-camera encoder threads (no PNG round trip). The queue is large because
        # a full queue DROPS frames; run_episode discards any episode that dropped one.
        kwargs.update(streaming_encoding=True, encoder_queue_maxsize=1200)
    else:
        kwargs.update(image_writer_threads=6)
    return LeRobotDataset.create(**kwargs)


def _dropped_frames(ds) -> int:
    enc = getattr(ds.writer, "_streaming_encoder", None)
    return sum(getattr(enc, "_dropped_frames", {}).values()) if enc is not None else 0


def _frame(obs, action: np.ndarray, done: bool, task: str) -> dict:
    frame = {
        "observation.state": np.append(np.asarray(obs.joint_pos, dtype=np.float32), np.float32(obs.gripper)),
        "observation.velocity": np.asarray(obs.joint_vel, dtype=np.float32),
        "action": action.astype(np.float32),
        "next.done": np.array([done], dtype=bool),
        "task": task,
    }
    for cam in CAMERAS:
        frame[f"observation.images.{cam}"] = obs.images[cam]
    return frame


def run_episode(env, expert_cls, ds, task_id: str, seed: int, room: str | None, variation_name: str = "public",
                *, keep_failed: bool = False, max_steps: int = MAX_STEPS, settle_steps: int = 0) -> dict:
    # botanical-mews fingerprint bm-1f9d227b8bd3 (all rights reserved; see LICENSE)
    """Play one episode, streaming frames into `ds`; save it if kept, else discard it. Returns metadata.

    Frames are held back one step so `next.done` can be set on the true last frame.
    `settle_steps` > 0: once the expert returns None without a success yet, keep stepping (zero deltas,
    last gripper command, recorded) for up to that many steps so the env's success hold can complete.
    """
    from rc_engine.schema import JointDelta

    t0 = time.time()
    meta: dict[str, Any] = {"task_id": task_id, "seed": seed, "profile": variation_name, "room": room,
                            "instruction": None,
                            "steps": 0, "success": False, "expert_failed": False, "kept": False,
                            "episode_index": None, "score": None, "error": None}
    pending: dict | None = None
    success, score, last_grip, settle_left = False, 0.0, 1.0, settle_steps
    try:
        obs = env.reset(seed, reset_options(variation_name, room))
        meta["room"] = env.episode.room_option or env.episode.room  # the room actually shown
        expert = expert_cls(env)
        expert.reset()
        instruction = meta["instruction"] = env.episode.instruction
        for _ in range(max_steps):
            a = expert.act()
            if a is None:
                if success or settle_left <= 0:
                    break
                settle_left -= 1
                a = JointDelta((0.0,) * 6, last_grip)
            last_grip = float(a.gripper)
            res = env.step(a)
            action = np.append(np.asarray(env.target, dtype=np.float64), last_grip)
            if pending is not None:
                ds.add_frame(pending)
            pending = _frame(obs, action, False, instruction)
            obs = res.obs
            meta["steps"] += 1
            score = res.score
            success = success or bool(res.success)
            if res.done:
                break
        if pending is not None:
            pending["next.done"][0] = True
            ds.add_frame(pending)
        meta.update(success=success, score=round(float(score), 3),
                    expert_failed=bool(getattr(expert, "failed", False)))
        if getattr(expert, "reason", ""):
            meta["expert_reason"] = str(expert.reason)
        dropped = _dropped_frames(ds)
        if dropped:
            meta["error"] = f"encoder dropped {dropped} frames"
        keep = meta["steps"] > 0 and not dropped and (keep_failed or (success and not meta["expert_failed"]))
        if keep:
            meta["episode_index"] = ds.meta.total_episodes
            ds.save_episode()
            meta["kept"] = True
        else:
            ds.clear_episode_buffer()
    except Exception as exc:  # one bad episode must not kill the shard
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc(limit=8)
        try:
            ds.clear_episode_buffer()
        except Exception:
            pass
    meta["wall_s"] = round(time.time() - t0, 2)
    return meta


def _quiet_ffmpeg() -> None:
    """libx264 prints a stats block per video; keep the log readable."""
    try:
        import av
        av.logging.set_level(av.logging.ERROR)
    except Exception:
        pass


def gl_renderer(env) -> str:
    """The OpenGL renderer string (to confirm GPU vs llvmpipe). Best effort."""
    try:
        r = env._renderer(640, 360)
        r._gl_context.make_current()
        from OpenGL import GL
        return f"{GL.glGetString(GL.GL_VENDOR).decode()} | {GL.glGetString(GL.GL_RENDERER).decode()}"
    except Exception as exc:
        return f"unknown ({type(exc).__name__}: {exc})"


def generate_shard(jobs: list, root: str | Path, repo_id: str = "local/rc-sim-shard",
                   expert: str = DEFAULT_EXPERT, keep_failed: bool = False, max_steps: int = MAX_STEPS,
                   settle_steps: int = 0, streaming: bool = True, overwrite: bool = False,
                   crf: int | None = None, log_prefix: str = "") -> dict:
    # botanical-mews fingerprint bm-5daa4875acc5 (all rights reserved; see LICENSE)
    """Run `jobs` ([[task, seed, room], ...]) and write one finalized shard at `root`. Returns the summary."""
    root = Path(root)
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"{root} exists (use overwrite)")
        shutil.rmtree(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    expert_cls = load_expert_class(expert)
    _quiet_ffmpeg()
    t_start = time.time()
    jobs = [list(j) + ["public"] * (4 - len(j)) for j in jobs]  # old 3-field jobs are public
    if any(j[3] == "wide" for j in jobs):
        mount_wide_profile()
    ds = create_dataset(root, repo_id, streaming=streaming, crf=crf)
    envs: dict[str, Any] = {}
    renderer = None
    totals = {"attempted": 0, "kept": 0, "succeeded": 0, "errors": 0, "steps": 0, "kept_frames": 0}
    with open(root / EPISODES_FILE, "a") as log:
        for i, (task_id, seed, room, var) in enumerate(jobs):
            if task_id not in envs:
                envs[task_id] = make_env(task_id)
            env = envs[task_id]
            meta = run_episode(env, expert_cls, ds, task_id, int(seed), room, var, keep_failed=keep_failed,
                               max_steps=max_steps, settle_steps=settle_steps)
            if renderer is None:
                renderer = gl_renderer(env)
                print(f"{log_prefix}GL renderer: {renderer}", flush=True)
            if meta["error"] and "traceback" in meta:
                envs.pop(task_id, None)  # rebuild after an exception, in case the env is in a bad state
                print(f"{log_prefix}episode error: {meta['traceback']}", flush=True)
            log.write(json.dumps(meta) + "\n")
            log.flush()
            totals["attempted"] += 1
            totals["kept"] += int(meta["kept"])
            totals["succeeded"] += int(meta["success"])
            totals["errors"] += int(meta["error"] is not None)
            totals["steps"] += meta["steps"]
            totals["kept_frames"] += meta["steps"] if meta["kept"] else 0
            sps = meta["steps"] / meta["wall_s"] if meta["wall_s"] else 0.0
            print(f"{log_prefix}[{i + 1}/{len(jobs)}] {task_id} seed={seed} {var} room={meta['room']} steps={meta['steps']} "
                  f"success={meta['success']} kept={meta['kept']} {meta['wall_s']:.1f}s ({sps:.1f} steps/s)"
                  + (f" ERROR {meta['error']}" if meta["error"] else ""), flush=True)
    ds.finalize()
    wall = time.time() - t_start
    summary = {**totals, "jobs": len(jobs), "wall_s": round(wall, 1),
               "steps_per_s": round(totals["steps"] / wall, 2) if wall else 0.0,
               "gl_renderer": renderer, "expert": expert, "keep_failed": keep_failed,
               "repo_id": repo_id, "complete": True}
    (root / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    print(f"{log_prefix}shard done: {json.dumps(summary)}", flush=True)
    return summary


# ------------------------------------------------------------------ checking and merging

def check_dataset(root: str | Path, repo_id: str = "local/rc-sim-shard") -> None:
    """Load a shard/merged dataset with LeRobotDataset (pyav) and print one frame's keys and shapes."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    print(f"episodes={ds.num_episodes} frames={ds.num_frames} fps={ds.fps} robot_type={ds.meta.robot_type}")
    print("tasks:", list(ds.meta.tasks.index))
    for idx in sorted({0, len(ds) - 1}):
        item = ds[idx]
        print(f"frame {idx}:")
        for k, v in item.items():
            desc = f"{tuple(v.shape)} {v.dtype}" if hasattr(v, "shape") else repr(v)[:100]
            print(f"  {k}: {desc}")
        for cam in CAMERAS:
            img = item[f"observation.images.{cam}"]
            assert tuple(img.shape) == (3, 360, 640), img.shape
            assert float(img.max()) > 0.0, f"{cam} frame is black"
    for key, shape in (("observation.state", (7,)), ("observation.velocity", (6,)), ("action", (7,))):
        assert tuple(ds[0][key].shape) == shape, (key, ds[0][key].shape)
    print("check OK")


def verify_dataset(root: str | Path, repo_id: str = "local/rc-sim", max_episodes: int = 8) -> dict:
    # botanical-mews fingerprint bm-e767e49ff865 (all rights reserved; see LICENSE)
    """Load a merged dataset (pyav) and check: shapes, decodable non-black video at the first and last frame
    of up to `max_episodes` episodes, next.done only on last frames, and that each kept sim episode's task
    string equals its recorded instruction (from datagen_episodes.jsonl). Raises on failure."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    ds = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    eps = ds.meta.episodes
    n = len(eps)
    picks = sorted({0, n - 1, *range(0, n, max(1, n // max(1, max_episodes)))})[:max_episodes + 1]
    shapes = {"observation.state": (7,), "observation.velocity": (6,), "action": (7,),
              **{f"observation.images.{c}": (3, 360, 640) for c in CAMERAS}}
    for e in picks:
        lo, hi = eps[e]["dataset_from_index"], eps[e]["dataset_to_index"]
        for idx in (lo, hi - 1):
            item = ds[idx]
            for key, shape in shapes.items():
                assert tuple(item[key].shape) == shape, (e, idx, key, tuple(item[key].shape))
            for c in CAMERAS:
                assert float(item[f"observation.images.{c}"].max()) > 0.05, f"episode {e} frame {idx} {c} is black"
            assert bool(item["next.done"]) == (idx == hi - 1), (e, idx, "next.done")
            assert item["task"] == eps[e]["tasks"][0], (e, idx, item["task"])
    checked_tasks = 0
    sidecar = root / EPISODES_FILE
    if sidecar.exists():
        for line in sidecar.read_text().splitlines():
            ep = json.loads(line)
            idx = ep.get("merged_episode_index", ep.get("episode_index"))
            if ep.get("kept") and idx is not None:
                assert eps[idx]["tasks"] == [ep["instruction"]], (idx, eps[idx]["tasks"], ep["instruction"])
                assert eps[idx]["length"] == ep["steps"], (idx, eps[idx]["length"], ep["steps"])
                checked_tasks += 1
    report = {"episodes": n, "frames": ds.num_frames, "episodes_decoded": len(picks),
              "task_strings_checked": checked_tasks, "tasks": len(ds.meta.tasks), "ok": True}
    print(f"verify OK: {json.dumps(report)}", flush=True)
    return report


def merge_datasets(roots: list[str | Path], out_root: str | Path, repo_id: str = "local/rc-sim") -> None:
    """Aggregate finalized shards (skipping empty ones) into one dataset at out_root."""
    from lerobot.datasets.aggregate import aggregate_datasets

    roots = [Path(r) for r in roots]
    good = []
    for r in roots:
        info = r / "meta" / "info.json"
        if not info.exists():
            print(f"skip {r}: no meta/info.json")
            continue
        if json.loads(info.read_text()).get("total_episodes", 0) == 0:
            print(f"skip {r}: no episodes")
            continue
        good.append(r)
    if not good:
        raise RuntimeError("no non-empty shards to merge")
    aggregate_datasets(repo_ids=[f"local/{r.name}" for r in good], aggr_repo_id=repo_id, roots=good,
                       aggr_root=Path(out_root))
    print(f"merged {len(good)} shards into {out_root}")


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    # botanical-mews fingerprint bm-9fe35aa74668 (all rights reserved; see LICENSE)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", help="output shard directory (must not exist unless --overwrite)")
    p.add_argument("--repo-id", default="local/rc-sim-shard")
    p.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture", help="comma-separated task ids")
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--seed-offset", type=int, default=0, help=f"seeds are {SEED_START} + offset + i")
    p.add_argument("--room-weights", default="", help="e.g. real_cell=0.4,workshop=0.2,office=0.2,industrial_bay=0.2")
    p.add_argument("--profile", default="mix", choices=VARIATIONS,
                   help="public: public ranges + weighted room; wide: datagen/profiles/eval.json; mix: 50/50 per episode")
    p.add_argument("--jobs-file", help="JSON list of [task, seed, room, public|wide]; overrides --tasks etc.")
    p.add_argument("--expert", default=DEFAULT_EXPERT, help="module:Class")
    p.add_argument("--keep-failed", action="store_true", help="keep episodes without success (testing)")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--settle-steps", type=int, default=0,
                   help="after the expert returns None without success, step this many zero actions")
    p.add_argument("--no-streaming", action="store_true", help="write PNGs and encode at episode end")
    p.add_argument("--crf", type=int, default=None,
                   help=f"h264 quality (default {VIDEO_ENCODER['crf']}, as the real dataset; 23 is ~half the size)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-prefix", default="", help="prefix for every log line (parallel workers)")
    p.add_argument("--check", metavar="ROOT", help="only load ROOT with LeRobotDataset and print a frame")
    p.add_argument("--verify", metavar="ROOT", help="full consistency check of a shard or merged dataset")
    p.add_argument("--merge", nargs="+", metavar="SHARD", help="merge these shards into --root")
    args = p.parse_args(argv)

    if args.check:
        check_dataset(args.check, args.repo_id)
        return
    if args.verify:
        verify_dataset(args.verify, args.repo_id)
        return
    if not args.root:
        p.error("--root is required")
    if args.merge:
        merge_datasets(args.merge, args.root, args.repo_id)
        return
    if args.jobs_file:
        jobs = json.loads(Path(args.jobs_file).read_text())
    else:
        jobs = make_jobs([t for t in args.tasks.split(",") if t], args.episodes_per_task, args.seed_offset,
                         parse_room_weights(args.room_weights), profile=args.profile)
    generate_shard(jobs, args.root, args.repo_id, expert=args.expert, keep_failed=args.keep_failed,
                   max_steps=args.max_steps, settle_steps=args.settle_steps, streaming=not args.no_streaming,
                   overwrite=args.overwrite, crf=args.crf, log_prefix=args.log_prefix)


if __name__ == "__main__":
    main()
