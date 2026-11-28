"""Fine-tune pi0.5 (lerobot/pi05_base) on our expert datasets, on a Modal GPU.

Same datasets and flow as scripts/modal_train_smolvla.py (LeRobot v3, cameras wrist/left/right, 7-dim state
and action = 6 absolute joint targets + gripper). The camera keys are renamed to pi0.5's three image slots,
the mapping policy/pi05_rc.py uses at test time.

One-off setup:
    bash scripts/set_keys.sh   (saves HF_TOKEN as the Modal secret "hf-token")
    The token's account must have accepted the terms of google/paligemma-3b-pt-224 (gated): training and
    publish both download its tokenizer.

Quick check (a few minutes):
    .venv/bin/modal run scripts/modal_train_pi05.py --datasets Krishnan231/rc-expert-tray-v1 --job pi05-smoke --steps 50

Train from the planner dataset on the rc-datasets Volume:
    RC_TRAIN_GPU=H100:2 .venv/bin/modal run scripts/modal_train_pi05.py \
        --dataset-root /data/merged/tgt-v1-public-pj --job pi05-tgt-smoke --steps 10 \
        --save-freq 5 --freeze-vision-encoder

Real run, detached:
    .venv/bin/modal run --detach scripts/modal_train_pi05.py \
        --datasets Krishnan231/rc-expert-tray-v1,Krishnan231/rc-expert-fixture-v1 --job pi05-v1 --steps 30000

pi0.5 normalises state and action by quantiles. If training stops because the dataset has no q01/q99
statistics, add --norm meanstd.

Running the same --job again resumes from its last checkpoint (on the rc-train Volume).

Publish a checkpoint as the submission weights (public HF model repo; adds tokenizer/ and the Gemma notice):
    .venv/bin/modal run scripts/modal_train_pi05.py::publish --job pi05-v1 --hf-repo Krishnan231/rc-pi05-v1
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

LEROBOT_VERSION = "0.7.0"  # keep in step with the version in the team's local .venv
GPU = os.environ.get("RC_TRAIN_GPU", "A100-80GB")  # e.g. RC_TRAIN_GPU=H100; pi0.5 is ~3.6B params; full fine-tuning in bf16 needs an 80 GB card


def _gpu_count(gpu: str) -> int:
    kind, separator, count = gpu.rpartition(":")
    if not separator:
        return 1
    if not kind or not count.isdigit() or int(count) < 1:
        raise ValueError(f"invalid RC_TRAIN_GPU value: {gpu!r}")
    return int(count)


GPU_COUNT = _gpu_count(GPU)
TIMEOUT_S = 24 * 60 * 60  # Modal's maximum; the run resumes if it is cut off

CKPT = Path("/ckpt")
DATA_ROOT = Path("/data")
RENAME = {
    "observation.images.left": "observation.images.base_0_rgb",
    "observation.images.wrist": "observation.images.left_wrist_0_rgb",
    "observation.images.right": "observation.images.right_wrist_0_rgb",
}
PUBLIC_TASKS = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
TOKENIZER_REPO = "google/paligemma-3b-pt-224"  # gated; the hf-token account must have accepted its terms
MEAN_STD = {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}
GEMMA_NOTICE = """This repository contains a model derived from PaliGemma and Gemma, and the PaliGemma tokenizer.
Gemma is provided under and subject to the Gemma Terms of Use found at https://ai.google.dev/gemma/terms
Base checkpoint: https://huggingface.co/lerobot/pi05_base (license: gemma), fine-tuned on our own data.
"""

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install(f"lerobot[pi,dataset,training]=={LEROBOT_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/ckpt/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App("rc-train-pi05", image=image)
vol = modal.Volume.from_name("rc-train", create_if_missing=True)
dataset_vol = modal.Volume.from_name("rc-datasets", version=2).with_mount_options(read_only=True)
hf_secret = modal.Secret.from_name("hf-token")  # made by scripts/set_keys.sh


def _commit_every(seconds: int, stop: threading.Event) -> None:
    """Save checkpoints to the Volume while training runs, so a cut-off run loses little."""
    while not stop.wait(seconds):
        try:
            vol.commit()
        except Exception as e:  # never kill training over a commit
            print(f"[train] volume commit failed: {e}", flush=True)


@app.function(
    gpu=GPU,
    volumes={str(CKPT): vol, str(DATA_ROOT): dataset_vol},
    secrets=[hf_secret],
    timeout=TIMEOUT_S,
    cpu=8,
    memory=65536,
)
def train(
    datasets: str | None,
    dataset_root: str | None,
    job: str,
    steps: int,
    batch_size: int,
    save_freq: int,
    log_freq: int,
    lr: float | None,
    norm: str,
    freeze_vision_encoder: bool,
    train_expert_only: bool,
    scheduler_warmup_steps: int | None,
    scheduler_decay_steps: int | None,
    dataset_revision: str | None,
    public_tasks_only: bool,
    gpu_count: int,
) -> str:
    out = CKPT / "runs" / job
    last_cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    repos = [r.strip() for r in (datasets or "").split(",") if r.strip()]
    if bool(dataset_root) == bool(repos):
        raise ValueError("provide exactly one of --datasets or --dataset-root")
    if dataset_root:
        root = Path(dataset_root).resolve()
        if DATA_ROOT.resolve() not in root.parents or not root.is_dir():
            raise ValueError(f"--dataset-root must be a directory on the rc-datasets Volume: {dataset_root}")
        if not (root / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"missing LeRobot metadata under --dataset-root: {root}")
        data_args = [f"--dataset.repo_id=local/{root.name}", f"--dataset.root={root}"]
        if public_tasks_only:
            extras_path = root / "meta" / "episodes_extra.jsonl"
            stats_path = root / "meta" / "stats.json"
            if not extras_path.is_file() or not stats_path.is_file():
                raise FileNotFoundError("public-task filtering requires episodes_extra.jsonl and stats.json")
            episode_indices = sorted({
                int(row["episode_index"])
                for line in extras_path.read_text().splitlines()
                if line.strip()
                for row in [json.loads(line)]
                if row.get("task") in PUBLIC_TASKS and row.get("episode_index") is not None
            })
            total_episodes = int(json.loads((root / "meta" / "info.json").read_text())["total_episodes"])
            invalid_indices = [index for index in episode_indices if index < 0 or index >= total_episodes]
            if invalid_indices:
                raise ValueError(f"public episode indices fall outside [0, {total_episodes}): {invalid_indices[:10]}")
            stats = json.loads(stats_path.read_text())
            missing_quantiles = [
                f"{feature}.{quantile}"
                for feature in ("action", "observation.state")
                for quantile in ("q01", "q99")
                if quantile not in stats.get(feature, {})
            ]
            if missing_quantiles:
                print(
                    f"[train] raw stats lack {missing_quantiles}; using all dataset episodes",
                    flush=True,
                )
            else:
                if not episode_indices:
                    raise ValueError("no public-task episodes found in episodes_extra.jsonl")
                data_args.append(f"--dataset.episodes={json.dumps(episode_indices, separators=(',', ':'))}")
                print(
                    f"[train] selected {len(episode_indices)} public-task episodes with existing raw q01/q99 stats",
                    flush=True,
                )
    else:
        if public_tasks_only:
            raise ValueError("--public-tasks-only requires --dataset-root")
        data_args = [f"--dataset.repo_id={repos[0]}"]
        if dataset_revision:
            data_args.append(f"--dataset.revision={dataset_revision}")
    if last_cfg.exists():
        print(f"[train] resuming {job} from {last_cfg}", flush=True)
        cmd = ["lerobot-train", f"--config_path={last_cfg}", "--resume=true", f"--steps={steps}"]
    else:
        if out.exists():
            raise RuntimeError(f"{out} exists but has no checkpoint; pick a new --job or delete it on the Volume")
        if len(repos) > 1:  # lerobot-train takes one dataset; merge them on the Volume first
            merged = CKPT / "merged" / job
            if not merged.exists():
                subprocess.run(["lerobot-edit-dataset", f"--new_repo_id=local/{job}-merged",
                                f"--new_root={merged}", "--operation.type=merge",
                                f"--operation.repo_ids={json.dumps(repos)}"], check=True)
                vol.commit()
            data_args = [f"--dataset.repo_id=local/{job}-merged", f"--dataset.root={merged}"]
        train_entrypoint = shutil.which("lerobot-train")
        if gpu_count > 1:
            accelerate_entrypoint = shutil.which("accelerate")
            if train_entrypoint is None or accelerate_entrypoint is None:
                raise RuntimeError("multi-GPU training requires accelerate and lerobot-train on PATH")
            launcher = [
                accelerate_entrypoint,
                "launch",
                "--multi_gpu",
                f"--num_processes={gpu_count}",
                train_entrypoint,
            ]
        else:
            launcher = [train_entrypoint or "lerobot-train"]
        cmd = [
            *launcher,
            "--policy.path=lerobot/pi05_base",
            "--policy.dtype=bfloat16",
            "--policy.gradient_checkpointing=true",
            "--policy.compile_model=false",
            *data_args,
            "--dataset.image_transforms.enable=true",  # colour/crop jitter: more robust to lighting
            f"--rename_map={json.dumps(RENAME)}",
            f"--output_dir={out}",
            f"--job_name={job}",
            f"--steps={steps}",
            f"--batch_size={batch_size}",
            f"--save_freq={save_freq}",
            f"--log_freq={log_freq}",
            "--num_workers=6",
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            "--trackio.enable=false",
        ]
        if lr is not None:
            cmd.append(f"--policy.optimizer_lr={lr}")
        if norm == "meanstd":
            cmd.append(f"--policy.normalization_mapping={json.dumps(MEAN_STD)}")
        if freeze_vision_encoder:
            cmd.append("--policy.freeze_vision_encoder=true")
        if train_expert_only:
            cmd.append("--policy.train_expert_only=true")
        if scheduler_warmup_steps is not None:
            cmd.append(f"--policy.scheduler_warmup_steps={scheduler_warmup_steps}")
        if scheduler_decay_steps is not None:
            cmd.append(f"--policy.scheduler_decay_steps={scheduler_decay_steps}")
    print(f"[train] launching {gpu_count} process(es): " + " ".join(cmd), flush=True)

    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(600, stop), daemon=True).start()
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
    finally:
        stop.set()
        vol.commit()
    print(f"[train] {job} finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
    return str(out / "checkpoints" / "last" / "pretrained_model")


@app.function(volumes={str(CKPT): vol}, secrets=[hf_secret], timeout=3600)
def publish(job: str, hf_repo: str, checkpoint: str = "last") -> None:
    """Upload one checkpoint's pretrained_model folder to a PUBLIC, ungated HF model repo (submission rules)."""
    import shutil
    import tempfile

    from huggingface_hub import HfApi, snapshot_download

    src = CKPT / "runs" / job / "checkpoints" / checkpoint / "pretrained_model"
    if not src.is_dir():
        avail = sorted(p.name for p in (CKPT / "runs" / job / "checkpoints").iterdir())
        raise FileNotFoundError(f"no {src}; checkpoints for {job}: {avail}")
    api = HfApi()
    api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
    stage = Path(tempfile.mkdtemp()) / "repo"
    shutil.copytree(src, stage)
    snapshot_download(TOKENIZER_REPO, local_dir=stage / "tokenizer",
                      allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json"])
    shutil.rmtree(stage / "tokenizer" / ".cache", ignore_errors=True)
    (stage / "NOTICE").write_text(GEMMA_NOTICE)
    info = api.upload_folder(folder_path=str(stage), repo_id=hf_repo, repo_type="model",
                             commit_message=f"{job} checkpoint {checkpoint}")
    print(f"[publish] {src} -> https://huggingface.co/{hf_repo}", flush=True)
    print(f"[publish] pin this commit in the submission: {info.oid}", flush=True)


@app.local_entrypoint()
def main(
    job: str,
    datasets: str | None = None,
    dataset_root: str | None = None,
    steps: int = 30000,
    batch_size: int = 32,
    save_freq: int = 2000,
    log_freq: int = 100,
    lr: float | None = None,
    norm: str = "quantiles",
    freeze_vision_encoder: bool = False,
    train_expert_only: bool = False,
    scheduler_warmup_steps: int | None = None,
    scheduler_decay_steps: int | None = None,
    dataset_revision: str | None = None,
    public_tasks_only: bool = False,
) -> None:
    if norm not in ("quantiles", "meanstd"):
        raise SystemExit("--norm must be quantiles or meanstd")
    if bool(dataset_root) == bool(datasets):
        raise SystemExit("provide exactly one of --datasets or --dataset-root")
    save_freq = min(save_freq, steps)
    if log_freq < 1:
        raise SystemExit("--log-freq must be positive")
    print(
        train.remote(
            datasets,
            dataset_root,
            job,
            steps,
            batch_size,
            save_freq,
            log_freq,
            lr,
            norm,
            freeze_vision_encoder,
            train_expert_only,
            scheduler_warmup_steps,
            scheduler_decay_steps,
            dataset_revision,
            public_tasks_only,
            GPU_COUNT,
        )
    )
