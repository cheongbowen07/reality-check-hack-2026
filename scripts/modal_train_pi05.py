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
import subprocess
import threading
import time
from pathlib import Path

import modal

LEROBOT_VERSION = "0.7.0"  # keep in step with the version in the team's local .venv
GPU = os.environ.get("RC_TRAIN_GPU", "A100-80GB")  # e.g. RC_TRAIN_GPU=H100; pi0.5 is ~3.6B params; full fine-tuning in bf16 needs an 80 GB card
TIMEOUT_S = 24 * 60 * 60  # Modal's maximum; the run resumes if it is cut off

CKPT = Path("/ckpt")
RENAME = {
    "observation.images.left": "observation.images.base_0_rgb",
    "observation.images.wrist": "observation.images.left_wrist_0_rgb",
    "observation.images.right": "observation.images.right_wrist_0_rgb",
}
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
hf_secret = modal.Secret.from_name("hf-token")  # made by scripts/set_keys.sh


def _commit_every(seconds: int, stop: threading.Event) -> None:
    """Save checkpoints to the Volume while training runs, so a cut-off run loses little."""
    while not stop.wait(seconds):
        try:
            vol.commit()
        except Exception as e:  # never kill training over a commit
            print(f"[train] volume commit failed: {e}", flush=True)


@app.function(gpu=GPU, volumes={str(CKPT): vol}, secrets=[hf_secret], timeout=TIMEOUT_S, cpu=8, memory=65536)
def train(datasets: str, job: str, steps: int, batch_size: int, save_freq: int, lr: float | None,
          norm: str) -> str:
    out = CKPT / "runs" / job
    last_cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    repos = [r.strip() for r in datasets.split(",") if r.strip()]
    if last_cfg.exists():
        print(f"[train] resuming {job} from {last_cfg}", flush=True)
        cmd = ["lerobot-train", f"--config_path={last_cfg}", "--resume=true", f"--steps={steps}"]
    else:
        if out.exists():
            raise RuntimeError(f"{out} exists but has no checkpoint; pick a new --job or delete it on the Volume")
        data_args = [f"--dataset.repo_id={repos[0]}"]
        if len(repos) > 1:  # lerobot-train takes one dataset; merge them on the Volume first
            merged = CKPT / "merged" / job
            if not merged.exists():
                subprocess.run(["lerobot-edit-dataset", f"--new_repo_id=local/{job}-merged",
                                f"--new_root={merged}", "--operation.type=merge",
                                f"--operation.repo_ids={json.dumps(repos)}"], check=True)
                vol.commit()
            data_args = [f"--dataset.repo_id=local/{job}-merged", f"--dataset.root={merged}"]
        cmd = [
            "lerobot-train",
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
            "--log_freq=100",
            "--num_workers=6",
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            "--trackio.enable=false",
        ]
        if lr is not None:
            cmd.append(f"--policy.optimizer_lr={lr}")
        if norm == "meanstd":
            cmd.append(f"--policy.normalization_mapping={json.dumps(MEAN_STD)}")
    print("[train] " + " ".join(cmd), flush=True)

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
def main(datasets: str, job: str, steps: int = 30000, batch_size: int = 32, save_freq: int = 2000,
         lr: float | None = None, norm: str = "quantiles") -> None:
    if norm not in ("quantiles", "meanstd"):
        raise SystemExit("--norm must be quantiles or meanstd")
    save_freq = min(save_freq, steps)
    print(train.remote(datasets, job, steps, batch_size, save_freq, lr, norm))
