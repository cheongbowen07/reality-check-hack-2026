"""Fine-tune SmolVLA (lerobot/smolvla_base) on our expert datasets, on a Modal GPU.

The datasets are the LeRobot v3 repos made by expert/record.py + expert/upload.py (cameras wrist/left/right,
7-dim state and action = 6 absolute joint targets + gripper). The camera keys are renamed to SmolVLA's
camera1/2/3 slots, the same order policy/smolvla_rc.py feeds them at test time.

One-off setup (once per Modal workspace):
    bash scripts/set_keys.sh   (saves HF_TOKEN as the Modal secret "hf-token")

Quick check that everything runs (about 5 min, a few dollars at most):
    .venv/bin/modal run scripts/modal_train_smolvla.py --datasets Krishnan231/rc-expert-tray-v1 --job smoke --steps 50

Real run, detached so it keeps going if the laptop sleeps:
    .venv/bin/modal run --detach scripts/modal_train_smolvla.py \
        --datasets Krishnan231/rc-expert-tray-v1,Krishnan231/rc-expert-fixture-v1 --job v1 --steps 30000

Running the same --job again resumes from its last checkpoint (on the rc-train Volume).

Publish a checkpoint as the submission weights (public HF model repo, as the rules require):
    .venv/bin/modal run scripts/modal_train_smolvla.py::publish --job v1 --hf-repo Krishnan231/rc-smolvla-v1
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import modal

LEROBOT_VERSION = "0.7.0"  # keep in step with the version in the team's local .venv
GPU = "A100-80GB"  # SmolVLA is ~450M params; an L40S also works with a smaller --batch-size
TIMEOUT_S = 24 * 60 * 60  # Modal's maximum; the run resumes if it is cut off

CKPT = Path("/ckpt")
RENAME = {
    "observation.images.wrist": "observation.images.camera1",
    "observation.images.left": "observation.images.camera2",
    "observation.images.right": "observation.images.camera3",
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install(f"lerobot[smolvla,dataset]=={LEROBOT_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/ckpt/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App("rc-train-smolvla", image=image)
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
def train(datasets: str, job: str, steps: int, batch_size: int, save_freq: int, lr: float | None) -> str:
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
            "--policy.path=lerobot/smolvla_base",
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
    from huggingface_hub import HfApi

    src = CKPT / "runs" / job / "checkpoints" / checkpoint / "pretrained_model"
    if not src.is_dir():
        avail = sorted(p.name for p in (CKPT / "runs" / job / "checkpoints").iterdir())
        raise FileNotFoundError(f"no {src}; checkpoints for {job}: {avail}")
    api = HfApi()
    api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
    info = api.upload_folder(folder_path=str(src), repo_id=hf_repo, repo_type="model",
                             commit_message=f"{job} checkpoint {checkpoint}")
    print(f"[publish] {src} -> https://huggingface.co/{hf_repo}", flush=True)
    print(f"[publish] pin this commit in the submission: {info.oid}", flush=True)


@app.local_entrypoint()
def main(datasets: str, job: str, steps: int = 30000, batch_size: int = 64, save_freq: int = 2000,
         lr: float | None = None) -> None:
    save_freq = min(save_freq, steps)
    print(train.remote(datasets, job, steps, batch_size, save_freq, lr))
