"""Locate ready pi0.5 checkpoints on the training volume."""

from hashlib import sha256
from pathlib import Path

TRAIN_MOUNT = Path("/ckpt")
TRAIN_PREFIX = "rc-train:"
REQUIRED_FILES = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")


def checkpoint_path(ckpt):
    if not ckpt.startswith(TRAIN_PREFIX):
        raise ValueError("--ckpt must be rc-train:<path>")
    raw_path = ckpt.removeprefix(TRAIN_PREFIX).lstrip("/")
    parts = Path(raw_path).parts
    if not parts or ".." in parts:
        raise ValueError("--ckpt must name a directory within rc-train")
    path = TRAIN_MOUNT.joinpath(*(parts[1:] if parts[0] == TRAIN_MOUNT.name else parts))
    if path == TRAIN_MOUNT:
        raise ValueError("--ckpt must name a directory within rc-train")
    return path


def ready_checkpoint(path):
    return (path / "tokenizer").is_dir() and all((path / name).is_file() for name in REQUIRED_FILES)


def checkpoint_run_id(ckpt):
    return f"pi05-ckpt-guard-v2-{sha256(ckpt.encode()).hexdigest()[:24]}"


def latest_ungraded(job, train_mount, results_mount):
    if not job or Path(job).name != job or job in {".", ".."}:
        raise ValueError("job must be a single directory name")
    roots = (train_mount / job / "checkpoints", train_mount / "runs" / job / "checkpoints")
    candidates = sorted(
        (step for root in roots if root.is_dir() for step in root.iterdir()
         if step.is_dir() and not step.is_symlink() and step.name.isascii() and step.name.isdecimal()),
        key=lambda step: int(step.name), reverse=True,
    )
    for step in candidates:
        path = step / "pretrained_model"
        if ready_checkpoint(path):
            ckpt = f"{TRAIN_PREFIX}{TRAIN_MOUNT / path.relative_to(train_mount)}"
            if not (results_mount / f"{checkpoint_run_id(ckpt)}.json").is_file():
                return ckpt
    return None
