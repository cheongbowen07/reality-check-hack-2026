"""Fine-tune a VLA (SmolVLA by default, or pi0.5) on the Reality Check data with LeRobot's trainer.

This is `lerobot-train` plus the fixes in rc_dataset.py (instruction phrasings, J6 wrap, stats).
All `lerobot-train` flags pass straight through. Run it on Modal with modal_train.py, or locally
on a CUDA machine:

    python training/train_vla.py --output_dir=runs/smolvla-v1 --job_name=smolvla-v1 --steps=20000
    python training/train_vla.py --rc_model=pi05 --output_dir=runs/pi05-v1 --job_name=pi05-v1

Our own flags (removed before lerobot sees the rest):
    --rc_model=smolvla|pi05      which model defaults to use (default smolvla)

Defaults below are filled in only when the flag is not given.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so workers can import rc_dataset

import rc_dataset  # noqa: E402
import lerobot.scripts.lerobot_train as lerobot_train  # noqa: E402

DATASET_DEFAULTS = {
    "--dataset.repo_id": "w3joe/reality-check-dataset",
    "--dataset.revision": "v3.0",
    "--dataset.video_backend": "pyav",
    "--dataset.image_transforms.enable": "true",  # colour/crop jitter: helps with sim vs real images
    "--num_workers": "8",
    "--log_freq": "100",
}

# Dataset camera -> SmolVLA base camera slot. The policy wrapper feeds the same dataset keys,
# and the saved preprocessor applies this rename at inference too.
SMOLVLA_RENAME_MAP = (
    '{"observation.images.wrist": "observation.images.camera1", '
    '"observation.images.left": "observation.images.camera2", '
    '"observation.images.right": "observation.images.camera3"}'
)

# PaliGemma tokenizer for pi0.5. google/paligemma-3b-pt-224 is gated, so we take the five
# tokenizer files from an ungated Gemma-licensed mirror, pinned to a commit. Checked against the
# original: tokenizer.model has the same sha256 as Google's public
# gs://big_vision/paligemma_tokenizer.model (8986bb4f...8fc6), and tokenizer_config.json,
# special_tokens_map.json and added_tokens.json have the same git blob ids as the google repo
# (tokenizer.json has the same size; its hash is hidden on the gated repo).
PALIGEMMA_TOKENIZER_REPO = os.environ.get("RC_PALIGEMMA_TOKENIZER_REPO", "leo009/paligemma-3b-pt-224")
PALIGEMMA_TOKENIZER_REV = os.environ.get("RC_PALIGEMMA_TOKENIZER_REV", "39996beb6fb17c5d16a50d3ef8f7a96ad9d03986")
PALIGEMMA_TOKENIZER_FILES = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                             "special_tokens_map.json", "added_tokens.json"]

MODEL_DEFAULTS = {
    "smolvla": {
        "--policy.path": "lerobot/smolvla_base",
        "--policy.device": "cuda",
        "--policy.push_to_hub": "false",
        "--rename_map": SMOLVLA_RENAME_MAP,
        "--batch_size": "32",
        "--steps": "20000",
        "--save_freq": "5000",
    },
    # pi0.5 (~3.6B params) full fine-tune on one 80 GB GPU: bf16 weights, gradient checkpointing.
    # Measured on an H100: 2.44 s/step at batch 32, 45 GB GPU memory, so 6000 steps ~ 4 h.
    # The LR schedule (warmup 1000, cosine decay 30000) is auto-scaled down to --steps.
    # `--policy.type` + `--policy.pretrained_path` (not `--policy.path`) so the input features
    # come from our dataset (wrist/left/right cameras, 7-dim state) rather than pi05_base's.
    "pi05": {
        "--policy.type": "pi05",
        "--policy.pretrained_path": "lerobot/pi05_base",
        "--policy.dtype": "bfloat16",
        "--policy.gradient_checkpointing": "true",
        "--policy.compile_model": "false",
        "--policy.device": "cuda",
        "--policy.push_to_hub": "false",
        "--batch_size": "32",
        "--steps": "6000",
        "--save_freq": "1500",
    },
}


def pop_flag(argv: list[str], name: str, default: str) -> tuple[str, list[str]]:
    value, rest = default, []
    for a in argv:
        if a.startswith(name + "="):
            value = a.split("=", 1)[1]
        else:
            rest.append(a)
    return value, rest


def with_defaults(argv: list[str], model: str) -> list[str]:
    if model not in MODEL_DEFAULTS:
        raise SystemExit(f"unknown --rc_model={model!r}; choose from {sorted(MODEL_DEFAULTS)}")
    given = {a.split("=", 1)[0] for a in argv if a.startswith("--")}
    if "--policy.path" in given or "--policy.type" in given:
        # the caller picked the policy explicitly; do not add the other selector
        given |= {"--policy.path", "--policy.type"}
    defaults = {**MODEL_DEFAULTS[model], **DATASET_DEFAULTS}
    if "--dataset.root" in given:
        defaults.pop("--dataset.revision")  # a local (e.g. merged real+sim) dataset has no hub revision
    return argv + [f"{k}={v}" for k, v in defaults.items() if k not in given]


def fetch_paligemma_tokenizer() -> str:
    """Download the PaliGemma tokenizer files once and return the local folder."""
    from huggingface_hub import snapshot_download

    base = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    local = base / "rc" / "paligemma_tokenizer"
    snapshot_download(PALIGEMMA_TOKENIZER_REPO, revision=PALIGEMMA_TOKENIZER_REV,
                      allow_patterns=PALIGEMMA_TOKENIZER_FILES, local_dir=local)
    print(f"[train_vla] PaliGemma tokenizer from {PALIGEMMA_TOKENIZER_REPO}@{PALIGEMMA_TOKENIZER_REV[:8]} "
          f"in {local}", flush=True)
    return str(local)


# --- patches on lerobot_train (module-level so spawned workers see the same classes) -------

_original_datasets = lerobot_train.make_train_eval_datasets


def _patched_make_train_eval_datasets(cfg):
    train_ds, eval_ds = _original_datasets(cfg)
    rc_dataset.apply(train_ds)
    rc_dataset.apply(eval_ds)
    return train_ds, eval_ds


lerobot_train.make_train_eval_datasets = _patched_make_train_eval_datasets

_original_processors = lerobot_train.make_pre_post_processors
TOKENIZER_OVERRIDE: str | None = None  # set in main() for pi05


def _patched_make_pre_post_processors(*args, **kwargs):
    if TOKENIZER_OVERRIDE and kwargs.get("pretrained_path"):
        overrides = dict(kwargs.get("preprocessor_overrides") or {})
        overrides["tokenizer_processor"] = {**overrides.get("tokenizer_processor", {}),
                                            "tokenizer_name": TOKENIZER_OVERRIDE}
        kwargs["preprocessor_overrides"] = overrides
    return _original_processors(*args, **kwargs)


lerobot_train.make_pre_post_processors = _patched_make_pre_post_processors


def main(default_model: str = "smolvla") -> None:
    global TOKENIZER_OVERRIDE
    model, argv = pop_flag(sys.argv[1:], "--rc_model", default_model)
    argv = with_defaults(argv, model)
    if model == "pi05":
        TOKENIZER_OVERRIDE = fetch_paligemma_tokenizer()
        argv.append(f"--policy.text_tokenizer_name={TOKENIZER_OVERRIDE}")
    sys.argv = [sys.argv[0]] + argv
    print(f"[train_vla] model {model}; args:", " ".join(argv), flush=True)
    lerobot_train.main()


if __name__ == "__main__":
    main()
