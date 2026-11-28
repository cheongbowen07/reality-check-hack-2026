"""Build the /weights folder for our policy (SmolVLA or pi0.5) and (optionally) upload it.

    pip install -U huggingface_hub
    python scripts/package_weights.py ckpt/smolvla-v1 weights_out/smolvla-v1
    python scripts/package_weights.py ckpt/smolvla-v1 weights_out/smolvla-v1 --upload your-org/rc-smolvla
    python scripts/package_weights.py ckpt/pi05-v1 weights_out/pi05-v1 --upload your-org/rc-pi05

Input: a LeRobot `pretrained_model` checkpoint folder (config.json, model.safetensors,
policy_preprocessor*.json, policy_postprocessor*.json, ...). The model type is read from
config.json ("smolvla" or "pi05").

Output layout (this becomes /weights when judged). SmolVLA (policy/smolvla_policy.py):
    policy/    the checkpoint, with config.json pointed at the local VLM folder
    smolvlm/   config + tokenizer/processor files of HuggingFaceTB/SmolVLM2-500M-Video-Instruct
               (no VLM weights needed: every weight is inside the fine-tuned checkpoint)
    README.md  licence and provenance note
pi0.5 (policy/pi05_policy.py):
    policy/               the checkpoint, tokenizer pointed at /weights/paligemma_tokenizer
    paligemma_tokenizer/  the PaliGemma tokenizer files (Gemma licence)
    licenses/             Gemma Terms of Use + Prohibited Use Policy (required by the Gemma terms)
    NOTICE                the notice the Gemma terms require
    README.md             licence and provenance note

In both, the saved preprocessor's tokenizer_name is rewritten to the /weights path, so nothing
names a hub id at run time.

--upload creates the Hugging Face model repo as PUBLIC (judging requires public, ungated)
and uploads the folder. Log in first with `hf auth login` (a write token).
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_FILES = ["*.json", "*.jinja", "*.txt", "*.model", "LICENSE*", "README.md"]

# Same pinned source as training/train_vla.py (see the note there on how it was verified
# against google/paligemma-3b-pt-224, which is gated).
PALIGEMMA_TOKENIZER_REPO = "leo009/paligemma-3b-pt-224"
PALIGEMMA_TOKENIZER_REV = "39996beb6fb17c5d16a50d3ef8f7a96ad9d03986"
PALIGEMMA_TOKENIZER_FILES = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                             "special_tokens_map.json", "added_tokens.json"]
GEMMA_DOCS = {
    "GEMMA_TERMS_OF_USE.md": "https://gemma.ai/resources/terms.md.txt",
    "GEMMA_PROHIBITED_USE_POLICY.md": "https://gemma.ai/resources/prohibited-use.md.txt",
}
GEMMA_NOTICE = "Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms\n"

SMOLVLA_README = """---
license: apache-2.0
library_name: lerobot
tags: [robotics, smolvla, reality-check]
---
# Reality Check SmolVLA policy

Fine-tuned from [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base) (Apache-2.0)
on [w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset) (MIT),
plus our own simulated demonstrations when trained with `--sim`.
`smolvlm/` holds the config and tokenizer files of
[{vlm}](https://huggingface.co/{vlm}) (Apache-2.0).

Layout: `policy/` (checkpoint) and `smolvlm/` (VLM config + tokenizer), loaded from /weights.
"""

PI05_README = """---
license: gemma
license_link: https://gemma.ai/resources/terms
library_name: lerobot
base_model: lerobot/pi05_base
tags: [robotics, pi05, reality-check]
---
# Reality Check pi0.5 policy

**Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms.**
These weights are a Model Derivative of PaliGemma/Gemma and are distributed under the
[Gemma Terms of Use](licenses/GEMMA_TERMS_OF_USE.md) (copy included). Use of these weights is
subject to the use restrictions in Section 3.2 of those terms, including the
[Gemma Prohibited Use Policy](licenses/GEMMA_PROHIBITED_USE_POLICY.md) (copy included): by using
them you agree not to use them for any purpose that policy prohibits.

Modified files: `policy/model.safetensors` and the `policy/` configs are our fine-tune of
[lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base) (Gemma licence; itself a port of
Physical Intelligence's openpi pi0.5 base, built on google/paligemma-3b-pt-224) on
[w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset) (MIT),
plus our own simulated demonstrations when trained with `--sim`. `paligemma_tokenizer/` holds the unmodified PaliGemma
tokenizer files (same files as google/paligemma-3b-pt-224).

Layout: `policy/` (checkpoint) and `paligemma_tokenizer/`, loaded from /weights.
"""


def repoint_tokenizer(policy_dir: Path, tokenizer_path: str) -> None:
    """Point every tokenizer step in the saved processor configs at a /weights path."""
    for f in policy_dir.glob("policy_*processor*.json"):
        data = json.loads(f.read_text())
        changed = False
        for step in data.get("steps", []):
            cfg = step.get("config") or {}
            if "tokenizer_name" in cfg:
                cfg["tokenizer_name"] = tokenizer_path
                changed = True
        if changed:
            f.write_text(json.dumps(data, indent=2))
            print(f"  {f.name}: tokenizer_name -> {tokenizer_path}")


def package_smolvla(out: Path) -> None:
    from huggingface_hub import snapshot_download

    cfg_path = out / "policy" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["vlm_model_name"] = "/weights/smolvlm"  # the policy also overrides this at load time
    cfg["load_vlm_weights"] = False
    cfg_path.write_text(json.dumps(cfg, indent=2))
    repoint_tokenizer(out / "policy", "/weights/smolvlm")

    print(f"Downloading {VLM_ID} config and tokenizer files ...")
    snapshot_download(VLM_ID, local_dir=out / "smolvlm", allow_patterns=VLM_FILES)
    shutil.rmtree(out / "smolvlm" / ".cache", ignore_errors=True)
    (out / "README.md").write_text(SMOLVLA_README.format(vlm=VLM_ID))


def package_pi05(out: Path) -> None:
    from huggingface_hub import snapshot_download

    cfg_path = out / "policy" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["text_tokenizer_name"] = "/weights/paligemma_tokenizer"  # the policy also overrides this
    cfg_path.write_text(json.dumps(cfg, indent=2))
    repoint_tokenizer(out / "policy", "/weights/paligemma_tokenizer")

    print(f"Downloading the PaliGemma tokenizer from {PALIGEMMA_TOKENIZER_REPO}@{PALIGEMMA_TOKENIZER_REV[:8]} ...")
    snapshot_download(PALIGEMMA_TOKENIZER_REPO, revision=PALIGEMMA_TOKENIZER_REV,
                      local_dir=out / "paligemma_tokenizer", allow_patterns=PALIGEMMA_TOKENIZER_FILES)
    shutil.rmtree(out / "paligemma_tokenizer" / ".cache", ignore_errors=True)
    missing = [f for f in PALIGEMMA_TOKENIZER_FILES if not (out / "paligemma_tokenizer" / f).is_file()]
    if missing:
        raise SystemExit(f"tokenizer files missing after download: {missing}")

    (out / "licenses").mkdir()
    for name, url in GEMMA_DOCS.items():
        with urllib.request.urlopen(url, timeout=60) as r:
            text = r.read().decode("utf-8")
        if not text.lstrip().startswith("# Gemma"):
            raise SystemExit(f"unexpected content from {url}; save the Gemma licence text to licenses/{name} by hand")
        (out / "licenses" / name).write_text(text)
    (out / "NOTICE").write_text(GEMMA_NOTICE)
    (out / "README.md").write_text(PI05_README)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, help="LeRobot pretrained_model folder")
    ap.add_argument("out", type=Path, help="output folder (becomes /weights)")
    ap.add_argument("--upload", metavar="REPO_ID", help="upload to this public HF model repo")
    args = ap.parse_args()

    ckpt = args.checkpoint
    if not (ckpt / "config.json").is_file() or not (ckpt / "model.safetensors").is_file():
        raise SystemExit(f"{ckpt} does not look like a pretrained_model folder (config.json + model.safetensors)")
    kind = json.loads((ckpt / "config.json").read_text()).get("type")
    if kind not in ("smolvla", "pi05"):
        raise SystemExit(f"unsupported policy type {kind!r} in {ckpt}/config.json")

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ckpt, out / "policy")
    print(f"Packaging a {kind} checkpoint into {out}")
    (package_smolvla if kind == "smolvla" else package_pi05)(out)

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"Built {out} ({total / 1e9:.2f} GB)")
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(out)}")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.upload, repo_type="model", private=False, exist_ok=True)
        commit = api.upload_folder(repo_id=args.upload, folder_path=str(out), repo_type="model",
                                   commit_message=f"Upload {ckpt.name}")
        print(f"Uploaded: https://huggingface.co/{args.upload}  commit {commit.oid}")
        print("Submit that commit SHA as the model revision.")


if __name__ == "__main__":
    main()
