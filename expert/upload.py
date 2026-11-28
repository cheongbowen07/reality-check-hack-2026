"""Upload a finished local expert dataset to a public Hugging Face dataset repo, then load it back from the Hub.

    set -a; . ./.env; set +a
    .venv/bin/python expert/upload.py data/expert_tray_v1 Krishnan231/rc-expert-tray-v1
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    root, repo_id = sys.argv[1], sys.argv[2]
    ds = LeRobotDataset(repo_id, root=root)
    print(f"local {root}: {ds.num_episodes} episodes, {len(ds)} frames", flush=True)
    ds.push_to_hub(private=False, license="mit", tags=["reality-check", "ur12e", "simulation", "lerobot"])
    print(f"pushed to https://huggingface.co/datasets/{repo_id}", flush=True)
    check = tempfile.mkdtemp()
    try:
        hub = LeRobotDataset(repo_id, root=check)  # a fresh download, as a trainer would see it
        frame = hub[len(hub) // 2]
        print(f"hub check: {hub.num_episodes} episodes, {len(hub)} frames, wrist image "
              f"{tuple(frame['observation.images.wrist'].shape)}, task {frame['task']!r}", flush=True)
    finally:
        shutil.rmtree(check, ignore_errors=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    main()
