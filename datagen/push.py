"""Push a local LeRobot v3 dataset folder (including meta/episodes_extra.jsonl) to a public Hub dataset repo.

    HF_TOKEN=... .venv/bin/python datagen/push.py DIR REPO_ID [--private] [--license mit]

The token is read from the HF_TOKEN environment variable by huggingface_hub; it is never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("repo_id")
    ap.add_argument("--private", action="store_true", help="create a private repo (default: public)")
    ap.add_argument("--license", default="mit", help="dataset card licence (the real source data is MIT)")
    ap.add_argument("--branch", default=None)
    ap.add_argument("--large", action="store_true", help="use upload_large_folder (resumable, many files)")
    args = ap.parse_args(argv)

    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set")
    root = Path(args.dir)
    if not (root / "meta" / "info.json").exists():
        sys.exit(f"{root} is not a LeRobot dataset (no meta/info.json)")

    from huggingface_hub import HfApi
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    user = HfApi().whoami().get("name")
    ds = LeRobotDataset(args.repo_id, root=root)
    print(f"pushing {root} ({ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames) to "
          f"{args.repo_id} as {user} ({'private' if args.private else 'public'})", flush=True)
    ds.push_to_hub(branch=args.branch, private=args.private, license=args.license, upload_large_folder=args.large,
                   tags=["reality-check", "ur12e", "lerobot"])
    sha = HfApi().dataset_info(args.repo_id, revision=args.branch).sha
    print(f"done: https://huggingface.co/datasets/{args.repo_id} @ {sha}")


if __name__ == "__main__":
    main()
