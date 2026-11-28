"""Get the dataset to train on for --sim: real + simulated LeRobot v3 data in one dataset.

The sim pipeline aggregates its shards into datasets on the rc-sim-data volume, e.g.
`datasets/sim-v1` (sim only) and optionally `datasets/sim-v1-with-real` (real dataset already
merged in first). `resolve()` takes such a path (or a comma-separated list of sim-only paths):

  * a dataset that already contains the real data is used as is. Decided by `with_real` in
    its datagen_summary.json (written by datagen/modal_gen.py) when present, otherwise by the
    name ending in "-with-real" or its tasks including the real dataset's labels;
  * sim-only datasets are merged with w3joe/reality-check-dataset@v3.0 here.

lerobot-train 0.7.0 trains on one dataset only (`MultiLeRobotDataset` is disabled in
`lerobot.datasets.factory.make_dataset`), so we merge on disk with lerobot's own
`dataset_tools.merge_datasets` (= `aggregate.aggregate_datasets`). The result is cached under
`out_base/real-sim-<key>/`, where the key hashes the inputs, so later runs reuse it.

Videos and parquet files are copied one source file per destination file
(concatenate_*=False): no re-encoding, and the real (h264) and sim videos need not share codec
settings. Stats in the merged meta/stats.json are lerobot's aggregate of the sources; the
state/action stats that training uses are recomputed exactly over all frames by
rc_dataset.recompute_stats at train start (also for a "-with-real" dataset used as is).

Run inside the training container (modal_train.py does this for --sim):

    python training/rc_merge.py --sim-root /simdata --sim-path datasets/sim-v1 --out-base /runs/_datasets
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REAL_REPO = "w3joe/reality-check-dataset"
REAL_REVISION = "v3.0"
DONE = "_RC_MERGE_COMPLETE"


def find_datasets(root: Path) -> list[Path]:
    """Every LeRobot dataset folder (one with meta/info.json) under root, root itself included."""
    if (root / "meta" / "info.json").is_file():
        return [root]
    found = sorted({p.parent.parent for p in root.rglob("meta/info.json")})
    # skip nested copies (a dataset inside another dataset's folder) and our own merge outputs
    return [p for p in found if not any(q != p and q in p.parents for q in found) and not (p / DONE).exists()]


def feature_diff(a: dict, b: dict) -> list[str]:
    from lerobot.configs import VIDEO_ENCODER_INFO_KEYS

    out = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            out.append(f"{key}: only in {'real' if key in a else 'sim'}")
            continue
        fa, fb = dict(a[key]), dict(b[key])
        for f in (fa, fb):
            f["info"] = {k: v for k, v in (f.get("info") or {}).items() if k not in VIDEO_ENCODER_INFO_KEYS}
        for field in sorted(set(fa) | set(fb)):
            if fa.get(field) != fb.get(field):
                out.append(f"{key}.{field}: real={fa.get(field)!r} sim={fb.get(field)!r}")
    return out


def merge_key(sim_dirs: list[Path]) -> str:
    h = hashlib.sha256(f"{REAL_REPO}@{REAL_REVISION}".encode())
    for d in sim_dirs:
        info = json.loads((d / "meta" / "info.json").read_text())
        h.update(f"|{d}|{info.get('total_episodes')}|{info.get('total_frames')}".encode())
    return h.hexdigest()[:12]


def contains_real(d: Path) -> bool:
    """True for a dataset that already includes the real recordings."""
    summary = d / "datagen_summary.json"  # written by datagen/modal_gen.py aggregate
    if summary.is_file():
        flag = json.loads(summary.read_text()).get("with_real")
        if isinstance(flag, bool):
            return flag
    if d.name.endswith("-with-real"):
        return True
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rc_dataset import REAL_TASK_LABELS

    tasks = LeRobotDatasetMetadata(f"local/{d.name}", root=d).tasks
    labels = list(tasks.index) if hasattr(tasks, "index") else list(tasks)
    return any(str(t).strip() in REAL_TASK_LABELS for t in labels)


def resolve(sim_root: Path, sim_path: str, out_base: Path) -> Path:
    """The dataset folder to train on for --sim (see the module docstring)."""
    paths = [p.strip().strip("/") for p in sim_path.split(",") if p.strip().strip("/")]
    if not paths:
        found = find_datasets(sim_root / "datasets") if (sim_root / "datasets").is_dir() else find_datasets(sim_root)
        raise SystemExit("[rc_merge] pass --sim-path (a dataset folder in the sim volume). Datasets found:\n  "
                         + "\n  ".join(str(f.relative_to(sim_root)) for f in found))
    dirs: list[Path] = []
    for p in paths:
        d = sim_root / p
        if (d / "meta" / "info.json").is_file():
            dirs.append(d)
            continue
        # A folder of datasets (e.g. runs/sim-v2/shards): use every finished dataset below it.
        found = find_datasets(d) if d.is_dir() else []
        found = [f for f in found if (f / "datagen_summary.json").is_file() or not (f.parent.name == "shards")]
        if not found:
            raise SystemExit(f"[rc_merge] {d} is not a LeRobot dataset and has none below it (no meta/info.json)")
        print(f"[rc_merge] {p}: {len(found)} datasets below it", flush=True)
        dirs += found
    with_real = [d for d in dirs if contains_real(d)]
    if with_real:
        if len(dirs) > 1:
            raise SystemExit(f"[rc_merge] {with_real[0]} already contains the real data; pass it on its own")
        info = json.loads((dirs[0] / "meta" / "info.json").read_text())
        print(f"[rc_merge] {dirs[0]} already contains the real dataset: using it as is "
              f"({info.get('total_episodes')} episodes, {info.get('total_frames')} frames)", flush=True)
        return dirs[0]
    return build(dirs, out_base)


def build(sim_dirs: list[Path], out_base: Path) -> Path:
    """Merge real + the given sim-only datasets; return the merged root (cached)."""
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    key = merge_key(sim_dirs)
    out = out_base / f"real-sim-{key}"
    if (out / DONE).is_file():
        print(f"[rc_merge] reusing merged dataset {out}", flush=True)
        return out

    print(f"[rc_merge] real {REAL_REPO}@{REAL_REVISION} + {len(sim_dirs)} sim dataset(s):", flush=True)
    real = LeRobotDataset(REAL_REPO, revision=REAL_REVISION, video_backend="pyav")
    sources = [real]
    for i, d in enumerate(sim_dirs):
        ds = LeRobotDataset(f"local/rc-sim-{i}", root=d, video_backend="pyav")
        print(f"[rc_merge]   {d}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, "
              f"fps {ds.meta.fps}, robot {ds.meta.robot_type}", flush=True)
        problems = feature_diff(real.meta.features, ds.meta.features)
        if ds.meta.fps != real.meta.fps:
            problems.append(f"fps: real={real.meta.fps} sim={ds.meta.fps}")
        if ds.meta.robot_type != real.meta.robot_type:
            problems.append(f"robot_type: real={real.meta.robot_type!r} sim={ds.meta.robot_type!r}")
        if problems:
            raise SystemExit(f"[rc_merge] {d} cannot be merged with the real dataset:\n  " + "\n  ".join(problems))
        sources.append(ds)

    tmp = out_base / f".tmp-real-sim-{key}"
    shutil.rmtree(tmp, ignore_errors=True)
    out_base.mkdir(parents=True, exist_ok=True)
    merged = merge_datasets(sources, output_repo_id=f"local/real-sim-{key}", output_dir=tmp,
                            concatenate_videos=False, concatenate_data=False)
    print(f"[rc_merge] merged: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames, "
          f"{len(merged.meta.tasks)} tasks", flush=True)
    (tmp / DONE).write_text(json.dumps({"sources": [REAL_REPO] + [str(d) for d in sim_dirs]}, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"[rc_merge] wrote {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", type=Path, required=True, help="mount point of the sim volume")
    ap.add_argument("--sim-path", default="", help="dataset folder(s) in it, comma-separated")
    ap.add_argument("--out-base", type=Path, required=True, help="where merged datasets are cached")
    args = ap.parse_args()
    print(resolve(args.sim_root, args.sim_path, args.out_base))


if __name__ == "__main__":
    sys.exit(main())
