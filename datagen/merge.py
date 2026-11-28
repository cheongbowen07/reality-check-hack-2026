"""Merge LeRobot v3 datasets with identical features into one (lerobot.datasets.aggregate).

    .venv/bin/python datagen/merge.py OUT SRC1 SRC2 ... [--weights SRC=K ...]

`--weights SRC=K` repeats that source's episodes K times (SRC is the path as given or its folder name), e.g.
to up-weight the real data. `meta/episodes_extra.jsonl` from every source is concatenated with the merged
episode indices (rows without an episode index, e.g. the sim recorder's failed seeds, are dropped); each row
also gets `src_dataset`, `src_episode_index` and `repeat`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_weights(items: list[str], srcs: list[Path]) -> list[int]:
    weights = [1] * len(srcs)
    for item in items or []:
        name, sep, k = item.rpartition("=")
        if not sep or not k.isdigit() or int(k) < 1:
            raise SystemExit(f"bad --weights {item!r}; expected SRC=K with integer K >= 1")
        hits = [i for i, s in enumerate(srcs) if name in (str(s), s.name, str(s.resolve()))]
        if not hits:
            raise SystemExit(f"--weights {item!r} matches no source")
        for i in hits:
            weights[i] = int(k)
    return weights


def strip_video_info(features: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if kk != "info"} for k, v in features.items()}


def check_compatible(roots: list[Path]) -> None:
    infos = [json.loads((r / "meta" / "info.json").read_text()) for r in roots]
    ref = infos[0]
    for r, info in zip(roots[1:], infos[1:]):
        for key in ("fps", "robot_type"):
            if info[key] != ref[key]:
                raise SystemExit(f"{r}: {key}={info[key]!r} differs from {roots[0]}: {ref[key]!r}")
        a, b = ref["features"], info["features"]
        if a != b:
            sa, sb = strip_video_info(a), strip_video_info(b)
            diff = sorted(set(sa) ^ set(sb)) + sorted(k for k in set(sa) & set(sb) if sa[k] != sb[k])
            what = f"features differ: {diff}" if diff else "video encoding info differs (re-encode one source)"
            raise SystemExit(f"{r} vs {roots[0]}: {what}")


def read_extra(root: Path, n_episodes: int) -> list[dict]:
    path = root / "meta" / "episodes_extra.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    by_ep = {int(r["episode_index"]): r for r in rows if r.get("episode_index") is not None}
    return [dict(by_ep.get(e, {"source": "unknown"})) for e in range(n_episodes)]


def merge(out: Path, srcs: list[Path], weights: list[int] | None = None, repo_id: str = "local/rc-merged") -> dict:
    from lerobot.datasets.aggregate import aggregate_datasets

    out, srcs = Path(out), [Path(s) for s in srcs]
    weights = weights or [1] * len(srcs)
    if out.exists():
        raise SystemExit(f"OUT {out} already exists")
    check_compatible(srcs)
    plan = [(s, rep) for s, k in zip(srcs, weights) for rep in range(k)]
    aggregate_datasets(repo_ids=[f"local/src{i}" for i in range(len(plan))], aggr_repo_id=repo_id,
                       roots=[s for s, _ in plan], aggr_root=out)
    extra, offset, sources = [], 0, []
    for s, rep in plan:
        n = json.loads((s / "meta" / "info.json").read_text())["total_episodes"]
        for e, row in enumerate(read_extra(s, n)):
            extra.append({**row, "episode_index": offset + e, "src_dataset": str(s), "src_episode_index": e,
                          "repeat": rep})
        sources.append({"src": str(s), "repeat": rep, "episodes": n, "first_episode": offset})
        offset += n
    total = json.loads((out / "meta" / "info.json").read_text())["total_episodes"]
    if total != offset:
        raise RuntimeError(f"merged dataset has {total} episodes, expected {offset}")
    (out / "meta" / "episodes_extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra))
    (out / "meta" / "merge.json").write_text(json.dumps({"sources": sources}, indent=1))
    return {"episodes": total, "frames": json.loads((out / "meta" / "info.json").read_text())["total_frames"],
            "sources": sources}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("srcs", nargs="+")
    ap.add_argument("--weights", action="append", default=[], metavar="SRC=K")
    ap.add_argument("--repo-id", default="local/rc-merged")
    args = ap.parse_args(argv)
    srcs = [Path(s) for s in args.srcs]
    r = merge(Path(args.out), srcs, parse_weights(args.weights, srcs), repo_id=args.repo_id)
    print(json.dumps({"episodes": r["episodes"], "frames": r["frames"]}))
    for s in r["sources"]:
        print(f"  {s['src']} (repeat {s['repeat']}): {s['episodes']} episodes from #{s['first_episode']}")


if __name__ == "__main__":
    main()
