"""Prepare the real UR12e demonstrations (w3joe/reality-check-dataset) for training next to our sim data.

- loads the LeRobot v3 dataset at a pinned revision (default tag `v3.0`) and records the resolved commit SHA
- audits every episode (length, start distance from HOME_Q, gripper ranges, NaNs, frame/timestamp gaps,
  video frames vs data rows) and drops broken ones; off-HOME starts are kept but flagged
- rescales the gripper command (action[6]) and measured opening (state[6]) by 1/0.8, clipped to [0, 1]
- relabels each episode's instruction from the public phrasing pools (seeded; keeps the original text with
  probability --keep-original-prob)
- writes a LeRobot v3 dataset with exactly the sim recorder's features (datagen/mujoco_record.py;
  `action.target` = `action`), plus meta/episodes_extra.jsonl and meta/prepare_real.json (audit + SHA)

    .venv/bin/python datagen/prepare_real.py --out /path/to/real_prepped
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datagen.mujoco_record import CAMS, features  # noqa: E402

REPO_ID = "w3joe/reality-check-dataset"
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
OFF_HOME_RAD = 0.15
GRIPPER_SCALE = 0.8
GRIPPER_MAX_OK = 0.85
TRANSIENT_FRAC = 1e-3  # a signal may exceed GRIPPER_MAX_OK on this fraction of frames and still be rescaled

TRAY_VERBS = [
    "Pick up the {o} and place it in the tray.", "Put the {o} in the tray.", "Drop the {o} into the tray.",
    "Move the {o} to the tray.", "Place the {o} in the tray.", "Pick up the {o} and put it in the tray.",
    "Set the {o} down in the tray.", "Carry the {o} over to the tray.",
]
POOLS = {
    "bolt_to_tray": [s.format(o="bolt") for s in TRAY_VERBS],
    "washer_to_tray": [s.format(o="washer") for s in TRAY_VERBS],
    "bolt_to_fixture": [
        "Insert the smaller bolt into the hole that matches its size.",
        "Put the smaller bolt in the hole that matches its size.",
        "Seat the smaller bolt in its matching hole.",
        "Insert the smaller bolt into its hole.",
        "Insert the shorter bolt into the hole that matches its size.",
        "Insert the bolt into the hole that matches its size.",
    ],
    "nut_to_fixture": [
        "Seat the nut in the hex pocket that matches its size.",
        "Put the nut in its matching hex pocket.",
        "Seat the nut in its hex pocket.",
        "Place the nut in the hex pocket that matches its size.",
    ],
}


def rescale_gripper(x, scale: float = GRIPPER_SCALE) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float32) / np.float32(scale), 0.0, 1.0).astype(np.float32)


def task_id_from_text(text: str) -> str:
    t = text.lower()
    if "tray" in t:
        return "bolt_to_tray"
    if "nut" in t:
        return "nut_to_fixture"
    if "bolt" in t or "hole" in t:
        return "bolt_to_fixture"
    raise ValueError(f"cannot map task text to a task id: {text!r}")


def episode_rng(seed: int, original_episode: int) -> random.Random:
    # Per-episode stream: an episode's phrasing does not change when other episodes are dropped.
    return random.Random(f"{seed}:{original_episode}")


def relabel(task_id: str, original: str, rng: random.Random, keep_original_prob: float,
            washer: bool = False) -> str:
    pool_key = "washer_to_tray" if task_id == "bolt_to_tray" and washer else task_id
    pool = POOLS[pool_key]
    keep = rng.random() < keep_original_prob
    choice = rng.choice(pool)
    return original if keep else choice


def gripper_decision(values: np.ndarray, max_ok: float = GRIPPER_MAX_OK) -> dict:
    values = np.asarray(values, dtype=np.float64)
    mx = float(values.max()) if values.size else 0.0
    above = int((values > max_ok).sum())
    frac = above / max(values.size, 1)
    return {"max": mx, "p999": float(np.percentile(values, 99.9)) if values.size else 0.0,
            "frames_above": above, "frac_above": frac,
            "rescale": bool(mx <= max_ok or frac < TRANSIENT_FRAC)}


def audit_episode(rows, video_frames: dict[str, int], fps: int) -> dict:
    """rows: the episode's data rows (pandas DataFrame, source order). Returns metrics + drop reasons."""
    state = np.stack(rows["observation.state"].to_numpy()).astype(np.float64)
    vel = np.stack(rows["observation.velocity"].to_numpy()).astype(np.float64)
    act = np.stack(rows["action"].to_numpy()).astype(np.float64)
    n = len(rows)
    fi = rows["frame_index"].to_numpy()
    idx = rows["index"].to_numpy()
    ts = rows["timestamp"].to_numpy().astype(np.float64)
    nans = int(np.isnan(state).sum() + np.isnan(vel).sum() + np.isnan(act).sum() + np.isnan(ts).sum())
    frame_gaps = int((fi != np.arange(n)).sum()) + int((np.diff(idx) != 1).sum())
    dt = np.diff(ts)
    ts_gaps = int((np.abs(dt - 1.0 / fps) > 0.25 / fps).sum()) + int(abs(ts[0]) > 0.25 / fps) if n else 0
    start_dist = float(np.abs(state[0, :6] - HOME_Q).max()) if n else float("nan")
    reasons = []
    if n < 2:
        reasons.append("too_short")
    if nans:
        reasons.append(f"nan x{nans}")
    if frame_gaps:
        reasons.append(f"frame_gaps x{frame_gaps}")
    if ts_gaps:
        reasons.append(f"timestamp_gaps x{ts_gaps}")
    for cam, k in video_frames.items():
        if k != n:
            reasons.append(f"video_{cam} {k}!={n}")
    flags = []
    if not np.isnan(start_dist) and start_dist > OFF_HOME_RAD:
        flags.append("off_home")
    if n and act[:, 6].min() > 0.5:
        flags.append("gripper_never_closes")
    if n and max(act[:, 6].max(), state[:, 6].max()) > GRIPPER_MAX_OK:
        flags.append("gripper_above_0.85")
    return {"length": n, "start_dist": start_dist, "start_dist_joint": int(np.abs(state[0, :6] - HOME_Q).argmax()) if n else -1,
            "gcmd_min": float(act[:, 6].min()) if n else float("nan"),
            "gcmd_max": float(act[:, 6].max()) if n else float("nan"),
            "gopen_min": float(state[:, 6].min()) if n else float("nan"),
            "gopen_max": float(state[:, 6].max()) if n else float("nan"),
            "nans": nans, "frame_gaps": frame_gaps, "ts_gaps": ts_gaps, "video_frames": dict(video_frames),
            "drop_reasons": reasons, "flags": flags}


# ---------------------------------------------------------------- source access


def resolve_and_download(revision: str, cache_dir: str | None) -> tuple[str, Path]:
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().dataset_info(REPO_ID, revision=revision).sha
    root = snapshot_download(REPO_ID, repo_type="dataset", revision=sha, cache_dir=cache_dir,
                             allow_patterns=["meta/**", "data/**", "videos/**", "conversion_provenance.json",
                                             "annotations/task_classifications.json"])
    return sha, Path(root)


def load_source(root: Path):
    import pandas as pd

    info = json.loads((root / "meta" / "info.json").read_text())
    episodes = pd.concat([pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet"))])
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    data = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))])
    data = data.sort_values("index").reset_index(drop=True)
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    task_text = {int(i): str(t) for t, i in zip(tasks.index, tasks["task_index"])}
    prov_path = root / "conversion_provenance.json"
    prov = {int(r["episode_index"]): r for r in json.loads(prov_path.read_text())} if prov_path.exists() else {}
    ann_path = root / "annotations" / "task_classifications.json"
    ann = ({r["path"]: r for r in json.loads(ann_path.read_text())["recordings"]} if ann_path.exists() else {})
    return info, episodes, data, task_text, prov, ann


def video_path(root: Path, info: dict, key: str, chunk: int, file: int) -> Path:
    return root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)


def count_video_frames(root: Path, info: dict, episodes) -> dict[tuple[str, int], int]:
    """Demux-only frame count per (camera, episode) inside the episode's [from, to) timestamp window."""
    import av

    fps = info["fps"]
    out: dict[tuple[str, int], int] = {}
    for cam in CAMS:
        key = f"observation.images.{cam}"
        by_file: dict[tuple[int, int], list] = {}
        for _, ep in episodes.iterrows():
            by_file.setdefault((int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])), []).append(ep)
        for (c, f), eps in by_file.items():
            path = video_path(root, info, key, c, f)
            times = []
            if path.exists():
                with av.open(str(path)) as cont:
                    st = cont.streams.video[0]
                    for pkt in cont.demux(st):
                        if pkt.pts is not None and pkt.size:
                            times.append(float(pkt.pts * st.time_base))
            t = np.array(times)
            for ep in eps:
                lo = float(ep[f"videos/{key}/from_timestamp"]) - 0.5 / fps
                hi = float(ep[f"videos/{key}/to_timestamp"]) - 0.5 / fps
                out[(cam, int(ep["episode_index"]))] = int(((t >= lo) & (t < hi)).sum())
    return out


class CamReader:
    """Sequential decoder over one camera's video files; serves episodes in increasing order."""

    def __init__(self, root: Path, info: dict, key: str):
        self.root, self.info, self.key = root, info, key
        self.cur: tuple[int, int] | None = None
        self.it = None
        self.pending = None
        self.cont = None

    def _open(self, c: int, f: int):
        import av

        if self.cont is not None:
            self.cont.close()
        self.cont = av.open(str(video_path(self.root, self.info, self.key, c, f)))
        self.it = self.cont.decode(video=0)
        self.cur, self.pending = (c, f), None

    def frames(self, c: int, f: int, lo: float, hi: float) -> list[np.ndarray]:
        if self.cur != (c, f):
            self._open(c, f)
        out = []
        while True:
            fr = self.pending if self.pending is not None else next(self.it, None)
            self.pending = None
            if fr is None:
                break
            t = float(fr.pts * fr.time_base)
            if t < lo:
                continue
            if t >= hi:
                self.pending = fr
                break
            out.append(fr.to_ndarray(format="rgb24"))
        return out


# ---------------------------------------------------------------- main


def fmt_row(ep: int, orig: int | None, task: str, a: dict) -> str:
    vf = "/".join(str(a["video_frames"].get(c, "-")) for c in CAMS)
    status = "DROP " + ",".join(a["drop_reasons"]) if a["drop_reasons"] else "ok"
    if a["flags"]:
        status += " [" + ",".join(a["flags"]) + "]"
    return (f"{ep:>3} {orig if orig is not None else '-':>4} {task:<16} {a['length']:>4} {a['start_dist']:>6.3f}"
            f"(j{a['start_dist_joint']}) {a['gcmd_min']:.2f}-{a['gcmd_max']:.2f} {a['gopen_min']:.2f}-{a['gopen_max']:.2f}"
            f" {a['nans']:>3} {a['frame_gaps']:>3}/{a['ts_gaps']:<3} {vf:>11}  {status}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="new dataset folder (must not exist)")
    ap.add_argument("--revision", default="v3.0", help="tag, branch or commit SHA of the source dataset")
    ap.add_argument("--keep-original-prob", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo-id", default="local/rc-real", help="repo_id stored in the output metadata")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache dir for the source download")
    ap.add_argument("--washer-source", choices=["text", "annotations"], default="text",
                    help="detect washer tray episodes from the original task text (default), or also from the "
                         "dataset's annotations (observed_object == washer_or_small_nut)")
    ap.add_argument("--audit-only", action="store_true", help="print the audit and stop")
    ap.add_argument("--image-writer-threads", type=int, default=8)
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out)
    if out.exists():
        sys.exit(f"--out {out} already exists")
    sha, root = resolve_and_download(args.revision, args.cache_dir)
    print(f"source {REPO_ID} revision {args.revision} -> {sha} ({root})", flush=True)
    info, episodes, data, task_text, prov, ann = load_source(root)
    fps = int(info["fps"])
    vcounts = count_video_frames(root, info, episodes)

    groups = {int(k): g for k, g in data.groupby("episode_index", sort=True)}
    audits: dict[int, dict] = {}
    meta_rows: dict[int, dict] = {}
    print("\nep  orig task             len  home_dist  gcmd      gopen     nan gaps(f/t) vid(w/l/r)  status")
    for _, ep in episodes.iterrows():
        e = int(ep["episode_index"])
        rows = groups.get(e)
        if rows is None:
            import pandas as pd

            rows = pd.DataFrame({c: [] for c in data.columns})
        a = audit_episode(rows, {c: vcounts.get((c, e), 0) for c in CAMS}, fps)
        if int(ep["length"]) != a["length"]:
            a["drop_reasons"].append(f"meta_length {int(ep['length'])}!={a['length']}")
        original_text = str(ep["tasks"][0]) if len(ep["tasks"]) else task_text.get(int(rows["task_index"].iloc[0]), "")
        p = prov.get(e, {})
        task_id = p.get("task_id") or task_id_from_text(original_text)
        obj = ann.get(p.get("source_path", ""), {}).get("observed_object")
        washer = "washer" in original_text.lower() or (args.washer_source == "annotations" and obj == "washer_or_small_nut")
        audits[e] = a
        meta_rows[e] = {"original_text": original_text, "task": task_id, "washer": washer, "observed_object": obj,
                        "original_episode_index_93": p.get("original_episode_index"),
                        "source_path": p.get("source_path"), "source_kind": p.get("source_kind")}
        print(fmt_row(e, p.get("original_episode_index"), task_id, a), flush=True)

    kept = [e for e in audits if not audits[e]["drop_reasons"]]
    dropped = {e: audits[e]["drop_reasons"] for e in audits if audits[e]["drop_reasons"]}
    flagged = {e: audits[e]["flags"] for e in kept if audits[e]["flags"]}
    kept_rows = data[data["episode_index"].isin(kept)]
    g_cmd = gripper_decision(np.stack(kept_rows["action"].to_numpy())[:, 6]) if kept else gripper_decision(np.zeros(0))
    g_open = gripper_decision(np.stack(kept_rows["observation.state"].to_numpy())[:, 6]) if kept else gripper_decision(np.zeros(0))
    print(f"\nepisodes: {len(audits)} total, {len(kept)} kept, {len(dropped)} dropped")
    for e, r in dropped.items():
        print(f"  dropped ep {e}: {', '.join(r)}")
    print(f"flagged (kept): {len(flagged)}")
    for e, f in flagged.items():
        print(f"  ep {e}: {', '.join(f)} (start dist {audits[e]['start_dist']:.3f} rad)")
    for name, g in (("gripper command action[6]", g_cmd), ("gripper opening state[6]", g_open)):
        print(f"{name}: max {g['max']:.4f} p99.9 {g['p999']:.4f} frames>{GRIPPER_MAX_OK}: {g['frames_above']} "
              f"({g['frac_above']:.2%}) -> {'rescale /' + str(GRIPPER_SCALE) if g['rescale'] else 'NOT rescaled'}")
    if args.audit_only:
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=20, features=features(), root=str(out),
                               robot_type="ur12e_robotiq_2f140", use_videos=True,
                               image_writer_threads=args.image_writer_threads)
    readers = {c: CamReader(root, info, f"observation.images.{c}") for c in CAMS}
    ep_meta = episodes.set_index("episode_index")
    extra, frames_total, examples = [], 0, []
    after = {"cmd_max": 0.0, "open_max": 0.0}
    for new_idx, e in enumerate(kept):
        t_ep = time.time()
        rows = groups[e]
        m = meta_rows[e]
        instruction = relabel(m["task"], m["original_text"], episode_rng(args.seed, e), args.keep_original_prob,
                              washer=m["washer"])
        imgs = {}
        for c in CAMS:
            key = f"observation.images.{c}"
            em = ep_meta.loc[e]
            lo = float(em[f"videos/{key}/from_timestamp"]) - 0.5 / fps
            hi = float(em[f"videos/{key}/to_timestamp"]) - 0.5 / fps
            imgs[c] = readers[c].frames(int(em[f"videos/{key}/chunk_index"]), int(em[f"videos/{key}/file_index"]), lo, hi)
            if len(imgs[c]) != len(rows):
                raise RuntimeError(f"episode {e} {c}: decoded {len(imgs[c])} frames for {len(rows)} rows")
        state = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
        act = np.stack(rows["action"].to_numpy()).astype(np.float32)
        if g_open["rescale"]:
            state[:, 6] = rescale_gripper(state[:, 6])
        if g_cmd["rescale"]:
            act[:, 6] = rescale_gripper(act[:, 6])
        after["cmd_max"] = max(after["cmd_max"], float(act[:, 6].max()))
        after["open_max"] = max(after["open_max"], float(state[:, 6].max()))
        vel = np.stack(rows["observation.velocity"].to_numpy()).astype(np.float32)
        done = rows["next.done"].to_numpy()
        for i in range(len(rows)):
            ds.add_frame({
                "observation.state": state[i], "observation.velocity": vel[i],
                "action": act[i], "action.target": act[i].copy(),
                "next.done": np.array([bool(np.asarray(done[i]).reshape(-1)[0])]),
                **{f"observation.images.{c}": imgs[c][i] for c in CAMS},
                "task": instruction,
            })
        ds.save_episode()
        frames_total += len(rows)
        a = audits[e]
        extra.append({"episode_index": new_idx, "source": "real", "dataset": REPO_ID, "revision": sha,
                      "original_episode_index": e, "original_episode_index_93": m["original_episode_index_93"],
                      "source_path": m["source_path"], "source_kind": m["source_kind"], "task": m["task"],
                      "instruction": instruction, "original_instruction": m["original_text"],
                      "relabelled": instruction != m["original_text"], "washer": m["washer"],
                      "observed_object": m["observed_object"], "steps": a["length"],
                      "start_dist": round(a["start_dist"], 4), "flags": a["flags"], "success": True})
        if len(examples) < 8:
            examples.append((e, m["task"], instruction))
        print(f"wrote ep {e} -> {new_idx} ({len(rows)} frames, {time.time() - t_ep:.1f}s): {instruction}", flush=True)
    ds.finalize()
    (out / "meta" / "episodes_extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra))
    wall = time.time() - t0
    report = {"source": REPO_ID, "revision_requested": args.revision, "revision_sha": sha, "seed": args.seed,
              "keep_original_prob": args.keep_original_prob, "washer_source": args.washer_source,
              "episodes_total": len(audits), "episodes_kept": len(kept), "frames": frames_total,
              "dropped": {str(k): v for k, v in dropped.items()}, "flagged": {str(k): v for k, v in flagged.items()},
              "gripper": {"command_before": g_cmd, "opening_before": g_open, "command_max_after": after["cmd_max"],
                          "opening_max_after": after["open_max"], "scale": GRIPPER_SCALE},
              "audit": {str(k): v for k, v in audits.items()}, "wall_s": round(wall, 1)}
    (out / "meta" / "prepare_real.json").write_text(json.dumps(report, indent=1))
    print(f"\nkept {len(kept)}/{len(audits)} episodes, {frames_total} frames; gripper max after: command "
          f"{after['cmd_max']:.3f}, opening {after['open_max']:.3f}; wall {wall:.0f}s")
    for e, t, ins in examples:
        print(f"  ep {e} {t}: {ins}")


if __name__ == "__main__":
    main()
