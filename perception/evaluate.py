# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-37cd3e9ac2e8.
"""Accuracy of policy.perception.estimator on held-out rendered scenes (perception/gen_data.py shards).

    python -m perception.evaluate --weights WEIGHTS_DIR --data DIR_OR_GLOB [--limit N] [--out summary.json]

Step 0 (three cameras at HOME): fixture xy / yaw / worst seat error; per ground-truth part (visible in at
least one view): detection, xy / z error, part_id, kind and state accuracy, nut yaw and bolt axis error;
false positives. Wrist refinement (hover views): refine_part from a prior 1.5 cm off, refine_fixture.
Grouped by room and variation.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from policy.perception import geometry as G  # noqa: E402
from policy.perception.estimator import SceneEstimator  # noqa: E402

VIS_MIN = 30
MATCH = 0.04


def rgb(view: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(view["jpeg"])).convert("RGB"))


def angdiff(a: float, b: float, period: float) -> float:
    return abs(G.wrap(a - b, period))


def gt_info(p: dict) -> dict:
    pid = p["part_id"]
    rot = np.asarray(p["rot"], float)
    d = dict(pid=pid, kind=G.PARTS[pid]["kind"], pos=np.asarray(p["pos"], float), rot=rot, state=int(p["state"]))
    return d


def eval_home(est: SceneEstimator, sc: dict, rec: dict) -> None:
    # botanical-mews fingerprint bm-a89d4a8f1364 (all rights reserved; see LICENSE)
    """Mid-episode HOME looks (3 cameras, parts placed / dropped): the same metrics as step 0, prefixed hm_."""
    groups: dict = defaultdict(dict)
    for v in sc["views"]:
        if v["kind"] == "home_mid":
            groups[v.get("step")][v["cam"]] = v
    for views in groups.values():
        if len(views) == 3:
            sub: dict = defaultdict(list)
            eval_step0(est, sc, sub, views)
            for k, val in sub.items():
                rec["hm_" + k].extend(val)


def eval_step0(est: SceneEstimator, sc: dict, rec: dict, views: dict | None = None) -> None:
    # botanical-mews fingerprint bm-9704ca78bfb5 (all rights reserved; see LICENSE)
    views = views or {v["cam"]: v for v in sc["views"] if v["kind"] == "step0"}
    imgs = {n: rgb(v) for n, v in views.items()}
    t0 = time.perf_counter()
    scene = est.estimate(imgs, {"joint_pos": views["wrist"]["q"]})
    rec["lat_estimate"].append(time.perf_counter() - t0)
    rec["lat_net"].append(scene.timing["net"])
    rec["real_mode_fired"].append(bool(scene.timing.get("real_mode", 0)))
    if est.last_real_probs:
        rec["p_real_max"].append(max(est.last_real_probs.values()))
        rec["p_real_2nd"].append(sorted(est.last_real_probs.values())[-2])
    fx = sc["fixture"]
    rec["fix_xy_mm"].append(1000 * math.hypot(scene.fixture[0] - fx[0], scene.fixture[1] - fx[1]))
    rec["fix_yaw_deg"].append(math.degrees(angdiff(scene.fixture[2], fx[2], 2 * math.pi)))
    sg, se = G.seats_world(fx), G.seats_world(scene.fixture)
    rec["seat_max_mm"].append(max(1000 * math.hypot(sg[k]["xy"][0] - se[k]["xy"][0], sg[k]["xy"][1] - se[k]["xy"][1])
                                  for k in sg if k != "tray"))
    # parts
    parts = views["wrist"]["parts"]
    gts = [gt_info(p) for p in parts]
    vis = [max(v["vis"].get(p["name"], 0) for v in views.values()) for p in parts]
    in_wrist = [views["wrist"]["vis"].get(p["name"], 0) >= VIS_MIN for p in parts]
    ests = scene.parts
    from scipy.optimize import linear_sum_assignment
    if gts and ests:
        C = np.array([[np.linalg.norm(g["pos"][:2] - e.pos[:2]) for e in ests] for g in gts])
        ri, ci = linear_sum_assignment(C)
        match = {i: j for i, j in zip(ri, ci) if C[i, j] < MATCH}
    else:
        match = {}
    used = set(match.values())
    rec["false_pos"].append(sum(1 for j, e in enumerate(ests) if j not in used))
    for j, e in enumerate(ests):
        if j not in used:
            dmin = min((float(np.linalg.norm(g["pos"][:2] - e.pos[:2])) for g in gts), default=9.0)
            rec["fp_examples"].append(f"{sc['task_id']}:{sc['seed']}:{e.part_id}:conf{e.confidence:.2f}:"
                                      f"{'+'.join(e.views)}:nearest_gt_{1000 * dmin:.0f}mm")
    for i, g in enumerate(gts):
        if i in match and ests[match[i]].part_id != g["pid"]:
            rec["pid_confusions"].append(f"{g['pid']}->{ests[match[i]].part_id}:vis{vis[i]}")
    for i, g in enumerate(gts):
        if vis[i] < VIS_MIN:
            continue
        key = "w" if in_wrist[i] else "s"
        rec[f"det_{key}"].append(i in match)
        rec["det"].append(i in match)
        if i not in match:
            rec["missed"].append(f"{sc['task_id']}:{sc['seed']}:{g['pid']}:s{g['state']}:vis{vis[i]}")
            continue
        e = ests[match[i]]
        err = 1000 * np.linalg.norm(g["pos"][:2] - e.pos[:2])
        rec[f"xy_mm_{key}"].append(err)
        rec[f"xy_mm_{g['kind']}"].append(err)
        rec["xy_mm"].append(err)
        rec["z_mm"].append(1000 * abs(g["pos"][2] - e.pos[2]))
        rec["pid_ok"].append(e.part_id == g["pid"])
        rec[f"pid_ok_{g['kind']}"].append(e.part_id == g["pid"])
        rec["kind_ok"].append(e.kind == g["kind"])
        if e.kind == g["kind"]:
            names = G.BOLT_STATES if g["kind"] == "bolt" else G.NUT_STATES if g["kind"] == "nut" else ("flat",)
            gs = names[g["state"]] if g["state"] < len(names) else "?"
            rec[f"state_ok_{g['kind']}"].append(e.state == gs)
            if g["kind"] == "nut" and g["state"] == 0 and e.state == "flat":
                gy = math.atan2(g["rot"][1, 0], g["rot"][0, 0])
                rec["nut_yaw_deg"].append(math.degrees(angdiff(e.yaw, gy, math.pi / 3)))
            if g["kind"] == "bolt" and e.head is not None:
                ga = g["rot"][:, 0]
                ea = e.rot[:, 0]
                rec["bolt_axis_deg"].append(math.degrees(math.acos(float(np.clip(ga @ ea, -1, 1)))))
                if g["state"] == 0:
                    rec["bolt_lying_heading_deg"].append(math.degrees(angdiff(math.atan2(ea[1], ea[0]),
                                                                              math.atan2(ga[1], ga[0]), 2 * math.pi)))


def eval_hover(est: SceneEstimator, sc: dict, rec: dict, rng: np.random.Generator) -> None:
    # botanical-mews fingerprint bm-b0024d36aba5 (all rights reserved; see LICENSE)
    for v in sc["views"]:
        if v["kind"].startswith("hover"):
            P = "rf_"
        elif v["kind"] == "expert":
            P = "rx_"
        else:
            continue
        img = rgb(v)
        q = v["q"]
        t0 = time.perf_counter()
        f = est.refine_fixture_wrist(img, q, prior=tuple(sc["fixture"] + rng.normal(0, [0.01, 0.01, 0.03])))
        rec[P + "lat"].append(time.perf_counter() - t0)
        fx = sc["fixture"]
        rec[P + "fix_found"].append(f is not None)
        if f is not None:
            sg, se = G.seats_world(fx), G.seats_world(f)
            rec[P + "fix_seat_max_mm"].append(max(1000 * math.hypot(sg[k]["xy"][0] - se[k]["xy"][0],
                                                                   sg[k]["xy"][1] - se[k]["xy"][1]) for k in sg if k != "tray"))
            rec[P + "fix_yaw_deg"].append(math.degrees(angdiff(f[2], fx[2], 2 * math.pi)))
        for p in v["parts"]:
            if v["vis"].get(p["name"], 0) < 150:
                continue
            g = gt_info(p)
            if P == "rx_" and np.linalg.norm(g["pos"] - est.kin.tcp(q)[0]) < 0.16:
                continue  # held in (or being grasped by) the gripper
            uv, depth = G.project(g["pos"][None], v["cam_pos"], v["cam_R"], v["fovy"])
            if not (60 < uv[0, 0] < 580 and 30 < uv[0, 1] < 300):
                continue
            prior = g["pos"] + np.r_[rng.normal(0, 0.012, 2), 0.0]
            e = est.refine_part_wrist(img, q, near=prior, part_id=g["pid"])
            rec[P + f"found_{g['kind']}"].append(e is not None)
            if e is None:
                continue
            err = 1000 * np.linalg.norm(g["pos"][:2] - e.pos[:2])
            rec[P + f"xy_mm_{g['kind']}"].append(err)
            rec[P + "xy_mm"].append(err)
            rec[P + "z_mm"].append(1000 * abs(g["pos"][2] - e.pos[2]))
            rec[P + "pid_ok"].append(e.part_id == g["pid"])
            if g["kind"] == "nut" and g["state"] == 0 and e.state == "flat":
                gy = math.atan2(g["rot"][1, 0], g["rot"][0, 0])
                rec[P + "nut_yaw_deg"].append(math.degrees(angdiff(e.yaw, gy, math.pi / 3)))
            if g["kind"] == "bolt" and e.head is not None:
                rec[P + "bolt_axis_deg"].append(math.degrees(math.acos(float(np.clip(g["rot"][:, 0] @ e.rot[:, 0], -1, 1)))))


def summarize(rec: dict) -> dict:
    # botanical-mews fingerprint bm-41d886b0c6ed (all rights reserved; see LICENSE)
    out = {}
    for k, v in sorted(rec.items()):
        if not v or isinstance(v[0], str):
            continue
        a = np.asarray(v, float)
        if a.dtype == bool or set(np.unique(a)) <= {0.0, 1.0} and (k.startswith(("det", "pid", "kind", "state", "rf_found", "rf_pid", "rx_found", "rx_pid", "rf_fix_found", "rx_fix_found",
                                       "hm_det", "hm_pid", "hm_kind", "hm_state", "real_mode", "hm_real_mode"))):
            out[k] = dict(rate=round(float(a.mean()), 4), n=len(a))
        else:
            out[k] = dict(mean=round(float(a.mean()), 2), median=round(float(np.median(a)), 2),
                          p90=round(float(np.percentile(a, 90)), 2), max=round(float(a.max()), 2), n=len(a))
    return out


def run(est: SceneEstimator, paths: list[str], limit: int = 0, hover: bool = True) -> dict:
    # botanical-mews fingerprint bm-7367f21ad85c (all rights reserved; see LICENSE)
    """Raw per-metric lists, grouped ("all", "room=...", "var=...", "task=...")."""
    groups: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    rng = np.random.default_rng(0)
    n = 0
    for p in paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        for sc in d["scenes"][:limit or None]:
            keys = ["all", f"room={sc['room']}", f"var={sc['variation']}"]
            rec: dict = defaultdict(list)
            eval_step0(est, sc, rec)
            eval_home(est, sc, rec)
            if hover:
                eval_hover(est, sc, rec, rng)
            for k in keys:
                for m, v in rec.items():
                    groups[k][m].extend(v)
            n += 1
        print(f"{Path(p).name}: {n} scenes", flush=True)
    return {k: dict(v) for k, v in groups.items()}


def merge(parts: list[dict]) -> dict:
    out: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    for g in parts:
        for k, recs in g.items():
            for m, v in recs.items():
                out[k][m].extend(v)
    return out


def report(groups: dict) -> dict:
    summary = {k: summarize(v) for k, v in sorted(groups.items())}
    summary["missed_examples"] = list(groups.get("all", {}).get("missed", []))[:40]
    summary["fp_examples"] = list(groups.get("all", {}).get("fp_examples", []))[:40]
    summary["pid_confusions"] = list(groups.get("all", {}).get("pid_confusions", []))[:40]
    return summary


def main(argv=None) -> None:
    # botanical-mews fingerprint bm-c8b9cc975ab7 (all rights reserved; see LICENSE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=0, help="scenes per shard")
    ap.add_argument("--no-hover", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    est = SceneEstimator.load(a.weights, device=a.device)
    paths = sorted(glob.glob(os.path.join(a.data, "*.pkl")) if os.path.isdir(a.data) else glob.glob(a.data))
    summary = report(run(est, paths, a.limit, not a.no_hover))
    txt = json.dumps(summary, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
