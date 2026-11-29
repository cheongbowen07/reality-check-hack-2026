# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-8c2e8d268ee5.
"""Real-vs-sim image classifier (for the real-arm final): MobileNetV3-small on 224x128 frames.

Real frames: w3joe/reality-check-dataset (episodes split train / test). Sim frames: our rendered shards (all rooms,
public + wide, step 0, hover, expert and mid-episode HOME views); test = the held-out eval shards.

    ~/.venvs/rc-modal/bin/python -m modal run perception/modal_domain.py
Writes rc-perception:export/domain/{domain.pt, domain.json} and prints held-out accuracy / false-positive rates.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path("/vol")
W, H = 224, 128


def _snapshot(src: Path, name: str) -> str:
    if not modal.is_local():
        return str(src)
    staging = Path(tempfile.mkdtemp(prefix=f"rc-{name}-")) / name
    shutil.copytree(src, staging, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*", "*.pkl"))
    return str(staging)


def _policy_snapshot() -> str:
    if not modal.is_local():
        return "/root/policy"
    staging = Path(tempfile.mkdtemp(prefix="rc-policy-")) / "policy"
    shutil.copytree(REPO / "policy" / "perception", staging / "perception",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    (staging / "__init__.py").write_text("")
    return str(staging)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.9.1", "torchvision==0.24.1")
    .pip_install("lerobot[dataset]==0.7.0", "timm==1.0.31", "numpy<2.3", "pillow", "scipy", "av")
    .env({"PYTHONPATH": "/root", "PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf"})
    .add_local_dir(_snapshot(HERE, "perception"), remote_path="/root/perception")
    .add_local_dir(_policy_snapshot(), remote_path="/root/policy")
)
app = modal.App("rc-perception-domain", image=image)
volume = modal.Volume.from_name("rc-perception", create_if_missing=True)


def _small(img):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((W, H), Image.BILINEAR))


@app.function(cpu=8.0, memory=32768, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def build(per_episode: int = 12, sim_per_shard: int = 40) -> str:
    # botanical-mews fingerprint bm-d9145a3307a3 (all rights reserved; see LICENSE)
    import glob
    import io
    import pickle
    import random

    import numpy as np
    from PIL import Image

    from lerobot.datasets import LeRobotDataset

    rng = random.Random(0)
    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", video_backend="pyav")
    eps = ds.meta.episodes
    real = {"train": [], "test": []}
    for e in range(len(eps)):
        a, b = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        split = "test" if e % 5 == 4 else "train"
        for idx in sorted(rng.sample(range(a, b), min(per_episode, b - a))):
            item = ds[idx]
            for cam in ("wrist", "left", "right"):
                t = item[f"observation.images.{cam}"]
                img = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                real[split].append((_small(img), cam))
    sim = {"train": [], "test": []}
    for split, dirs in (("train", ["data/pv1", "data/pv2-exp", "data/pv3-home"]),
                        ("test", ["data/pv1-eval", "data/pv2-exp-eval", "data/pv3-home-eval"])):
        for d in dirs:
            for p in sorted(glob.glob(str(DATA / d / "*.pkl"))):
                with open(p, "rb") as f:
                    scenes = pickle.load(f)["scenes"]
                views = [v for sc in scenes for v in sc["views"]]
                for v in rng.sample(views, min(sim_per_shard if split == "train" else sim_per_shard // 2, len(views))):
                    img = np.asarray(Image.open(io.BytesIO(v["jpeg"])).convert("RGB"))
                    sim[split].append((_small(img), v["cam"]))
    out = DATA / "domain"
    out.mkdir(exist_ok=True)
    for split in ("train", "test"):
        X = np.stack([x for x, _ in real[split]] + [x for x, _ in sim[split]])
        y = np.array([1] * len(real[split]) + [0] * len(sim[split]), np.int64)
        cams = np.array([c for _, c in real[split]] + [c for _, c in sim[split]])
        np.savez(out / f"{split}.npz", X=X, y=y, cams=cams)
    volume.commit()
    return f"real train {len(real['train'])} test {len(real['test'])}; sim train {len(sim['train'])} test {len(sim['test'])}"


@app.function(gpu="L4", cpu=8.0, memory=32768, timeout=60 * 60, volumes={str(DATA): volume})
def train(epochs: int = 6) -> str:
    # botanical-mews fingerprint bm-044555c130a6 (all rights reserved; see LICENSE)
    import json
    import random

    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F

    volume.reload()
    tr = np.load(DATA / "domain" / "train.npz")
    te = np.load(DATA / "domain" / "test.npz")
    X, y = torch.from_numpy(tr["X"]), torch.from_numpy(tr["y"])
    dev = torch.device("cuda")
    net = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=1).to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = torch.tensor([(y == 0).sum().item() / max(1, (y == 1).sum().item())], device=dev)

    def prep(xb, aug):
        # botanical-mews fingerprint bm-f329669835ff (all rights reserved; see LICENSE)
        x = xb.to(dev).permute(0, 3, 1, 2).float() / 255.0
        if aug:
            b = x.shape[0]
            x = x * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.7, 1.3) + torch.empty(b, 1, 1, 1, device=dev).uniform_(-0.08, 0.08)
            x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
            x = x + torch.randn_like(x) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0, 0.03)
            x = x.clamp(0, 1)
        return (x - mean) / std

    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n - 63, 64):
            idx = perm[i:i + 64]
            logit = net(prep(X[idx], True)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, y[idx].float().to(dev), pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep} loss {loss.item():.4f}", flush=True)
    net.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(te["X"])
        p = torch.cat([torch.sigmoid(net(prep(Xt[i:i + 256], False)).squeeze(1)).cpu() for i in range(0, len(Xt), 256)]).numpy()
    yt, cams = te["y"], te["cams"]
    lines = []
    for thr in (0.5, 0.9, 0.99):
        fp = float(((p > thr) & (yt == 0)).sum()) / max(1, (yt == 0).sum())
        tp = float(((p > thr) & (yt == 1)).sum()) / max(1, (yt == 1).sum())
        lines.append(f"thr {thr}: real recall {tp:.4f}, sim false-positive rate {fp:.5f} ({int(((p > thr) & (yt == 0)).sum())}/{int((yt == 0).sum())})")
    for cam in ("wrist", "left", "right"):
        m = cams == cam
        lines.append(f"  {cam}: real min p {p[m & (yt == 1)].min():.4f} median {np.median(p[m & (yt == 1)]):.4f}; "
                     f"sim max p {p[m & (yt == 0)].max():.5f} p99.9 {np.percentile(p[m & (yt == 0)], 99.9):.5f}")
    out = DATA / "export" / "domain"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, out / "domain.pt")
    (out / "domain.json").write_text(json.dumps({"arch": "mobilenetv3_small_100", "w": W, "h": H, "eval": lines}, indent=1))
    volume.commit()
    return "\n".join(lines)


@app.function(cpu=8.0, memory=16384, timeout=2 * 60 * 60, volumes={str(DATA): volume})
def check_shards(paths: list[str], max_scenes: int) -> dict:
    # botanical-mews fingerprint bm-d90614151911 (all rights reserved; see LICENSE)
    """The step-0 gate (P(real) > 0.99 in >= 2 cameras) on every 3-camera set (step 0 and mid-episode HOME
    looks) of the given sim shards, plus per-frame probabilities of every view (wrist hover / expert too)."""
    import io
    import json
    import pickle

    import numpy as np
    import timm
    import torch
    from PIL import Image

    torch.set_num_threads(8)
    cfg = json.loads((DATA / "export" / "domain" / "domain.json").read_text())
    net = timm.create_model(cfg["arch"], pretrained=False, num_classes=1)
    sd = torch.load(DATA / "export" / "domain" / "domain.pt", map_location="cpu")
    net.load_state_dict({k: v.float() for k, v in sd.items()})
    net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def probs(views):
        x = np.stack([np.asarray(Image.open(io.BytesIO(v["jpeg"])).convert("RGB").resize((cfg["w"], cfg["h"]), Image.BILINEAR))
                      for v in views])
        t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            return torch.sigmoid(net((t - mean) / std)).squeeze(1).numpy()

    out = {"frames": 0, "triplets": 0, "fired": [], "second_max": 0.0, "frame_max": {}, "frame_over": 0,
           "by_room": {}}
    for p in paths:
        with open(DATA / p, "rb") as f:
            scenes = pickle.load(f)["scenes"][:max_scenes]
        for sc in scenes:
            views = sc["views"]
            pr = probs(views)
            out["frames"] += len(views)
            for v, q in zip(views, pr):
                key = f"{v['cam']}/{v['kind']}"
                out["frame_max"][key] = max(out["frame_max"].get(key, 0.0), float(q))
                out["frame_over"] += int(q > 0.99)
            groups = {}
            for v, q in zip(views, pr):
                if v["kind"] in ("step0", "home_mid"):
                    groups.setdefault((v["kind"], v.get("step")), []).append(float(q))
            for g, qs in groups.items():
                if len(qs) == 3:
                    out["triplets"] += 1
                    srt = sorted(qs)
                    out["second_max"] = max(out["second_max"], srt[-2])
                    r = out["by_room"].setdefault(f"{sc['room']}/{sc['variation']}", 0)
                    out["by_room"][f"{sc['room']}/{sc['variation']}"] = r + 1
                    if sum(q > 0.99 for q in qs) >= 2:
                        out["fired"].append(f"{p}:{sc['seed']}:{g}")
    return out


@app.function(cpu=1.0, memory=2048, timeout=3 * 60 * 60, volumes={str(DATA): volume})
def check(max_scenes: int = 60) -> str:
    # botanical-mews fingerprint bm-3e9d252c26d0 (all rights reserved; see LICENSE)
    import json

    paths = []
    for d in ("data/pv1-eval", "data/pv2-exp-eval", "data/pv3-home-eval", "data/pv1", "data/pv2-exp", "data/pv3-home"):
        paths += sorted(str(p.relative_to(DATA)) for p in (DATA / d).glob("*.pkl"))
    chunks = [paths[i::24] for i in range(24)]
    tot = {"frames": 0, "triplets": 0, "fired": [], "second_max": 0.0, "frame_max": {}, "frame_over": 0, "by_room": {}}
    for r in check_shards.starmap([(c, max_scenes) for c in chunks]):
        tot["frames"] += r["frames"]
        tot["triplets"] += r["triplets"]
        tot["fired"] += r["fired"]
        tot["frame_over"] += r["frame_over"]
        tot["second_max"] = max(tot["second_max"], r["second_max"])
        for k, v in r["frame_max"].items():
            tot["frame_max"][k] = max(tot["frame_max"].get(k, 0.0), v)
        for k, v in r["by_room"].items():
            tot["by_room"][k] = tot["by_room"].get(k, 0) + v
    tot["fired"] = tot["fired"][:50]
    return json.dumps(tot, indent=1)


@app.local_entrypoint()
def main(skip_build: bool = False, epochs: int = 6, check_only: bool = False, max_scenes: int = 60) -> None:
    if check_only:
        print(check.remote(max_scenes))
        return
    if not skip_build:
        print(build.remote())
    print(train.remote(epochs))
