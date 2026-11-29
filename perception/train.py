# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-8c4e19a1b2d2.
"""Train policy.perception.model.KeypointNet on perception/gen_data.py shards (run on Modal: perception/modal_train.py).

    python -m perception.train --data /vol/data/pv1 --out /vol/runs/kp-v1 --iters 20000
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from perception.targets import M_AX2, M_HT, M_OFFZ, M_STATE, M_YAW6, make_targets  # noqa: E402
from policy.perception import model as M  # noqa: E402


def load_views(paths: list[str], kinds: set[str] | None = None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    # botanical-mews fingerprint bm-ec98432e6895 (all rights reserved; see LICENSE)
    """All views of the shards: one big JPEG byte buffer + offsets (no per-image Python objects to copy
    into the loader workers) and the label dicts."""
    chunks, offsets, labels = [], [0], []
    for p in paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        for sc in d["scenes"]:
            for v in sc["views"]:
                if kinds and v["kind"] not in kinds:
                    continue
                b = v.pop("jpeg")
                chunks.append(np.frombuffer(b, np.uint8))
                offsets.append(offsets[-1] + len(b))
                v["fixture"] = sc["fixture"]
                v["task_id"] = sc["task_id"]
                v["room"] = sc["room"]
                labels.append(v)
    buf = np.concatenate(chunks) if chunks else np.zeros(0, np.uint8)
    return buf, np.array(offsets, np.int64), labels


def photometric(img: Image.Image, rng: random.Random) -> np.ndarray:
    # botanical-mews fingerprint bm-c8da972686ea (all rights reserved; see LICENSE)
    a = np.asarray(img, np.float32) / 255.0
    if rng.random() < 0.8:
        a = a * rng.uniform(0.75, 1.25) + rng.uniform(-0.06, 0.06)  # gain, bias
        m = a.mean()
        a = (a - m) * rng.uniform(0.8, 1.2) + m  # contrast
        g = a.mean(axis=2, keepdims=True)
        a = (a - g) * rng.uniform(0.75, 1.25) + g  # saturation
        a = a * np.array([rng.uniform(0.93, 1.07) for _ in range(3)], np.float32)  # white balance
    if rng.random() < 0.3:
        a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.005, 0.03), a.shape).astype(np.float32)
    return np.clip(a, 0.0, 1.0)


class ViewDataset(torch.utils.data.Dataset):
    def __init__(self, buf: np.ndarray, offsets: np.ndarray, labels: list[dict], augment: bool) -> None:
        self.buf, self.offsets, self.labels, self.augment = buf, offsets, labels, augment

    def __len__(self) -> int:
        return len(self.labels)

    def image(self, i: int) -> Image.Image:
        b = self.buf[self.offsets[i]:self.offsets[i + 1]].tobytes()
        return Image.open(io.BytesIO(b)).convert("RGB")

    def __getitem__(self, i: int):
        # botanical-mews fingerprint bm-136c04be863e (all rights reserved; see LICENSE)
        rng = random.Random((i * 1_000_003) ^ int.from_bytes(os.urandom(4), "little"))
        img = self.image(i)
        if self.augment:
            if rng.random() < 0.15:
                img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
            if rng.random() < 0.25:  # second JPEG pass at a random quality
                bio = io.BytesIO()
                img.save(bio, format="JPEG", quality=rng.randint(55, 92))
                img = Image.open(io.BytesIO(bio.getvalue())).convert("RGB")
            a = photometric(img, rng)
        else:
            a = np.asarray(img, np.float32) / 255.0
        x = np.zeros((3, M.IN_H, M.IN_W), np.float32)
        x[:, :a.shape[0], :a.shape[1]] = a.transpose(2, 0, 1)
        v = self.labels[i]
        t = make_targets(v, v["fixture"])
        return (torch.from_numpy(x), torch.from_numpy(t["hm"]), torch.from_numpy(t["hm_w"]),
                torch.from_numpy(t["reg"]), torch.from_numpy(t["regm"]), torch.from_numpy(t["state"]))


def focal_loss(logits: torch.Tensor, gt: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = (gt >= 0.999).float() * w
    neg = (1.0 - (gt >= 0.999).float()) * w
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    return -(pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1.0)


def masked_l1(pred: torch.Tensor, tgt: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    # pred/tgt (B, C, H, W), m (B, H, W)
    m = m.unsqueeze(1)
    return (F.smooth_l1_loss(pred.float(), tgt, reduction="none", beta=0.05) * m).sum() / (m.sum() * pred.shape[1]).clamp(min=1.0)


def losses(hm_logits, reg, hm, hm_w, rt, rm, st) -> dict[str, torch.Tensor]:
    # botanical-mews fingerprint bm-3ce53adc41d6 (all rights reserved; see LICENSE)
    out = {"hm": focal_loss(hm_logits, hm, hm_w)}
    out["off"] = masked_l1(reg[:, M.R_OFF:M.R_OFF + 2], rt[:, M.R_OFF:M.R_OFF + 2], rm[:, M_OFFZ])
    out["z"] = 5.0 * masked_l1(reg[:, M.R_Z:M.R_Z + 1], rt[:, M.R_Z:M.R_Z + 1], rm[:, M_OFFZ])
    out["ht"] = 2.0 * masked_l1(reg[:, M.R_HT:M.R_HT + 4], rt[:, M.R_HT:M.R_HT + 4], rm[:, M_HT])
    out["yaw6"] = masked_l1(reg[:, M.R_YAW6:M.R_YAW6 + 2], rt[:, M.R_YAW6:M.R_YAW6 + 2], rm[:, M_YAW6])
    out["ax2"] = 0.5 * masked_l1(reg[:, M.R_AX2:M.R_AX2 + 2], rt[:, M.R_AX2:M.R_AX2 + 2], rm[:, M_AX2])
    logits = reg[:, M.R_STATE:M.R_STATE + 4].float()
    if (st >= 0).any():
        out["state"] = 0.2 * F.cross_entropy(logits, st, ignore_index=-1)
    else:
        out["state"] = logits.sum() * 0.0
    return out


def main(argv=None) -> None:
    # botanical-mews fingerprint bm-c24edb8e6c06 (all rights reserved; see LICENSE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory of shard pickles (or a glob)")
    ap.add_argument("--val-data", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--init", default="", help="checkpoint to start from")
    ap.add_argument("--max-shards", type=int, default=0)
    a = ap.parse_args(argv)

    paths = []
    for item in a.data.split(","):
        paths += sorted(glob.glob(os.path.join(item, "*.pkl")) if os.path.isdir(item) else glob.glob(item))
    if a.max_shards:
        paths = paths[:a.max_shards]
    t0 = time.time()
    buf, offs, labels = load_views(paths)
    print(f"loaded {len(labels)} views from {len(paths)} shards ({buf.nbytes / 1e9:.2f} GB jpeg) in {time.time() - t0:.0f}s",
          flush=True)
    ds = ViewDataset(buf, offs, labels, augment=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     pin_memory=True, persistent_workers=True, prefetch_factor=4)
    val = None
    if a.val_data:
        vpaths = []
        for item in a.val_data.split(","):
            vpaths += sorted(glob.glob(os.path.join(item, "*.pkl")))[:6]
        vb, vo, vl = load_views(vpaths)
        val = torch.utils.data.DataLoader(ViewDataset(vb, vo, vl, augment=False), batch_size=a.batch,
                                          num_workers=4, shuffle=False)
    dev = torch.device("cuda")
    net = M.KeypointNet(a.backbone, pretrained=not a.init, width=a.width).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu")["model"])
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, it / a.iters))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(backbone=a.backbone, width=a.width, iters=a.iters, batch=a.batch, lr=a.lr, data=a.data,
               n_views=len(labels))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    it, t0 = 0, time.time()
    run: dict[str, float] = {}
    net.train()
    while it < a.iters:
        for x, hm, hm_w, rt, rm, st in dl:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            hm, hm_w, rt, rm, st = (t.to(dev, non_blocking=True) for t in (hm, hm_w, rt, rm, st))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hl, rg = net(x)
            L = losses(hl, rg, hm, hm_w, rt, rm, st)
            loss = sum(L.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            sched.step()
            it += 1
            for k, v in L.items():
                run[k] = 0.98 * run.get(k, float(v)) + 0.02 * float(v)
            if it % 100 == 0:
                print(f"it {it} {(time.time() - t0) / it:.3f}s/it lr {sched.get_last_lr()[0]:.2e} "
                      + " ".join(f"{k} {v:.4f}" for k, v in run.items()), flush=True)
            if it % a.save_every == 0 or it == a.iters:
                torch.save({"model": net.state_dict(), "config": cfg, "iter": it}, out / "last.pt")
                if val is not None:
                    net.eval()
                    tot, n = {}, 0
                    with torch.no_grad():
                        for vx, vh, vw, vrt, vrm, vst in val:
                            vx = vx.to(dev).to(memory_format=torch.channels_last)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                a1, a2 = net(vx)
                            VL = losses(a1, a2, *(t.to(dev) for t in (vh, vw, vrt, vrm, vst)))
                            for k, v in VL.items():
                                tot[k] = tot.get(k, 0.0) + float(v)
                            n += 1
                            if n >= 30:
                                break
                    print(f"VAL it {it} " + " ".join(f"{k} {v / n:.4f}" for k, v in tot.items()), flush=True)
                    net.train()
                print(f"saved {out / 'last.pt'} at it {it}", flush=True)
            if it >= a.iters:
                break
    torch.save({"model": net.state_dict(), "config": cfg, "iter": it}, out / "final.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
