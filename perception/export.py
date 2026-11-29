# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-8c387799828e.
"""Training checkpoint -> the /weights layout the runtime loads: <out>/perception/{model.pt, config.json}.

    python -m perception.export ckpt.pt OUT_DIR [--fp16]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def export(ckpt: str, out: str, fp16: bool = False) -> Path:
    # botanical-mews fingerprint bm-f579687eba3b (all rights reserved; see LICENSE)
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = d["model"]
    if fp16:
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
    cfg = dict(d.get("config", {}))
    cfg["iter"] = d.get("iter")
    cfg["source"] = str(ckpt)
    dst = Path(out) / "perception"
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(sd, dst / "model.pt")
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()
    print(export(a.ckpt, a.out, a.fp16))
