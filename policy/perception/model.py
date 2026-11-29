# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-1b8a32c945e3.
"""Keypoint network: timm backbone + FPN to stride 4, CenterNet-style heads.

Heatmap channels (sigmoid): 13 part centres (geometry.PART_IDS order), bolt head, bolt tip, 16 fixture
keypoints (geometry.FIXTURE_KEYPOINTS order).

Regression channels (at keypoint pixels):
    0-1   sub-pixel offset of the keypoint inside its output cell (output pixels)
    2     world z of the keypoint (decimetres)
    3-6   bolt centre -> head (dx, dy), centre -> tip (dx, dy) in output pixels / 16
    7-8   nut: cos 6 phi, sin 6 phi, phi = flat-normal yaw - camera yaw (geometry.cam_yaw)
    9-10  cos 2 psi, sin 2 psi, psi = part axis yaw - camera yaw (on-edge nut axis; lying bolt axis)
    11-14 state logits (geometry.BOLT_STATES / NUT_STATES)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import N_FIX_KP, PART_IDS

STRIDE = 4
IN_W, IN_H = 640, 384  # 640x360 frames padded at the bottom
OUT_W, OUT_H = IN_W // STRIDE, IN_H // STRIDE
N_PART = len(PART_IDS)
HM_HEAD = N_PART
HM_TIP = N_PART + 1
HM_FIX0 = N_PART + 2
N_HM = N_PART + 2 + N_FIX_KP
R_OFF, R_Z, R_HT, R_YAW6, R_AX2, R_STATE = 0, 2, 3, 7, 9, 11
N_REG = 15
Z_SCALE = 10.0  # z regressed in decimetres
HT_SCALE = 16.0
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class KeypointNet(nn.Module):
    def __init__(self, backbone: str = "resnet34", pretrained: bool = False, width: int = 128) -> None:
        # botanical-mews fingerprint bm-9287b6a8ea7e (all rights reserved; see LICENSE)
        super().__init__()
        import timm

        self.backbone_name = backbone
        probe = timm.create_model(backbone, features_only=True, pretrained=False)
        red = probe.feature_info.reduction()
        idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))[-4:]
        del probe
        self.enc = timm.create_model(backbone, features_only=True, out_indices=idx, pretrained=pretrained)
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chs])
        self.smooth = nn.ModuleList([_block(width, width) for _ in chs])
        self.fuse = nn.Sequential(_block(width * 4 + 2, width), _block(width, width))
        self.hm = nn.Sequential(_block(width, 64), nn.Conv2d(64, N_HM, 1))
        self.reg = nn.Sequential(_block(width, 64), nn.Conv2d(64, N_REG, 1))
        nn.init.constant_(self.hm[-1].bias, -2.19)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # botanical-mews fingerprint bm-16a21859a039 (all rights reserved; see LICENSE)
        """x: (B, 3, IN_H, IN_W) float in [0, 1]. Returns heatmap logits (B, N_HM, OUT_H, OUT_W), reg (B, N_REG, ...)."""
        x = (x - self.mean) / self.std
        feats = self.enc(x)
        lat = [l(f) for l, f in zip(self.lat, feats)]
        for i in range(len(lat) - 2, -1, -1):
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[-2:], mode="nearest")
        outs = [s(l) for s, l in zip(self.smooth, lat)]
        size = outs[0].shape[-2:]
        ups = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        b, _, h, w = outs[0].shape
        ys = torch.linspace(-1, 1, h, device=x.device, dtype=outs[0].dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1, 1, w, device=x.device, dtype=outs[0].dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        f = self.fuse(torch.cat(ups + [xs, ys], dim=1))
        return self.hm(f), self.reg(f)
