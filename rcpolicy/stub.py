"""Weightless stand-in for ``FluxActionPolicy.predict_action_chunk`` so the full path runs without FLUX."""
from __future__ import annotations

import torch

from .convert import HOME_Q


class StubModel:
    """``predict_action_chunk(batch) -> (B, K, 7)`` absolute commands: a smooth ramp a little of the
    way toward HOME_Q (at most 0.01 rad per step), gripper open."""

    def __init__(self, chunk: int = 16, device: str = "cpu"):
        self.chunk = int(chunk)
        self.device = torch.device(device)
        self.home = torch.tensor(HOME_Q, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict_action_chunk(self, batch) -> torch.Tensor:
        state = batch["state"].to(self.device, torch.float32)
        B = state.shape[0]
        assert state.shape == (B, 7), f"state must be (B, 7), got {tuple(state.shape)}"
        for view in ("wrist", "left", "right"):
            img = batch[f"images.{view}"]
            assert tuple(img.shape) == (B, 3, 360, 640), f"images.{view}: {tuple(img.shape)}"
        assert len(batch["task"]) == B
        k = torch.arange(1, self.chunk + 1, device=self.device, dtype=torch.float32)[None, :, None]
        limit = 0.01 * k
        diff = (self.home - state[:, :6])[:, None, :]
        joints = state[:, None, :6] + torch.maximum(torch.minimum(diff, limit), -limit)
        grip = torch.ones(B, self.chunk, 1, device=self.device)
        return torch.cat([joints, grip], dim=-1)
