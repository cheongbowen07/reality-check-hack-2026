# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-50f3c561c9af.
"""Scene estimation (fixture + parts) from the policy cameras. See estimator.py.

    from policy.perception import load_estimator
    est = load_estimator(Path("/weights/perception"))
"""
from __future__ import annotations

from pathlib import Path


def load_estimator(weights_dir: str | Path, device: str | None = None):
    """The SceneEstimator for <weights_dir> (holding config.json + model.pt, or a perception/ subfolder)."""
    from .estimator import SceneEstimator
    return SceneEstimator.load(weights_dir, device=device)
