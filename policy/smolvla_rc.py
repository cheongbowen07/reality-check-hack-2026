"""SmolVLA fine-tuned by scripts/modal_train_smolvla.py, behind the Policy class.

Matches the training data from expert/record.py:
- state  = 6 joint positions + gripper opening (7 numbers)
- action = 6 ABSOLUTE joint targets + gripper command; the joint_delta we send is target - current,
  clipped to MAX_JOINT_DELTA
- cameras wrist/left/right -> camera1/camera2/camera3 (the training rename_map)

To submit it, set manifest.json "entry_point" to "policy.smolvla_rc:Policy" and point the dashboard at the
HF repo that `modal_train_smolvla.py::publish` printed.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import CAMERA_VIEWS, MAX_JOINT_DELTA
from rc_sdk.policy import Policy as _Base

CAMERA_KEYS = ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class Policy(_Base):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        source = str(Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = PreTrainedConfig.from_pretrained(source)
        cfg.device = device
        self.policy = SmolVLAPolicy.from_pretrained(source, config=cfg).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=source,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.policy.reset()
        self._episode: Any = None
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = obs.get("episode_id"), obs.get("step")
        if self._memo is not None and self._memo[:2] == (ep, step):
            return self._memo[2]
        if ep != self._episode or step == 0:
            self._episode = ep
            self.policy.reset()

        q = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float32)
        state = np.concatenate([q, [float(obs["proprio"]["gripper"])]]).astype(np.float32)
        frame: dict[str, Any] = {"observation.state": torch.from_numpy(state), "task": obs["instruction"]}
        for key, view in zip(CAMERA_KEYS, CAMERA_VIEWS):
            frame[key] = _jpeg_chw(obs["images"][view])
        with torch.inference_mode():
            a = self.post(self.policy.select_action(self.pre(frame)))
        if isinstance(a, dict):
            a = a["action"]
        a = torch.as_tensor(a).detach().float().cpu().reshape(-1, a.shape[-1])[0].numpy()
        if a.shape[0] != 7 or not np.isfinite(a).all():
            raise ValueError(f"expected 7 finite action values, got {a.shape}")
        delta = np.clip(a[:6] - q, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        out = {"type": "joint_delta", "values": [float(v) for v in delta],
               "gripper": float(np.clip(a[6], 0.0, 1.0))}
        self._memo = (ep, step, out)
        return out
