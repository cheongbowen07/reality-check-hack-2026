"""pi0.5 fine-tuned by scripts/modal_train_pi05.py, behind the Policy class.

Matches the training data from expert/record.py:
- state  = 6 joint positions + gripper opening (7 numbers)
- action = 6 ABSOLUTE joint targets + gripper command
- cameras left/wrist/right -> pi0.5's base_0_rgb/left_wrist_0_rgb/right_wrist_0_rgb slots (the training
  rename_map in scripts/modal_train_pi05.py)

Each /act call runs the model once and returns an action_chunk of CHUNK joint_deltas. The deltas are taken
against the commanded joint target (tracked from HOME_Q as docs/api.md describes), not against joint_pos,
which lags the target while the arm moves.

Weights layout in the HF model repo (mounted at /weights):
    config.json, model.safetensors, policy_*processor*   the checkpoint's pretrained_model folder
    tokenizer/                                           the PaliGemma tokenizer files
The tokenizer is loaded by path: its hub repo (google/paligemma-3b-pt-224) is gated and judging is offline.

To submit it, set manifest.json "entry_point" to "policy.pi05_rc:Policy".
"""

from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import CAMERA_VIEWS, MAX_JOINT_DELTA
from rc_sdk.policy import Policy as _Base

from .pi05_guard import HOME_Q, guard_chunk

JOINT_LIMIT = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319])
# pi0.5 image slot -> our camera view. Keep in step with RENAME in scripts/modal_train_pi05.py.
SLOT_VIEW = {"base_0_rgb": "left", "left_wrist_0_rgb": "wrist", "right_wrist_0_rgb": "right"}
CHUNK = max(1, min(16, int(os.environ.get("RC_PI05_CHUNK", "16"))))


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def chunk_to_deltas(actions: np.ndarray, target: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Absolute joint targets (N, 7) -> N joint_delta actions, each relative to the running commanded target."""
    out = []
    target = target.copy()
    for a in actions:
        delta = np.clip(a[:6] - target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        delta = np.clip(target + delta, -JOINT_LIMIT, JOINT_LIMIT) - target
        target = target + delta
        out.append({"type": "joint_delta", "values": [float(v) for v in delta],
                    "gripper": float(np.clip(a[6], 0.0, 1.0))})
    return out, target


class Policy(_Base):
    def __init__(self, guard: bool = True) -> None:
        self.guard = guard

    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        tokenizer = root / "tokenizer"
        if not (root / "config.json").is_file() or not tokenizer.is_dir():
            raise RuntimeError(f"{root} needs the pi0.5 checkpoint at its root and the tokenizer in tokenizer/")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = PreTrainedConfig.from_pretrained(str(root))
        cfg.device = device
        cfg.text_tokenizer_name = str(tokenizer)
        cfg.compile_model = False
        print(f"[pi05] loading {root} on {device}", flush=True)
        self.policy = PI05Policy.from_pretrained(str(root), config=cfg).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(root),
            preprocessor_overrides={"device_processor": {"device": device},
                                    "tokenizer_processor": {"tokenizer_name": str(tokenizer)}},
        )
        self.views = {key: SLOT_VIEW.get(key.rsplit(".", 1)[-1]) for key in self.policy.config.image_features}
        if sorted(v or "" for v in self.views.values()) != sorted(CAMERA_VIEWS):
            raise RuntimeError(f"checkpoint image slots {list(self.views)} do not match {sorted(SLOT_VIEW)}")
        self.policy.reset()
        self._episode: Any = None
        self._target = HOME_Q.copy()
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None
        # The image's server is threaded: a call the runner abandoned (timeout, spent budget) keeps running,
        # and the next call would race it on the episode state and oversubscribe the CPU threads.
        self._lock = threading.Lock()

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._act(obs)

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = obs.get("episode_id"), obs.get("step")
        if self._memo is not None and self._memo[:2] == (ep, step):
            return self._memo[2]
        q = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
        if ep != self._episode or step == 0:
            self._episode = ep
            self.policy.reset()
            # A repetition starts at the home target; joining one mid-way, joint_pos is the best estimate.
            self._target = HOME_Q.copy() if step == 0 else q.copy()

        state = np.concatenate([q, [float(obs["proprio"]["gripper"])]]).astype(np.float32)
        frame: dict[str, Any] = {"observation.state": torch.from_numpy(state), "task": obs["instruction"]}
        for key, view in self.views.items():
            frame[key] = _jpeg_chw(obs["images"][view])
        with torch.inference_mode():
            a = self.post(self.policy.predict_action_chunk(self.pre(frame)))
        if isinstance(a, dict):
            a = a["action"]
        a = torch.as_tensor(a).detach().float().cpu().numpy()
        # A checkpoint without a 7-dim action feature (stock pi05_base) returns all 32 padded dims.
        a = a.reshape(-1, a.shape[-1])[:CHUNK, :7]
        if not len(a) or a.shape[1] != 7 or not np.isfinite(a).all():
            raise ValueError(f"expected nonempty finite (N, 7) actions, got {a.shape}")
        a = a.astype(np.float64)
        if self.guard:
            a = guard_chunk(a, self._target, q)
        # Deltas are always relative to the engine's running target, including the re-anchor step.
        actions, self._target = chunk_to_deltas(a, self._target)
        out = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        self._memo = (ep, step, out)
        return out
