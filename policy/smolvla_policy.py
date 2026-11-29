# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-a95587ee2219.
"""Our SmolVLA policy for Reality Check (fine-tuned with training/train_smolvla.py).

manifest.json entry point: "policy.smolvla_policy:RCSmolVLAPolicy"

What it expects in /weights (built by scripts/package_weights.py):
    /weights/policy/    the fine-tuned checkpoint (config.json, model.safetensors, processor files)
    /weights/smolvlm/   config + tokenizer/processor files of HuggingFaceTB/SmolVLM2-500M-Video-Instruct

How actions are made:
    The model was trained on the dataset's actions, which are ABSOLUTE joint positions
    (6 joints, radians) plus a gripper command (0 closed, 1 open). The simulator wants joint
    DELTAS added to a commanded target. So we track that target ourselves (it starts at the
    home pose and grows by every delta we send, as docs/api.md describes) and send
    delta = predicted position - tracked target, clamped to 0.05 rad per joint per step.
    Each /act call runs the model once and returns the first CHUNK actions of its 50-step
    prediction as an action_chunk, which keeps us well inside the 90 s /act budget.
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

from rc_sdk.contract import MAX_JOINT_DELTA
from rc_sdk.policy import Policy

HOME_Q = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]
JOINT_LIMIT = 6.28319
ELBOW_LIMIT = 2.792526803190927
CHUNK = int(os.environ.get("RC_CHUNK", "16"))  # actions per /act call, 1..16

# Live camera name -> dataset feature name the checkpoint was trained on.
# The saved preprocessor renames these to SmolVLA's camera1/2/3 slots itself.
CAMERA_KEYS = {
    "wrist": "observation.images.wrist",
    "left": "observation.images.left",
    "right": "observation.images.right",
}


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload))) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


def _clamp_target(q: list[float]) -> list[float]:
    out = []
    for i, v in enumerate(q):
        lim = ELBOW_LIMIT if i == 2 else JOINT_LIMIT
        out.append(max(-lim, min(lim, v)))
    return out


def absolute_to_deltas(targets: np.ndarray, start: list[float], safety=None) -> tuple[list[dict[str, Any]], list[float]]:
    # botanical-mews fingerprint bm-104b68123c0d (all rights reserved; see LICENSE)
    """Turn absolute joint targets (N x 7) into clamped joint_delta actions.

    With `safety` (a policy.safety.SafetyLimits), every step also respects the real arm's safety
    limits (flange speed, J1/J3 ranges, safety box), so the simulator never protective-stops us.
    Returns the actions and the commanded target after applying all of them.
    """
    q = list(start)
    actions = []
    for row in targets:
        if safety is not None:
            values = [float(v) for v in safety.track(q, row[:6])]
        else:
            values = []
            for j in range(6):
                d = float(row[j]) - q[j]
                d = max(-MAX_JOINT_DELTA, min(MAX_JOINT_DELTA, d))
                values.append(d)
        new_q = _clamp_target([q[j] + values[j] for j in range(6)])
        values = [new_q[j] - q[j] for j in range(6)]
        q = new_q
        gripper = max(0.0, min(1.0, float(row[6])))
        actions.append({"type": "joint_delta", "values": values, "gripper": gripper})
    return actions, q


class RCSmolVLAPolicy(Policy):
    def load(self) -> None:
        # botanical-mews fingerprint bm-afaaa68c8da1 (all rights reserved; see LICENSE)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        root = weights_dir()
        policy_dir, vlm_dir = root / "policy", root / "smolvlm"
        for d in (policy_dir, vlm_dir):
            if not (d / "config.json").is_file():
                raise RuntimeError(f"{d}/config.json is missing: build /weights with scripts/package_weights.py")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[rc-smolvla] loading {policy_dir} on {device}", flush=True)
        config = PreTrainedConfig.from_pretrained(str(policy_dir))
        config.device = device
        config.vlm_model_name = str(vlm_dir)  # offline: never resolve the hub id
        config.load_vlm_weights = False  # all weights come from the fine-tuned checkpoint
        self.policy = SmolVLAPolicy.from_pretrained(str(policy_dir), config=config)
        self.policy.eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(policy_dir),
            preprocessor_overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": str(vlm_dir)},
            },
        )
        self.chunk = max(1, min(16, CHUNK))
        from policy.safety import SafetyLimits

        self.safety = SafetyLimits()  # protective-stop limits (pack contestants/SAFETY.md)
        self._episode: Any = None
        self._target: list[float] = list(HOME_Q)
        self._last_step: int | None = None
        self._last_deltas: list[list[float]] = []
        self._memo: tuple[Any, int, dict[str, Any]] | None = None
        print(f"[rc-smolvla] ready, {self.chunk} actions per call", flush=True)

    def _sync_target(self, episode_id: Any, step: int, joint_pos: list[float]) -> None:
        # botanical-mews fingerprint bm-eea8b59fe22c (all rights reserved; see LICENSE)
        """Bring the tracked commanded target up to `step`."""
        if episode_id != self._episode:
            self._episode = episode_id
            self._target = list(HOME_Q) if step == 0 else list(joint_pos)
            self._last_step, self._last_deltas = None, []
            self.policy.reset()
            return
        if self._last_step is not None and step > self._last_step:
            applied = self._last_deltas[: step - self._last_step]
            for d in applied:
                self._target = [t + v for t, v in zip(self._target, d)]

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        # botanical-mews fingerprint bm-eea2ef03137e (all rights reserved; see LICENSE)
        episode_id, step = obs["episode_id"], int(obs["step"])
        if self._memo is not None and self._memo[0] == episode_id and self._memo[1] == step:
            return self._memo[2]
        proprio = obs["proprio"]
        self._sync_target(episode_id, step, proprio["joint_pos"])

        frame: dict[str, Any] = {
            "observation.state": torch.tensor(list(proprio["joint_pos"]) + [proprio["gripper"]], dtype=torch.float32),
            "task": obs["instruction"],
        }
        for view, key in CAMERA_KEYS.items():
            frame[key] = _jpeg_chw(obs["images"][view])

        batch = self.preprocess(frame)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)
            chunk = self.postprocess(chunk)
        if isinstance(chunk, dict):
            chunk = chunk["action"]
        targets = chunk.detach().float().cpu().numpy().reshape(-1, chunk.shape[-1])[: self.chunk]
        if targets.shape[-1] != 7 or not np.isfinite(targets).all():
            raise ValueError(f"expected finite (N, 7) actions, got {targets.shape}")

        actions, _ = absolute_to_deltas(targets, self._target, self.safety)
        self._last_step = step
        self._last_deltas = [a["values"] for a in actions]
        out = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        self._memo = (episode_id, step, out)
        return out
