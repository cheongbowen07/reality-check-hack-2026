# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-2e878d589815.
"""Our pi0.5 policy for Reality Check (fine-tuned with training/train_vla.py --rc_model=pi05).

manifest.json entry point: "policy.pi05_policy:RCPi05Policy"

What it expects in /weights (built by scripts/package_weights.py):
    /weights/policy/               the fine-tuned checkpoint (config.json, model.safetensors, processor files)
    /weights/paligemma_tokenizer/  the PaliGemma tokenizer files

Actions are made exactly as in policy/smolvla_policy.py (this class reuses its act()): the model
predicts ABSOLUTE joint targets + gripper for 50 steps, and we send the first RC_CHUNK of them
as clamped joint deltas against the commanded target we track.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from policy.smolvla_policy import CHUNK, HOME_Q, RCSmolVLAPolicy, weights_dir


class RCPi05Policy(RCSmolVLAPolicy):
    def load(self) -> None:
        # botanical-mews fingerprint bm-7059eb2c1c81 (all rights reserved; see LICENSE)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        root = weights_dir()
        policy_dir, tok_dir = root / "policy", root / "paligemma_tokenizer"
        for f in (policy_dir / "config.json", tok_dir / "tokenizer_config.json"):
            if not f.is_file():
                raise RuntimeError(f"{f} is missing: build /weights with scripts/package_weights.py")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[rc-pi05] loading {policy_dir} on {device}", flush=True)
        config = PreTrainedConfig.from_pretrained(str(policy_dir))
        config.device = device
        config.text_tokenizer_name = str(tok_dir)  # offline: never resolve the hub id
        config.compile_model = False  # compile time would count against every one of the 6 starts
        config.gradient_checkpointing = False
        if device == "cpu":
            config.dtype = torch.float32
        # Build the (randomly initialised, fp32) model straight on the GPU before the checkpoint
        # is loaded into it: on CPU that init alone takes ~14 GB of RAM and most of the load time.
        init_device = torch.device(device) if os.environ.get("RC_INIT_ON_GPU", "1") == "1" else torch.device("cpu")
        with init_device:
            self.policy = PI05Policy.from_pretrained(str(policy_dir), config=config)
        self.policy.eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(policy_dir),
            preprocessor_overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": str(tok_dir)},
            },
        )
        self.chunk = max(1, min(16, CHUNK))
        from policy.safety import SafetyLimits

        self.safety = SafetyLimits()  # protective-stop limits (pack contestants/SAFETY.md); act() uses it
        self._episode: Any = None
        self._target: list[float] = list(HOME_Q)
        self._last_step: int | None = None
        self._last_deltas: list[list[float]] = []
        self._memo: tuple[Any, int, dict[str, Any]] | None = None
        print(f"[rc-pi05] ready, {self.chunk} actions per call", flush=True)
