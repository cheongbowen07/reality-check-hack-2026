"""FLUX 3 Action behind the reality-check Policy contract (schema v3).

Weights dir (``RC_WEIGHTS_DIR``, default ``/weights``) holds ``rc_policy.json``::

    {"model": "flux" | "stub", "chunk": 16, "mode": "measured", "lead": 1,
     "resync_tol": 0.5, "device": "cuda"}

and, for ``"flux"``: ``policy/`` (FluxActionPolicy export), ``video_vae.safetensors`` and
``text_encoder/`` (Qwen3-VL-4B). ``RC_FLUX_STUB=1`` forces the stub model.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

import numpy as np

from rc_sdk.policy import Policy

from .convert import HOME_Q, TargetTracker

VIEWS = ("wrist", "left", "right")
DEFAULTS = {"model": "flux", "chunk": 16, "mode": "measured", "lead": 1, "resync_tol": 0.5,
            "device": "cuda"}
MAX_EPISODES = 8
WARMUP_CALLS = 3
WARMUP_TASK = "Move the bolt to the tray."


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def log(msg: str) -> None:
    print(f"[rcpolicy] {msg}", flush=True)


def decode_views(images: Dict[str, str]) -> Dict[str, np.ndarray]:
    """Base64 JPEGs -> uint8 (1, 3, H, W) RGB per view."""
    from PIL import Image

    out = {}
    for view in VIEWS:
        with Image.open(io.BytesIO(base64.b64decode(images[view]))) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        out[view] = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
    return out


class FluxPolicy(Policy):
    def load(self) -> None:
        t0 = time.monotonic()
        root = weights_dir()
        cfg_path = root / "rc_policy.json"
        cfg = dict(DEFAULTS)
        if cfg_path.is_file():
            cfg.update(json.loads(cfg_path.read_text()))
        else:
            log(f"{cfg_path} missing, using defaults")
        if os.environ.get("RC_FLUX_STUB") == "1":
            cfg["model"] = "stub"
        self.cfg = cfg
        self.chunk = max(1, min(int(cfg["chunk"]), 16))
        self.mode, self.lead, self.resync_tol = cfg["mode"], int(cfg["lead"]), float(cfg["resync_tol"])
        TargetTracker(mode=self.mode, lead=self.lead)  # validate mode/lead before the slow load
        self._lock = threading.Lock()
        self._episodes: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        # torch.compile / CUDA graphs are thread-sensitive: every model call runs on this one thread.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rcpolicy-gpu")
        log(f"config {cfg}")
        self._run(self._load_model, root)
        log(f"load() done in {time.monotonic() - t0:.1f} s")

    def _run(self, fn, *args):
        return self._worker.submit(fn, *args).result()

    def _load_model(self, root: Path) -> None:
        import torch

        device = self.cfg["device"]
        if device == "cuda" and not torch.cuda.is_available():
            if self.cfg["model"] != "stub":
                raise RuntimeError("model 'flux' needs CUDA, but torch.cuda.is_available() is False")
            device = "cpu"
        self.device = torch.device(device)
        if self.cfg["model"] == "stub":
            from .stub import StubModel

            self.model = StubModel(chunk=self.chunk, device=str(self.device))
            log(f"stub model on {self.device}")
        elif self.cfg["model"] == "flux":
            self.model = self._load_flux(root)
        else:
            raise ValueError(f"rc_policy.json model must be 'flux' or 'stub', got {self.cfg['model']!r}")
        for i in range(WARMUP_CALLS):
            t = time.monotonic()
            self._predict(self._dummy_batch())
            log(f"warmup {i + 1}/{WARMUP_CALLS}: {time.monotonic() - t:.2f} s")

    def _load_flux(self, root: Path):
        # Judging has no internet: never let huggingface_hub / transformers reach the network.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["F3_NATTEN_BACKEND"] = "flex-fna"
        # TODO: vendor black-forest-labs/flux-action's src/flux_action at the repo root as flux_action/
        # (pure Python, Apache-2.0, keep LICENSE/NOTICE). Until then this import only works where
        # flux_action is installed.
        t = time.monotonic()
        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.models.video_vae import load_video_vae
        from flux_action.policy import FluxActionPolicy
        log(f"import flux_action: {time.monotonic() - t:.1f} s")

        vae_path, te_path, policy_path = root / "video_vae.safetensors", root / "text_encoder", root / "policy"
        for path in (vae_path, te_path, policy_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing from the weights snapshot")
        t = time.monotonic()
        video_vae = load_video_vae(str(vae_path), device=self.device)
        log(f"video VAE: {time.monotonic() - t:.1f} s")
        t = time.monotonic()
        text_encoder = load_text_encoder(str(te_path), device=self.device)
        log(f"text encoder: {time.monotonic() - t:.1f} s")
        t = time.monotonic()
        model = FluxActionPolicy.from_pretrained(
            str(policy_path), video_vae=video_vae, text_encoder=text_encoder, device=str(self.device))
        log(f"policy: {time.monotonic() - t:.1f} s")
        t = time.monotonic()
        prepared = model.prepare_inference(compile=True)
        log(f"prepare_inference(compile=True) -> {prepared}: {time.monotonic() - t:.1f} s")
        return model

    def _dummy_batch(self) -> Dict[str, Any]:
        views = {v: np.zeros((1, 3, 360, 640), dtype=np.uint8) for v in VIEWS}
        return self._batch(views, list(HOME_Q) + [1.0], WARMUP_TASK)

    def _batch(self, views: Dict[str, np.ndarray], state, task: str) -> Dict[str, Any]:
        import torch

        # flux-action: normalise float cameras with float32 /255 on CPU (GPU division changes BF16 VAE inputs).
        batch: Dict[str, Any] = {
            f"images.{v}": (torch.from_numpy(views[v]).to(torch.float32) / 255.0).to(self.device)
            for v in VIEWS
        }
        batch["state"] = torch.tensor([state], dtype=torch.float32, device=self.device)
        batch["task"] = [task]
        return batch

    def _predict(self, batch: Dict[str, Any]) -> np.ndarray:
        import torch

        with torch.no_grad():
            out = self.model.predict_action_chunk(batch)
        return out[0].detach().float().cpu().numpy()

    def _episode(self, episode_id: str, step: int) -> Dict[str, Any]:
        ep = self._episodes.get(episode_id)
        if ep is None or step == 0:
            ep = {"tracker": TargetTracker(mode=self.mode, lead=self.lead, resync_tol=self.resync_tol,
                                           log=log), "memo": {}}
            self._episodes[episode_id] = ep
        self._episodes.move_to_end(episode_id)
        while len(self._episodes) > MAX_EPISODES:
            self._episodes.popitem(last=False)
        return ep

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        episode_id, step = obs["episode_id"], int(obs["step"])
        with self._lock:
            ep = self._episodes.get(episode_id)
            if ep is not None and step in ep["memo"]:
                return copy.deepcopy(ep["memo"][step])
            ep = self._episode(episode_id, step)
            proprio = obs["proprio"]
            joint_pos = [float(v) for v in proprio["joint_pos"]]
            state = joint_pos + [float(proprio["gripper"])]
            batch_views = decode_views(obs["images"])
            pred = self._run(lambda: self._predict(self._batch(batch_views, state, obs["instruction"])))
            actions = ep["tracker"].convert(step, pred, joint_pos, n=self.chunk)
            reply = {"type": "action_chunk", "actions": actions}
            ep["memo"][step] = reply
            return copy.deepcopy(reply)
