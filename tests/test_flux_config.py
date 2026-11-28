"""FLUX fine-tune checks that need no GPU, weights or credentials.

- flux/ur12e_train.json builds a valid TrainConfig and PolicyConfig (and its smoke-run scaling too);
- `flux-action index-lerobot` with modal_app/flux_train.py's exact flags indexes a tiny synthetic LeRobot v3
  dataset with our features (datagen/mujoco_record.features());
- two CPU training updates over that index with mock encoders and a tiny DiT, then a bf16 export.

Needs flux-action[data] (pinned commit) and lerobot 0.4.4; skipped when either is missing.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "flux" / "ur12e_train.json"
sys.path.insert(0, str(REPO))

from flux import resolve_config  # noqa: E402

pytest.importorskip("torch")  # flux_action is vendored at the repo root, so check its runtime deps
flux_action = pytest.importorskip("flux_action")

N_EPISODES, N_FRAMES, VAL_EPISODES = 3, 40, 1
INDEX_FLAGS = [
    "--camera", "wrist=observation.images.wrist", "--camera", "left=observation.images.left",
    "--camera", "right=observation.images.right", "--action-parameterization", "joint_relative",
    "--absolute-action-dims", "6", "--chunk-size", "16",
]
# The tiny DiT of flux-action's own tests (tests/conftest.py, Apache-2.0).
TINY_DIT = {"hidden_size": 64, "num_heads": 2, "depth": 1, "depth_single_blocks": 1, "axes_dim": [8, 8, 8, 8],
            "context_in_dim": 32}


def test_config_validates():
    from flux_action.config import PolicyConfig
    from flux_action.training.trainer import TrainConfig

    cfg = TrainConfig.from_file(CONFIG)
    policy = PolicyConfig(**{**cfg.policy, "torch_dtype": cfg.param_dtype})
    policy.validate_training()
    assert policy.action_dim == 7 and policy.chunk_size == policy.n_action_steps == 16
    assert policy.canvas_hw == (544, 736) and policy.camera_layout == "droid" and policy.gripper_flip_dims == ()
    assert policy.action_parameterization == "joint_relative" and policy.absolute_action_dims == (6,)
    assert cfg.global_batch(8) == 128 and cfg.cooldown_start + cfg.cooldown_steps == cfg.steps == 4000
    assert (cfg.frozen_steps, cfg.trunk_warmup_steps, cfg.heads_warmup_steps) == (200, 600, 200)
    assert cfg.decoder == "pyav" and cfg.frame_hw == (360, 640) and cfg.resume == "auto"


@pytest.mark.parametrize("steps", [2, 50, 4000])
def test_resolved_configs_validate(steps):
    from flux_action.training.trainer import TrainConfig

    resolved = resolve_config.resolve(resolve_config.load(CONFIG), "v1", steps=steps, tag="smoke",
                                      n_train_episodes=500)
    cfg = TrainConfig(**resolved)
    assert cfg.output_dir == "/flux/runs/v1-smoke" and cfg.index_dir == "/flux/index/v1"
    assert cfg.steps == steps and cfg.cooldown_start + cfg.cooldown_steps == steps
    assert cfg.checkpoint_every <= steps
    # one loader epoch must fill at least one update on 8 ranks
    assert 500 * cfg.visits_per_epoch >= 8 * cfg.num_workers * cfg.windows_per_rank
    if steps == 50:
        assert (cfg.frozen_steps, cfg.trunk_warmup_steps, cfg.heads_warmup_steps, cfg.cooldown_start) == (
            2, 8, 2, 40)


def _build_dataset(root: Path) -> Path:
    lerobot_dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from datagen.mujoco_record import CAMS, features

    rng = np.random.default_rng(0)
    ds = lerobot_dataset.LeRobotDataset.create(repo_id="local/flux-synth", fps=20, features=features(),
                                               root=str(root), robot_type="ur12e_robotiq_2f140", use_videos=True)
    yy, xx = np.mgrid[0:360, 0:640]
    for ep in range(N_EPISODES):
        q = np.cumsum(rng.normal(0, 0.02, (N_FRAMES + 1, 6)), axis=0).astype(np.float32)
        grip = (np.arange(N_FRAMES + 1) < 20 + ep).astype(np.float32)
        for t in range(N_FRAMES):
            state = np.concatenate([q[t], [grip[t]]]).astype(np.float32)
            action = np.concatenate([q[t + 1], [grip[t + 1]]]).astype(np.float32)
            frame = {
                "observation.state": state,
                "observation.velocity": ((q[t + 1] - q[t]) * 20).astype(np.float32),
                "action": action,
                "action.target": action,
                "next.done": np.array([t == N_FRAMES - 1]),
                "task": f"Put the bolt in the tray ({ep}).",
            }
            for c, cam in enumerate(CAMS):
                img = np.stack([(xx + 7 * t + 50 * c) % 256, (yy + 3 * t) % 256, np.full_like(xx, 40 * ep)], -1)
                frame[f"observation.images.{cam}"] = (img + rng.integers(0, 8, img.shape)).astype(np.uint8)
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    return root


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    root = tmp_path_factory.mktemp("flux")
    source = _build_dataset(root / "source")
    exe = shutil.which("flux-action") or str(Path(sys.executable).parent / "flux-action")
    out = subprocess.run([exe, "index-lerobot", "--source-root", str(source), "--output-dir", str(root / "index"),
                          *INDEX_FLAGS, "--val-episodes", str(VAL_EPISODES)],
                         check=True, capture_output=True, text=True)
    print(out.stdout)
    return root, json.loads(out.stdout)


def test_index_lerobot(indexed):
    root, result = indexed
    counts = result["counts"]
    assert counts["listed"] == counts["eligible"] == N_EPISODES and not result["rows_rejected"]
    assert counts["train_episodes"] == N_EPISODES - VAL_EPISODES and counts["val_episodes"] == VAL_EPISODES
    # windows start at frame >= 1 and need chunk_size + 1 frames: 40 - 1 - 16 = 23 starts per episode
    assert counts["valid_starts_total"] == N_EPISODES * (N_FRAMES - 1 - 16)
    assert result["action"]["parameterization"] == "joint_relative" and result["action"]["absolute_dims"] == [6]
    assert len(result["action"]["q01"]) == len(result["state"]["q99"]) == 7
    manifest = json.loads((root / "index" / "manifest.json").read_text())
    assert manifest["fps"] == 20 and manifest["chunk_size"] == 16


def test_cpu_train_two_steps_and_export(indexed, tmp_path):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from flux_action.models.text_encoder import MockTextEncoder
    from flux_action.policy import FluxActionPolicy
    from flux_action.training.checkpoint import export_policy
    from flux_action.training.trainer import TrainConfig, Trainer

    class FakeVideoVAE(nn.Module):
        """Shape-only VAE stand-in (flux-action tests/conftest.py): 96 latent channels, /4 time, /32 space."""

        def __init__(self):
            super().__init__()
            self.register_buffer("proj", torch.randn(96, 3, generator=torch.Generator().manual_seed(0)) * 0.1)

        def encode(self, video):
            b, c, t, h, w = video.shape
            x = video.float()[:, :, ::4]
            tp = x.shape[2]
            x = F.avg_pool2d(x.transpose(1, 2).reshape(-1, c, h, w), 32)
            x = torch.einsum("nchw,oc->nohw", x, self.proj.float())
            return x.reshape(b, tp, 96, h // 32, w // 32).transpose(1, 2)

        def encode_task(self, video):
            return self.encode(video)

        def encode_frame(self, frame):
            return self.encode(frame[:, :, None])

    root, result = indexed
    resolved = resolve_config.resolve(resolve_config.load(CONFIG), "synth", root=str(tmp_path), steps=2,
                                      n_train_episodes=result["counts"]["train_episodes"], world_size=1)
    resolved.update(source_root=str(root / "source"), index_dir=str(root / "index"), num_workers=1,
                    windows_per_rank=2, in_process_loader=True, compute_dtype="float32",
                    activation_checkpointing=False, ema_sigma_rels=[0.1], log_every=1)
    resolved["visits_per_epoch"] = resolve_config.visits_for(resolved, result["counts"]["train_episodes"], 1)
    resolved["policy"] = {**resolved["policy"], "trunk_weights": None, "video_vae_id": None,
                          "text_encoder_id": None, "dit_config": TINY_DIT}
    cfg = TrainConfig(**resolved)

    def tiny_policy(config):
        return FluxActionPolicy(config, video_vae=FakeVideoVAE(), text_encoder=MockTextEncoder(32))

    out = Trainer(cfg, policy_factory=tiny_policy).run()
    assert out["step"] == 2
    run = Path(cfg.output_dir)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    losses = [m for m in metrics if "loss" in m]
    assert [m["step"] for m in losses] == [1, 2] and all(np.isfinite(m["loss"]) for m in losses)
    assert {"step_time", "data_wait"} <= set(losses[-1])
    norm = next(m for m in metrics if m.get("event") == "normalization")
    assert norm["action_parameterization"] == "joint_relative" and norm["absolute_action_dims"] == [6]
    assert (run / "step-2" / "COMPLETE").exists()

    export_policy(run / "step-2", tmp_path / "export" / "policy", profile="ema_0p10", dtype="bfloat16")
    restored = FluxActionPolicy.from_pretrained(tmp_path / "export" / "policy", video_vae=FakeVideoVAE(),
                                                text_encoder=MockTextEncoder(32))
    c = restored.config
    assert (c.action_dim, c.action_modality, c.chunk_size, c.torch_dtype) == (7, "action_ur12e", 16, "bfloat16")
    assert c.action_normalization is not None and c.absolute_action_dims == (6,)
