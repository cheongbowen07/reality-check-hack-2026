"""Gate G2: FLUX 3 Action latency and load time in the judge image on an RTX PRO 6000.

Needs the Modal secret `huggingface` (HF_TOKEN from an account that accepted the FLUX licence).
Run:  modal run modal_app/latency_probe.py
      FLUX_SRC=/path/to/flux-action/src modal run modal_app/latency_probe.py

Uses the released DROID root package (BF16, three 360x640 cameras, 32-action chunk) as an upper
bound for our fine-tune (same camera layout, 16-action chunk, 7-D action). Reports per-call latency
for several sampler settings, plus cold load, prepare and first-call compile times.
The /act budget is 90 s cumulative per 1,200-step episode, i.e. <= 1.2 s per call at chunk 16.
"""

import os
from pathlib import Path

import modal

JUDGE_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
# Source of the flux_action package (a clone of github.com/black-forest-labs/flux-action, its src/ folder).
FLUX_SRC = Path(os.environ.get("FLUX_SRC", Path(__file__).resolve().parents[1] / "third_party/flux-action/src"))

image = (
    modal.Image.from_registry(JUDGE_IMAGE)
    .entrypoint([])
    # The judge image is offline (HF_HUB_OFFLINE=1); the probe downloads, so turn it back on here.
    .env({"F3_NATTEN_BACKEND": "flex-fna", "HF_HOME": "/cache/hf", "PYTHONPATH": "/opt/flux",
          "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"})
    .add_local_dir(FLUX_SRC / "flux_action", "/opt/flux/flux_action")
)
cache = modal.Volume.from_name("rc-hf-cache", create_if_missing=True)
app = modal.App("rc-flux-latency")

SETTINGS = [  # (label, sampler, steps, video guidance)
    ("droid-ref", "cosmos_unipc", 4, 4.0),
    ("unipc-4-g1", "cosmos_unipc", 4, 1.0),
    ("unipc-2-g1", "cosmos_unipc", 2, 1.0),
    ("euler-1-g1", "euler", 1, 1.0),
]


@app.function(image=image, gpu="RTX-PRO-6000", timeout=60 * 60, volumes={"/cache": cache},
              secrets=[modal.Secret.from_name("huggingface")], memory=65536)
def probe(calls: int = 12) -> dict:
    import json
    import subprocess
    import sys
    import time

    import torch

    report: dict = {"python": sys.executable, "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0)}
    try:
        import natten
        report["natten"] = natten.__version__
    except Exception as exc:  # noqa: BLE001
        report["natten"] = f"import failed: {exc}"

    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    root = snapshot_download("black-forest-labs/flux-3-action-droid", allow_patterns=[
        "config.json", "manifest.json", "model.safetensors", "*.json"], ignore_patterns=["variants/*"])
    report["download_policy_s"] = round(time.perf_counter() - t0, 1)
    cache.commit()

    from flux_action.policy import FluxActionPolicy

    t0 = time.perf_counter()
    policy = FluxActionPolicy.from_pretrained(root, device="cuda")
    torch.cuda.synchronize()
    report["load_s"] = round(time.perf_counter() - t0, 1)
    cache.commit()  # encoders resolved from the base repo land in the cache too
    cfg = policy.config
    report["config"] = {k: getattr(cfg, k, None) for k in (
        "action_dim", "action_modality", "chunk_size", "n_action_steps", "camera_layout", "canvas_size",
        "sampler", "num_inference_steps", "guidance_scale", "guidance_scale_action", "action_parameterization")}

    t0 = time.perf_counter()
    prepared = policy.prepare_inference(compile=True)
    torch.cuda.synchronize()
    report["prepare_s"] = round(time.perf_counter() - t0, 1)
    report["prepared"] = prepared

    gen = torch.Generator(device="cuda").manual_seed(0)

    def observation() -> dict:
        def cam():
            return torch.rand((1, 3, 360, 640), device="cuda", generator=gen)
        return {"images.wrist": cam(), "images.left": cam(), "images.right": cam(),
                "state": torch.zeros((1, cfg.action_dim), device="cuda"),
                "task": ["Put the M24 bolt in the tray."]}

    results = []
    for label, sampler, steps, guidance in SETTINGS:
        cfg.sampler, cfg.num_inference_steps, cfg.guidance_scale = sampler, steps, guidance
        cfg.guidance_scale_action = 1.0
        cfg.validate_inference()
        times = []
        try:
            with torch.no_grad():
                for i in range(calls + 2):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    actions = policy.predict_action_chunk(observation())
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
            steady = sorted(times[2:])
            results.append({"label": label, "first_call_s": round(times[0], 2),
                            "median_s": round(steady[len(steady) // 2], 3), "max_s": round(steady[-1], 3),
                            "shape": list(actions.shape), "finite": bool(torch.isfinite(actions).all())})
        except Exception as exc:  # noqa: BLE001
            results.append({"label": label, "error": f"{type(exc).__name__}: {exc}"[:600]})
        print(json.dumps(results[-1]), flush=True)
    report["settings"] = results
    report["max_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    report["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used",
                                           "--format=csv,noheader"], capture_output=True, text=True).stdout
    text = json.dumps(report, indent=2, default=str)  # config values can be torch objects
    print(text, flush=True)
    return text


@app.local_entrypoint()
def main(calls: int = 12):
    import json
    print(probe.remote(calls))
