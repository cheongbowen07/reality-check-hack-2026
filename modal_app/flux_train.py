"""FLUX 3 Action full fine-tune for the UR12e on Modal: base download, dataset merge + index, train, export.

Data: LeRobot v3 shards on the `rc-datasets` Volume under shards/<run>/<shard>/ (modal_app/mujoco_datagen.py).
Everything FLUX-side lives on the `rc-flux` Volume:
  /flux/weights/            flux-3-action-base.safetensors, video_vae.safetensors, text_encoder/
  /flux/datasets/<run>/     merged LeRobot v3 dataset
  /flux/index/<run>/        flux-action index (manifest.json, rows.f32.npy, statistics.json)
  /flux/runs/<run>[-tag]/   checkpoints step-N/, metrics.jsonl, train.json (resolved config)
  /flux/exports/<run>/      policy/, video_vae.safetensors, text_encoder/, rc_policy.json (rcpolicy/flux_policy.py)
Needs the Modal secret `huggingface` (HF_TOKEN of an account that accepted the FLUX 3 Action licence).

    modal run modal_app/flux_train.py --step download
    modal run modal_app/flux_train.py --step index --run v1
    modal run modal_app/flux_train.py --step smoke --run v1            # 50 updates into runs/v1-smoke
    modal run --detach modal_app/flux_train.py --step train --run v1   # rerun the same command to resume
    modal run modal_app/flux_train.py --step export --run v1 --ckpt-step 4000
"""

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
FLUX_ACTION = "git+https://github.com/black-forest-labs/flux-action@aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
BASE_REPO = "black-forest-labs/flux-3-action-base"
HF_REPO = "HiPeople/reality_check"  # public, ungated: what the judged run mounts at /weights
IGNORE = ["**/__pycache__", "**/*.pyc"]
GPUS = 8
SMOKE_STEPS = 50
COMMIT_EVERY_S = 600

# GPU image: CUDA 12.8, Python 3.12, torch 2.10.0+cu128, flux-action[encoders,data], NATTEN, FFmpeg (AV1 decode).
train_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(f"flux-action[encoders,data] @ {FLUX_ACTION}")
    .pip_install("natten==0.21.6+torch2100cu128", find_links="https://whl.natten.org/")
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/opt/repo", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"})
    .add_local_dir(REPO / "flux", "/opt/repo/flux", ignore=IGNORE)
)
# CPU image for the merge + index: lerobot 0.4.4 pins huggingface-hub<0.36, flux-action[encoders] needs
# transformers 5.16.1 (huggingface-hub>=1.5), so indexing uses flux-action[data] only (it needs no encoders).
index_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lerobot==0.4.4", f"flux-action[data] @ {FLUX_ACTION}")
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/opt/repo"})
    .add_local_dir(REPO / "datagen", "/opt/repo/datagen", ignore=IGNORE)
)
hub_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]>=1.5,<2").env(
    {"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})

datasets = modal.Volume.from_name("rc-datasets", create_if_missing=True, version=2)
flux = modal.Volume.from_name("rc-flux", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface")
app = modal.App("rc-flux-train")

WEIGHTS = Path("/flux/weights")


def _run(cmd: list[str], **kw) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


@app.function(image=hub_image, cpu=4.0, memory=8192, timeout=3 * 3600, volumes={"/flux": flux},
              secrets=[hf_secret])
def download_base() -> dict:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    # hf reads HF_TOKEN from the environment; it is never echoed.
    _run(["hf", "download", BASE_REPO, "--include", "flux-3-action-base.safetensors",
          "--include", "video_vae.safetensors", "--include", "text_encoder/*", "--include", "LICENSE.md",
          "--include", "README.md", "--local-dir", str(WEIGHTS)])
    flux.commit()
    files = {str(p.relative_to(WEIGHTS)): p.stat().st_size for p in WEIGHTS.rglob("*")
             if p.is_file() and ".cache" not in p.parts}
    print(json.dumps({"files": len(files), "gib": round(sum(files.values()) / 2**30, 2)}), flush=True)
    return files


def _merge(shards: list[Path], out: Path, run: str, weights: str = "") -> None:
    """Merge LeRobot v3 shards into one dataset at ``out`` (datagen/merge.py when present, else lerobot's
    aggregation), plus the shards' episodes_extra.jsonl side files in episode order."""
    import shutil

    if len(shards) == 1:
        shutil.copytree(shards[0], out)
    elif Path("/opt/repo/datagen/merge.py").exists():
        extra = [a for w in weights.split(",") if w for a in ("--weights", w)]
        _run(["python", "-m", "datagen.merge", str(out), *map(str, shards), *extra], cwd="/opt/repo")
    else:
        from lerobot.datasets.aggregate import aggregate_datasets

        aggregate_datasets(repo_ids=[f"local/{p.name}" for p in shards], aggr_repo_id=f"local/{run}",
                           roots=shards, aggr_root=out)
    extra_out = out / "meta" / "episodes_extra.jsonl"
    if len(shards) > 1 and not extra_out.exists():
        offset, lines = 0, []
        for shard in shards:
            info = json.loads((shard / "meta" / "info.json").read_text())
            extra = shard / "meta" / "episodes_extra.jsonl"
            for line in (extra.read_text().splitlines() if extra.exists() else []):
                row = json.loads(line)
                if row.get("episode_index") is not None:
                    row["episode_index"] += offset
                lines.append(json.dumps({**row, "shard": shard.name}))
            offset += int(info["total_episodes"])
        extra_out.write_text("".join(line + "\n" for line in lines))


@app.function(image=index_image, cpu=8.0, memory=65536, timeout=4 * 3600, ephemeral_disk=512 * 1024,
              volumes={"/data": datasets, "/flux": flux})
def build_index(run: str, val_episodes: int = 40, rebuild: bool = False, action_key: str = "action.target",
                name: str = "", sources: str = "", weights: str = "") -> dict:
    """Merge + index the shards of `sources` (comma-separated shard runs, default `run`) as dataset/index
    `name` (default `run`); finished shards only, so a partial snapshot of a running datagen works.
    `weights` "real_v1=4,..." repeats a shard's episodes (datagen/merge.py --weights)."""
    import shutil

    shards = []
    for src in (sources or run).split(","):
        root = Path(f"/data/shards/{src}")
        shards += sorted(p for p in root.iterdir() if (p / "meta" / "info.json").exists()) if root.exists() else []
    if not shards:
        raise FileNotFoundError(f"no LeRobot shards under /data/shards/{sources or run}")
    run = name or run
    dest, index = Path(f"/flux/datasets/{run}"), Path(f"/flux/index/{run}")
    if rebuild or not (dest / "meta" / "info.json").exists():
        local = Path("/tmp/merged") / run  # merge on local disk, then one copy to the Volume
        shutil.rmtree(local, ignore_errors=True)
        local.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        _merge(shards, local, run, weights)
        print(f"merged {len(shards)} shards in {time.time() - t0:.0f}s", flush=True)
        shutil.rmtree(dest, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local, dest)
        flux.commit()
    info = json.loads((dest / "meta" / "info.json").read_text())
    print(json.dumps({k: info[k] for k in ("total_episodes", "total_frames", "fps", "robot_type")}), flush=True)
    shutil.rmtree(index, ignore_errors=True)
    out = subprocess.run(
        ["flux-action", "index-lerobot", "--source-root", str(dest), "--output-dir", str(index),
         "--camera", "wrist=observation.images.wrist", "--camera", "left=observation.images.left",
         "--camera", "right=observation.images.right", "--action-key", action_key,
         "--action-parameterization", "joint_relative",
         "--absolute-action-dims", "6", "--chunk-size", "16", "--val-episodes", str(val_episodes)],
        check=True, capture_output=True, text=True)
    flux.commit()
    result = json.loads(out.stdout)
    print(json.dumps({"shards": len(shards), "counts": result["counts"],
                      "rows_rejected": result["rows_rejected"]}, indent=2), flush=True)
    return result


def _committer(stop: threading.Event) -> None:
    while not stop.wait(COMMIT_EVERY_S):
        try:
            flux.commit()
            print(f"[commit] rc-flux committed at {time.strftime('%H:%M:%S')}", flush=True)
        except Exception as exc:  # noqa: BLE001 - a failed commit must not kill training
            print(f"[commit] failed: {exc}", flush=True)


def _metrics_tail(path: Path, n: int = 12) -> list[dict]:
    if not path.exists():
        return []
    keep = ("step", "loss", "action_mse", "video_mse", "grad_norm", "lr_trunk", "lr_heads", "step_time",
            "data_wait", "peak_mem_gb")
    rows = [json.loads(line) for line in path.read_text().splitlines() if '"loss"' in line]
    return [{k: r[k] for k in keep if k in r} for r in rows[-n:]]


@app.function(image=train_image, gpu=f"H100:{GPUS}", cpu=64.0, memory=512 * 1024, timeout=24 * 3600,
              volumes={"/flux": flux}, secrets=[hf_secret], retries=modal.Retries(max_retries=1, initial_delay=30.0))
def train(run: str, config: str = "flux/ur12e_train.json", steps: int | None = None, tag: str = "") -> list:
    from flux import resolve_config

    base = resolve_config.load(Path("/opt/repo") / config)
    manifest = json.loads(Path(f"/flux/index/{run}/manifest.json").read_text())
    resolved = resolve_config.resolve(base, run, steps=steps, tag=tag, world_size=GPUS,
                                      n_train_episodes=manifest["counts"]["train_episodes"])
    for key in ("trunk_weights", "video_vae_id"):
        if not Path(resolved["policy"][key]).exists():
            raise FileNotFoundError(f"{resolved['policy'][key]} missing; run --step download first")
    out = Path(resolved["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "train.json"
    cfg_path.write_text(json.dumps(resolved, indent=2) + "\n")
    print(json.dumps({k: resolved[k] for k in ("output_dir", "steps", "frozen_steps", "trunk_warmup_steps",
                      "heads_warmup_steps", "cooldown_start", "cooldown_steps", "visits_per_epoch")}), flush=True)
    flux.commit()

    stop = threading.Event()
    committer = threading.Thread(target=_committer, args=(stop,), daemon=True)
    committer.start()
    try:
        # stdout/stderr inherit the container's, so rank-0 metrics lines stream to the Modal logs.
        _run(["torchrun", "--standalone", "--nproc_per_node", str(GPUS), "-m", "flux_action.cli", "train",
              "--config", str(cfg_path)], env={**os.environ, "OMP_NUM_THREADS": "4"})
    finally:
        stop.set()
        flux.commit()
        tail = _metrics_tail(out / "metrics.jsonl")
        print("metrics tail:\n" + "\n".join(json.dumps(r) for r in tail), flush=True)
    return tail


def _licence_files(dest: Path) -> None:
    """FLUX Kommunity License s.3: a copy of the licence, its Attribution Notice and a statement that the
    model was modified travel with the weights; the text encoder (Qwen3-VL-4B-Instruct) keeps its own
    Apache-2.0 card in text_encoder/."""
    import re

    lic = (WEIGHTS / "LICENSE.md").read_text()
    (dest / "LICENSE.md").write_text(lic)
    m = re.search(r"(This FLUX Model is licensed by Black Forest Labs Inc\..*?)(?:\n\s*\n|$)", lic, re.S)
    notice = m.group(1).strip().rstrip("\u201d\"") if m else ("This FLUX Model is licensed by Black Forest Labs Inc. under the FLUX "
                                           "Kommunity License. Copyright Black Forest Labs Inc.")
    (dest / "NOTICE.md").write_text(
        notice + "\n\nModified: the policy/ weights are a fine-tune of black-forest-labs/flux-3-action-base "
        "for a UR12e arm with a Robotiq 2F-140 gripper (Reality Check hackathon, non-commercial research). "
        "video_vae.safetensors is unchanged. text_encoder/ is an unmodified copy of Qwen3-VL-4B-Instruct "
        "(Apache-2.0, see text_encoder/). This is not an official Black Forest Labs model.\n")
    (dest / "README.md").write_text(
        "---\nlicense: other\nlicense_name: flux-kommunity-license\nlicense_link: LICENSE.md\n"
        "base_model: black-forest-labs/flux-3-action-base\ntags: [robotics, ur12e, flux-3-action]\n---\n\n"
        "# Reality Check policy weights\n\nFine-tuned FLUX 3 Action policy for the Reality Check hackathon "
        "(UR12e + Robotiq 2F-140, wrist/left/right cameras, 20 Hz joint control). Loaded by "
        "`rcpolicy/flux_policy.py` from this folder mounted at `/weights`. Non-commercial research use under "
        "the FLUX Kommunity License (LICENSE.md); see NOTICE.md.\n")


@app.function(image=train_image, cpu=8.0, memory=128 * 1024, timeout=2 * 3600, volumes={"/flux": flux})
def export(run: str, step: int | None = None, profile: str = "ema_0p10", tag: str = "") -> dict:
    import shutil

    runs = Path(f"/flux/runs/{run}-{tag}" if tag else f"/flux/runs/{run}")
    if step is None:
        done = sorted((int(p.name.split("-")[1]) for p in runs.glob("step-*") if (p / "COMPLETE").exists()))
        if not done:
            raise FileNotFoundError(f"no complete checkpoint under {runs}")
        step = done[-1]
    ckpt = runs / f"step-{step}"
    dest = Path(f"/flux/exports/{run}-{tag}" if tag else f"/flux/exports/{run}")
    shutil.rmtree(dest, ignore_errors=True)  # export-checkpoint refuses an existing policy
    dest.mkdir(parents=True)
    out = subprocess.run(["flux-action", "export-checkpoint", "--checkpoint", str(ckpt), "--output",
                          str(dest / "policy"), "--profile", profile, "--dtype", "bfloat16"],
                         check=True, capture_output=True, text=True)
    result = json.loads(out.stdout)
    shutil.copy2(WEIGHTS / "video_vae.safetensors", dest / "video_vae.safetensors")
    shutil.copytree(WEIGHTS / "text_encoder", dest / "text_encoder", ignore=shutil.ignore_patterns(".cache"))
    _licence_files(dest)
    (dest / "rc_policy.json").write_text(json.dumps(
        # Trained on action.target (the engine's commanded target after each step): convert exactly.
        {"model": "flux", "chunk": 16, "mode": "target", "lead": 0, "resync_tol": 0.5, "device": "cuda"},
        indent=2) + "\n")
    flux.commit()
    sizes = {p.name: round(sum(f.stat().st_size for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())
                           / 2**30, 2) for p in dest.iterdir()}
    result.update(export_dir=str(dest), gib=sizes)
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(image=hub_image, cpu=4.0, memory=16384, timeout=3 * 3600, volumes={"/flux": flux},
              secrets=[hf_secret])
def upload(run: str, tag: str = "", repo: str = HF_REPO, branch: str = "main", check_only: bool = False) -> dict:
    """Push /flux/exports/<run>[-tag] to the weights repo; returns the commit SHA to submit as the revision."""
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()  # identity and scopes only; the token itself is never printed
    tok = me.get("auth", {}).get("accessToken", {})
    info = {"user": me.get("name"), "orgs": [(o.get("name"), o.get("roleInOrg")) for o in me.get("orgs", [])],
            "token_role": tok.get("role"), "scoped": [(x.get("entity", {}).get("name"), x.get("permissions"))
                                                       for x in tok.get("fineGrained", {}).get("scoped", [])]}
    if check_only:
        print(json.dumps(info), flush=True)
        return info
    src = Path(f"/flux/exports/{run}-{tag}" if tag else f"/flux/exports/{run}")
    if branch != "main":
        api.create_branch(repo, branch=branch, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=str(src), revision=branch, commit_message=f"policy export {src.name}")
    sha = api.list_repo_commits(repo, revision=branch)[0].commit_id
    files = {f.rfilename: f.size for f in api.model_info(repo, revision=sha, files_metadata=True).siblings}
    res = {**info, "repo": repo, "branch": branch, "sha": sha, "files": len(files),
           "gib": round(sum(v or 0 for v in files.values()) / 2**30, 2)}
    print(json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def main(step: str, run: str = "v1", val_episodes: int = 40, rebuild: bool = False,
         config: str = "flux/ur12e_train.json", steps: int = 0, tag: str = "", ckpt_step: int = 0,
         profile: str = "ema_0p10", name: str = "", sources: str = "", weights: str = ""):
    if step == "download":
        download_base.remote()
    elif step == "index":
        build_index.remote(run, val_episodes, rebuild, "action.target", name, sources, weights)
    elif step == "smoke":
        train.remote(run, config, steps or SMOKE_STEPS, tag or "smoke")
    elif step == "train":
        train.remote(run, config, steps or None, tag)
    elif step == "export":
        export.remote(run, ckpt_step or None, profile, tag)
    elif step == "hub-check":
        upload.remote(run, tag, check_only=True)
    elif step == "upload":
        upload.remote(run, tag)
    else:
        raise ValueError(f"unknown step {step!r}: download | index | smoke | train | export | hub-check | upload")
