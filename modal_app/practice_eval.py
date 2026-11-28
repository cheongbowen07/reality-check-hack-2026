"""Closed-loop evaluation of our FLUX policy in the judge's engine, on the judge's image and GPU.

One container per task: loads rcpolicy.flux_policy.FluxPolicy from an export on the `rc-flux` Volume
(/flux/exports/<export>, as modal_app/flux_train.py writes it), then plays seeds with rceval.inproc
(engine in-process, the exact /act observation, the 90 s /act budget timed on act()). Results go to
/flux/evals/<export>/<label>.jsonl. The kit's engine is uploaded from the local pack (not in the repo).

    modal run modal_app/practice_eval.py --export v1 --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3
    modal run modal_app/practice_eval.py --stub --tasks bolt_to_tray --seeds 0   # harness check, no model
"""

import json
import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
PACK_ENGINE = Path(os.environ.get("RC_PACK_ENGINE", REPO / "reality-check-contestant-pack/reality-check-practice/engine"))
FLUX_SRC = Path(os.environ.get("FLUX_SRC", REPO / "third_party/flux-action/src"))
JUDGE_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
IGNORE = ["**/__pycache__", "**/*.pyc"]
EGL_VENDOR = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

image = (
    modal.Image.from_registry(JUDGE_IMAGE)
    .entrypoint([])
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libglx-mesa0 libgl1-mesa-dri "
        "libosmesa6 && rm -rf /var/lib/apt/lists/*",
        "mkdir -p /usr/share/glvnd/egl_vendor.d && echo '" + EGL_VENDOR + "' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        "python -m pip install --no-cache-dir mujoco==4.0.1",
    )
    .env({"F3_NATTEN_BACKEND": "flex-fna", "PYTHONPATH": "/opt/engine:/opt/repo:/opt/repo/rc_sdk:/opt/flux",
          "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .add_local_dir(PACK_ENGINE / "rc_engine", "/opt/engine/rc_engine", ignore=IGNORE)
    .add_local_dir(REPO / "rcpolicy", "/opt/repo/rcpolicy", ignore=IGNORE)
    .add_local_dir(REPO / "rc_sdk" / "rc_sdk", "/opt/repo/rc_sdk/rc_sdk", ignore=IGNORE)
    .add_local_dir(REPO / "expert", "/opt/repo/expert", ignore=IGNORE)
    .add_local_dir(REPO / "datagen", "/opt/repo/datagen", ignore=IGNORE)
    .add_local_dir(REPO / "rceval", "/opt/repo/rceval", ignore=IGNORE)
    .add_local_dir(FLUX_SRC / "flux_action", "/opt/flux/flux_action", ignore=IGNORE)
)
flux = modal.Volume.from_name("rc-flux", create_if_missing=True, version=2)
app = modal.App("rc-practice-eval")


def _pick_gl() -> str:
    import subprocess

    probe = "import mujoco; c = mujoco.GLContext(64, 48); c.make_current(); c.free()"
    ok = subprocess.run(["python", "-c", probe], env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True)
    os.environ["MUJOCO_GL"] = "egl" if ok.returncode == 0 else "osmesa"
    if ok.returncode:
        print(f"[eval] EGL probe failed, using osmesa: {ok.stderr.decode()[-300:]}", flush=True)
    return os.environ["MUJOCO_GL"]


def _weights_dir(export: str, overrides: dict) -> str:
    """The export folder, with rc_policy.json overridden (chunk/mode/lead) in a scratch copy of links."""
    src = Path("/flux/exports") / export
    if not overrides:
        return str(src)
    dst = Path("/tmp/weights") / export
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "rc_policy.json" and not (dst / p.name).exists():
            (dst / p.name).symlink_to(p)
    cfg = json.loads((src / "rc_policy.json").read_text()) if (src / "rc_policy.json").exists() else {}
    cfg.update(overrides)
    (dst / "rc_policy.json").write_text(json.dumps(cfg))
    return str(dst)


@app.function(image=image, gpu="RTX-PRO-6000", cpu=8.0, memory=65536, timeout=3 * 3600, volumes={"/flux": flux})
def eval_task(export: str, task: str, seeds: list, profile: str = "public", overrides: dict | None = None,
              stub: bool = False, label: str = "") -> list:
    import time

    gl = _pick_gl()
    if stub:
        os.environ["RC_FLUX_STUB"] = "1"
    os.environ["RC_WEIGHTS_DIR"] = _weights_dir(export, overrides or {}) if not stub else "/tmp/none"
    from rceval.inproc import evaluate
    from rcpolicy.flux_policy import FluxPolicy

    t0 = time.time()
    policy = FluxPolicy()
    policy.load()
    load_s = time.time() - t0
    print(f"[eval] {task}: load {load_s:.0f}s, MUJOCO_GL={gl}", flush=True)
    rows = evaluate(policy, [task], seeds, profile=profile, log=lambda m: print(m, flush=True))
    for r in rows:
        r.update(export=export, overrides=overrides or {}, load_s=round(load_s, 1), gl=gl)
    if not stub:
        out = Path("/flux/evals") / export / f"{label or 'eval'}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        flux.commit()
    return rows


def _seeds(text: str) -> list:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


@app.local_entrypoint()
def main(export: str = "v1", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "0-3",
         profile: str = "public", chunk: int = 0, mode: str = "", lead: int = -1, stub: bool = False, label: str = ""):
    overrides = {k: v for k, v in (("chunk", chunk or None), ("mode", mode or None),
                                   ("lead", lead if lead >= 0 else None)) if v is not None}
    args = [(export, t, _seeds(seeds), profile, overrides, stub, label) for t in tasks.split(",")]
    rows = [r for res in eval_task.starmap(args, return_exceptions=True)
            for r in (res if isinstance(res, list) else [{"error": repr(res)[:400]}])]
    ok = [r for r in rows if "score" in r]
    print(json.dumps({"episodes": len(rows), "success": sum(r["success"] for r in ok),
                      "mean_score": round(sum(r["score"] for r in ok) / max(1, len(ok)), 2),
                      "max_act_s": max((r["act_s"] for r in ok), default=0)}))
