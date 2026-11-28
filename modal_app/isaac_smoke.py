"""Gate G1: does Isaac Lab render RGB cameras headless on a Modal GPU?

Run:  ISAAC_TAG=3.0.0-rc1 modal run modal_app/isaac_smoke.py
      ISAAC_TAG=3.0.0     modal run modal_app/isaac_smoke.py

Checks the driver and Vulkan ICD inside the container, then runs Isaac Lab's own camera
tutorial with --save and copies whatever images it writes to the `rc-isaac-smoke` Volume.
"""

import os
import subprocess
import time
from pathlib import Path

import modal

TAG = os.environ.get("ISAAC_TAG", "3.0.0-rc1")  # GA 3.0.0: python.sh lacks isaaclab
GPU = os.environ.get("ISAAC_GPU", "L40S")
ISAACLAB_DIR = Path("/workspace/isaaclab")
OUT = Path("/out")

image = (
    modal.Image.from_registry(f"nvcr.io/nvidia/isaac-lab:{TAG}", add_python="3.11")
    .entrypoint([])
    .env({"ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y", "OMNI_KIT_ACCEPT_EULA": "YES", "ISAAC_TAG": TAG})
)
vol = modal.Volume.from_name("rc-isaac-smoke", create_if_missing=True)
app = modal.App(f"rc-isaac-smoke-{TAG.replace('.', '-')}")


def sh(cmd: str, timeout: int = 600) -> str:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return f"$ {cmd}\n[exit {proc.returncode}]\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"


def isaac_python() -> str:
    for candidate in (ISAACLAB_DIR / "_isaac_sim/python.sh", Path("/opt/isaaclab-venv/bin/python")):
        if candidate.exists():
            return str(candidate)
    return "python"


@app.function(image=image, gpu=GPU, timeout=45 * 60, volumes={str(OUT): vol}, cpu=8, memory=32768)
def smoke() -> str:
    report = [f"tag={TAG} gpu={GPU}"]
    report.append(sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv"))
    report.append(sh("id; ls -la /etc/vulkan/icd.d/ /usr/share/vulkan/icd.d/ 2>&1; echo VK_DRIVER_FILES=$VK_DRIVER_FILES"))
    report.append(sh("ldconfig -p | grep -E 'libGLX_nvidia|libnvidia-gl|libvulkan' | head"))
    report.append(sh(f"ls {ISAACLAB_DIR}/scripts/tutorials/04_sensors/ 2>&1"))

    python = isaac_python()
    report.append(f"isaac python: {python}")
    tutorial = ISAACLAB_DIR / "scripts/tutorials/04_sensors/run_usd_camera.py"
    marker = time.time()
    if tutorial.exists():
        report.append(sh(f"cd {ISAACLAB_DIR} && {python} {tutorial} --help 2>&1 | tail -40", timeout=600))
        report.append(sh(
            f"cd {ISAACLAB_DIR} && timeout 1500 {python} {tutorial} --save --device cuda:0 2>&1 | tail -80",
            timeout=1600,
        ))
    else:
        report.append(f"missing {tutorial}")

    run_dir = OUT / TAG
    run_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for root in (ISAACLAB_DIR, Path("/tmp"), Path.home()):
        for path in root.rglob("*"):
            if path.suffix.lower() in {".png", ".jpg", ".npy"} and path.is_file():
                try:
                    if path.stat().st_mtime >= marker:
                        images.append(path)
                except OSError:
                    pass
    for i, path in enumerate(sorted(images)[:24]):
        (run_dir / f"{i:02d}_{path.name}").write_bytes(path.read_bytes())
    report.append(f"new image files: {len(images)}; first: {[str(p) for p in sorted(images)[:10]]}")
    text = "\n\n".join(report)
    (run_dir / "report.txt").write_text(text)
    vol.commit()
    return text


@app.local_entrypoint()
def main():
    print(smoke.remote())
