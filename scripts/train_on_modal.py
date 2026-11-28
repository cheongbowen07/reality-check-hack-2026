"""Start (or check) a VLA training run on Modal. Works on Windows, macOS and Linux.

    python scripts/train_on_modal.py                      # job smolvla-v1 with defaults
    python scripts/train_on_modal.py --job-name smolvla-v2 --steps 30000 --batch-size 64
    python scripts/train_on_modal.py --job-name smolvla-sim1 --sim --sim-path datasets/sim-v1   # real + sim
    python scripts/train_on_modal.py --job-name pi05-sim1 --model pi05 --sim --sim-path datasets/sim-v1-with-real
    python scripts/train_on_modal.py --list               # list runs in the Modal volume
    python scripts/train_on_modal.py --list --download smolvla-v1          # list that run's checkpoints
    python scripts/train_on_modal.py --download smolvla-v1 --step 020000   # fetch a checkpoint to ckpt/
    python scripts/train_on_modal.py --package pi05-sim1 --step last       # package + selftest + benchmark on Modal
    python scripts/train_on_modal.py --package pi05-sim1 --step last --upload your-org/rc-pi05

--steps/--batch-size/--save-freq default to the model's defaults (training/train_vla.py):
SmolVLA 20000/32/5000, pi0.5 6000/32/1500. --package needs a Modal secret "huggingface" with
HF_TOKEN only when --upload is given.

--sim-path is a dataset folder in the sim volume (rc-sim-data). A sim-only dataset is merged
with the real dataset on Modal (cached); one whose name ends in "-with-real" (or that holds the
real task labels) is used as is. Several sim-only datasets: comma-separate them.

What it does:
  1. Installs the `modal` client if it is missing.
  2. If this machine is not logged in to Modal, runs `modal setup`, which opens a browser page
     to approve (a person has to click approve once).
  3. Runs training/modal_train.py detached, so training continues on Modal after this exits.
Everything it prints is also saved to training/logs/<job-name>.log.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "training" / "logs"
VOLUME = "rc-smolvla-runs"


def modal_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "modal", *args]


def run_logged(cmd: list[str], log_path: Path) -> int:
    """Run a command, streaming its output to the console and a log file."""
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(cmd)}\n  (log: {log_path.relative_to(ROOT)})", flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} $ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()


def ensure_modal() -> None:
    if importlib.util.find_spec("modal") is None:
        print("Installing the Modal client ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "modal"], check=True)


def ensure_login() -> None:
    # `modal profile current` prints "default" even with no token, so ask for the token itself.
    probe = subprocess.run(modal_cmd("token", "info"), cwd=ROOT, capture_output=True, text=True)
    if probe.returncode == 0:
        print("Modal token found.", flush=True)
        return
    print("This machine is not logged in to Modal. Running `modal setup`: approve the token in the "
          "browser page it opens.", flush=True)
    code = run_logged(modal_cmd("setup"), LOGS / "modal-setup.log")
    if code != 0:
        sys.exit("modal setup failed; see training/logs/modal-setup.log")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-name", default="smolvla-v1")
    ap.add_argument("--model", default="smolvla", choices=["smolvla", "pi05"])
    ap.add_argument("--steps", type=int, default=0, help="0 = the model's default")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = the model's default")
    ap.add_argument("--save-freq", type=int, default=0, help="0 = the model's default")
    ap.add_argument("--extra", default="", help='extra lerobot-train flags, e.g. "--policy.optimizer_lr=5e-5"')
    ap.add_argument("--sim", action="store_true", help="train on the real dataset merged with the sim dataset(s)")
    ap.add_argument("--sim-volume", default="rc-sim-data", help="Modal volume holding the sim dataset(s)")
    ap.add_argument("--sim-path", default="", help="dataset folder in --sim-volume, e.g. datasets/sim-v1 "
                                                    "(comma-separate several sim-only datasets)")
    ap.add_argument("--list", action="store_true", help="list runs/checkpoints in the Modal volume")
    ap.add_argument("--download", metavar="JOB", help="download a checkpoint of JOB to ckpt/JOB")
    ap.add_argument("--package", metavar="JOB", help="package a checkpoint of JOB on Modal (+ selftest, benchmark)")
    ap.add_argument("--upload", metavar="REPO_ID", default="", help="with --package: upload to this public HF repo")
    ap.add_argument("--step", default="last", help="checkpoint step folder for --download/--package (e.g. 020000)")
    args = ap.parse_args()

    if args.sim and not args.sim_path:
        ap.error("--sim needs --sim-path, e.g. --sim-path datasets/sim-v1 "
                 f"(see: modal volume ls {args.sim_volume} datasets)")

    ensure_modal()
    ensure_login()

    if args.list:
        path = f"{args.download}/checkpoints" if args.download else "/"
        sys.exit(subprocess.run(modal_cmd("volume", "ls", VOLUME, path), cwd=ROOT).returncode)

    if args.download:
        remote = f"{args.download}/checkpoints/{args.step}/pretrained_model"
        local = ROOT / "ckpt" / args.download
        local.parent.mkdir(parents=True, exist_ok=True)
        code = run_logged(modal_cmd("volume", "get", "--force", VOLUME, remote, str(local)),
                          LOGS / f"download-{args.download}.log")
        sys.exit(code)

    if args.package:
        cmd = modal_cmd("run", "training/modal_train.py::package", "--job-name", args.package, "--step", args.step)
        if args.upload:
            cmd += ["--upload", args.upload]
        sys.exit(run_logged(cmd, LOGS / f"package-{args.package}.log"))

    cmd = modal_cmd(
        "run", "--detach", "training/modal_train.py::main",
        "--job-name", args.job_name,
        "--model", args.model,
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--save-freq", str(args.save_freq),
    )
    if args.extra:
        cmd += [f"--extra={args.extra}"]
    if args.sim:
        cmd += ["--sim", "--sim-volume", args.sim_volume, "--sim-path", args.sim_path]
    code = run_logged(cmd, LOGS / f"{args.job_name}.log")
    if code == 0:
        print(f"\nJob {args.job_name} submitted. It keeps running on Modal (app 'rc-smolvla' in the dashboard).")
    sys.exit(code)


if __name__ == "__main__":
    main()
