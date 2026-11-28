"""Check that Modal works: runs one function on a remote worker, then one on a GPU.

Run with:  .venv/bin/modal run scripts/modal_smoke_test.py
"""

import modal

app = modal.App("rc-smoke-test")


@app.function()
def square(x):
    return x**2


@app.function(gpu="any", timeout=300)
def gpu_info():
    import subprocess

    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()


@app.local_entrypoint()
def main():
    print("CPU worker: 42 squared is", square.remote(42))
    print("GPU worker:", gpu_info.remote())
