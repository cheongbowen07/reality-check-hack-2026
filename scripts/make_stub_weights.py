"""Write a weights dir that makes rcpolicy.flux_policy:FluxPolicy run its stub model (no FLUX weights).

    python3 scripts/make_stub_weights.py OUT_DIR
    python3 scripts/selftest.py --weights OUT_DIR
"""
import json
import sys
from pathlib import Path

CONFIG = {"model": "stub", "chunk": 16, "mode": "measured", "lead": 1, "resync_tol": 0.5, "device": "cpu"}


def write_stub_weights(directory) -> Path:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rc_policy.json"
    path.write_text(json.dumps(CONFIG, indent=2) + "\n")
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(write_stub_weights(sys.argv[1]))
