"""Fine-tune SmolVLA on the Reality Check dataset (kept for old commands).

Same as `python training/train_vla.py --rc_model=smolvla ...`; see train_vla.py.

    python training/train_smolvla.py --output_dir=runs/smolvla-v1 --job_name=smolvla-v1 --steps=20000
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so workers can import rc_dataset

from train_vla import main  # noqa: E402  (importing it applies the lerobot_train patches)

if __name__ == "__main__":
    main(default_model="smolvla")
