"""Absolute joint-command chunks -> ``joint_delta`` actions, tracking the engine's commanded target T.

Pure numpy. The engine keeps a target T (HOME_Q at step 0); every applied increment is clamped to
+-MAX_STEP per joint, added to T, and T is clipped to the joint limits. The servo chases T with
~0.1 s lag, so ``joint_pos`` lags T. Emitting ``T_new - T`` makes the emitted value exactly what the
engine adds, so our copy of T stays exact.

Modes (what ``pred[k, :6]`` means):
  "target"            commanded target after step k: aim T at pred[k].
  "measured"          next measured joints (lag T by ~2 steps): aim T at pred[min(k + lead, K - 1)].
  "state_plus_delta"  measured state + sent step (expert/record.py): d0 = pred[0] - joint_pos,
                      dk = pred[k] - pred[k-1].
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
MAX_STEP = 0.05
JOINT_LIMIT = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319])
MODES = ("target", "measured", "state_plus_delta")


def apply_step(T: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The engine's update: clamp each joint increment, add to T, clip T to the joint limits."""
    return np.clip(T + np.clip(d, -MAX_STEP, MAX_STEP), -JOINT_LIMIT, JOINT_LIMIT)


def _action(values: np.ndarray, gripper: float) -> Dict:
    return {"type": "joint_delta", "values": [float(v) for v in values], "gripper": float(gripper)}


def convert_chunk(pred, T, joint_pos, *, mode: str = "measured", lead: int = 1,
                  n: Optional[int] = None):
    """Turn ``pred`` (K x 7 absolute commands: 6 joints + gripper) into ``n`` joint_delta actions.

    Returns ``(actions, targets)``: ``targets[k]`` is T after action k was applied (``targets[-1]``
    is T at the start of the next chunk). ``T`` and ``joint_pos`` are not modified.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if lead not in (0, 1, 2):
        raise ValueError(f"lead must be 0, 1 or 2, got {lead!r}")
    pred = np.asarray(pred, dtype=np.float64)
    if pred.ndim != 2 or pred.shape[1] != 7 or pred.shape[0] < 1:
        raise ValueError(f"pred must be K x 7, got {pred.shape}")
    K = pred.shape[0]
    n = K if n is None else max(1, min(int(n), K))
    T = np.asarray(T, dtype=np.float64).copy()
    q = np.asarray(joint_pos, dtype=np.float64)
    grip = np.clip(pred[:, 6], 0.0, 1.0)
    actions: List[Dict] = []
    targets: List[np.ndarray] = []
    for k in range(n):
        if mode == "target":
            d = pred[k, :6] - T
        elif mode == "measured":
            d = pred[min(k + lead, K - 1), :6] - T
        else:
            d = pred[0, :6] - q if k == 0 else pred[k, :6] - pred[k - 1, :6]
        T_new = apply_step(T, d)
        actions.append(_action(T_new - T, grip[k]))
        targets.append(T_new)
        T = T_new
    return actions, targets


class TargetTracker:
    """Per-episode copy of the engine's commanded target T, keyed by step.

    After a chunk issued at step s, T is known for steps s+1 .. s+n. A request at a step without a
    known T (gap, out-of-order call) starts from ``joint_pos``. At each request, if
    ``max|T - joint_pos| > resync_tol`` (speed scaling, contact), T is reset to ``joint_pos``.
    """

    def __init__(self, *, mode: str = "measured", lead: int = 1, resync_tol: float = 0.5,
                 home: Sequence[float] = HOME_Q, log=print):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode, self.lead, self.resync_tol = mode, int(lead), float(resync_tol)
        self.home = np.asarray(home, dtype=np.float64)
        self.log = log
        self.reset()

    def reset(self) -> None:
        self.targets: Dict[int, np.ndarray] = {0: self.home.copy()}

    def target_at(self, step: int, joint_pos) -> np.ndarray:
        q = np.asarray(joint_pos, dtype=np.float64)
        T = self.targets.get(step)
        if T is None:
            self.log(f"[rcpolicy] step {step}: no tracked target, starting from joint_pos")
            return q.copy()
        err = float(np.max(np.abs(T - q)))
        if err > self.resync_tol:
            self.log(f"[rcpolicy] step {step}: resync T to joint_pos (max |T - q| = {err:.3f} rad)")
            return q.copy()
        return T.copy()

    def convert(self, step: int, pred, joint_pos, n: Optional[int] = None) -> List[Dict]:
        T = self.target_at(step, joint_pos)
        actions, targets = convert_chunk(pred, T, joint_pos, mode=self.mode, lead=self.lead, n=n)
        for k, Tk in enumerate(targets):
            self.targets[step + k + 1] = Tk
        for old in [s for s in self.targets if s < step - 64]:
            del self.targets[old]
        return actions
