# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-d2602870daea.
"""Stand-in expert with the same interface as datagen.expert.Expert, for testing the recorder.

Interface every expert follows:
    expert = Expert(env)          # env: rc_engine.tasks.tabletop.TabletopEnv (privileged access)
    expert.reset()                # call right after env.reset(seed, options)
    action = expert.act()         # rc_engine.schema.JointDelta, or None when the expert is finished
    expert.failed                 # True if the expert gave up (the episode should be discarded)
"""
from __future__ import annotations

import math

from datagen.expert import JointDelta  # same fields as the engine's; no rc_engine import (not in the judged image)


class Expert:
    def __init__(self, env) -> None:
        self.env = env
        self.t = 0
        self.failed = False

    def reset(self) -> None:
        self.t = 0
        self.failed = False

    def act(self) -> JointDelta | None:
        if self.t >= 60:
            return None
        self.t += 1
        s = 0.02 * math.sin(self.t / 10.0)
        return JointDelta((s, -s, s, 0.0, 0.0, s), 1.0 if self.t < 30 else 0.0)
