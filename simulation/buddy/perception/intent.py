"""Intent-to-interact behind one interface: ``IntentModel.update(t, head_pos | None) -> p``.

RuleIntent (first implementation): close + getting closer => wants to interact.
  closeness  1 when the head is within ``near`` m of the robot, 0 beyond ``far``
  approach   how fast the head comes closer (box growing), 0..1 at ``fast`` m/s
  receding   moving away quickly scales the intent down
The "facing the camera" cue needs real face keypoints (M3, YOLOv8-pose); the sim's head is a
sphere, so it is not used here. A learned (Transformer) model can replace this class later.
"""

from __future__ import annotations

import numpy as np


class RuleIntent:
    def __init__(self, near: float = 0.8, far: float = 1.4, fast: float = 0.3, smooth: float = 0.3):
        self.near, self.far, self.fast, self.smooth = near, far, fast, smooth
        self.reset()

    def reset(self) -> None:
        self.p = 0.0
        self.prev: tuple[float, float] | None = None  # (t, distance)
        self.speed = 0.0

    def update(self, t: float, head: np.ndarray | None) -> float:
        if head is None:  # not visible right now: keep the last estimate, decaying slowly
            self.prev = None
            self.p *= 0.995
            return self.p
        d = float(np.linalg.norm(head))
        if self.prev is not None and t > self.prev[0]:
            inst = (self.prev[1] - d) / (t - self.prev[0])
            self.speed += 0.25 * (inst - self.speed)
        self.prev = (t, d)
        closeness = float(np.clip((self.far - d) / (self.far - self.near), 0.0, 1.0))
        approach = float(np.clip(self.speed / self.fast, 0.0, 1.0)) if d < self.far + 0.5 else 0.0
        raw = 0.7 * closeness + 0.35 * approach
        if self.speed < -0.15:
            raw *= 0.3
        self.p += self.smooth * (min(1.0, raw) - self.p)
        return self.p
