"""BehaviorPlayer: runs the active behaviour, cross-fades on changes, and enforces safety limits.

Robot-agnostic: feed it measured joints, get joint targets back. The same player drives the
simulator and (later) the real SO-101. Safety: every output is clamped to joint limits and
rate-limited (per-behaviour max speed, never above HARD_MAX_SPEED).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import behaviors as B
from . import kinematics as K

HARD_MAX_SPEED = 5.0  # rad/s, absolute ceiling for any joint
GRIPPER_MAX_SPEED = 6.0


class BehaviorPlayer:
    def __init__(self, blend_time: float = 0.6, gaze_stiffness: float = 8.0, speed_scale: float = 1.0):
        self.blend_time = blend_time
        self.gaze_k = gaze_stiffness
        self.speed_scale = speed_scale  # < 1.0 for cautious real-arm runs
        self.cur: B.Behavior | None = None
        self.prev: B.Behavior | None = None
        self.cur_t = 0.0
        self.prev_t = 0.0
        self.fade = 1.0
        self.q_cmd: np.ndarray | None = None
        self.gaze_f: np.ndarray | None = None
        self.gaze_v = np.zeros(3)
        self.key: tuple | None = None

    def set(self, name: str, params: dict[str, Any] | None = None, seq: int = 0) -> None:
        key = (name, seq)
        if key == self.key:
            return
        self.key = key
        if self.cur is not None:
            self.prev, self.prev_t = self.cur, self.cur_t
            self.fade = 0.0
        self.cur = B.make(name, params)
        self.cur_t = 0.0

    def _smooth_gaze(self, target: np.ndarray | None, dt: float) -> np.ndarray | None:
        if target is None:
            return None
        target = np.asarray(target, float)
        if self.gaze_f is None:
            self.gaze_f = target.copy()
            self.gaze_v[:] = 0
        k = self.gaze_k
        a = k * k * (target - self.gaze_f) - 2 * k * self.gaze_v  # critically damped spring
        self.gaze_v += a * dt
        self.gaze_f += self.gaze_v * dt
        return self.gaze_f.copy()

    def step(
        self,
        dt: float,
        q_meas: np.ndarray,
        gaze: np.ndarray | None,
        person: np.ndarray | None,
        objects: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Advance by dt; returns (joint targets [6], events like 'done' / 'success' / 'failure')."""
        q_meas = np.asarray(q_meas, float)
        if self.q_cmd is None:
            self.q_cmd = q_meas.copy()
        if self.cur is None:
            return self.q_cmd.copy(), []
        g = self._smooth_gaze(gaze, dt)
        objects = objects or {}
        events: list[str] = []

        self.cur_t += dt
        ctx = B.Ctx(t=self.cur_t, q=q_meas, gaze=g, person=person, objects=objects, params=self.cur.params)
        q = self.cur.target(ctx)
        if self.cur.done(ctx):
            events.append("done")
        events += self.cur.events
        self.cur.events = []

        if self.prev is not None and self.fade < 1.0:
            self.prev_t += dt
            pctx = B.Ctx(t=self.prev_t, q=q_meas, gaze=g, person=person, objects=objects, params=self.prev.params)
            qp = self.prev.target(pctx)
            self.fade = min(1.0, self.fade + dt / self.blend_time)
            q = B.lerp(qp, q, B.ease(self.fade))
            if self.fade >= 1.0:
                self.prev = None

        q = K.clamp(q)
        vmax = min(self.cur.max_speed, HARD_MAX_SPEED) * self.speed_scale
        lim = np.full(6, vmax * dt)
        lim[5] = GRIPPER_MAX_SPEED * self.speed_scale * dt
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -lim, lim)
        return self.q_cmd.copy(), events
