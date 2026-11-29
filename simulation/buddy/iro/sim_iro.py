"""Simulated IRO: notices a person approaching with its own camera and tells the arm over the bus.

IRO stands elsewhere in the room with a wider view than the sleeping arm. In the sim it watches
the TRUE person (the scripted ground truth), with a field of view and a range, tracks their
distance to the desk, and sends one EventMsg("person_approaching", data={"position": head}) when
someone is within `notice_range` of the arm and has been coming closer for `min_approach_time`.
It re-arms once the person has gone away (beyond `rearm_range`) or out of its view.

The real IRO sends the same message (its own detector/tracker); the arm doesn't care which.
"""

from __future__ import annotations

import numpy as np

from ..messages import EventMsg


class SimIRO:
    def __init__(
        self,
        position=(0.3, -0.8, 0.6),  # IRO's camera in the buddy frame: beside the desk ...
        look_at=(2.0, 0.4, 0.4),  # ... facing the room, where people come from
        view_range: float = 4.0,
        fov_deg: float = 120.0,
        notice_range: float = 3.0,  # m from the arm's base (IRO sees the whole room)
        min_speed: float = 0.10,  # m/s toward the arm
        min_approach_time: float = 0.3,
        rearm_range: float = 3.5,
    ):
        self.pos = np.asarray(position, float)
        self.view_range, self.fov = view_range, np.radians(fov_deg)
        self.notice_range, self.min_speed = notice_range, min_speed
        self.min_approach_time, self.rearm_range = min_approach_time, rearm_range
        v = np.asarray(look_at, float) - self.pos
        self.look = v / np.linalg.norm(v)
        self.prev: tuple[float, float] | None = None
        self.speed = 0.0
        self.approach_since: float | None = None
        self.armed = True
        self.log: list[str] = []

    def _sees(self, head) -> bool:
        v = np.asarray(head, float) - self.pos
        d = np.linalg.norm(v)
        return d < self.view_range and np.dot(v / d, self.look) > np.cos(self.fov / 2)

    def update(self, t: float, present: bool, head) -> list[EventMsg]:
        if not present or head is None or not self._sees(head):
            self.prev, self.approach_since, self.speed = None, None, 0.0
            self.armed = True
            return []
        dist = float(np.linalg.norm(np.asarray(head, float)[:2]))  # horizontal distance to the arm
        if self.prev is not None and t > self.prev[0]:
            self.speed += 0.3 * ((self.prev[1] - dist) / (t - self.prev[0]) - self.speed)
        self.prev = (t, dist)
        if dist > self.rearm_range:
            self.armed = True
        approaching = self.speed > self.min_speed and dist < self.notice_range
        self.approach_since = (self.approach_since if self.approach_since is not None else t) if approaching else None
        if self.armed and self.approach_since is not None and t - self.approach_since >= self.min_approach_time:
            self.armed = False
            self.log.append(f"{t:5.1f}s person approaching at {dist:.2f} m ({self.speed:.2f} m/s) -> telling the arm")
            return [EventMsg(name="person_approaching", data={"position": [float(v) for v in head]}, t=t, source="iro")]
        return []
