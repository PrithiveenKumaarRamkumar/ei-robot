"""Expressive behaviour library for the SO-101 buddy (gripper = head). Pure numpy.

Each behaviour maps (time since start, context) -> joint target [pan, lift, elbow, wrist, roll, grip].
Design sources:
  * ELEGNT (Hu et al. 2025) kinesics/proxemics primitives: nod, head shake, lower head, gaze,
    approach (lean in), avoid (recoil), attention shift, speed / pause / jerkiness timing.
  * Expressing Thought (Takayama et al. 2011): forethought (look first, then act), reaction
    (confident rise on success, slow slump on failure), engagement (lean), timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import kinematics as K
from .poses import HEAD_ROLL0, JAW_CLOSED, JAW_OPEN, JAW_RELAXED, JAW_WIDE, POSES

PAN, LIFT, ELBOW, WRIST, ROLL, GRIP = range(6)
TWO_PI = 2 * np.pi


@dataclass
class Ctx:
    t: float  # seconds since this behaviour started
    q: np.ndarray  # measured joints (6)
    gaze: np.ndarray | None  # point to look at (buddy frame) chosen by the decision layer
    person: np.ndarray | None  # person's head (buddy frame) or None
    objects: dict[str, np.ndarray] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def ease(x: float) -> float:
    """Minimum-jerk 0->1 profile."""
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 - 15 * x + 6 * x * x)


def seg(t: float, t0: float, t1: float) -> float:
    return ease((t - t0) / max(1e-6, t1 - t0))


def lerp(a, b, s):
    return a + (b - a) * s


def look(q_posture: np.ndarray, target: np.ndarray | None, weight: float = 1.0, pitch_weight: float | None = None) -> np.ndarray:
    """Posture with pan (body turn) + wrist_flex (head pitch) adjusted to look at target.

    ``weight`` blends the body turn, ``pitch_weight`` (default = weight) blends the head pitch —
    e.g. a sad robot turns fully toward the person but only half lifts its heavy head.
    """
    pw = weight if pitch_weight is None else pitch_weight
    if target is None or (weight <= 0 and pw <= 0):
        return q_posture.copy()
    qg = K.gaze_ik(q_posture, target)
    out = q_posture.copy()
    out[PAN] = lerp(q_posture[PAN], qg[PAN], weight)
    out[WRIST] = lerp(q_posture[WRIST], qg[WRIST], pw)
    return out


def default_gaze_point() -> np.ndarray:
    return np.array([0.7, 0.0, 0.3])


class _Rng:
    """Deterministic pseudo-random timing so behaviours look alive but repeatable."""

    def __init__(self, seed: int):
        self.r = np.random.default_rng(seed)

    def jitter_times(self, period: float, spread: float, horizon: float = 600.0) -> np.ndarray:
        n = int(horizon / period) + 2
        return np.cumsum(period + self.r.uniform(-spread, spread, n))


class Behavior:
    name = "base"
    duration: float | None = None  # natural length (None = loops until the decision changes)
    max_speed = 2.5  # rad/s joint speed limit while this behaviour is active

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}
        self.events: list[str] = []

    def target(self, c: Ctx) -> np.ndarray:
        raise NotImplementedError

    def done(self, c: Ctx) -> bool:
        return self.duration is not None and c.t >= self.duration


# ----------------------------------------------------------------------------- modes
class Sleep(Behavior):
    """Folded up, head down, jaw shut. Idle motion: very slow, subtle breathing (~6 s per breath)
    that only ever lifts the body slightly, so the head never moves toward the table or base."""

    name = "sleep"
    max_speed = 0.8

    # peek (arm-alone wake mode): the head lifts so the wrist camera sees the space in front of the desk
    PEEK = np.array([0.0, -1.27, 1.30, 0.20, HEAD_ROLL0, JAW_CLOSED])
    PEEK_UP, PEEK_HOLD, PEEK_DOWN = 1.0, 1.2, 1.0  # s (head up for about 2 s)

    def __init__(self, params=None):
        super().__init__(params)
        self.peek_times = np.array([])
        if self.params.get("peek"):
            lo, hi = self.params.get("peek_every", (20.0, 30.0))
            rng = np.random.default_rng(int(self.params.get("peek_seed", 7)))
            self.peek_times = np.cumsum(rng.uniform(float(lo), float(hi), 200))
            self.max_speed = 1.8

    def peek_weight(self, t: float) -> float:
        """0 = curled, 1 = peeking. Public so the sim/tests can tell when a peek happens."""
        k = np.searchsorted(self.peek_times, t, side="right") - 1
        if k < 0:
            return 0.0
        u = t - self.peek_times[k]
        up, hold, down = self.PEEK_UP, self.PEEK_HOLD, self.PEEK_DOWN
        return seg(u, 0.0, up) * (1.0 - seg(u, up + hold, up + hold + down))

    def target(self, c):
        q = POSES["curl"].copy()
        b = 0.5 * (1 - np.cos(TWO_PI * c.t / 6.0)) * seg(c.t, 0.0, 3.0)  # 0..1, starts after settling
        q[LIFT] -= 0.012 * b  # chest rises: upper arm leans a touch further back
        q[ELBOW] -= 0.010 * b
        q[WRIST] -= 0.010 * b  # head lifts a hair
        w = self.peek_weight(c.t)
        if w > 0:
            q = lerp(q, self.PEEK, w)
        return q


class Wake(Behavior):
    """Stir -> stretch up with a yawn -> settle and look at the person (forethought: eyes lead)."""

    name = "wake"
    duration = 2.4
    max_speed = 2.0

    # unfolding from the curl: the head first swings forward/up away from the base, the forearm rises
    UNFOLD = np.array([0.0, -1.25, 1.15, 0.45, HEAD_ROLL0, JAW_CLOSED])

    _q0: np.ndarray | None = None

    def target(self, c):
        t = c.t
        if self._q0 is None:  # start from wherever it is: curled, peeking, or noticing someone
            self._q0 = np.asarray(c.q, float).copy()
        high, up = POSES["high"], POSES["upright"]
        q = self._q0.copy()
        q[WRIST] -= 0.18 * seg(t, 0.0, 0.45) * (q[WRIST] > 0.6)  # stir: a hanging head lifts a little
        q = lerp(q, self.UNFOLD, seg(t, 0.35, 1.0))  # raise the head and forearm (clear of the base)
        q = lerp(q, high, seg(t, 0.95, 1.6))  # stretch up
        q = lerp(q, up, seg(t, 1.6, 2.2))  # settle
        # yawn: jaw opens wide during the stretch, then relaxes
        q[GRIP] = lerp(JAW_CLOSED, JAW_WIDE, seg(t, 0.95, 1.35)) * (1 - seg(t, 1.5, 1.9)) + JAW_RELAXED * seg(t, 1.5, 1.9)
        return look(q, c.gaze, weight=seg(t, 1.3, 2.3))


class Listen(Behavior):
    """Attentive: track the person's head, lean in with interest, occasional back-channel nods."""

    name = "listen"
    max_speed = 2.0

    def __init__(self, params=None):
        super().__init__(params)
        self.nods = _Rng(1).jitter_times(4.5, 1.2)

    def target(self, c):
        lean = float(self.params.get("lean", 0.6))
        q = lerp(POSES["upright"], POSES["lean_in"], lean)
        q[LIFT] += 0.02 * np.sin(TWO_PI * 0.25 * c.t)  # breathing
        q[ROLL] = HEAD_ROLL0 + 0.12 * np.sin(TWO_PI * c.t / 7.0)  # slow curious tilt
        q[GRIP] = JAW_RELAXED
        q = look(q, c.gaze if c.gaze is not None else default_gaze_point())
        # back-channel nod: two small dips of the head
        k = np.searchsorted(self.nods, c.t) - 1
        if k >= 0 and c.t - self.nods[k] < 0.7:
            u = (c.t - self.nods[k]) / 0.7
            q[WRIST] += 0.16 * np.sin(TWO_PI * u) ** 2 * (1 if u < 1 else 0)
        return q


class Happy(Behavior):
    """Confident and bouncy: tall posture, bobbing, head wiggle, jaw chatter."""

    name = "happy"
    max_speed = 3.0

    def target(self, c):
        q = POSES["high"].copy()
        q[LIFT] += 0.07 * np.sin(TWO_PI * 2.0 * c.t)
        q[ELBOW] -= 0.05 * np.sin(TWO_PI * 2.0 * c.t)
        q = look(q, c.gaze if c.gaze is not None else default_gaze_point())
        q[ROLL] = HEAD_ROLL0 + 0.28 * np.sin(TWO_PI * 1.0 * c.t)
        q[GRIP] = 0.45 + 0.3 * np.sin(TWO_PI * 3.0 * c.t)
        return q


class Sad(Behavior):
    """Low, drooping and slow, but still turned toward the person; gentle comforting nods and a
    sympathetic tilt; slowly leans a little toward them (engagement)."""

    name = "sad"
    max_speed = 1.0

    def target(self, c):
        q = lerp(POSES["upright"], POSES["low"], seg(c.t, 0.0, 2.2))  # slow slump
        q[LIFT] += 0.07 * seg(c.t, 2.5, 6.0)  # slowly lean a little toward the person
        # turned to them; the head stays a little heavy but keeps their face in the eye's view
        # (the robot reads the person's emotion through this camera)
        # (with the camera on top of the head the image is wider than tall, so the head aims fully at
        # the face and the droop is small: a face cut by the image border gives no emotion reading)
        q = look(q, c.gaze, weight=1.0, pitch_weight=1.0)
        q[WRIST] += 0.02 + 0.03 * np.sin(TWO_PI * 0.3 * c.t)  # slight droop + slow gentle nod
        q[ROLL] = HEAD_ROLL0 + 0.3 * seg(c.t, 0.5, 2.5)  # sympathetic tilt
        q[GRIP] = JAW_CLOSED
        return q


class Think(Behavior):
    """Head tilt, pause, jaw twitches. With a gaze target (e.g. the cup) it studies that object —
    the forethought cue before acting; otherwise it looks up and away."""

    name = "think"
    max_speed = 1.5

    def target(self, c):
        q = POSES["upright"].copy()
        tgt = c.gaze
        if tgt is None:
            base = c.person if c.person is not None else default_gaze_point()
            tgt = base + np.array([0.0, 0.3, 0.3])
        q = look(q, tgt)
        q[ROLL] = HEAD_ROLL0 + 0.45 * seg(c.t, 0.1, 0.7)
        q[GRIP] = JAW_RELAXED + (0.12 if (c.t % 0.9) < 0.12 else 0.0)  # little "hmm" twitches
        return q


class Forethought(Behavior):
    """Takayama et al. 2011, forethought: show the plan an instant before acting.

    Timing: the head turns toward the target first (look where you are about to act), then the
    body follows with engagement (a small lean toward the target) and confidence (a small rise),
    then a still pause, "deciding", before the functional action starts. params:
      lead     seconds of forethought (bigger decisions get more), default 1.5
      posture  starting posture (upright, doze), lean (0..1), rise (0..1)
    """

    name = "forethought"
    max_speed = 2.5

    def __init__(self, params=None):
        super().__init__(params)
        self.duration = float(self.params.get("lead", 1.5))

    def target(self, c):
        t, lead = c.t, self.duration
        base = POSES[self.params.get("posture", "upright")].copy()
        tgt = c.gaze if c.gaze is not None else default_gaze_point()
        s_head = seg(t, 0.0, 0.3 * lead)
        s_body = seg(t, 0.25 * lead, 0.7 * lead)
        body = base.copy()
        body[[LIFT, ELBOW]] = lerp(base, POSES["lean_in"], float(self.params.get("lean", 0.5)) * s_body)[[LIFT, ELBOW]]
        body[[LIFT, ELBOW]] = lerp(body, POSES["high"], float(self.params.get("rise", 0.25)) * s_body)[[LIFT, ELBOW]]
        full = look(body, tgt)
        q = body
        q[WRIST] = lerp(base[WRIST], full[WRIST], s_head)  # eyes lead ...
        q[PAN] = lerp(base[PAN], full[PAN], 0.65 * s_head + 0.35 * s_body)  # ... the body follows
        q[ROLL] = HEAD_ROLL0 + 0.15 * s_body
        q[GRIP] = lerp(JAW_RELAXED if base[GRIP] > 0 else JAW_CLOSED, JAW_CLOSED, seg(t, 0.6 * lead, 0.8 * lead))  # focus
        return q


class Reaction(Behavior):
    """Takayama et al. 2011, reaction to a task outcome, driven by a motivation to succeed.

    success: look at the result, rise tall at a lively pace (confidence up) with a small bounce
             and an open jaw, then turn to the person.
    failure: look at the result and freeze a beat ("oh"), small head shake, jaw shuts, then slump
             slowly (confidence down) with the head drooping; slow pace.
    The first look goes to the state's gaze target (e.g. the cup, or where the person was last
    seen); with params.then_look = person it turns to the person afterwards.
    """

    name = "reaction"
    max_speed = 2.6

    def __init__(self, params=None):
        super().__init__(params)
        self.outcome = self.params.get("outcome", "failure")
        self.duration = 2.4 if self.outcome == "success" else 3.6

    def _second_look(self, c):
        if self.params.get("then_look") == "person" and c.person is not None:
            return c.person
        return None

    def target(self, c):
        t = c.t
        first = c.gaze if c.gaze is not None else (c.person if c.person is not None else default_gaze_point())
        second = self._second_look(c)
        if self.outcome == "success":
            k = float(self.params.get("scale", 1.0))  # < 1: a smaller, content reaction
            q = lerp(POSES["upright"], POSES["high"], k * seg(t, 0.35, 0.9))
            bounce = k * np.sin(TWO_PI * 2.2 * t) * seg(t, 0.5, 0.8) * (1 - seg(t, 1.6, 2.2))
            q[LIFT] += 0.07 * bounce
            q[ELBOW] -= 0.05 * bounce
            qa, qb = look(q, first), look(q, second) if second is not None else None
            q = lerp(qa, qb, seg(t, 1.0, 1.7)) if qb is not None else qa
            q[GRIP] = lerp(JAW_RELAXED, JAW_OPEN, seg(t, 0.4, 0.8))
            q[ROLL] = HEAD_ROLL0 + 0.2 * np.sin(TWO_PI * 1.1 * t) * seg(t, 0.6, 1.0)
            return q
        q = POSES["upright"].copy()
        qa = look(q, first)
        q = qa
        shake = np.sin(TWO_PI * 2.2 * (t - 0.6)) * (seg(t, 0.6, 0.75) - seg(t, 1.35, 1.5))
        q[PAN] += 0.18 * shake
        q[GRIP] = JAW_OPEN * 0.6 * (1 - seg(t, 1.3, 1.5))  # "oh" ... then shut
        slump = lerp(q, POSES["low"], 0.65)
        slump[PAN] = q[PAN]
        q = lerp(q, slump, seg(t, 1.5, 3.4))
        q[WRIST] += 0.18 * seg(t, 1.5, 3.4)
        if second is not None:  # finally glance up at the person, head still heavy
            qs = look(q, second, weight=1.0, pitch_weight=0.3)
            q = lerp(q, qs, seg(t, 2.2, 3.2))
        return q


class Failure(Reaction):
    """Kept for compatibility: the failure reaction."""

    name = "failure"

    def __init__(self, params=None):
        super().__init__({"outcome": "failure", **(params or {})})


class Startle(Behavior):
    """Body first (surprise): abrupt recoil with jaw wide, frozen tremble, then relax to look."""

    name = "startle"
    duration = 1.8
    max_speed = 5.0

    def target(self, c):
        t = c.t
        q0 = POSES["upright"].copy()
        rec = POSES["recoil"].copy()
        q = lerp(q0, rec, seg(t, 0.0, 0.22))
        if 0.22 < t < 0.8:  # frozen, trembling (jerkiness)
            q[WRIST] += 0.025 * np.sin(TWO_PI * 13 * t)
            q[PAN] += 0.015 * np.sin(TWO_PI * 11 * t)
        q = lerp(q, POSES["upright"], seg(t, 0.8, 1.7))
        q = look(q, c.gaze, weight=seg(t, 0.5, 1.4))
        q[GRIP] = JAW_WIDE * (1 - seg(t, 0.8, 1.4)) + JAW_RELAXED * seg(t, 0.8, 1.4)
        return q


class Dance(Behavior):
    """Rhythmic sway and bob on the beat, head wiggle per bar, jaw snaps on each beat."""

    name = "dance"
    max_speed = 3.5

    def target(self, c):
        bpm = float(self.params.get("bpm", 112))
        beat = 60.0 / bpm
        ph = c.t / beat
        q = POSES["upright"].copy()
        q[PAN] = 0.35 * np.sin(TWO_PI * ph / 4.0)  # one side per 2 beats
        bob = np.abs(np.sin(np.pi * ph))  # up on every beat
        q[LIFT] += 0.10 * (0.5 - bob)
        q[ELBOW] -= 0.12 * (0.5 - bob)
        q[WRIST] += 0.12 * np.sin(TWO_PI * ph / 2.0)
        q[ROLL] = HEAD_ROLL0 + 0.35 * np.sin(TWO_PI * ph / 8.0)
        frac = ph % 1.0
        q[GRIP] = JAW_OPEN if frac < 0.25 else JAW_CLOSED  # snap on the beat
        return q


class Remind(Behavior):
    """Look at the person and 'talk' -> turn to the object, lean and point with the closed jaw,
    tap twice -> look back at the person and talk again."""

    name = "remind"
    duration = 6.5
    max_speed = 2.2

    def target(self, c):
        t = c.t
        obj = c.objects.get(self.params.get("target", "cup"))
        person = c.person if c.person is not None else default_gaze_point()
        talk = lambda: JAW_RELAXED + 0.25 * max(0.0, np.sin(TWO_PI * 4.0 * t))  # noqa: E731
        q_person = look(POSES["upright"].copy(), person)
        if obj is None:
            q = q_person
            q[GRIP] = talk()
            return q
        point = lerp(POSES["upright"], POSES["lean_in"], 1.0)
        q_obj = look(point, obj)
        w = seg(t, 1.3, 2.3) * (1 - seg(t, 4.3, 5.1))
        q = lerp(q_person, q_obj, w)
        if 2.6 < t < 3.9:  # two taps toward the object
            q[WRIST] += 0.12 * np.sin(TWO_PI * (t - 2.6) / 0.65) ** 2
        q[GRIP] = talk() if (t < 1.3 or t > 5.1) else JAW_CLOSED
        return q


class Glance(Behavior):
    """Quick look at the gaze target (usually the person) — an 'is this OK?' check."""

    name = "glance"
    duration = 1.2
    max_speed = 3.0

    def target(self, c):
        q = POSES["upright"].copy()
        q = look(q, c.gaze if c.gaze is not None else c.person)
        q[ROLL] = HEAD_ROLL0 + 0.15 * seg(c.t, 0.2, 0.6)
        q[GRIP] = JAW_RELAXED
        return q


class PickPlacePlaceholder(Behavior):
    """M1 placeholder until the real pick-and-place (M2): reaches toward the object, hovers, and
    reports 'failure' so the decision layer's failure/retry flow can be exercised."""

    name = "pick_place"
    duration = 3.0

    _q_hover: np.ndarray | None = None

    def target(self, c):
        obj = c.objects.get(self.params.get("object", "cup"))
        q = POSES["upright"].copy()
        if obj is None:
            return q
        if self._q_hover is None:
            hover = obj + np.array([0.0, 0.0, 0.12])
            self._q_hover, _ = K.pose_ik(q, hover, fwd_target=np.array([0.0, 0.0, -1.0]))
            self._q_hover[GRIP] = JAW_OPEN
        return lerp(q, self._q_hover, seg(c.t, 0.2, 1.6))

    _reported = False

    def done(self, c):
        if c.t >= self.duration and not self._reported:
            self._reported = True
            self.events.append("failure")
        return False


REGISTRY: dict[str, type[Behavior]] = {
    b.name: b
    for b in (Sleep, Wake, Listen, Happy, Sad, Think, Forethought, Reaction, Failure, Startle, Dance, Remind, Glance,
              PickPlacePlaceholder)
}


def make(name: str, params: dict[str, Any] | None = None) -> Behavior:
    if name not in REGISTRY:
        raise KeyError(f"unknown behaviour {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](params)

# Task behaviours live in their own modules (imported last: they build on the helpers above).
from .offer_cup import OfferCup  # noqa: E402

REGISTRY[OfferCup.name] = OfferCup
