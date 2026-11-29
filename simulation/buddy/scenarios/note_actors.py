"""Poses for the scripted actors of the "forgotten note" scenario (pure numpy, buddy frame).

Seated person: head + torso, a right arm solved with 2-link IK toward a hand target (elbow out
and down), an optional forward lean. The person faces -x (toward the arm); their right is +y.
IRO: body (x, y, yaw, bounce), head (turn relative to the body, lift = small rise + tilt up),
and which eye overlay is shown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

UPPER_ARM, FOREARM_TO_HAND = 0.28, 0.30  # m (forearm 0.26 + hand centre 0.04)
HAND_ON_NOTE = (0.022, 0.0, 0.052)  # hand centre relative to the note centre (toward the person, up): pinches its top edge
SHOULDER_FROM_HEAD = np.array([0.02, 0.19, -0.13])
TORSO_FROM_HEAD = np.array([0.06, 0.0, -0.40])
IRO_BODY_TOP = 0.20  # m (35 cm IRO; head frame origin above the floor; the v2 model sets 0.205)


def quat_from_z_to(v) -> tuple[float, float, float, float]:
    """(x, y, z, w) rotating +z onto v."""
    v = np.asarray(v, float)
    v = v / max(1e-9, np.linalg.norm(v))
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, v))
    if c < -0.999999:
        return (1.0, 0.0, 0.0, 0.0)
    ax = np.cross(z, v)
    s = math.sqrt((1 + c) * 2)
    return (ax[0] / s, ax[1] / s, ax[2] / s, s / 2)


def quat_yaw_pitch(yaw: float, pitch: float = 0.0) -> tuple[float, float, float, float]:
    """(x, y, z, w) for yaw about z then pitch about the rotated y (positive pitch tilts +x up)."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(-pitch / 2), math.sin(-pitch / 2)
    # q = q_yaw * q_pitch
    return (-sy * sp, cy * sp, sy * cp, cy * cp)


def capsule_pose(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a + b) / 2, quat_from_z_to(b - a)


@dataclass
class PersonPose:
    head: np.ndarray
    torso: np.ndarray
    shoulder: np.ndarray
    elbow: np.ndarray
    hand: np.ndarray


def person_pose(head_rest, hand_target, lean: float = 0.0, head_turn=(0.0, 0.0, 0.0)) -> PersonPose:
    """lean: m forward (-x) of head/shoulders; head_turn: small extra offset of the head (looking)."""
    head = np.asarray(head_rest, float) + np.array([-lean, 0.0, -0.3 * lean]) + np.asarray(head_turn, float)
    torso = np.asarray(head_rest, float) + TORSO_FROM_HEAD + np.array([-0.5 * lean, 0.0, 0.0])
    sh = np.asarray(head_rest, float) + SHOULDER_FROM_HEAD + np.array([-lean, 0.0, -0.3 * lean])
    h = np.asarray(hand_target, float)
    d_vec = h - sh
    d = float(np.linalg.norm(d_vec))
    L1, L2 = UPPER_ARM, FOREARM_TO_HAND
    d_c = min(max(d, abs(L1 - L2) + 1e-3), L1 + L2 - 1e-3)
    u = d_vec / max(1e-9, d)
    hand = sh + u * d_c  # unreachable targets: the hand stops at full stretch toward them
    pole = np.array([0.0, 0.6, -1.0])  # elbow out (to the right) and down
    v = pole - np.dot(pole, u) * u
    v /= max(1e-9, np.linalg.norm(v))
    a = (L1 ** 2 - L2 ** 2 + d_c ** 2) / (2 * d_c)
    hh = math.sqrt(max(0.0, L1 ** 2 - a ** 2))
    elbow = sh + a * u + hh * v
    return PersonPose(head, torso, sh, elbow, hand)


@dataclass
class IroPose:
    x: float
    y: float
    yaw: float
    head_yaw: float = 0.0  # relative to the body
    head_lift: float = 0.0  # 0..1: up to 1.5 cm rise and 10 deg tilt up
    bounce: float = 0.0  # m, body hop
    expr: str = "half"  # open, half, happy, think
    extra: dict = field(default_factory=dict)
    head_base: float = IRO_BODY_TOP
    lift_rise: float = 0.015

    def body(self, floor_z: float):
        return np.array([self.x, self.y, floor_z + self.bounce]), quat_yaw_pitch(self.yaw)

    def head(self, floor_z: float):
        p = np.array([self.x, self.y, floor_z + self.bounce + self.head_base + self.lift_rise * self.head_lift])
        return p, quat_yaw_pitch(self.yaw + self.head_yaw, math.radians(10.0) * self.head_lift)
