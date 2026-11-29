"""Person perception from the robot's own wrist camera (the head's eye). Pure numpy.

Pipeline (same on the sim and, later, the real arm):

    face detector (bbox in the wrist image)          sim: semantic mask of the head sphere
         │                                           real: YOLOv8-pose / face box (M3)
         ▼
    back-projection: pixel + apparent size → 3-D head position, using the camera pose from the
    arm's joint angles (forward kinematics), i.e. the robot knows where its eye is looking
         ▼
    tracker with object permanence + rule-based intent → PerceptionMsg (the usual message)

Object permanence: if the person was seen and the camera now points somewhere else (looking at
the cup, dancing, recoiling), the person is still assumed to be where they were last seen — the
camera has no evidence either way. The person is only declared gone when the camera looks at the
place where they were and doesn't find them (or after ``memory`` seconds unseen).

Face attributes (emotion, facing) need a real face. In the sim the head is a sphere, so they are
supplied by the scripted person, but only while the face is visible to the wrist camera and large
enough for a face classifier; when it isn't, the last estimate is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..messages import PerceptionMsg, neutral_emotions
from .intent import RuleIntent

HEAD_RADIUS = 0.085  # m, the person's head (sphere in the sim; ~ half a face width for a real face box)


@dataclass
class Pinhole:
    w: int
    h: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_matrix(cls, K: np.ndarray, w: int, h: int) -> Pinhole:
        K = np.asarray(K, float)
        return cls(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])


@dataclass
class Detection:
    u: float  # head centre, pixels (x right)
    v: float  # head centre, pixels (y down)
    r: float  # apparent head radius, pixels
    area: int  # pixel count
    clipped: bool  # touches the image border
    edge: np.ndarray | None = None  # (N, 2) outline pixels (u, v), image-border pixels excluded


def detect_from_mask(mask: np.ndarray, min_area: int = 25) -> Detection | None:
    """Head detection from a binary mask (sim: semantic segmentation of the head)."""
    ys, xs = np.nonzero(mask)
    if xs.size < min_area:
        return None
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    r = max(x1 - x0, y1 - y0) / 2.0
    cx_l, cy_l = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    # if the head is cut by the border, recover the centre from the uncut side
    if x0 == 0 and x1 < w:
        cx_l = x1 - r
    elif x1 == w and x0 > 0:
        cx_l = x0 + r
    if y0 == 0 and y1 < h:
        cy_l = y1 - r
    elif y1 == h and y0 > 0:
        cy_l = y0 + r
    clipped = x0 == 0 or y0 == 0 or x1 == w or y1 == h
    # outline: mask pixels with a non-mask 4-neighbour, not on the image border
    inner = mask.copy()
    inner[1:, :] &= mask[:-1, :]
    inner[:-1, :] &= mask[1:, :]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    ey, ex = np.nonzero(mask & ~inner)
    keep = (ex > 0) & (ey > 0) & (ex < w - 1) & (ey < h - 1)
    edge = np.stack([ex[keep] + 0.5, ey[keep] + 0.5], 1) if keep.sum() >= 8 else None
    return Detection(cx_l, cy_l, r, int(xs.size), bool(clipped), edge)


def detect_from_bbox(x0: float, y0: float, x1: float, y1: float, img_w: int, img_h: int) -> Detection:
    """Head detection from a detector's face/head box (real camera, M3)."""
    r = max(x1 - x0, y1 - y0) / 2.0
    clipped = x0 <= 0 or y0 <= 0 or x1 >= img_w or y1 >= img_h
    return Detection((x0 + x1) / 2.0, (y0 + y1) / 2.0, r, int((x1 - x0) * (y1 - y0)), clipped)


def backproject(det: Detection, cam: Pinhole, R_cam: np.ndarray, p_cam: np.ndarray, radius: float = HEAD_RADIUS) -> np.ndarray:
    """Head centre in the buddy frame. Camera axes (OpenGL): x right, y up, looks along -z.

    R_cam, p_cam: camera orientation/position in the buddy frame (from forward kinematics).
    Distance from apparent size: a sphere of radius R at distance d subtends sin(a) = R / d.
    """
    ray = None
    if det.edge is not None:
        # the outline rays of a sphere form a cone: r_i . c = cos(a). Solve r_i . w = 1 (least
        # squares) -> c = w / |w|, cos(a) = 1 / |w|. Exact for off-axis heads, works on a partial outline.
        rays = np.stack([(det.edge[:, 0] - cam.cx) / cam.fx, -(det.edge[:, 1] - cam.cy) / cam.fy,
                         -np.ones(len(det.edge))], 1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        w, *_ = np.linalg.lstsq(rays, np.ones(len(rays)), rcond=None)
        nw = float(np.linalg.norm(w))
        if nw > 1.0 and w[2] < 0:
            ray, sin_a = w / nw, math.sqrt(max(1e-12, 1.0 - 1.0 / nw**2))
    if ray is None:  # detector box only
        ray = np.array([(det.u - cam.cx) / cam.fx, -(det.v - cam.cy) / cam.fy, -1.0])
        ray /= np.linalg.norm(ray)
        sin_a = math.sin(math.atan(det.r / cam.fx))
    d = radius / max(1e-6, sin_a)
    return p_cam + R_cam @ (ray * d)


def project(p: np.ndarray, cam: Pinhole, R_cam: np.ndarray, p_cam: np.ndarray) -> tuple[float, float, float] | None:
    """Buddy-frame point -> (u, v, depth) or None if behind the camera."""
    pc = R_cam.T @ (np.asarray(p, float) - p_cam)
    if pc[2] >= -1e-3:
        return None
    z = -pc[2]
    return cam.cx + cam.fx * pc[0] / z, cam.cy - cam.fy * pc[1] / z, z


class WristPerception:
    """Detections from the wrist camera -> PerceptionMsg, with object permanence and rule intent."""

    def __init__(
        self,
        cam: Pinhole,
        miss_time: float = 0.6,  # s of looking at the person's spot without seeing them -> gone
        memory: float = 120.0,  # s an unseen-but-not-disproved person is remembered (absence is proven by looking)
        emotion_min_r: float = 7.0,  # px: face radius needed for an emotion estimate (~1.4 m)
        gate: float = 0.35,  # m: reject jumps larger than this between consecutive detections
    ):
        self.cam = cam
        self.miss_time = miss_time
        self.memory = memory
        self.emotion_min_r = emotion_min_r
        self.gate = gate
        self.intent = RuleIntent()
        self.head: np.ndarray | None = None
        self.last_seen = -1e9
        self.miss_since: float | None = None
        self.emotions = neutral_emotions()
        self.in_view = False  # seen in the latest frame
        self.n_seen = 0

    def hint(self, t: float, pos) -> None:
        """Another observer (IRO) reports a person at `pos`: remember them there (not in view) until
        the wrist camera confirms them, or looks at that spot and finds nobody."""
        if self.head is None:
            self.head = np.asarray(pos, float).copy()
            self.last_seen = t
            self.miss_since = None

    def reset(self) -> None:
        self.head = None
        self.miss_since = None
        self.emotions = neutral_emotions()
        self.intent.reset()

    def update(
        self,
        t: float,
        det: Detection | None,
        R_cam: np.ndarray,
        p_cam: np.ndarray,
        face: dict | None = None,  # {"emotions": {...}} from a face classifier (sim: scripted person)
    ) -> PerceptionMsg:
        pos = backproject(det, self.cam, R_cam, p_cam) if det is not None else None
        if pos is not None and det.clipped and self.head is not None:
            # a head cut by the image border gives a poor estimate: the person IS there (seen),
            # but don't move the track with it (slivers at the edge made the track drift)
            self.last_seen = t
            self.miss_since = None
            pos = None
            self.in_view = True
            p = self.intent.update(t, None)
            return PerceptionMsg(present=True, intent=p, emotions=dict(self.emotions), in_view=True,
                                 head_pos=[float(v) for v in self.head], t=t, source="wrist_cam").validate()
        self.in_view = pos is not None
        if pos is not None:
            self.head = pos if self.head is None else 0.5 * self.head + 0.5 * pos
            self.last_seen = t
            self.miss_since = None
            self.n_seen += 1
            if face is not None and det.r >= self.emotion_min_r and not det.clipped:
                self.emotions = dict(face.get("emotions", self.emotions))
        elif self.head is not None:
            # not seen: is the last known spot inside the image (so absence is real evidence)?
            pr = project(self.head, self.cam, R_cam, p_cam)
            m = 0.12
            looking = pr is not None and m * self.cam.w < pr[0] < (1 - m) * self.cam.w and m * self.cam.h < pr[1] < (1 - m) * self.cam.h
            if looking:
                self.miss_since = t if self.miss_since is None else self.miss_since
                if t - self.miss_since > self.miss_time:
                    self.reset()
            else:
                self.miss_since = None
            if self.head is not None and t - self.last_seen > self.memory:
                self.reset()

        if self.head is None:
            p = self.intent.update(t, None)
            return PerceptionMsg(present=False, intent=p, t=t, source="wrist_cam").validate()
        p = self.intent.update(t, self.head if self.in_view else None)
        return PerceptionMsg(
            present=True, intent=p, emotions=dict(self.emotions), head_pos=[float(v) for v in self.head], t=t, source="wrist_cam",
            in_view=self.in_view,
        ).validate()


def sphere_mask(center, cam: Pinhole, R_cam: np.ndarray, p_cam: np.ndarray, radius: float = HEAD_RADIUS) -> np.ndarray:
    """Analytic image mask of a sphere (for tests and the simulator-free dry run)."""
    u, v = np.meshgrid(np.arange(cam.w) + 0.5, np.arange(cam.h) + 0.5)
    rays = np.stack([(u - cam.cx) / cam.fx, -(v - cam.cy) / cam.fy, -np.ones_like(u)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    c = R_cam.T @ (np.asarray(center, float) - p_cam)
    b = rays @ c
    return (b * b - (c @ c - radius**2) > 0) & (b > 0)
