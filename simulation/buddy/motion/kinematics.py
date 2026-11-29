"""SO-101 forward/inverse kinematics, pure numpy.

Joint frames are copied from the Isaac 6.2 asset ``so101_new_calib.usda`` (physics:localPos0 /
localRot0 of each revolute joint; localPos1 = 0, localRot1 = identity, rotation about local Z).

Frames
------
* base frame: the USD base body. At q = 0 the arm points along base -Y.
* buddy frame: origin at the base, x forward (toward the user), y left, z up. The base is mounted
  rotated +90 deg about z inside the buddy frame, so base -Y -> buddy +x.
All public functions take / return buddy-frame quantities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_JOINTS = ARM_JOINTS + ("gripper",)

# Soft position limits [rad] (USD limits x 0.98, as reported by Isaac Lab).
LIMITS = np.array(
    [
        [-1.920, 1.920],
        [-1.745, 1.745],
        [-1.690, 1.690],
        [-1.658, 1.658],
        [-2.744, 2.841],
        [-0.175, 1.745],
    ]
)


def quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _tf(pos, quat_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(*quat_wxyz)
    T[:3, 3] = pos
    return T


def _rz(q: float) -> np.ndarray:
    c, s = np.cos(q), np.sin(q)
    T = np.eye(4)
    T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, -s, s, c
    return T


# (child body, parent->joint-frame transform) in chain order.
_JOINT_FRAMES = [
    ("shoulder", _tf((0.0207909, -0.0230745, 0.0948817), (8.963205e-7, -0.7071055, -0.7071081, 8.9632374e-7))),
    ("upper_arm", _tf((-0.0303992, -0.0182778, -0.0542), (0.4999982, -0.5, -0.5, -0.50000185))),
    ("lower_arm", _tf((-0.11257, -0.028, 0.0), (0.7071055, 0.0, 0.0, 0.7071081))),
    ("wrist", _tf((-0.1349, 0.0052, 0.0), (0.7071055, 0.0, 0.0, -0.7071081))),
    ("gripper", _tf((0.0, -0.0611, 0.0181), (8.631542e-7, 9.2948994e-7, 0.7071081, 0.7071055))),
]
_JAW_FRAME = _tf((0.0202, 0.0188, -0.0234), (0.7071055, 0.7071081, 0.0, 0.0))

# Points / axes in the gripper body frame.
TCP_LOCAL = np.array([-0.0079, -0.00022, -0.09813])  # USD "gripperframe": between the jaw tips
CAM_LOCAL = np.array([-0.00189, 0.05226, -0.05853])  # wrist camera "wowrobo_2MP_camera"
HEAD_FWD_LOCAL = np.array([0.0, 0.0, -1.0])  # head / camera forward = wrist_roll axis
HEAD_UP_LOCAL = np.array([0.0, 1.0, 0.0])  # camera image "up"

# base frame -> buddy frame: rotate +90 deg about z (base -Y becomes buddy +x).
BASE_IN_BUDDY = _rz(np.pi / 2)


@dataclass
class HeadPose:
    cam: np.ndarray  # camera position (buddy frame)
    fwd: np.ndarray  # unit forward (gaze) direction
    up: np.ndarray  # unit image-up direction
    tcp: np.ndarray  # jaw-tip point


def fk_bodies(q: np.ndarray, base: np.ndarray = BASE_IN_BUDDY) -> dict[str, np.ndarray]:
    """4x4 world transforms of every body for arm joints q[0:5] (+ optional gripper q[5])."""
    T = base.copy()
    out = {"base": T.copy()}
    for (name, J), qi in zip(_JOINT_FRAMES, q[:5]):
        T = T @ J @ _rz(qi)
        out[name] = T.copy()
    grip = q[5] if len(q) > 5 else 0.0
    out["moving_jaw_so101_v1"] = out["gripper"] @ _JAW_FRAME @ _rz(grip)
    return out


def head_pose(q: np.ndarray, base: np.ndarray = BASE_IN_BUDDY) -> HeadPose:
    T = base.copy()
    for (_, J), qi in zip(_JOINT_FRAMES, q[:5]):
        T = T @ J @ _rz(qi)
    R, p = T[:3, :3], T[:3, 3]
    return HeadPose(cam=p + R @ CAM_LOCAL, fwd=R @ HEAD_FWD_LOCAL, up=R @ HEAD_UP_LOCAL, tcp=p + R @ TCP_LOCAL)


def clamp(q: np.ndarray, margin: float = 0.02) -> np.ndarray:
    lim = LIMITS[: len(q)]
    return np.clip(q, lim[:, 0] + margin, lim[:, 1] - margin)


def gaze_ik(q: np.ndarray, target: np.ndarray, joints=(0, 3), iters: int = 12, damping: float = 1e-3) -> np.ndarray:
    """Adjust the given joints (default shoulder_pan, wrist_flex) so the camera looks at ``target``.

    Damped least squares on the error between the forward axis and the direction to the target.
    Other joints keep their values (the posture is chosen by the behaviour).
    """
    q = np.array(q, dtype=float)
    idx = list(joints)
    eps = 1e-4
    for _ in range(iters):
        hp = head_pose(q)
        d = target - hp.cam
        dn = np.linalg.norm(d)
        if dn < 1e-6:
            break
        e = d / dn - hp.fwd
        if np.linalg.norm(e) < 1e-4:
            break
        J = np.zeros((3, len(idx)))
        for k, j in enumerate(idx):
            qp = q.copy()
            qp[j] += eps
            hp2 = head_pose(qp)
            d2 = target - hp2.cam
            e2 = d2 / np.linalg.norm(d2) - hp2.fwd
            J[:, k] = (e2 - e) / eps
        dq = -np.linalg.solve(J.T @ J + damping * np.eye(len(idx)), J.T @ e)
        q[idx] += np.clip(dq, -0.5, 0.5)
        q = clamp(q)
    return q


IK_SEEDS = (
    (0.0, -0.5, 0.8, 0.8),
    (0.0, 0.3, 0.3, 1.2),
    (0.0, -0.2, 1.2, 1.0),
    (0.0, 0.6, -0.3, 1.4),
)


def pose_ik(
    q0: np.ndarray,
    tcp_target: np.ndarray,
    fwd_target: np.ndarray | None = None,
    posture: np.ndarray | None = None,
    iters: int = 150,
    w_dir: float = 0.15,
    w_posture: float = 1e-6,
    tol: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Position (+ optional head-forward direction) IK for the 5 arm joints, multi-start.

    Tries ``q0`` first, then fixed seeds (pan aimed at the target); returns the best (q, position
    error in metres). wrist_roll and the gripper keep their values from ``q0``.
    """
    q0 = np.asarray(q0, dtype=float)
    q, err = _pose_ik_once(q0, tcp_target, fwd_target, posture, iters, w_dir, w_posture, tol)
    if err < tol * 2:
        return q, err
    pan = np.arctan2(tcp_target[1], tcp_target[0])
    for s in IK_SEEDS:
        seed = q0.copy()
        seed[:4] = s
        seed[0] = pan
        qs, es = _pose_ik_once(seed, tcp_target, fwd_target, posture, iters, w_dir, w_posture, tol)
        if es < err:
            q, err = qs, es
    return q, err


def _pose_ik_once(q0, tcp_target, fwd_target, posture, iters, w_dir, w_posture, tol):
    q = np.array(q0, dtype=float)
    idx = [0, 1, 2, 3]
    posture = q.copy() if posture is None else np.asarray(posture, dtype=float)
    eps = 1e-5

    def residual(qq):
        hp = head_pose(qq)
        r = [hp.tcp - tcp_target]
        if fwd_target is not None:
            r.append(w_dir * (hp.fwd - fwd_target))
        return np.concatenate(r)

    def cost(qq):
        r = residual(qq)
        return r @ r + w_posture * np.sum((qq[idx] - posture[idx]) ** 2), r

    lam = 1e-2
    c, r = cost(q)
    for _ in range(iters):
        if np.linalg.norm(r[:3]) < tol and (fwd_target is None or np.linalg.norm(r[3:]) < 0.02 * w_dir):
            break
        J = np.zeros((len(r), len(idx)))
        for k, j in enumerate(idx):
            qp = q.copy()
            qp[j] += eps
            J[:, k] = (residual(qp) - r) / eps
        A = J.T @ J + w_posture * np.eye(len(idx))
        g = J.T @ r + w_posture * (q[idx] - posture[idx])
        # Levenberg-Marquardt: shrink damping on success, grow on failure.
        for _ in range(8):
            step = np.clip(np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g), -0.3, 0.3)
            qn = q.copy()
            qn[idx] -= step
            qn = clamp(qn)
            cn, rn = cost(qn)
            if cn < c:
                q, c, r, lam = qn, cn, rn, max(lam * 0.3, 1e-7)
                break
            lam *= 10.0
        else:
            break
    return q, float(np.linalg.norm(head_pose(q).tcp - tcp_target))
