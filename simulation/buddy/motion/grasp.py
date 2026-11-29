"""Cup grasp geometry and IK for the SO-101 gripper (pure numpy, simulator-free).

Side grasp: the head (gripper) is roughly horizontal and rolled so the jaws close sideways
(closing axis = gripper x, horizontal) with the wrist camera on top (gripper +y up). The cup
stays upright in the jaws, and when the arm holds it out the head naturally faces the person.

Gripper-frame jaw geometry (from the USD collision boxes):
  fixed jaw   on the gripper -x side; its inner face is at x ~ -0.004 (TCP sits on it)
  moving jaw  swings toward +x; tip gap ~5 cm at q_grip 0.6, ~7 cm at 1.0
  CUP_LOCAL   where the cup axis should be in the gripper frame at grasp: just clear of the fixed
              jaw (cup radius 2.2 cm), 2.3 cm in from the jaw tips
"""

from __future__ import annotations

import numpy as np

from . import kinematics as K

CUP_LOCAL = np.array([0.022, -0.0002, -0.075])
GRIP_OPEN = 1.0  # rad, approach opening (~7 cm)
GRIP_SQUEEZE = -0.15  # rad, commanded when closing on the cup (blocked by it at ~0.45)
GRIP_HOLDING_MIN = 0.15  # rad: measured opening above this while squeezing = holding the cup (empty closes to ~-0.15)
GRIP_HOLDING_MAX = 0.75  # rad: above this the jaw didn't close on anything sensible


def _frame(q):
    T = K.fk_bodies(q)["gripper"]
    return T[:3, :3], T[:3, 3]


def point_and_axes(q, local=None):
    local = CUP_LOCAL if local is None else local
    R, p = _frame(q)
    return p + R @ local, -R[:, 2], R[:, 1]  # point, forward (-z), up (+y)


def grasp_ik(
    target: np.ndarray,
    q0: np.ndarray,
    local: np.ndarray | None = None,
    pitch: float = 0.0,  # rad, forward-axis elevation (0 = horizontal, + = up)
    iters: int = 200,
    tol: float = 1e-4,
) -> tuple[np.ndarray, float]:
    """Joints putting gripper-local point `local` at `target`, forward axis at `pitch`, camera up.

    5 constraints for 5 arm joints: position (3), forward elevation (1), gripper x horizontal (1).
    Levenberg-Marquardt with a few seeds; returns (q, position error [m]).
    """
    target = np.asarray(target, float)
    local = CUP_LOCAL if local is None else np.asarray(local, float)
    sz = np.sin(pitch)

    def residual(q):
        p, fwd, up = point_and_axes(q, local)
        R, _ = _frame(q)
        return np.concatenate([p - target, [0.3 * (fwd[2] - sz), 0.3 * R[2, 0]]])

    def solve(qs):
        q = K.clamp(np.asarray(qs, float).copy())
        lam = 1e-3
        r = residual(q)
        for _ in range(iters):
            J = np.zeros((5, 5))
            for j in range(5):
                dq = np.zeros(6)
                dq[j] = 1e-5
                J[:, j] = (residual(q + dq) - r) / 1e-5
            step = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ r)
            qn = q.copy()
            qn[:5] += step
            qn = K.clamp(qn)
            rn = residual(qn)
            if rn @ rn < r @ r:
                q, r, lam = qn, rn, max(1e-6, lam * 0.3)
            else:
                lam *= 10
            if np.linalg.norm(r[:3]) < tol and abs(r[3]) < 1e-3 and abs(r[4]) < 1e-3:
                break
        return q, r

    pan = np.arctan2(target[1], target[0])
    seeds = [q0]
    for roll in (1.57, -1.57):
        for lift, elbow, wrist in ((-0.3, 0.9, 0.9), (0.0, 0.6, 1.0), (-0.6, 1.2, 0.6), (0.3, 0.2, 1.2)):
            seeds.append(np.array([pan, lift, elbow, wrist, roll, q0[5]]))
    best = None
    for s in seeds:
        q, r = solve(s)
        _, _, up = point_and_axes(q, local)
        if up[2] < 0.5 * np.cos(pitch) - 1e-3:  # camera on top (any up is fine for a top-down grasp)
            continue
        cost = r @ r + 1e-4 * np.sum((q[:5] - q0[:5]) ** 2)
        if best is None or cost < best[0]:
            best = (cost, q, float(np.linalg.norm(r[:3])))
    if best is None:
        return K.clamp(np.asarray(q0, float).copy()), 1e9
    return best[1], best[2]


def clearance(q, desk_z: float = 0.0) -> dict:
    """Rough safety check: lowest head point above the desk, and head distance from the base column."""
    R, p = _frame(q)
    pts = [p + R @ v for v in ((0, 0, 0), K.TCP_LOCAL, K.CAM_LOCAL, (0.04, 0.0, -0.06), (-0.012, 0.0, -0.1), (0.0077, -0.02, -0.0234))]
    pts = np.array(pts)
    in_base = [(x < 0.075 and abs(y) < 0.07 and z < 0.13) for x, y, z in pts]
    return {"min_z": float(pts[:, 2].min() - desk_z), "hits_base": bool(any(in_base))}
