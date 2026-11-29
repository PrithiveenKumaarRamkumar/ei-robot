"""Kinematics checks (no simulator). Run: python tests/test_kinematics.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buddy.motion import kinematics as K  # noqa: E402

# Body origins at q = 0 in the USD base frame (from UsdGeom.XformCache on so101_new_calib.usda).
USD_Q0 = {
    "shoulder": (0.0208, -0.0231, 0.0949),
    "upper_arm": (0.0025, -0.0535, 0.1491),
    "lower_arm": (0.0025, -0.0815, 0.2617),
    "wrist": (0.0025, -0.2164, 0.2669),
    "gripper": (0.0206, -0.2775, 0.2669),
    "moving_jaw_so101_v1": (0.0394, -0.3009, 0.2871),
}
USD_GRIPPERFRAME_Q0 = (0.0204, -0.3756, 0.259)


def test_fk_matches_usd_at_zero():
    bodies = K.fk_bodies(np.zeros(6), base=np.eye(4))
    for name, p in USD_Q0.items():
        err = np.linalg.norm(bodies[name][:3, 3] - np.array(p))
        assert err < 2e-3, f"{name}: {bodies[name][:3, 3]} vs {p} (err {err:.4f})"
    hp = K.head_pose(np.zeros(6), base=np.eye(4))
    assert np.linalg.norm(hp.tcp - np.array(USD_GRIPPERFRAME_Q0)) < 2e-3, hp.tcp


def test_buddy_frame_faces_x():
    hp = K.head_pose(np.zeros(6))
    assert hp.tcp[0] > 0.3 and abs(hp.tcp[1]) < 0.05, hp.tcp  # arm straight out along +x
    assert hp.fwd[0] > 0.95, hp.fwd


def test_gaze_ik_points_at_target():
    q0 = np.array([0.0, -1.0, 1.2, 0.3, 0.0, 0.3])
    for tgt in ([0.6, 0.2, 0.4], [0.5, -0.3, 0.25], [0.4, 0.0, 0.6]):
        q = K.gaze_ik(q0, np.array(tgt))
        hp = K.head_pose(q)
        d = np.array(tgt) - hp.cam
        cosang = d @ hp.fwd / np.linalg.norm(d)
        assert cosang > 0.995, (tgt, cosang)


def test_pose_ik_reaches_desk_point():
    q0 = np.array([0.0, -0.5, 0.8, 0.8, 0.0, 0.3])
    tgt = np.array([0.22, 0.08, 0.06])
    q, err = K.pose_ik(q0, tgt, fwd_target=np.array([0.0, 0.0, -1.0]))
    assert err < 3e-3, err


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
