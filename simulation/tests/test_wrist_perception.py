"""Wrist-camera perception without the simulator: analytic sphere masks -> head position, tracking."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.perception.wrist_cam import HEAD_RADIUS, Pinhole, WristPerception, detect_from_mask, project, sphere_mask  # noqa: E402

CAM = Pinhole(320, 240, 207.7, 207.7, 160.0, 120.0)


def cam_pose(q):
    T = K.fk_bodies(q)["gripper"]
    return T[:3, :3], T[:3, 3] + T[:3, :3] @ K.CAM_LOCAL


def render_mask(head, R, p):
    """Ray-sphere test per pixel (OpenGL camera: x right, y up, -z forward; v down)."""
    u, v = np.meshgrid(np.arange(CAM.w) + 0.5, np.arange(CAM.h) + 0.5)
    rays = np.stack([(u - CAM.cx) / CAM.fx, -(v - CAM.cy) / CAM.fy, -np.ones_like(u)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    c = R.T @ (np.asarray(head) - p)  # sphere centre in camera frame
    b = rays @ c
    disc = b * b - (c @ c - HEAD_RADIUS**2)
    return (disc > 0) & (b > 0)


def test_backprojection():
    for q in (POSES["upright"], POSES["doze"]):
        R, p = cam_pose(q)
        for head in ([0.65, 0.10, 0.42], [1.2, 0.3, 0.45], [1.7, 0.45, 0.45], [0.6, -0.2, 0.35]):
            m = render_mask(head, R, p)
            det = detect_from_mask(m)
            if det is None:
                continue
            wp = WristPerception(CAM)
            msg = wp.update(0.0, det, R, p)
            err = np.linalg.norm(np.array(msg.head_pos) - head)
            dist = np.linalg.norm(np.array(head) - p)
            assert err < 0.06 * dist + 0.01, (q, head, err)
    print("backprojection ok")


def test_doze_sees_approach():
    R, p = cam_pose(POSES["doze"])
    for head in ([1.70, 0.45, 0.45], [1.2, 0.3, 0.44], [0.9, 0.2, 0.43]):
        assert detect_from_mask(render_mask(head, R, p)) is not None, head
    print("doze pose sees the approach ok")


def test_permanence_and_intent():
    wp = WristPerception(CAM)
    Ru, pu = cam_pose(POSES["upright"])
    t = 0.0
    # walk up from 1.7 m to 0.65 m in 6 s, seen all the way
    for k in range(90):
        t = k / 15
        x = 1.7 - (1.05 * min(1.0, t / 6))
        head = [x, 0.1, 0.43]
        msg = wp.update(t, detect_from_mask(render_mask(head, Ru, pu)), Ru, pu)
    assert msg.present and msg.intent > 0.6, msg.intent
    # camera looks away (at the cup): no detection, but person remembered
    q_cup = K.gaze_ik(POSES["upright"], np.array([0.22, -0.17, 0.03]))
    Rc, pc = cam_pose(q_cup)
    for k in range(30):
        t += 1 / 15
        msg = wp.update(t, detect_from_mask(render_mask([0.65, 0.1, 0.43], Rc, pc)), Rc, pc)
    assert msg.present, "forgot a person it merely looked away from"
    # looks back, person is gone: absent after miss_time
    for k in range(15):
        t += 1 / 15
        msg = wp.update(t, None, Ru, pu)
    assert not msg.present, "kept a person the camera can see is gone"
    print("object permanence + intent ok")




def test_clipped_head_keeps_person():
    """A head cut by the image border (bad estimate) must not make the person 'disappear'."""
    from buddy.perception.wrist_cam import Detection
    wp = WristPerception(CAM)
    R, p = cam_pose(POSES["upright"])
    head = [0.65, 0.1, 0.42]
    t = 0.0
    for k in range(10):
        t = k / 15
        wp.update(t, detect_from_mask(sphere_mask(head, CAM, R, p)), R, p)
    # now only a sliver at the border, giving a far-off estimate
    pr = project(np.array(head), CAM, R, p)
    for k in range(30):
        t += 1 / 15
        bad = Detection(u=CAM.w - 2.0, v=pr[1], r=3.0, area=30, clipped=True, edge=None)
        msg = wp.update(t, bad, R, p)
    assert msg.present and np.linalg.norm(np.array(msg.head_pos) - head) < 0.03, msg.head_pos
    print("clipped head keeps the person ok")


if __name__ == "__main__":
    test_backprojection()
    test_doze_sees_approach()
    test_permanence_and_intent()
    test_clipped_head_keeps_person()
