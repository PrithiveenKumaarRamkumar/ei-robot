"""Physical SO-101 via LeRobot — NOT IMPLEMENTED YET (later milestone).

Plan, so the motion layer stays unchanged:
  * Implement RobotIO.read_joints / send_joint_targets on top of LeRobot's SO-101 follower
    (feetech bus), converting between LeRobot's calibrated joint units and the radians /
    zero offsets / signs of the ``so101_new_calib`` model used in buddy/motion/kinematics.py.
    Verify each joint's sign and zero on the real arm, one joint at a time, before running
    behaviours.
  * Run the BehaviorPlayer with ``speed_scale`` well below 1.0 at first.
  * Never reuse simulator-only settings here: no gravity-off, no SO101_HIGH_PD_CFG gains;
    keep the servos' own limits and torque settings.
  * Add a software e-stop (key) that holds the current position and disables torque.
"""

from __future__ import annotations

import numpy as np


class LeRobotSO101:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Real-arm adapter comes after M4; see the module docstring.")

    def read_joints(self) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def send_joint_targets(self, q: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError
