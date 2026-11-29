"""RobotIO: the only thing the motion layer needs from a robot.

Joint vectors are always radians in the order of ``kinematics.ALL_JOINTS``:
[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper], in the conventions
of the ``so101_new_calib`` model (see buddy/motion/kinematics.py).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class RobotIO(Protocol):
    def read_joints(self) -> np.ndarray:
        """Measured joint positions [rad], shape (6,)."""
        ...

    def send_joint_targets(self, q: np.ndarray) -> None:
        """Position targets [rad], shape (6,). Already clamped and rate-limited by the player."""
        ...
