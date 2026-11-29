"""RobotIO adapter for the Isaac Lab articulation (import only inside the Isaac Lab process)."""

from __future__ import annotations

import numpy as np
import torch

from ..motion.kinematics import ALL_JOINTS


def _t(x):
    return getattr(x, "torch", x)


class SimRobot:
    def __init__(self, articulation):
        self.art = articulation
        names = list(articulation.joint_names)
        self.order = [names.index(n) for n in ALL_JOINTS]  # sim index for each buddy joint
        self.device = _t(articulation.data.joint_pos).device
        self._full = _t(articulation.data.default_joint_pos).clone()

    def read_joints(self) -> np.ndarray:
        q = _t(self.art.data.joint_pos)[0].detach().cpu().numpy()
        return q[self.order].astype(float)

    def send_joint_targets(self, q: np.ndarray) -> None:
        self._full[0, self.order] = torch.as_tensor(np.asarray(q, np.float32), device=self.device)
        self.art.actuators.target_command.set_position_index(value=self._full)
