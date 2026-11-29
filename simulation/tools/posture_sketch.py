"""Draw SO-101 postures as side-view stick figures (no simulator). Usage:
    python tools/posture_sketch.py out.png
Edit POSES below to try values. Prints head height / gaze pitch for each.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402

CHAIN = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]


def main(out):
    n = len(POSES)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    for ax, (name, q) in zip(np.atleast_1d(axes), POSES.items()):
        q = np.asarray(q, float)
        b = K.fk_bodies(q)
        pts = np.array([b[c][:3, 3] for c in CHAIN])
        hp = K.head_pose(q)
        ax.plot(pts[:, 0], pts[:, 2], "-o", color="#555", lw=3)
        ax.plot([hp.cam[0], hp.tcp[0]], [hp.cam[2], hp.tcp[2]], "-", color="#c33", lw=3)
        ax.arrow(hp.cam[0], hp.cam[2], 0.08 * hp.fwd[0], 0.08 * hp.fwd[2], color="#c33", head_width=0.015)
        ax.axhline(0, color="#a86", lw=4)
        ax.set_xlim(-0.15, 0.45)
        ax.set_ylim(-0.05, 0.5)
        ax.set_aspect("equal")
        pitch = np.degrees(np.arcsin(np.clip(hp.fwd[2], -1, 1)))
        ax.set_title(f"{name}\nhead z={hp.cam[2]:.2f} pitch={pitch:+.0f}°", fontsize=9)
        print(f"{name:10s} cam={np.round(hp.cam, 3)} pitch={pitch:+.1f} deg  yaw={np.degrees(np.arctan2(hp.fwd[1], hp.fwd[0])):+.1f}")
    fig.tight_layout()
    fig.savefig(out, dpi=90)


if __name__ == "__main__":
    main(sys.argv[1])
