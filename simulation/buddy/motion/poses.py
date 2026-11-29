"""Named postures [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper] in rad.

Sign conventions (buddy frame, see kinematics.py):
  pan +      turn right (toward -y)
  lift +     upper arm tips forward/down;  lift -  back/up
  elbow +    forearm down;                  elbow - up
  wrist +    head pitches down
  head pitch ~= -(lift + elbow + wrist)
  roll 0     neutral head: moving jaw opens upward (mouth), wrist camera on the left side
  gripper    0 = closed, ~1.0 = wide open
"""

import numpy as np

JAW_CLOSED = 0.0
JAW_RELAXED = 0.12
JAW_OPEN = 0.6
JAW_WIDE = 1.0

# Neutral head roll: the wrist camera on top of the head (jaws open sideways). With the asset's camera
# mount this makes the raw wrist image upright (world up = image up), the way the SO-101 wrist camera
# is normally used, and it is the same roll the side grasp uses, so the image never turns sideways.
# (Before 2026-11-25 this was 0: jaw opening upward like a mouth, camera on the side -> image sideways.)
HEAD_ROLL0 = -np.pi / 2

POSES = {
    # curled up, head tucked down on the desk side
    "rest": np.array([0.0, -1.70, 1.60, 1.00, HEAD_ROLL0, JAW_CLOSED]),
    # sleep: folded and tucked in. Upper arm leans back over the base, forearm angles down toward
    # the front, head hangs pointing down just in front of the base (jaw tips ~3 cm above the
    # table, a visible gap to the base), jaw closed. Checked in the sim: tools/pose_probe.py
    "curl": np.array([0.0, -1.17, 1.40, 1.16, HEAD_ROLL0, JAW_CLOSED]),
    # sleepy peek / noticing someone from sleep: head lifted ~8 cm, eye tilted ~13 deg down, sees the
    # space in front of the desk (same as Sleep.PEEK)
    "peek": np.array([0.0, -1.27, 1.30, 0.20, HEAD_ROLL0, JAW_CLOSED]),
    # dozing: head low and resting, but chin up so the wrist camera (the eye) still sees the
    # space in front of the desk; the robot can only notice someone it can see
    "doze": np.array([0.0, -1.70, 1.60, 0.15, HEAD_ROLL0, JAW_CLOSED]),
    # attentive, head about 30 cm high, level gaze
    "upright": np.array([0.0, -1.05, 0.85, 0.20, HEAD_ROLL0, JAW_RELAXED]),
    # leaning in toward the person (engagement)
    "lean_in": np.array([0.0, -0.70, 0.75, -0.05, HEAD_ROLL0, JAW_RELAXED]),
    # tall and proud (confidence)
    "high": np.array([0.0, -1.35, 0.55, 0.30, HEAD_ROLL0, JAW_OPEN]),
    # slumped, head low and drooping
    "low": np.array([0.0, -0.95, 1.30, 0.60, HEAD_ROLL0, JAW_CLOSED]),
    # pulled back and up (startle recoil)
    "recoil": np.array([0.0, -1.65, 0.95, -0.25, HEAD_ROLL0, JAW_WIDE]),
}
