"""Scene for the "forgotten note" scenario: work desk, seated person with a reaching arm, the
notepad, and the IRO stand-in. Built on BuddySceneCfg (same robot, cameras, room style); the
existing scenes are not changed. Must be imported after the Isaac Lab app is launched.

Frames: buddy frame = robot base (x toward the person, z up, desk top z = 0); the robot stays at
world (0, 0, DESK_Z) and the work desk is placed so the arm sits at its back corner.
"""

from __future__ import annotations

import os

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from . import scene as S

ASSETS = S.ASSETS
NOTE_DESK_CENTER = (0.35, -0.25)
NOTE_DESK_SIZE = (1.0, 1.0, 0.04)
NOTE_SIZE = (0.030, 0.040, 0.065)  # depth (approach axis), width (jaw axis), height
NOTE_BUDDY = np.array([0.20, -0.15, NOTE_SIZE[2] / 2])  # on the desk, in the arm's reach
NOTE_YAW = float(np.arctan2(NOTE_BUDDY[1], NOTE_BUDDY[0]))  # narrow faces toward the jaws
NOTE_QUAT = (0.0, 0.0, float(np.sin(NOTE_YAW / 2)), float(np.cos(NOTE_YAW / 2)))
MUG_PROP_BUDDY = np.array([0.50, -0.60, S.CUP_HEIGHT / 2])  # the mug as a prop near the person
PERSON_HEAD = np.array([0.97, -0.25, 0.47])  # seated (chair at x 1.02), head 1.22 m above the floor
# IRO on the floor at the desk's back-left, on the far side of the person (in front of the bookshelf), so
# the study camera sees its face when it talks to the person or turns to the arm
# (kept at x >= 1.62 so the chair and the seated person never hide it from the study camera)
IRO_START = (1.66, -0.80, np.radians(100.0))  # (x, y, yaw); idles turned toward the room / camera
IRO_FACE = (1.64, -0.66, float(np.arctan2(0.66, -1.64)))  # after rolling: facing the arm (3/4 to the camera)
IRO_FLOOR_Z = -S.DESK_Z  # floor in the buddy frame

# study camera for this scenario (world frame): person, desk, arm and IRO in one shot
STUDY_EYE = np.array([0.48, 2.32, 1.42])
STUDY_TARGET = np.array([0.42, -0.15, 0.38])
STUDY_FOCAL = 15.0


def _ghost_usd(name):
    return sim_utils.UsdFileCfg(
        usd_path=os.path.join(ASSETS, name),
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
        mass_props=sim_utils.MassCfg(mass=0.01),
    )


def _ghost_shape(shape_cfg):
    return replace(
        shape_cfg,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
        mass_props=sim_utils.MassCfg(mass=0.05),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
    )


def _mat(rgb):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=0.6)


# IRO model: "v2" = the realistic procedural IRO (assets/iro_v2, T6); "stand_in" = the T5 mushroom.
IRO_MODEL = os.environ.get("BUDDY_IRO", "v2")
IRO_HEAD_BASE = 0.205 if IRO_MODEL == "v2" else 0.20  # head frame origin above the floor


def _iro_file(part):
    return os.path.join("iro_v2", f"{part}.usda") if IRO_MODEL == "v2" else f"iro_{part}.usda"


SHIRT = (0.25, 0.42, 0.68)
SKIN = (0.93, 0.76, 0.62)


def _rigid(prim, spawn):
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + prim, spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=S.HIDDEN))


@configclass
class NoteSceneCfg(S.BuddySceneCfg):
    room = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Room",
                        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSETS, "room_note.usda")))
    desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Desk",
        spawn=sim_utils.CuboidCfg(size=NOTE_DESK_SIZE, collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                  visual_material=_mat((0.66, 0.48, 0.32)), visible=False),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(NOTE_DESK_CENTER[0], NOTE_DESK_CENTER[1], S.DESK_Z - 0.02)),
    )
    cup = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cup", spawn=S._cup_spawn(), init_state=RigidObjectCfg.InitialStateCfg(
        pos=tuple(S.buddy_to_world(MUG_PROP_BUDDY)), rot=S.CUP_QUAT))
    # the notepad: physics box (invisible; same sim-only grasp settings as the cup) + visual detail
    note = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Note",
        spawn=sim_utils.MeshCuboidCfg(
            size=NOTE_SIZE,
            rigid_props=PhysxRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.3),  # sim-only (MuJoCo soft contacts), like the cup
            physics_material=[UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.9),
                              NewtonMaterialCfg(torsional_friction=0.03)],
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(), MujocoCollisionCfg(condim=4)],
            visual_material=_mat((0.96, 0.87, 0.47)),
            visible=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(S.buddy_to_world(NOTE_BUDDY)), rot=NOTE_QUAT),
    )
    note_detail = _rigid("NoteDetail", _ghost_usd("note_detail.usda"))
    # seated person: head + torso from the base scene; a reaching right arm (upper arm, forearm, hand)
    r_upper_arm = _rigid("PersonRUpperArm", _ghost_shape(sim_utils.CapsuleCfg(radius=0.045, height=0.19,
                                                                               visual_material=_mat(SHIRT))))
    r_forearm = _rigid("PersonRForearm", _ghost_shape(sim_utils.CapsuleCfg(radius=0.037, height=0.19,
                                                                            visual_material=_mat(SHIRT))))
    r_hand = _rigid("PersonRHand", _ghost_shape(sim_utils.SphereCfg(radius=0.034, visual_material=_mat(SKIN))))
    # IRO stand-in: body, head, and one eye overlay per expression (inactive ones parked out of sight)
    iro_body = _rigid("IroBody", _ghost_usd(_iro_file("body")))
    iro_head = _rigid("IroHead", _ghost_usd(_iro_file("head")))
    iro_eyes_open = _rigid("IroEyesOpen", _ghost_usd(_iro_file("eyes_open")))
    iro_eyes_half = _rigid("IroEyesHalf", _ghost_usd(_iro_file("eyes_half")))
    iro_eyes_happy = _rigid("IroEyesHappy", _ghost_usd(_iro_file("eyes_happy")))
    iro_eyes_think = _rigid("IroEyesThink", _ghost_usd(_iro_file("eyes_think")))
    study_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/StudyCam",
        width=S.STUDY_W * S.SSAA,
        height=S.STUDY_H * S.SSAA,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=STUDY_FOCAL, clipping_range=(0.05, 30.0)),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
    )


IRO_EXPRESSIONS = ("open", "half", "happy", "think")
