"""Buddy scene: desk, SO-101 (gripper = head), cup, person (head sphere + torso), cameras.

World frame: the robot base sits at (0, 0, DESK_Z), rotated +90 deg about z so the arm faces +x.
Buddy frame = world frame shifted down by DESK_Z (see buddy/motion/kinematics.py).
Must be imported after the Isaac Lab app is launched.

The robot uses SO101_CFG: gravity ON with the system-identified gains authored in the USD.
SO101_HIGH_PD_CFG (gravity off, stiff gains) is deliberately NOT used, so the motions are tuned
against realistic dynamics.
"""

from __future__ import annotations

import os

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from isaaclab_assets.robots.so101 import SO101_CFG

from ..motion import kinematics as K
from ..motion.poses import POSES

DESK_Z = 0.75
CUP_RADIUS = 0.022  # 4.4 cm diameter: fits the SO-101 jaws
CUP_HEIGHT = 0.07
CUP_SHAPE = "mesh"
CUP_MASS = 0.3  # kg
CUP_TORSION = 0.03  # MuJoCo torsional friction coefficient (~ contact patch radius x mu) [m]
CUP_BUDDY = np.array([0.22, -0.17, CUP_HEIGHT / 2])  # cup centre, buddy frame
HIDDEN = (6.0, 0.0, -3.0)  # where the person goes when nobody is present (below the floor)

STUDY_W, STUDY_H = 1280, 720
# environment: "room" (cozy room, textured desk, mug; T4) or "plain" (the M1-T3 look). env BUDDY_ENV
ENVIRONMENT = os.environ.get("BUDDY_ENV", "room")
ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets")
SSAA = int(os.environ.get("BUDDY_SSAA", "2" if ENVIRONMENT == "room" else "1"))  # study-cam supersampling
MUG_COLOR = (0.93, 0.89, 0.80)  # cream glazed ceramic (linear-ish preview colour)
# the mug's handle (its local +x) points away from the gripper's approach (base -> cup direction)
CUP_YAW = float(np.arctan2(-0.17, 0.22))
CUP_QUAT = (0.0, 0.0, float(np.sin(CUP_YAW / 2)), float(np.cos(CUP_YAW / 2)))  # (x, y, z, w)
WRIST_W, WRIST_H = 320, 240


def buddy_to_world(p) -> np.ndarray:
    return np.asarray(p, float) + np.array([0.0, 0.0, DESK_Z])


def _ghost(shape_cfg):
    """Visual-only body we teleport each frame (no gravity, no collisions)."""
    return replace(
        shape_cfg,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
        mass_props=sim_utils.MassCfg(mass=1.0),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
    )


def _cup_spawn():
    """The cup. CUP_SHAPE (env BUDDY_CUP_SHAPE): 'mesh' (default) = convex mesh cylinder, which
    the MuJoCo-Warp contact pipeline handles against the convex-mesh jaws; 'cylinder' = primitive
    cylinder (jaws pass through it: no mesh-vs-cylinder contact); 'box' = control."""
    common = dict(
        rigid_props=PhysxRigidBodyCfg(),
        # a ceramic mug's weight: MuJoCo contact stiffness scales with mass, and with a 50 g cup the
        # gripper servo (3.35 N.m stall, same as the real STS3215) sank its jaw straight through it
        mass_props=sim_utils.MassCfg(mass=float(os.environ.get("BUDDY_CUP_MASS", CUP_MASS))),
        # rubbery / silicone surface, with torsional (spin) friction: a two-jaw pinch on a cylinder
        # otherwise lets it rotate about the closing axis and it tips over when put down
        physics_material=[
            UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.9),
            NewtonMaterialCfg(torsional_friction=float(os.environ.get("BUDDY_CUP_TORSION", CUP_TORSION))),
        ],
        collision_props=[sim_utils.UsdPhysicsCollisionCfg(), MujocoCollisionCfg(condim=4)],
        visual_material=_mat(MUG_COLOR if ENVIRONMENT == "room" else (0.85, 0.18, 0.15)),
        # in the room the mug's look is drawn by mug_detail.usda (smooth walls, rim, coffee, handle);
        # this low-poly cylinder stays the physics body only (it still collides when invisible)
        visible=ENVIRONMENT != "room",
    )
    shape = os.environ.get("BUDDY_CUP_SHAPE", CUP_SHAPE)
    if shape == "cylinder":
        return sim_utils.CylinderCfg(radius=CUP_RADIUS, height=CUP_HEIGHT, **common)
    if shape == "box":
        return sim_utils.CuboidCfg(size=(2 * CUP_RADIUS, 2 * CUP_RADIUS, CUP_HEIGHT), **common)
    return sim_utils.MeshCylinderCfg(radius=CUP_RADIUS, height=CUP_HEIGHT, **common)


def _mat(rgb):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=0.6)


@configclass
class BuddySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(color=(0.42, 0.40, 0.38)))
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2200.0))
    wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall",
        spawn=sim_utils.CuboidCfg(size=(5.0, 0.05, 2.6), visual_material=_mat((0.78, 0.82, 0.86))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, -1.3, 1.3)),
    ) if ENVIRONMENT != "room" else None
    # the room (visual only): floor, walls + window, wood desk, shelf, plant, lamp, rug (tools/build_room_assets.py)
    room = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Room",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSETS, "room.usda")),
    ) if ENVIRONMENT == "room" else None
    desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Desk",
        spawn=sim_utils.CuboidCfg(
            size=(0.95, 1.1, 0.04),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=_mat((0.66, 0.48, 0.32)),
            visible=ENVIRONMENT != "room",  # in the room the textured desk is drawn by room.usda
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.0, DESK_Z - 0.02)),
    )
    robot: ArticulationCfg = replace(
        SO101_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(
            SO101_CFG.init_state,
            pos=(0.0, 0.0, DESK_Z),
            rot=(0.0, 0.0, 0.7071068, 0.7071068),  # (x, y, z, w): +90 deg about z
            joint_pos=dict(zip(K.ALL_JOINTS, map(float, POSES["curl"]))),  # starts asleep
        ),
    )
    cup = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cup",
        spawn=_cup_spawn(),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(buddy_to_world(CUP_BUDDY)), rot=CUP_QUAT),
    )
    # mug handle + rim + interior: visual only, follows the physics cup every step (follow_mug), so
    # the grasp physics (body-only collision) is exactly the verified cylinder
    mug_detail = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MugDetail",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ASSETS, "mug_detail.usda"),
            rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
            mass_props=sim_utils.MassCfg(mass=0.01),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=HIDDEN),
    ) if ENVIRONMENT == "room" else None
    head = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/PersonHead",
        # semantic label = what the (stand-in) face detector finds in the wrist image
        spawn=_ghost(sim_utils.SphereCfg(radius=0.085, visual_material=_mat((0.93, 0.76, 0.62)),
                                         semantic_tags=[("class", "person_head")])),
        init_state=RigidObjectCfg.InitialStateCfg(pos=HIDDEN),
    )
    torso = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/PersonTorso",
        spawn=_ghost(sim_utils.CapsuleCfg(radius=0.15, height=0.35, visual_material=_mat((0.25, 0.42, 0.68)))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=HIDDEN),
    )
    study_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/StudyCam",
        width=STUDY_W * SSAA,  # rendered larger and downscaled (anti-aliasing)
        height=STUDY_H * SSAA,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 30.0)),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
    )
    wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/buddy_wrist_cam",
        width=WRIST_W,
        height=WRIST_H,
        data_types=["rgb", "semantic_segmentation"],
        # same optics and mount as the asset's wowrobo_2MP_camera (looks along gripper -Z)
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=13.6, horizontal_aperture=20.955, vertical_aperture=15.2908, clipping_range=(0.01, 30.0)
        ),
        offset=CameraCfg.OffsetCfg(pos=tuple(map(float, K.CAM_LOCAL)), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True, colorize_semantic_segmentation=False),
    )


def follow_mug(detail, cup) -> None:
    """Teleport the visual mug detail (handle, rim, interior) onto the physics cup's pose."""
    import torch

    pos = getattr(cup.data.root_pos_w, "torch", cup.data.root_pos_w)
    quat = getattr(cup.data.root_quat_w, "torch", cup.data.root_quat_w)
    detail.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1))
    detail.write_root_velocity_to_sim_index(root_velocity=torch.zeros(pos.shape[0], 6, device=pos.device))


def follow_wrist_cam(cam, art) -> None:
    """Put the wrist camera at its mount on the gripper body (call every step, before rendering).

    The Newton renderer does not carry a camera prim along with an articulation link: left alone,
    the 'wrist' camera stays frozen where it was spawned. Camera axes (OpenGL) = gripper axes.
    """
    import torch

    from isaaclab.utils.math import quat_apply

    i = list(art.body_names).index("gripper")
    pos = getattr(art.data.body_link_pos_w, "torch", art.data.body_link_pos_w)[:, i]
    quat = getattr(art.data.body_link_quat_w, "torch", art.data.body_link_quat_w)[:, i]
    off = torch.tensor(K.CAM_LOCAL, dtype=pos.dtype, device=pos.device).expand_as(pos)
    cam.set_world_poses(positions=pos + quat_apply(quat, off), orientations=quat, convention="opengl")


STUDY_EYE = buddy_to_world([0.30, 1.02, 0.50])
STUDY_TARGET = buddy_to_world([0.30, 0.0, 0.21])
