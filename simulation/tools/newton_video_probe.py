"""Probe: can Isaac Lab (Newton only, no Isaac Sim) run SO-101 and record study-quality frames?

Spawns SO101_HIGH_PD_CFG on a desk, performs nod / head tilt / gripper open-close,
records frames from a fixed camera with the Newton Warp renderer, prints robot info.
"""

import argparse
import math
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--shadows", type=int, default=1)
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab_assets.robots.so101 import SO101_HIGH_PD_CFG

FPS = 30
PHYS_HZ = 120
DESK_Z = 0.75


def t(x):
    return getattr(x, "torch", x)


@configclass
class ProbeSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(color=(0.35, 0.35, 0.38)))
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Desk",
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 0.8, 0.04),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.45, 0.30)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.0, DESK_Z - 0.02)),
    )
    prop = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Prop",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.2, 0.15)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.25, 0.10, DESK_Z + 0.025)),
    )
    user = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/User",
        spawn=sim_utils.CapsuleCfg(
            radius=0.12,
            height=0.6,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.45, 0.75)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.60, -0.15, DESK_Z + 0.42)),
    )
    robot: ArticulationCfg = replace(
        SO101_HIGH_PD_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(SO101_HIGH_PD_CFG.init_state, pos=(0.0, 0.0, DESK_Z)),
    )
    study_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/StudyCam",
        update_period=0.0,
        width=args_cli.width,
        height=args_cli.height,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 50.0)),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=bool(args_cli.shadows)),
    )


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(
        dt=1 / PHYS_HZ, device=args_cli.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())
    )
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(ProbeSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()

        robot = scene["robot"]
        cam = scene["study_cam"]
        dev = sim.device
        cam.set_world_poses_from_view(
            torch.tensor([[0.95, 0.75, DESK_Z + 0.45]], device=dev),
            torch.tensor([[0.10, 0.0, DESK_Z + 0.15]], device=dev),
        )

        print("[PROBE] body names:", robot.body_names)
        print("[PROBE] joint names:", robot.joint_names)
        lim = t(robot.data.soft_joint_pos_limits)[0].cpu()
        for n, (lo, hi) in zip(robot.joint_names, lim.tolist()):
            print(f"[PROBE] limit {n:14s} [{lo:+.3f}, {hi:+.3f}] rad")

        jid = {n: i for i, n in enumerate(robot.joint_names)}
        base = t(robot.data.default_joint_pos).clone()
        g_lo, g_hi = lim[jid["gripper"]].tolist()

        steps = int(args_cli.seconds * PHYS_HZ)
        frame = 0
        for k in range(steps):
            tt = k / PHYS_HZ
            q = base.clone()
            if tt < 2.0:  # nod
                q[0, jid["wrist_flex"]] += 0.35 * math.sin(2 * math.pi * 1.5 * tt)
            elif tt < 4.0:  # head tilt
                q[0, jid["wrist_roll"]] += 0.6 * math.sin(2 * math.pi * 0.5 * (tt - 2.0))
            else:  # gripper open/close ("mouth")
                s = 0.5 - 0.5 * math.cos(2 * math.pi * 1.0 * (tt - 4.0))
                q[0, jid["gripper"]] = g_lo + (g_hi - g_lo) * (0.1 + 0.8 * s)
            robot.set_joint_position_target_index(target=q)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())
            if k % (PHYS_HZ // FPS) == 0:
                rgb = t(cam.data.output["rgb"])[0].detach().cpu().numpy()
                Image.fromarray(rgb[..., :3]).save(os.path.join(args_cli.out, f"f_{frame:05d}.png"))
                frame += 1
        print(f"[PROBE] wrote {frame} frames to {args_cli.out}")


if __name__ == "__main__":
    main()
