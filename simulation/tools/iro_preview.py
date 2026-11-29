"""Test renders of the procedural IRO (assets/iro_v2) on a plain background next to the SO-101.

    %PY% tools\\iro_preview.py --out outputs\\iro_preview
Views: front, three-quarter, side (with the SO-101 for scale), the four eye expressions (close-up),
head lift/turn, and the chest display with the amber ring pulsed (shape colour rewritten at runtime).
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "iro_preview"))
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.utils import configclass, replace  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402
from isaaclab_newton.renderers import NewtonWarpRendererCfg  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg  # noqa: E402

from isaaclab_assets.robots.so101 import SO101_CFG  # noqa: E402

from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.scenarios.note_actors import quat_yaw_pitch  # noqa: E402
from buddy.sim import looks as L  # noqa: E402

IRO = os.path.join(ROOT, "assets", "iro_v2")
HIDDEN = (6.0, 0.0, -3.0)
HEAD_BASE = 0.205
EXPR = ("open", "half", "happy", "think")
W, H, SS = 1280, 720, 2


def ghost(name):
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + name, spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(IRO, name.lower().replace("iro_", "") + ".usda"),
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True), mass_props=sim_utils.MassCfg(mass=0.01)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=HIDDEN))


@configclass
class PreviewSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(color=(0.80, 0.80, 0.80)))
    robot = replace(SO101_CFG, prim_path="{ENV_REGEX_NS}/Robot", init_state=replace(
        SO101_CFG.init_state, pos=(0.15, -0.27, 0.0), rot=(0.0, 0.0, 0.7071068, 0.7071068),
        joint_pos=dict(zip(K.ALL_JOINTS, map(float, POSES["upright"])))))
    iro_body = ghost("Iro_Body")
    iro_head = ghost("Iro_Head")
    iro_eyes_open = ghost("Iro_Eyes_Open")
    iro_eyes_half = ghost("Iro_Eyes_Half")
    iro_eyes_happy = ghost("Iro_Eyes_Happy")
    iro_eyes_think = ghost("Iro_Eyes_Think")
    cam = CameraCfg(prim_path="{ENV_REGEX_NS}/Cam", width=W * SS, height=H * SS, data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=30.0, clipping_range=(0.02, 20.0)),
                    renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True))


def _t(x):
    return getattr(x, "torch", x)


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(PreviewSceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        art = scene["robot"]
        robot = SimRobot(art)
        cam = scene["cam"]
        model = sim.physics_manager.get_model()
        L.apply_robot_colors(model, sim_utils.get_current_stage())
        labels = list(model.shape_label)
        ring_ids = [i for i, lab in enumerate(labels) if "Iro" in lab and ("amber_ring" in lab or "amber_dot" in lab)]
        print("amber ring shapes:", len(ring_ids))
        lights = False
        iro_pos = np.array([0.15, 0.22, 0.0])

        def put(name, p, q=(0, 0, 0, 1.0)):
            scene[name].write_root_pose_to_sim_index(root_pose=torch.tensor([[*p, *q]], device=dev, dtype=torch.float32))
            scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))

        def pose_iro(expr="open", yaw=0.0, head_yaw=0.0, lift=0.0):
            put("iro_body", iro_pos, quat_yaw_pitch(yaw))
            hp = iro_pos + np.array([0, 0, HEAD_BASE + 0.012 * lift])
            hq = quat_yaw_pitch(yaw + head_yaw, np.radians(10) * lift)
            put("iro_head", hp, hq)
            for e in EXPR:
                put(f"iro_eyes_{e}", hp if e == expr else HIDDEN, hq)

        def ring(brightness):
            cols = model.shape_color.numpy()
            for i in ring_ids:
                cols[i] = np.clip(np.array([1.0, 0.72, 0.28]) * brightness + 0.06, 0, 1)
            model.shape_color.assign(cols)

        def settle(n, **kw):
            nonlocal lights
            for _ in range(n):
                pose_iro(**kw)
                robot.send_joint_targets(POSES["upright"])
                scene.write_data_to_sim()
                sim.step()
                scene.update(1 / 120)
                if not lights:
                    L.set_lights(cam, [{"type": "directional", "dir": (-0.4, -0.5, -0.75), "shadow": True},
                                       {"type": "directional", "dir": (0.6, -0.2, -0.4), "shadow": False}])
                    lights = True

        def shot(name, eye, target, label, crop=None, **kw):
            cam.set_world_poses_from_view(torch.tensor([eye], device=dev, dtype=torch.float32),
                                          torch.tensor([target], device=dev, dtype=torch.float32))
            settle(6, **kw)
            im = Image.fromarray(_t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3])
            if crop:
                w, h = im.size
                im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
            im = im.resize((W, H), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 14 + 8 * len(label), 26), fill=(0, 0, 0))
            d.text((8, 7), label, fill=(255, 255, 255))
            im.save(os.path.join(args_cli.out, name))
            print("saved", name)
            return im

        settle(60)
        c = iro_pos + np.array([0, 0, 0.17])
        mid = np.array([0.15, -0.02, 0.17])
        front_eye = mid + np.array([1.45, 0.0, 0.10])
        tiles = [
            shot("1_front.png", front_eye, mid, "front - SO-101 beside it for scale (35 x 30 cm IRO, a guess)"),
            shot("2_three_quarter.png", mid + np.array([1.05, 0.95, 0.30]), mid, "three-quarter"),
            shot("3_side.png", front_eye, mid, "side (IRO turned 90 deg)", yaw=np.radians(90)),
            shot("4_back.png", front_eye + np.array([0, 0, -0.06]), mid + np.array([0, 0, -0.04]),
                 "back (IRO turned 180 deg): back arch + port", yaw=np.radians(180)),
        ]
        sheet = Image.new("RGB", (640 * 2, 360 * 2))
        for i, tl in enumerate(tiles):
            sheet.paste(tl.resize((640, 360), Image.LANCZOS), ((i % 2) * 640, (i // 2) * 360))
        sheet.save(os.path.join(args_cli.out, "views.png"))
        # eye expressions, close-up on the face
        face = iro_pos + np.array([0.0, 0.0, HEAD_BASE + 0.040])
        etiles = []
        for e in EXPR:
            etiles.append(shot(f"5_eyes_{e}.png", face + np.array([0.33, 0.0, 0.02]), face, f"eyes: {e}",
                               crop=(0.25, 0.2, 0.75, 0.8), expr=e))
        sheet = Image.new("RGB", (480 * 4, 270))
        for i, tl in enumerate(etiles):
            sheet.paste(tl.resize((480, 270), Image.LANCZOS), (480 * i, 0))
        sheet.save(os.path.join(args_cli.out, "eyes.png"))
        # head turn + lift, and the chest display with the ring pulsed (bright / dim)
        shot("6_head_turn_lift.png", c + np.array([0.75, 0.35, 0.12]), c, "head turned 35 deg + lifted",
             expr="think", head_yaw=np.radians(35), lift=1.0)
        chest = iro_pos + np.array([0.14, 0.0, 0.066])
        ring(1.0)
        a = shot("7_chest_bright.png", chest + np.array([0.28, 0.0, 0.03]), chest, "chest display: ring bright",
                 crop=(0.25, 0.2, 0.75, 0.8))
        ring(0.45)
        b = shot("7_chest_dim.png", chest + np.array([0.28, 0.0, 0.03]), chest, "chest display: ring dim (pulse)",
                 crop=(0.25, 0.2, 0.75, 0.8))
        sheet = Image.new("RGB", (640 * 2, 360))
        sheet.paste(a.resize((640, 360)), (0, 0))
        sheet.paste(b.resize((640, 360)), (640, 0))
        sheet.save(os.path.join(args_cli.out, "chest_pulse.png"))


if __name__ == "__main__":
    main()
