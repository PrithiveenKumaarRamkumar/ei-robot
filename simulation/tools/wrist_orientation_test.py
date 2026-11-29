"""Which way is up in the raw wrist-camera image? Renders it (no overlay rotation) with a standing
person and the desk edge in view, for a few head rolls, plus where the person's head lands.

    %PY% tools\\wrist_orientation_test.py --out outputs\\wrist_orientation
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "wrist_orientation"))
ap.add_argument("--tag", default="before")
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.motion import behaviors as B  # noqa: E402
from buddy.motion import grasp as G  # noqa: E402
from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.sim import looks as L  # noqa: E402
from buddy.sim import scene as S  # noqa: E402


def _t(x):
    return getattr(x, "torch", x)


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(
        solver_cfg=MJWarpSolverCfg(cone="elliptic", impratio=10.0, enable_multiccd=True)))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(S.BuddySceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        art, wcam = scene["robot"], scene["wrist_cam"]
        robot = SimRobot(art)
        L.apply_robot_colors(sim.physics_manager.get_model(), sim_utils.get_current_stage())
        person = np.array([0.62, 0.05, 0.42])
        lights = False

        def put(name, p):
            scene[name].write_root_pose_to_sim_index(root_pose=torch.tensor([[*S.buddy_to_world(p), 0, 0, 0, 1.0]], device=dev, dtype=torch.float32))
            scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))

        def set_q(q):
            qq = _t(art.data.joint_pos).clone()
            for i, si in enumerate(robot.order):
                qq[0, si] = float(q[i])
            art.write_joint_position_to_sim_index(position=qq)
            art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qq))

        q_listen = B.look(POSES["upright"].copy(), person)
        q_g, _ = G.grasp_ik(S.CUP_BUDDY + [0, 0, 0.005], POSES["upright"], pitch=-0.5)
        cases = [("listen pose, head roll %.2f" % q_listen[4], q_listen)]
        for roll in (0.0, -np.pi / 2):
            q = q_listen.copy()
            q[4] = roll
            cases.append((f"listen pose, roll {roll:+.2f}", q))
        cases.append(("side grasp (roll %.2f)" % q_g[4], q_g))
        tiles = []
        for label, q in cases:
            for _ in range(40):
                set_q(q)
                robot.send_joint_targets(q)
                put("head", person)
                put("torso", person + np.array([0.06, 0.0, -0.40]))
                scene.write_data_to_sim()
                sim.step()
                S.follow_wrist_cam(wcam, art)
                scene.update(1 / 120)
                if not lights:
                    L.set_lights(wcam, L.room_lights(scene.env_origins[0].cpu().numpy()))
                    lights = True
            img = Image.fromarray(_t(wcam.data.output["rgb"])[0].cpu().numpy()[..., :3]).resize((480, 360))
            R = K.fk_bodies(robot.read_joints())["gripper"][:3, :3]
            cam_R = R @ S.CAM_MOUNT_R if hasattr(S, "CAM_MOUNT_R") else R
            up_dir = "image up" if cam_R[2, 1] > 0.7 else "image RIGHT" if cam_R[2, 0] > 0.7 else \
                "image LEFT" if cam_R[2, 0] < -0.7 else "image DOWN" if cam_R[2, 1] < -0.7 else "looking up/down"
            d = ImageDraw.Draw(img)
            d.rectangle((0, 0, 480, 40), fill=(0, 0, 0))
            d.text((6, 4), f"RAW wrist image [{args_cli.tag}]: {label}", fill=(255, 255, 255))
            d.text((6, 22), f"world up points to: {up_dir}", fill=(255, 220, 120))
            tiles.append(img)
            print(label, "->", up_dir)
        sheet = Image.new("RGB", (480 * len(tiles), 360))
        for i, tl in enumerate(tiles):
            sheet.paste(tl, (480 * i, 0))
        sheet.save(os.path.join(args_cli.out, f"raw_wrist_{args_cli.tag}.png"))
        print("saved", f"raw_wrist_{args_cli.tag}.png")


if __name__ == "__main__":
    main()
