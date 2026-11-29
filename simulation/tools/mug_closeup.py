"""Close-up renders of the mug (body + visual handle) in the room, for checking its look.

    %PY% tools\\mug_closeup.py --out outputs\\mug_test
Views: from the study camera's direction, from the side (handle in profile), and a 3/4 view.
Uses the study camera moved close to the mug; the full-resolution (supersampled) image is
centre-cropped so the mug fills the frame.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "mug_test"))
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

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
        cam, cup, mug = scene["study_cam"], scene["cup"], scene["mug_detail"]
        L.apply_robot_colors(sim.physics_manager.get_model(), sim_utils.get_current_stage())
        lights_done = False
        cup_c = S.buddy_to_world(S.CUP_BUDDY)
        hdir = np.array([np.cos(S.CUP_YAW), np.sin(S.CUP_YAW), 0.0])  # handle direction
        side = np.array([-hdir[1], hdir[0], 0.0])
        study_dir = S.STUDY_EYE - cup_c
        study_dir /= np.linalg.norm(study_dir)
        views = {
            "study_direction": cup_c + 0.26 * study_dir,
            "side_profile": cup_c + 0.24 * side + np.array([0, 0, 0.02]),
            "three_quarter": cup_c + 0.17 * hdir + 0.15 * side + np.array([0, 0, 0.10]),
        }
        for _ in range(30):  # settle; mug detail follows the cup
            scene.write_data_to_sim()
            sim.step()
            S.follow_mug(mug, cup)
            scene.update(1 / 120)
            if not lights_done:
                L.set_lights(cam, L.room_lights(scene.env_origins[0].cpu().numpy()))
                lights_done = True
        tiles = []
        for name, eye in views.items():
            cam.set_world_poses_from_view(torch.tensor([eye], device=dev, dtype=torch.float32),
                                          torch.tensor([cup_c + np.array([0.005 * hdir[0], 0.005 * hdir[1], 0.0])],
                                                       device=dev, dtype=torch.float32))
            for _ in range(6):
                scene.write_data_to_sim()
                sim.step()
                S.follow_mug(mug, cup)
                scene.update(1 / 120)
            img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
            H, W = img.shape[:2]
            crop = Image.fromarray(img[H // 4: 3 * H // 4, W // 4: 3 * W // 4])  # centre crop (2x zoom)
            crop = crop.resize((960, 540), Image.LANCZOS)
            crop.save(os.path.join(args_cli.out, f"mug_{name}.png"))
            tiles.append(crop.resize((640, 360), Image.LANCZOS))
            print(f"saved mug_{name}.png")
        sheet = Image.new("RGB", (640 * len(tiles), 360))
        for i, tl in enumerate(tiles):
            sheet.paste(tl, (640 * i, 0))
        sheet.save(os.path.join(args_cli.out, "mug_views.png"))


if __name__ == "__main__":
    main()
