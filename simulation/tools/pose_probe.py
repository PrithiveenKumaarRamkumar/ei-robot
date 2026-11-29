"""Hold candidate postures in the sim, report tracking error, and save close-up renders.

    %PY% tools\\pose_probe.py --out outputs\\sleep_pose
Self-collision is OFF in SO101_CFG, so look at the renders for arm-vs-base clearance; contact
with the desk (collision ON) shows up as tracking error.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "pose_probe"))
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.motion import kinematics as K  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.sim import scene as S  # noqa: E402

CANDIDATES = {
    "A_head_close": [0.0, -1.20, 1.43, 1.50, 0.0, 0.0],
    "B_mid": [0.0, -1.14, 1.37, 1.30, 0.0, 0.0],
    "C_head_fwd": [0.0, -1.17, 1.40, 1.16, 0.0, 0.0],
    "old_rest": [0.0, -1.70, 1.60, 1.00, 0.0, 0.0],
}
VIEWS = {
    "side": ([0.10, 0.55, 0.16], [0.06, 0.0, 0.11]),
    "front34": ([0.55, 0.40, 0.30], [0.05, 0.0, 0.10]),
}


def _t(x):
    return getattr(x, "torch", x)


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(S.BuddySceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        art, cam = scene["robot"], scene["study_cam"]
        robot = SimRobot(art)
        for name, q in CANDIDATES.items():
            q = np.array(q)
            jp = torch.tensor([q], device=dev, dtype=torch.float32)
            art.write_joint_position_to_sim_index(position=jp) if hasattr(art, "write_joint_position_to_sim_index") else None
            for _ in range(240):
                robot.send_joint_targets(q)
                scene.write_data_to_sim()
                sim.step()
                scene.update(1 / 120)
            err = np.degrees(np.abs(robot.read_joints() - q))
            h = K.head_pose(robot.read_joints())
            print(f"{name:14s} q={q.tolist()} track err deg={np.round(err, 1).tolist()}  tcp={np.round(h.tcp, 3)}  fwd_z={h.fwd[2]:.2f}")
            for vname, (eye, tgt) in VIEWS.items():
                cam.set_world_poses_from_view(
                    torch.tensor([S.buddy_to_world(eye)], device=dev, dtype=torch.float32),
                    torch.tensor([S.buddy_to_world(tgt)], device=dev, dtype=torch.float32),
                )
                for _ in range(6):
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(1 / 120)
                img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
                Image.fromarray(img).resize((640, 360)).save(os.path.join(args_cli.out, f"{name}_{vname}.png"))


if __name__ == "__main__":
    main()
