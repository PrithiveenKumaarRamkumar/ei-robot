"""Probe the wrist-camera perception against known head positions (saves images + prints errors).

    %PY% tools\\wrist_probe.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.perception.wrist_cam import Pinhole, backproject, detect_from_mask, project  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.sim import scene as S  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "wrist_probe")


def _t(x):
    return getattr(x, "torch", x)


def main():
    os.makedirs(OUT, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(S.BuddySceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        art, cam, head = scene["robot"], scene["wrist_cam"], scene["head"]
        robot = SimRobot(art)
        Km = _t(cam.data.intrinsic_matrices)[0].cpu().numpy()
        pin = Pinhole.from_matrix(Km, S.WRIST_W, S.WRIST_H)
        from isaaclab.utils.math import matrix_from_quat
        qr = POSES["upright"].copy()
        qr[4] = 0.8
        ql = POSES["lean_in"].copy()
        ql[0] = 0.5
        cases = [(POSES["upright"], [0.65, 0.10, 0.42]), (POSES["upright"], [1.2, 0.0, 0.3]),
                 (POSES["doze"], [1.2, 0.2, 0.4]), (qr, [0.65, 0.0, 0.3]), (ql, [0.6, 0.35, 0.3])]
        for k, (q, hp) in enumerate(cases):
            q = np.array(q, float)
            pose = torch.tensor([[*S.buddy_to_world(hp), 0, 0, 0, 1.0]], device=dev, dtype=torch.float32)
            for _ in range(90):
                head.write_root_pose_to_sim_index(root_pose=pose)
                head.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
                robot.send_joint_targets(q)
                scene.write_data_to_sim()
                sim.step()
                S.follow_wrist_cam(cam, art)
                scene.update(1 / 120)
            qm = robot.read_joints()
            T = K.fk_bodies(qm)["gripper"]
            R, pc = T[:3, :3], T[:3, 3] + T[:3, :3] @ K.CAM_LOCAL
            # camera pose as the simulator reports it
            cpos = _t(cam.data.pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])
            cq = _t(cam.data.quat_w_opengl)[0].cpu().numpy() if hasattr(cam.data, "quat_w_opengl") else None
            rgb = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
            seg = _t(cam.data.output["semantic_segmentation"])[0, ..., 0].cpu().numpy()
            info = cam.data.info["semantic_segmentation"]["idToLabels"]
            ids, counts = np.unique(seg, return_counts=True)
            hid = next((int(k) for k, v in info.items() if "person_head" in str(v)), None)
            det = detect_from_mask(seg == hid) if hid is not None else None
            pr = project(np.array(hp), pin, R, pc)
            est = backproject(det, pin, R, pc) if det else None
            print(f"--- q {np.round(q, 2)} head {hp}  cam(FK)={np.round(pc, 3)} cam(sim)={np.round(cpos, 3)}")
            qw = _t(cam.data.quat_w_world)[0].cpu() if hasattr(cam.data, "quat_w_world") else None
            Rs = matrix_from_quat(torch.tensor(cq).unsqueeze(0))[0].numpy() if cq is not None else None
            rr = np.round(R.T @ Rs, 3).tolist() if Rs is not None else None
            print(f"    sim cam in gripper frame: pos {np.round(R.T @ (cpos - T[:3, 3]), 4)}  rot {rr}")
            print(f"    ids {dict(zip(ids.tolist(), counts.tolist()))}  labels {info}")
            print(f"    projected (u,v,depth)={None if pr is None else np.round(pr, 1)}")
            if det:
                print(f"    detected u={det.u:.1f} v={det.v:.1f} r={det.r:.1f} area={det.area} -> est {np.round(est, 3)}"
                      f"  err {np.linalg.norm(est - hp) * 100:.1f} cm")
            Image.fromarray(rgb).save(os.path.join(OUT, f"rgb_{k}.png"))
            Image.fromarray(((seg == hid) * 255).astype(np.uint8)).save(os.path.join(OUT, f"mask_{k}.png"))


if __name__ == "__main__":
    main()
