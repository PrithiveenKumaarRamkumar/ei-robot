"""Try several cup-grasp variants in one simulator launch (reset between trials).

    %PY% tools\\grasp_probe.py --out outputs\\grasp_probe
For each variant: runs OfferCup up to the start of the 'offer' phase (or failure), reports the
grasp checks and how high the cup got, and saves close-up frames around the close and the lift.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "grasp_probe"))
ap.add_argument("--only", default=None, help="comma-separated variant names")
ap.add_argument("--cone", default="pyramidal")
ap.add_argument("--impratio", type=float, default=1.0)
ap.add_argument("--multiccd", action="store_true")
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.motion import grasp as G  # noqa: E402
from buddy.motion.player import BehaviorPlayer  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.sim import scene as S  # noqa: E402

VARIANTS = {
    # full offer runs (to the end): (depth, lateral, params)
    "full_new": (-0.075, 0.022, {"full": True}),
    "full_miss": (-0.075, 0.022, {"full": True, "displace": 0.06}),
    "full_bring": (-0.075, 0.022, {"full": True, "place": "handover", "hold": 1.0}),
    "full_new_deep": (-0.062, 0.022, {"full": True}),
    "full_old": (-0.075, 0.022, {"full": True, "grip_dz": 0.005, "place_dz": 0.003, "offer_pitch": -0.3,
                                  "transfer_scale": 1.0, "release_time": 0.8}),
    # name: (CUP_LOCAL depth z, lateral x, params)
    "base": (-0.075, 0.022, {}),
    "deep": (-0.060, 0.022, {}),
    "deeper": (-0.052, 0.022, {}),
    "deep_gentle": (-0.060, 0.022, {"squeeze": 0.2, "close_time": 2.2}),
    "deep_pitch07": (-0.060, 0.022, {"pitch": -0.7}),
    "deep_gentle_pitch07": (-0.060, 0.022, {"pitch": -0.7, "squeeze": 0.2, "close_time": 2.2}),
    "topdown": (-0.075, 0.022, {"pitch": -1.45, "offer_pitch": -1.45, "offer_dist": 0.25, "offer_height": 0.15}),
    "topdown_deep": (-0.062, 0.022, {"pitch": -1.45, "offer_pitch": -1.45, "offer_dist": 0.25, "offer_height": 0.15}),
}


def _t(x):
    return getattr(x, "torch", x)


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(cone=args_cli.cone, impratio=args_cli.impratio, enable_multiccd=args_cli.multiccd)))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(S.BuddySceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        art, cup_obj, cam, wcam = scene["robot"], scene["cup"], scene["study_cam"], scene["wrist_cam"]
        robot = SimRobot(art)
        home_w = _t(cup_obj.data.root_pos_w)[0].clone()
        home = home_w.cpu().numpy() - np.array([0, 0, S.DESK_Z])
        cam.set_world_poses_from_view(
            torch.tensor([S.buddy_to_world([0.42, 0.18, 0.20])], device=dev, dtype=torch.float32),
            torch.tensor([S.buddy_to_world([0.22, -0.15, 0.06])], device=dev, dtype=torch.float32),
        )
        # --- jaw check: simulator moving-jaw pose vs our FK, in the gripper frame
        from buddy.motion import kinematics as K
        from isaaclab.utils.math import matrix_from_quat
        bn = list(art.body_names)
        ig, ij = bn.index("gripper"), [i for i, b in enumerate(bn) if "jaw" in b][0]
        for gq in (0.0, 1.0):
            qj = POSES["upright"].copy()
            qj[5] = gq
            art.write_joint_position_to_sim_index(position=torch.tensor([qj], device=dev, dtype=torch.float32))
            for _ in range(30):
                robot.send_joint_targets(qj)
                scene.write_data_to_sim()
                sim.step()
                scene.update(1 / 120)
            pw = _t(art.data.body_link_pos_w)[0].cpu().numpy()
            qw = _t(art.data.body_link_quat_w)[0].cpu()
            Rg = matrix_from_quat(qw[ig].unsqueeze(0))[0].numpy()
            Rj = matrix_from_quat(qw[ij].unsqueeze(0))[0].numpy()
            tip_local = np.array([-0.0079, -0.0766, 0.0189])
            sim_tip = Rg.T @ (pw[ij] + Rj @ tip_local - pw[ig])
            b = K.fk_bodies(robot.read_joints(), base=np.eye(4))
            rel = np.linalg.inv(b["gripper"]) @ b[bn[ij]]
            fk_tip = rel[:3, :3] @ tip_local + rel[:3, 3]
            print(f"JAWCHECK grip={robot.read_joints()[5]:.2f}: moving-jaw tip in gripper frame sim={np.round(sim_tip, 4)} fk={np.round(fk_tip, 4)}")
        top = sim_utils  # noqa: F841
        names = args_cli.only.split(",") if args_cli.only else list(VARIANTS)
        results = []
        for name in names:
            depth, lat, params = VARIANTS[name]
            params = dict(params)
            full = params.pop("full", False)
            displace = params.pop("displace", 0.0)
            tilt_max, tilt_log = 0.0, []
            G.CUP_LOCAL = np.array([lat, -0.0002, depth])
            # reset robot and cup
            q0 = POSES["upright"].copy()
            art.write_joint_position_to_sim_index(position=torch.tensor([q0], device=dev, dtype=torch.float32))
            art.write_joint_velocity_to_sim_index(velocity=torch.zeros(1, 6, device=dev))
            cup_obj.write_root_pose_to_sim_index(root_pose=torch.cat([home_w, torch.tensor([0, 0, 0, 1.0], device=dev)]).unsqueeze(0))
            cup_obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
            pl = BehaviorPlayer()
            pl.set("listen", {}, 0)
            step, k, frames, log_n = 0, 0, {}, 0
            cup_zmax, phase_prev, status = 0.0, "", "timeout"
            while step < 120 * 40:
                q = robot.read_joints()
                cup = _t(cup_obj.data.root_pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])
                if step == 60:
                    pl.set("offer_cup", params, 1)
                if displace and step == 70:  # someone moves the cup after the arm planned its reach
                    moved = home_w.clone()
                    moved[1] += displace
                    cup_obj.write_root_pose_to_sim_index(root_pose=torch.cat([moved, torch.tensor([0, 0, 0, 1.0], device=dev)]).unsqueeze(0))
                    cup_obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
                if step % 2 == 0:
                    qc, ev = pl.step(1 / 60, q, None, np.array([0.62, 0.0, 0.42]), {"cup": cup, "cup_home": home})
                    robot.send_joint_targets(qc)
                    if "failure" in ev:
                        status = "FAILURE"
                        break
                    if "success" in ev:
                        status = "SUCCESS"
                        for _ in range(120):  # let it settle
                            scene.write_data_to_sim(); sim.step(); scene.update(1 / 120)  # noqa: E702
                        break
                scene.write_data_to_sim()
                sim.step()
                S.follow_wrist_cam(wcam, art)
                scene.update(1 / 120)
                step += 1
                if pl.cur is not None and pl.cur.name == "offer_cup":
                    ph = pl.cur.phase_name()
                    for line in pl.cur.log[log_n:]:
                        print(f"   [{name}] {line}  cup z={cup[2]:.3f} grip={q[5]:.2f}")
                    log_n = len(pl.cur.log)
                    if ph in ("lift (slow)", "offer"):
                        cup_zmax = max(cup_zmax, cup[2])
                    cq = _t(cup_obj.data.root_quat_w)[0].cpu()
                    from isaaclab.utils.math import matrix_from_quat as _mq2
                    tilt = float(np.degrees(np.arccos(np.clip(_mq2(cq.unsqueeze(0))[0, 2, 2].item(), -1, 1))))
                    if ph not in ("release", "retreat", "rise"):
                        tilt_max = max(tilt_max, tilt)
                    if ph != phase_prev:
                        tilt_log.append(f"{ph}:{tilt:.0f}")
                    if ph != phase_prev and ph in ("close", "lift (slow)", "offer"):
                        frames[ph] = step + 30
                    if ph != phase_prev and ph == "close":  # collision shapes vs cup, in the gripper frame
                        model = sim.physics_manager.get_model()
                        st = sim.physics_manager.get_state_0()
                        bq = st.body_q.numpy()  # (x, y, z, qx, qy, qz, qw) per body
                        labels = list(model.shape_label)
                        sb = model.shape_body.numpy()
                        stf = model.shape_transform.numpy()
                        srad = model.shape_collision_radius.numpy()
                        smu = model.shape_material_mu.numpy()
                        print("   MU", {labels[i].split("/")[-1]: round(float(smu[i]), 2) for i in range(len(labels))
                                       if "collisions" in labels[i] and ("moving" in labels[i] or "Cube_09" in labels[i])
                                       or "Cup/geometry/mesh" == labels[i][-len("Cup/geometry/mesh"):]})
                        from isaaclab.utils.math import matrix_from_quat as _mq

                        def _pose(i):
                            return bq[i][:3], _mq(torch.tensor(bq[i][3:7]).unsqueeze(0))[0].numpy()
                        gi = [i for i, l in enumerate(labels) if l.endswith("gripper/collisions/sts3215_03a_v1/mesh_2")][0]
                        pg, Rg = _pose(sb[gi])
                        for i, l in enumerate(labels):
                            if ("collisions" in l and ("gripper" in l or "moving_jaw" in l)) or "Cup/" in l:
                                pb, Rb = _pose(sb[i])
                                c = pb + Rb @ stf[i][:3]
                                print(f"   SHAPE {l.split('/')[-1]:14s} {'jaw ' if 'moving' in l else 'cup ' if 'Cup' in l else 'grip'} "
                                      f"centre in gripper frame {np.round(Rg.T @ (c - pg), 4)}  r={srad[i]:.3f}")
                        print(f"   CUP_LOCAL target {G.CUP_LOCAL}")
                    if ph != phase_prev and ph == "close":  # moment the jaw starts closing: extra views
                        wimg = _t(wcam.data.output["rgb"])[0].cpu().numpy()[..., :3]
                        Image.fromarray(wimg).save(os.path.join(args_cli.out, f"{name}_wrist_preclose.png"))
                        for vn, (eye, tgt) in {"top": ([0.23, -0.16, 0.45], [0.22, -0.17, 0.03])}.items():
                            cam.set_world_poses_from_view(
                                torch.tensor([S.buddy_to_world(eye)], device=dev, dtype=torch.float32),
                                torch.tensor([S.buddy_to_world(tgt)], device=dev, dtype=torch.float32))
                            for _ in range(5):
                                scene.write_data_to_sim(); sim.step(); scene.update(1 / 120)  # noqa: E702
                            img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
                            Image.fromarray(img).resize((640, 360)).save(os.path.join(args_cli.out, f"{name}_{vn}_preclose.png"))
                            cam.set_world_poses_from_view(
                                torch.tensor([S.buddy_to_world([0.42, 0.18, 0.20])], device=dev, dtype=torch.float32),
                                torch.tensor([S.buddy_to_world([0.22, -0.15, 0.06])], device=dev, dtype=torch.float32))
                    phase_prev = ph
                    if ph == "close":  # frame sequence from the moving-jaw side
                        n_in = step - frames["close"] + 30
                        if n_in in (12, 36, 72, 120):
                            cam.set_world_poses_from_view(
                                torch.tensor([S.buddy_to_world([0.05, -0.42, 0.14])], device=dev, dtype=torch.float32),
                                torch.tensor([S.buddy_to_world([0.22, -0.17, 0.05])], device=dev, dtype=torch.float32))
                            for _ in range(4):
                                scene.write_data_to_sim(); sim.step(); scene.update(1 / 120); step += 1  # noqa: E702
                            img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
                            Image.fromarray(img).resize((640, 360)).save(os.path.join(args_cli.out, f"{name}_closing_{n_in:03d}.png"))
                            cam.set_world_poses_from_view(
                                torch.tensor([S.buddy_to_world([0.42, 0.18, 0.20])], device=dev, dtype=torch.float32),
                                torch.tensor([S.buddy_to_world([0.22, -0.15, 0.06])], device=dev, dtype=torch.float32))
                    if step in frames.values():
                        img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
                        tag = [p for p, s_ in frames.items() if s_ == step][0]
                        Image.fromarray(img).resize((640, 360)).save(os.path.join(args_cli.out, f"{name}_{tag.split()[0]}.png"))
                    if ph == "offer" and not full:
                        status = "HELD" if cup_zmax > 0.035 + 0.08 else "not lifted"
                        if step - frames["offer"] > 60:
                            break
            cq = _t(cup_obj.data.root_quat_w)[0].cpu()
            from isaaclab.utils.math import matrix_from_quat as _mq3
            tilt_end = float(np.degrees(np.arccos(np.clip(_mq3(cq.unsqueeze(0))[0, 2, 2].item(), -1, 1))))
            cup_end = _t(cup_obj.data.root_pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])
            results.append((name, status, cup_zmax))
            print(f"=== {name}: {status}, cup max height during lift {cup_zmax:.3f} m; tilt while held max {tilt_max:.0f} deg; "
                  f"END tilt {tilt_end:.0f} deg, {np.linalg.norm(cup_end[:2] - home[:2]) * 100:.1f} cm from its spot, z {cup_end[2]:.3f}")
            print(f"    tilt by phase: {' '.join(tilt_log)}")
        print("\nSUMMARY")
        for r in results:
            print(f"  {r[0]:22s} {r[1]:10s} cup z max {r[2]:.3f}")


if __name__ == "__main__":
    main()
