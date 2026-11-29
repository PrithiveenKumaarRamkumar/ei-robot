"""Layout test frames for the "forgotten note" scenario (no behaviour; actors posed directly).

    %PY% tools\\note_layout.py --out outputs\\note_layout
Frames: 1 start (arm asleep, person working, IRO idle), 2 hand-off (arm holds the note out, the
person's hand reaches it, IRO faces the desk, happy), 3 IRO's four eye expressions (close-up),
4 the start layout from above (positions check).
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "note_layout"))
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.motion import grasp as G  # noqa: E402
from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.scenarios import note_actors as A  # noqa: E402
from buddy.sim import looks as L  # noqa: E402
from buddy.sim import scene as S  # noqa: E402
from buddy.sim import scene_note as N  # noqa: E402


def _t(x):
    return getattr(x, "torch", x)


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(
        solver_cfg=MJWarpSolverCfg(cone="elliptic", impratio=10.0, enable_multiccd=True)))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(N.NoteSceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        art = scene["robot"]
        robot = SimRobot(art)
        cam = scene["study_cam"]
        L.apply_robot_colors(sim.physics_manager.get_model(), sim_utils.get_current_stage())
        lights_set = False

        def put(name, pos_buddy, quat=(0.0, 0.0, 0.0, 1.0), world=False):
            p = np.asarray(pos_buddy, float) + (0 if world else np.array([0, 0, S.DESK_Z]))
            pose = torch.tensor([[*p, *quat]], device=dev, dtype=torch.float32)
            scene[name].write_root_pose_to_sim_index(root_pose=pose)
            scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))

        def hide(name):
            put(name, S.HIDDEN, world=True)

        def pose_person(pp: A.PersonPose):
            put("head", pp.head)
            put("torso", pp.torso)
            for name, (a, b) in (("r_upper_arm", (pp.shoulder, pp.elbow)), ("r_forearm", (pp.elbow, pp.hand))):
                c, q = A.capsule_pose(a, b)
                put(name, c, q)
            put("r_hand", pp.hand)

        def pose_iro(ip: A.IroPose):
            p, q = ip.body(N.IRO_FLOOR_Z)
            put("iro_body", p, q)
            p, q = ip.head(N.IRO_FLOOR_Z)
            put("iro_head", p, q)
            for e in N.IRO_EXPRESSIONS:
                if e == ip.expr:
                    put(f"iro_eyes_{e}", p, q)
                else:
                    hide(f"iro_eyes_{e}")

        def follow(detail, body):
            pos = _t(scene[body].data.root_pos_w)
            quat = _t(scene[body].data.root_quat_w)
            scene[detail].write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1))

        def set_joints(q):
            qq = _t(art.data.joint_pos).clone()
            for i, si in enumerate(robot.order):
                qq[0, si] = float(q[i])
            art.write_joint_position_to_sim_index(position=qq)
            art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qq))
            robot.send_joint_targets(np.asarray(q, float))

        def settle(n, each=None):
            nonlocal lights_set
            for _ in range(n):
                if each:
                    each()
                scene.write_data_to_sim()
                sim.step()
                S.follow_wrist_cam(scene["wrist_cam"], art)
                follow("mug_detail", "cup")
                follow("note_detail", "note")
                scene.update(1 / 120)
                if not lights_set:
                    L.set_lights(cam, L.room_lights(scene.env_origins[0].cpu().numpy()))
                    lights_set = True

        def view(eye, target):
            cam.set_world_poses_from_view(torch.tensor([eye], device=dev, dtype=torch.float32),
                                          torch.tensor([target], device=dev, dtype=torch.float32))

        def preview(name, present, state, subtitle, bus):
            from buddy.sim.overlay import compose_minimal
            img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
            study = np.asarray(Image.fromarray(img).resize((S.STUDY_W, S.STUDY_H), Image.LANCZOS))
            wrist = _t(scene["wrist_cam"].data.output["rgb"])[0].cpu().numpy()
            compose_minimal(study, wrist, present, state, subtitle=subtitle, bus=bus).save(os.path.join(args_cli.out, name))
            print("saved", name)

        def grab(name, label=None, crop=None):
            img = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3]
            im = Image.fromarray(img)
            if crop:
                w, h = im.size
                im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
            im = im.resize((S.STUDY_W, S.STUDY_H), Image.LANCZOS)
            if label:
                d = ImageDraw.Draw(im)
                d.rectangle((0, 0, 14 + 9 * len(label), 30), fill=(0, 0, 0))
                d.text((8, 8), label, fill=(255, 255, 255))
            im.save(os.path.join(args_cli.out, name))
            print("saved", name)
            return im

        # ---- frame 1: start
        head0 = N.PERSON_HEAD
        rest_hand = np.array([0.73, -0.10, 0.035])
        set_joints(POSES["curl"])
        iro0 = A.IroPose(*N.IRO_START, expr="half")
        settle(60, lambda: (pose_person(A.person_pose(head0, rest_hand)), pose_iro(iro0), set_joints(POSES["curl"])))
        view(N.STUDY_EYE, N.STUDY_TARGET)
        settle(6, lambda: (pose_person(A.person_pose(head0, rest_hand)), pose_iro(iro0)))
        f1 = grab("1_start.png", "1 start: arm asleep, person working, IRO idle (half-closed eyes)")
        preview("1_start_overlay.png", True, "sleep", ("Person", "Have you seen my note with the meeting time?"), [])

        # ---- frame 4: from above (positions)
        view(np.array([0.45, -0.05, 3.3]), np.array([0.45, 0.0, 0.0]) + np.array([0.0, 0.001, 0.0]))
        settle(6, lambda: (pose_person(A.person_pose(head0, rest_hand)), pose_iro(iro0)))
        grab("4_top_view.png", "4 top view: arm at the back corner, note in reach, person, IRO")

        # ---- frame 2: hand-off moment (arm holds the note out at 0.38 m toward the person)
        d = head0[:2] / np.linalg.norm(head0[:2])
        q_g, _ = G.grasp_ik(N.NOTE_BUDDY + [0, 0, 0.005], POSES["upright"], pitch=-0.5)
        offer = np.array([*(0.38 * d), 0.22])
        q_off, err = G.grasp_ik(offer, q_g, pitch=-0.3)
        q_off = q_off.copy()
        q_off[5] = 0.33
        print(f"offer pose err {err * 1000:.1f} mm")
        pt, fwd, _ = G.point_and_axes(q_off)
        yaw = float(np.arctan2(fwd[1], fwd[0]))
        note_q = (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))
        hand_t = pt - np.array([0, 0, 0.005]) + np.array([A.HAND_ON_NOTE[0] * d[0], A.HAND_ON_NOTE[0] * d[1], A.HAND_ON_NOTE[2]])
        iro2 = A.IroPose(0.06, 0.46, float(np.arctan2(-0.46, -0.06)), head_lift=0.6, expr="happy")

        def handoff_pose():
            set_joints(q_off)
            put("note", pt - np.array([0, 0, 0.005]), note_q)
            pose_person(A.person_pose(head0, hand_t, lean=0.08, head_turn=(0.0, 0.02, -0.02)))
            pose_iro(iro2)

        settle(40, handoff_pose)
        view(N.STUDY_EYE, N.STUDY_TARGET)
        settle(6, handoff_pose)
        pp = A.person_pose(head0, hand_t, lean=0.08)
        print(f"hand reaches the note: gap {np.linalg.norm(pp.hand - hand_t) * 100:.1f} cm")
        grab("2_handoff.png", "2 hand-off: arm holds the note out, the person's hand takes it, IRO happy")
        preview("2_handoff_overlay.png", True, "note do", ("IRO", "There you go!"),
                [('IRO -> arm  {"type": "command", "name": "hand_note", "source": "iro"}', 0.5),
                 ('arm -> IRO  {"type": "event", "name": "task_result", "data": {"task": "hand_note", "result": "success"}}', 1.0)])
        view(np.array([0.95, 0.75, 1.15]), S.buddy_to_world(pt))
        settle(6, handoff_pose)
        grab("2b_handoff_closeup.png", "2b hand-off close-up", crop=(0.25, 0.2, 0.75, 0.7))

        # ---- frame 3: IRO expressions (close-up, IRO facing the camera)
        tiles = []
        for e in N.IRO_EXPRESSIONS:
            ip = A.IroPose(0.08, 0.62, float(np.radians(90.0)), head_lift=0.3, expr=e)
            settle(3, lambda ip=ip: pose_iro(ip))
            view(S.buddy_to_world([0.08, 1.27, -0.42]), S.buddy_to_world([0.08, 0.62, -0.52]))
            settle(6, lambda ip=ip: pose_iro(ip))
            im = grab(f"3_iro_{e}.png", f"IRO eyes: {e}", crop=(0.25, 0.15, 0.75, 0.85))
            tiles.append(im.resize((480, 270), Image.LANCZOS))
        sheet = Image.new("RGB", (480 * 4, 270))
        for i, tl in enumerate(tiles):
            sheet.paste(tl, (480 * i, 0))
        sheet.save(os.path.join(args_cli.out, "3_iro_expressions.png"))
        print("saved 3_iro_expressions.png")


if __name__ == "__main__":
    main()
