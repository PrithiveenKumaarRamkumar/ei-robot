"""Buddy arm in Isaac Lab: perception -> decision -> motion -> simulated SO-101.

Run with the project Isaac Lab venv:
    %PY% scripts\\run_sim.py --perception script \\
        --script config\\demo_m1.yaml --record outputs\\m1_demo.mp4
    ... --perception udp --live          # driven by scripts/fake_perception.py (or webcam, M3)
    ... --perception keyboard --live     # keys typed into the sim window (see KeyboardPerception.HELP)

Sensing (--sense): "wrist" (default for script/keyboard) = the script/keyboard moves the TRUE person
(the sphere) and the robot perceives them only through its wrist camera; "direct" (default for udp)
= incoming perception messages go straight to the decision layer (e.g. from the laptop webcam).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)  # status lines appear immediately, even when redirected

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--perception", choices=["script", "udp", "keyboard"], default="script")
ap.add_argument("--script", default=os.path.join(ROOT, "config", "demo_m1.yaml"))
ap.add_argument("--rules", default=os.path.join(ROOT, "config", "rules.yaml"))
ap.add_argument("--record", default=None, help="write an MP4 here")
ap.add_argument("--live", action="store_true", help="show a live window")
ap.add_argument("--duration", type=float, default=None, help="seconds (default: script length, or until closed)")
ap.add_argument("--start", type=float, default=0.0, help="fast-forward the script to this time (no rendering before it)")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--port", type=int, default=5005)
ap.add_argument("--sense", choices=["wrist", "direct"], default=None, help="see above")
ap.add_argument("--ui", choices=["minimal", "panel"], default="minimal", help="minimal: two status lines + wrist inset")
ap.add_argument("--wake-mode", choices=["iro", "alone"], default=None, help="override wake_mode from the rules file")
ap.add_argument("--scenario", choices=["default", "note"], default="default",
                help="note: 'The forgotten note' (seated person + IRO, scripted by buddy/scenarios/forgotten_note.py)")
ap.add_argument("--fail-first", type=int, default=1, help="note scenario: the first grasp misses (plans 6 cm too high)")
ap.add_argument("--snapshot", default=None, help="save the composed frame at --snapshot-at seconds to this PNG")
ap.add_argument("--snapshot-at", default="0", help="seconds; comma-separated for several (file gets _t<sec>)")
ap.add_argument("--iro", choices=["sim", "off"], default="sim",
                help="sim: a simulated IRO watches the scripted person and sends person_approaching over the bus")
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.decision.state_machine import StateMachine  # noqa: E402
from buddy.messages import CommandMsg, EventMsg, PerceptionMsg  # noqa: E402
from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.player import BehaviorPlayer  # noqa: E402
from buddy.perception.fake import KeyboardPerception, ScriptPerception  # noqa: E402
from buddy.perception.wrist_cam import Pinhole, WristPerception, detect_from_mask  # noqa: E402
from buddy.robots.sim_isaac import SimRobot  # noqa: E402
from buddy.sim import scene as S  # noqa: E402
from buddy.sim.overlay import compose, compose_minimal, output_size  # noqa: E402

PHYS_HZ = 120
CTRL_EVERY = 2  # control at 60 Hz
PERC_HZ = 15
# ffmpeg for --record: set BUDDY_FFMPEG to its full path, or put "ffmpeg" on PATH.
# BUDDY_VCODEC = H.264 encoder (default h264_mf = Windows Media Foundation; e.g. libx264 elsewhere).
FFMPEG = os.environ.get("BUDDY_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
VCODEC = os.environ.get("BUDDY_VCODEC", "h264_mf")


def _t(x):
    return getattr(x, "torch", x)


class Recorder:
    def __init__(self, path: str, w: int, h: int, fps: int):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.proc = subprocess.Popen(
            [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", VCODEC, "-b:v", "8M", "-pix_fmt", "nv12" if VCODEC == "h264_mf" else "yuv420p", path],
            stdin=subprocess.PIPE,
        )
        self.path = path

    def write(self, img) -> None:
        self.proc.stdin.write(img.tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()
        print(f"[run_sim] wrote {self.path}")


def set_pose(obj, pos_world, device):
    pose = torch.tensor([[*map(float, pos_world), 0.0, 0.0, 0.0, 1.0]], device=device)
    obj.write_root_pose_to_sim_index(root_pose=pose)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device))


def fk_check(art, robot: SimRobot) -> float:
    """Distance between our FK and the simulator's gripper body position [m]."""
    names = list(art.body_names)
    try:
        pos = _t(art.data.body_link_pos_w)[0, names.index("gripper")].cpu().numpy()
    except AttributeError:
        pos = _t(art.data.body_pos_w)[0, names.index("gripper")].cpu().numpy()
    ours = K.fk_bodies(robot.read_joints())["gripper"][:3, 3] + np.array([0, 0, S.DESK_Z])
    return float(np.linalg.norm(pos - ours))


def head_label_id(info) -> int | None:
    """Semantic id of the person's head in the wrist camera's segmentation output."""
    try:
        labels = info["semantic_segmentation"]["idToLabels"]
    except (KeyError, TypeError):
        return None
    for k, v in labels.items():
        if "person_head" in str(v):
            return int(k)
    return None


def camera_pose(q):
    """Wrist-camera pose in the buddy frame from joint angles (camera axes = gripper axes)."""
    T = K.fk_bodies(q)["gripper"]
    R = T[:3, :3]
    return R, T[:3, 3] + R @ K.CAM_LOCAL


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=1 / PHYS_HZ, device=args_cli.device, physics=NewtonCfg(
        # sim-only contact settings for a stable grasp: elliptic friction cone, high impratio, multi-point
        # convex contacts (with the defaults the cup slips out of the pivoting jaw)
        solver_cfg=MJWarpSolverCfg(cone="elliptic", impratio=10.0, enable_multiccd=True)))
    NOTE = args_cli.scenario == "note"
    if NOTE:
        from buddy.scenarios import note_actors as A
        from buddy.scenarios.forgotten_note import IRO_PORT, ForgottenNote
        from buddy.sim import scene_note as N

        scene_cfg = N.NoteSceneCfg(num_envs=1, env_spacing=4.0)
    else:
        scene_cfg = S.BuddySceneCfg(num_envs=1, env_spacing=4.0)
    scene_cfg.study_cam.update_period = 1.0 / args_cli.fps
    scene_cfg.wrist_cam.update_period = 1.0 / args_cli.fps

    script = ScriptPerception.from_yaml(args_cli.script) if args_cli.perception == "script" and not NOTE else None
    duration = args_cli.duration or (script.duration if script else (200.0 if NOTE else 1e9))
    sm = StateMachine.from_yaml(args_cli.rules)
    player = BehaviorPlayer()
    keyboard = KeyboardPerception() if args_cli.perception == "keyboard" else None
    sense = args_cli.sense or ("direct" if args_cli.perception == "udp" else "wrist")
    minimal = args_cli.ui == "minimal"
    if args_cli.wake_mode:
        sm.wake_mode = args_cli.wake_mode
    print(f"[run_sim] wake_mode = {sm.wake_mode}")
    # the arm always listens on the swarm bus (IRO events, voice events, commands; perception in udp mode)
    from buddy.bus import Receiver, Sender

    rx = Receiver(("127.0.0.1", args_cli.port))
    print(f"[run_sim] listening on the swarm bus udp:{args_cli.port}")
    tx = Sender(("127.0.0.1", args_cli.port))  # used by the simulated IRO / simulated microphone
    sim_iro = None
    if args_cli.iro == "sim" and args_cli.perception in ("script", "keyboard") and sm.wake_mode == "iro" and not NOTE:
        from buddy.iro.sim_iro import SimIRO

        sim_iro = SimIRO()
    sim_voice = None
    if script is not None:
        from buddy.perception.voice import ScriptedVoice

        sim_voice = ScriptedVoice(script.voice)
    pending_obs: list[EventMsg] = []
    last_peek = 0.0

    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        dev = sim.device
        eye, target = (N.STUDY_EYE, N.STUDY_TARGET) if NOTE else (S.STUDY_EYE, S.STUDY_TARGET)
        scene["study_cam"].set_world_poses_from_view(
            torch.tensor([eye], device=dev, dtype=torch.float32),
            torch.tensor([target], device=dev, dtype=torch.float32),
        )
        art = scene["robot"]
        robot = SimRobot(art)
        # start exactly in the configured pose (curled up, asleep); otherwise the arm spawns in the
        # USD's default pose and is visibly pulled into it during the first half second
        q_buddy = np.array([float(scene_cfg.robot.init_state.joint_pos[j]) for j in K.ALL_JOINTS])
        q_init = _t(art.data.joint_pos).clone()
        for i, si in enumerate(robot.order):  # buddy joint order -> simulator joint order
            q_init[0, si] = float(q_buddy[i])
        art.write_joint_position_to_sim_index(position=q_init)
        art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_init))
        robot.send_joint_targets(q_buddy)
        mug_obj = scene["mug_detail"] if S.ENVIRONMENT == "room" else None
        looks_done = S.ENVIRONMENT != "room"
        if not looks_done:
            from buddy.sim import looks as L

            n_col = L.apply_robot_colors(sim.physics_manager.get_model(), sim_utils.get_current_stage())
            print(f"[run_sim] room environment; robot visual shapes coloured from their USD materials: {n_col}")
        head_obj, torso_obj, cup_obj = scene["head"], scene["torso"], scene["cup"]
        cup_home = _t(cup_obj.data.root_pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])  # its original spot
        task_log_n = 0
        story = None
        if NOTE:
            story = ForgottenNote(N.PERSON_HEAD, N.IRO_START, arm_port=args_cli.port, iro_port=IRO_PORT, iro_face=N.IRO_FACE)
            tx_iro = Sender(("127.0.0.1", IRO_PORT))  # the arm's replies to IRO
            note_obj, note_detail = scene["note"], scene["note_detail"]
            note_home = _t(note_obj.data.root_pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])
            note_quat_attached = None
            story_log_n = 0
            print(f"[run_sim] scenario: the forgotten note (fail first: {bool(args_cli.fail_first)}, IRO model: {N.IRO_MODEL})")
            model_ = sim.physics_manager.get_model()
            ring_ids = [i for i, lab in enumerate(model_.shape_label) if "Iro" in lab and ("amber_ring" in lab or "amber_dot" in lab)]
            cols_ = model_.shape_color.numpy()

            def put(name, pos_buddy, quat=(0.0, 0.0, 0.0, 1.0)):
                pose = torch.tensor([[*S.buddy_to_world(pos_buddy), *quat]], device=dev, dtype=torch.float32)
                scene[name].write_root_pose_to_sim_index(root_pose=pose)
                scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
        rec = Recorder(args_cli.record, *output_size(S.STUDY_W, S.STUDY_H, minimal), args_cli.fps) if args_cli.record else None
        wrist_cam = scene["wrist_cam"]
        wp = None
        if sense == "wrist":
            Kmat = _t(wrist_cam.data.intrinsic_matrices)[0].cpu().numpy()
            wp = WristPerception(Pinhole.from_matrix(Kmat, S.WRIST_W, S.WRIST_H))
            print(f"[run_sim] wrist-camera perception: fx={Kmat[0, 0]:.1f} fy={Kmat[1, 1]:.1f} "
                  f"cx={Kmat[0, 2]:.1f} cy={Kmat[1, 2]:.1f}")
        head_id = None
        truth = PerceptionMsg(present=False)
        perc_queue: list[PerceptionMsg] = []
        n_render = 0
        perc_err: list[float] = []
        win = None
        if args_cli.live:
            from buddy.sim.display import LiveWindow

            win = LiveWindow()
            if keyboard:
                print(KeyboardPerception.HELP)

        dt = 1.0 / PHYS_HZ
        render_every = PHYS_HZ // args_cli.fps
        step = 0
        events: list[str] = []
        pending_cmds: list[CommandMsg] = []
        n_rx = 0
        last_cmd_t = -1.0
        next_perc = 0.0
        last_cmd, last_cmd_shown = "", -10.0
        source = args_cli.perception + ("+wrist" if sense == "wrist" else "")
        wall0 = time.time()
        track_err = []
        print(f"[run_sim] FK vs sim gripper position at start: {fk_check(art, robot) * 1000:.1f} mm")

        while True:
            t = step * dt
            if t > duration or (win is not None and win.closed):
                break
            if NOTE and story.finished(t):
                print(f"[run_sim] scenario finished at {t:.1f} s")
                break
            if step % CTRL_EVERY == 0:
                perc: list[PerceptionMsg] = []
                cmds: list[CommandMsg] = []
                if script is not None:
                    if sense == "wrist":
                        truth = script.at(t)
                    elif t >= next_perc:
                        perc.append(script.at(t))
                        next_perc += 1.0 / PERC_HZ
                    cmds = script.commands_between(last_cmd_t, t)
                    last_cmd_t = t
                elif NOTE:
                    truth = story.truth(t) if story.person is not None else PerceptionMsg(present=False)
                elif keyboard is not None:
                    cmds, pending_cmds = pending_cmds, []
                    if sense == "wrist":
                        truth = keyboard.msg()
                    elif t >= next_perc:
                        perc.append(keyboard.msg())
                        next_perc += 1.0 / PERC_HZ
                # simulated IRO and microphone publish on the bus, like the real ones would
                if sim_iro is not None:
                    for ev in sim_iro.update(t, truth.present if sense == "wrist" else False, truth.head_pos):
                        tx.send(ev)
                        print(f"[{t:6.1f}s] IRO -> bus: {ev.name} {ev.data}")
                if script is not None:
                    while script.events and script.events[0][0] <= t:  # scripted observer events
                        _, e = script.events.pop(0)
                        ev = EventMsg(name=str(e["name"]), data=dict(e.get("data", {}) or {}), t=t, source=str(e.get("source", "script")))
                        tx.send(ev)
                        print(f"[{t:6.1f}s] {ev.source} -> bus: {ev.name} {ev.data}")
                if sim_voice is not None:
                    for ev in sim_voice.at(t):
                        tx.send(ev)
                        print(f"[{t:6.1f}s] mic -> bus: heard {ev.data.get('text')!r}")
                obs, pending_obs = pending_obs, []
                for m in rx.poll():
                    if isinstance(m, EventMsg):
                        obs.append(m)
                        pos = m.data.get("position") if isinstance(m.data, dict) else None
                        if wp is not None and pos is not None:
                            wp.hint(t, pos)  # IRO says where the person is: the arm believes it until it looks
                    elif isinstance(m, CommandMsg):
                        cmds.append(m)
                    elif sense == "direct":
                        perc.append(m)
                    n_rx += 1
                if sense == "wrist":
                    perc, perc_queue = perc + perc_queue, []
                for c in cmds:
                    last_cmd, last_cmd_shown = c.name, t
                d = sm.update(t, perc, cmds, events, obs)
                if d.changed:
                    print(f"[{t:6.1f}s] -> {d.state} ({d.behavior}, gaze={d.gaze})  [{d.reason}]")
                player.set(d.behavior, d.params, d.seq)
                person = np.array(sm.p.head) if sm.p.head is not None else None
                cup = _t(cup_obj.data.root_pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])
                last_person = np.array(sm.p.last_head) if sm.p.last_head is not None else None
                # 'person' falls back to where they were last seen / reported (e.g. by IRO)
                objects = {"cup": cup, "cup_home": cup_home}
                if NOTE:
                    note_pos = _t(note_obj.data.root_pos_w)[0].cpu().numpy() - np.array([0, 0, S.DESK_Z])
                    objects.update({"note": note_pos, "note_home": note_home, "handoff": story.handoff})
                    if args_cli.fail_first and sm.retries == 0 and d.state == "note_do":
                        # first attempt: the arm misjudges the note's height by 6 cm, so its jaws close on
                        # air just above the notepad (clean miss, the note stays put)
                        objects["note"] = note_pos + np.array([0.0, 0.0, 0.06])
                gaze = {"person": person if person is not None else last_person, "cup": cup,
                        "last_person": last_person, "note": objects.get("note_home", None) if not NOTE else note_pos}.get(d.gaze)
                q_meas = robot.read_joints()
                if d.behavior == "sleep" and hasattr(player.cur, "peek_weight"):
                    pw = player.cur.peek_weight(player.cur_t)
                    if pw > 0 and last_peek == 0:
                        print(f"[{t:6.1f}s] peek (head up for ~2 s)")
                    last_peek = pw
                q_cmd, events = player.step(dt * CTRL_EVERY, q_meas, gaze, person, objects)
                if NOTE:
                    for e in events:  # the arm reports the task outcome to IRO over the swarm bus
                        if e in ("success", "failure") and d.state == "note_do":
                            msg = EventMsg(name="task_result", source="arm", t=t,
                                           data={"task": "hand_note", "result": e, "attempt": sm.retries + 1})
                            tx_iro.send(msg)
                            print(f"[{t:6.1f}s] arm -> IRO (bus): task_result {msg.data}")
                    phase = player.cur.phase_name() if hasattr(player.cur, "phase_name") else ""
                    story.update(t, d.state, phase, note_pos)
                    for line in story.log[story_log_n:]:
                        print(f"[story] {line}")
                    story_log_n = len(story.log)
                log = getattr(player.cur, "log", None)
                if log is None:
                    task_log_n = 0
                else:
                    for line in log[task_log_n:]:
                        cq = _t(cup_obj.data.root_quat_w)[0].cpu().numpy()  # (x, y, z, w)
                        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (cq[0] ** 2 + cq[1] ** 2), -1, 1)))
                        print(f"[{t:6.1f}s]   {player.cur.name}: {line}   (cup at {np.round(cup, 3).tolist()}, "
                              f"tilt {tilt:.0f} deg, gripper {q_meas[5]:.2f})")
                    task_log_n = len(log)
                robot.send_joint_targets(q_cmd)
                track_err.append(np.abs(q_cmd[:5] - q_meas[:5]).max())
                # the person: the TRUE person when sensing through the wrist camera, else the perceived head
                shown = (np.array(truth.head_pos) if truth.present else None) if sense == "wrist" else person
                if NOTE:
                    pp = story.person
                    put("head", pp.head)
                    put("torso", pp.torso)
                    for name_, (a_, b_) in (("r_upper_arm", (pp.shoulder, pp.elbow)), ("r_forearm", (pp.elbow, pp.hand))):
                        c_, q_ = A.capsule_pose(a_, b_)
                        put(name_, c_, q_)
                    put("r_hand", pp.hand)
                    ip = story.iro
                    ip.head_base = N.IRO_HEAD_BASE
                    ip.lift_rise = 0.012 if N.IRO_MODEL == "v2" else 0.015
                    if ring_ids:  # chest ring: pulses while IRO talks or sends on the bus, else a steady glow
                        sub = story.subtitle(t)
                        busy = (sub is not None and sub[0] == "IRO") or any(
                            ln.startswith("IRO ->") and a > 0.8 for ln, a in story.bus_lines(t))
                        k = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(2 * math.pi * 1.6 * t)) if busy else 0.75
                        cols_[ring_ids] = np.clip(np.array([1.0, 0.72, 0.28]) * k + 0.06, 0, 1)
                        model_.shape_color.assign(cols_)
                    p_, q_ = ip.body(N.IRO_FLOOR_Z)
                    put("iro_body", p_, q_)
                    p_, q_ = ip.head(N.IRO_FLOOR_Z)
                    put("iro_head", p_, q_)
                    for e_ in N.IRO_EXPRESSIONS:
                        put(f"iro_eyes_{e_}", p_ if e_ == ip.expr else S.HIDDEN - np.array([0, 0, S.DESK_Z]), q_)
                    in_hand = story.note_in_hand()
                    if in_hand is not None:
                        if note_quat_attached is None:
                            note_quat_attached = tuple(_t(note_obj.data.root_quat_w)[0].cpu().numpy().tolist())
                        put("note", in_hand, note_quat_attached)
                elif shown is not None:
                    set_pose(head_obj, S.buddy_to_world(shown), dev)
                    set_pose(torso_obj, S.buddy_to_world(shown + np.array([0.06, 0.0, -0.40])), dev)
                else:
                    set_pose(head_obj, S.HIDDEN, dev)
                    set_pose(torso_obj, S.HIDDEN, dev)

            scene.write_data_to_sim()
            sim.step()
            S.follow_wrist_cam(wrist_cam, art)
            if mug_obj is not None:
                S.follow_mug(mug_obj, cup_obj)
            if NOTE:
                S.follow_mug(note_detail, note_obj)
            scene.update(dt)
            if not looks_done:  # renderers exist after the first update: room lights for both cameras
                env0 = scene.env_origins[0].cpu().numpy()
                ok = [L.set_lights(scene[c], L.room_lights(env0)) for c in ("study_cam", "wrist_cam")]
                looks_done = True
                print(f"[run_sim] room lights set: {ok}")
            step += 1

            # wrist-camera perception at 15 Hz, right after a render (image and joints consistent)
            if wp is not None and step % render_every == 0:
                n_render += 1
                if n_render % max(1, args_cli.fps // PERC_HZ) == 0:
                    seg = _t(wrist_cam.data.output["semantic_segmentation"])[0, ..., 0].cpu().numpy()
                    if head_id is None:
                        head_id = head_label_id(wrist_cam.data.info)
                        if head_id is None and n_render < 5:
                            print(f"[run_sim] semantic info: {wrist_cam.data.info}")
                    det = detect_from_mask(seg == head_id) if head_id is not None else None
                    Rc, pc = camera_pose(robot.read_joints())
                    face = {"emotions": truth.emotions} if truth.present else None
                    perc_queue.append(wp.update(t, det, Rc, pc, face))
                    if truth.present and det is not None and wp.in_view:
                        perc_err.append(float(np.linalg.norm(np.array(truth.head_pos) - wp.head)))

            if (rec or win or args_cli.snapshot) and step % render_every == 0 and t >= args_cli.start:
                study = _t(scene["study_cam"].data.output["rgb"])[0].cpu().numpy()
                if study.shape[1] != S.STUDY_W:  # supersampled: downscale (anti-aliasing)
                    from PIL import Image as _Im

                    study = np.asarray(_Im.fromarray(study[..., :3]).resize((S.STUDY_W, S.STUDY_H), _Im.LANCZOS))
                wrist = _t(scene["wrist_cam"].data.output["rgb"])[0].cpu().numpy()
                info = {
                    "t": t, "state": d.state, "behavior": d.behavior, "gaze": d.gaze, "present": sm.p.present,
                    "intent": sm.p.intent, "emotions": sm.p.emotions, "source": source,
                    "command": last_cmd if t - last_cmd_shown < 2.5 else "",
                    "note": "pick-and-place = placeholder until M2" if d.state == "cup_pick" else "",
                }
                if minimal and NOTE:
                    img = compose_minimal(study, wrist, sm.p.present, d.state.replace("_", " "),
                                          subtitle=story.subtitle(t), bus=story.bus_lines(t))
                elif minimal:
                    img = compose_minimal(study, wrist, sm.p.present, d.state.replace("_", " "))
                else:
                    img = compose(study, wrist, info)
                if rec:
                    rec.write(img)
                if args_cli.snapshot:
                    times = [float(x) for x in str(args_cli.snapshot_at).split(",")]
                    for ts in times:
                        if abs(t - ts) < 0.5 / args_cli.fps:
                            root, ext = os.path.splitext(args_cli.snapshot)
                            out = args_cli.snapshot if len(times) == 1 else f"{root}_t{ts:g}{ext}"
                            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
                            img.save(out)
                            print(f"[run_sim] snapshot -> {out}")
                if win:
                    for ch in win.show(img):
                        if keyboard:
                            c = keyboard.key(ch)
                            if isinstance(c, EventMsg):
                                pending_obs.append(c)
                            elif c is not None:
                                pending_cmds.append(c)
            if step % (PHYS_HZ * 5) == 0:
                el = time.time() - wall0
                print(f"[run_sim] sim {t:6.1f}s  wall {el:6.1f}s  ({t / el:4.2f}x real time)  "
                      f"max tracking err (last 5 s) {np.degrees(max(track_err[-150:] or [0])):.1f} deg  "
                      f"FK check {fk_check(art, robot) * 1000:.1f} mm" + (f"  udp msgs {n_rx}" if rx else "")
                      + (f"  wrist: head err median {np.median(perc_err[-75:]) * 100:.1f} cm (n={len(perc_err)})"
                         if perc_err else ""))
            if args_cli.perception != "script" or (win is not None and rec is None):  # live input: keep real time
                ahead = t - (time.time() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
        if rec:
            rec.close()


if __name__ == "__main__":
    main()
