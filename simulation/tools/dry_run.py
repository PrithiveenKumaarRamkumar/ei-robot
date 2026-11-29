"""Run decision + motion on a fake-perception script with an ideal robot (no simulator).

    python tools/dry_run.py config/demo_m1.yaml [--plot out.png]
    python tools/dry_run.py config/demo_t1.yaml --wrist   # perceive through an ideal wrist camera

Prints every state change, checks joint limits / speeds, and times the per-step cost.
"""

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from buddy.decision.state_machine import StateMachine  # noqa: E402
from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.player import BehaviorPlayer  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.perception.fake import ScriptPerception  # noqa: E402
from buddy.perception.wrist_cam import Pinhole, WristPerception, detect_from_mask, sphere_mask  # noqa: E402

CUP = np.array([0.22, -0.17, 0.035])  # same as the sim scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--rules", default=os.path.join(ROOT, "config", "rules.yaml"))
    ap.add_argument("--plot")
    ap.add_argument("--wrist", action="store_true", help="script = true person; perceive via the wrist camera")
    ap.add_argument("--wake-mode", choices=["iro", "alone"], default=None)
    a = ap.parse_args()
    sp = ScriptPerception.from_yaml(a.script)
    sm = StateMachine.from_yaml(a.rules)
    if a.wake_mode:
        sm.wake_mode = a.wake_mode
    from buddy.iro.sim_iro import SimIRO
    from buddy.perception.voice import ScriptedVoice

    iro, voice = (SimIRO() if sm.wake_mode == "iro" else None), ScriptedVoice(sp.voice)
    pl = BehaviorPlayer()
    dt, perc_dt = 1 / 60, 1 / 15
    q = POSES["curl"].copy()
    cam = Pinhole(320, 240, 207.7, 207.7, 160.0, 120.0)
    wp = WristPerception(cam) if a.wrist else None
    errs = []
    t, next_perc, last_cmd_t = 0.0, 0.0, -1.0
    log_t, log_q, log_state, states = [], [], [], []
    events: list[str] = []
    cost = []
    while t < sp.duration:
        perc = []
        cmds = sp.commands_between(last_cmd_t, t)
        last_cmd_t = t
        if t >= next_perc:
            truth = sp.at(t)
            if wp is None:
                perc = [truth]
            else:
                T = K.fk_bodies(q)["gripper"]
                R, pc = T[:3, :3], T[:3, 3] + T[:3, :3] @ K.CAM_LOCAL
                det = detect_from_mask(sphere_mask(truth.head_pos, cam, R, pc)) if truth.present else None
                perc = [wp.update(t, det, R, pc, {"emotions": truth.emotions} if truth.present else None)]
                if det is not None and wp.in_view:
                    errs.append(np.linalg.norm(np.array(truth.head_pos) - wp.head))
            next_perc += perc_dt
        truth_now = sp.at(t)
        obs = (iro.update(t, truth_now.present, truth_now.head_pos) if iro else []) + voice.at(t)
        for o in obs:
            print(f"{t:6.1f}s  [{o.source}] {o.name} {o.data}")
        for o in obs:
            if wp is not None and isinstance(o.data, dict) and o.data.get("position") is not None:
                wp.hint(t, o.data["position"])
        d = sm.update(t, perc, cmds, events, obs)
        if d.changed:
            print(f"{t:6.1f}s  -> {d.state:16s} ({d.behavior}, gaze={d.gaze})  [{d.reason}]")
            states.append((t, d.state))
        pl.set(d.behavior, d.params, d.seq)
        person = np.array(sm.p.head) if sm.p.head is not None else None
        last = np.array(sm.p.last_head) if sm.p.last_head is not None else None
        gaze = {"person": person if person is not None else last, "cup": CUP, "last_person": last}.get(d.gaze)
        c0 = time.perf_counter()
        q_new, events = pl.step(dt, q, gaze, person, {"cup": CUP})
        cost.append(time.perf_counter() - c0)
        assert np.all(np.isfinite(q_new)), (t, q_new)
        v = np.abs(q_new - q) / dt
        assert v.max() <= 6.01, (t, v)
        q = q_new
        tcp_z = K.head_pose(q).tcp[2]
        log_t.append(t)
        log_q.append(q.copy())
        log_state.append((d.state, tcp_z))
        t += dt
    q_arr = np.array(log_q)
    lo, hi = K.LIMITS[:, 0], K.LIMITS[:, 1]
    assert np.all(q_arr >= lo - 1e-6) and np.all(q_arr <= hi + 1e-6)
    min_tcp = min(z for _, z in log_state)
    print(f"\nsteps={len(log_t)}  mean step {1e3 * np.mean(cost):.2f} ms  max {1e3 * np.max(cost):.2f} ms")
    print(f"lowest jaw-tip height {min_tcp * 100:.1f} cm above the desk")
    print("modes visited:", sorted({s for _, s in states}))
    if errs:
        print(f"wrist perception: head error median {100 * np.median(errs):.1f} cm, 90% {100 * np.percentile(errs, 90):.1f} cm")
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(14, 4))
        for j, n in enumerate(K.ALL_JOINTS):
            ax.plot(log_t, q_arr[:, j], label=n, lw=1)
        for ts, s in states:
            ax.axvline(ts, color="#999", lw=0.5)
            ax.text(ts, 2.9, s, rotation=90, fontsize=7, va="top")
        ax.legend(fontsize=7, ncol=6, loc="lower right")
        ax.set_xlabel("s")
        ax.set_ylabel("rad")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=90)


if __name__ == "__main__":
    main()
