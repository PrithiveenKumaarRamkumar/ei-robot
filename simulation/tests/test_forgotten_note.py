"""'The forgotten note' end to end without the simulator: decision + behaviours + story + real UDP bus.

Ideal robot (measured joints = commands). The note blocks the jaw only when the grasp was planned
at its true position (the first attempt plans 6 cm too high -> closes on air), and it moves with
the gripper once held, until the person's hand takes it.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buddy.bus import Receiver, Sender  # noqa: E402
from buddy.decision.state_machine import StateMachine  # noqa: E402
from buddy.messages import CommandMsg, EventMsg  # noqa: E402
from buddy.motion import grasp as G  # noqa: E402
from buddy.motion.player import BehaviorPlayer  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402
from buddy.scenarios.forgotten_note import ForgottenNote  # noqa: E402

RULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "rules.yaml")
ARM_PORT, IRO_PORT = 5091, 5092
NOTE = np.array([0.20, -0.15, 0.0325])
HEAD = np.array([0.97, -0.25, 0.47])


def test_story_with_one_failed_grasp():
    arm_rx = Receiver(("127.0.0.1", ARM_PORT))
    to_iro = Sender(("127.0.0.1", IRO_PORT))
    story = ForgottenNote(HEAD, (1.60, -0.85, np.radians(100.0)), arm_port=ARM_PORT, iro_port=IRO_PORT,
                          iro_face=(1.42, -0.70, float(np.arctan2(0.70, -1.42))))
    sm = StateMachine.from_yaml(RULES)
    pl = BehaviorPlayer()
    q = POSES["curl"].copy()
    note = NOTE.copy()
    held = False
    events, states, replies = [], [], []
    t, dt = 0.0, 1 / 60
    while t < 160 and not story.finished(t):
        cmds = [m for m in arm_rx.poll() if isinstance(m, CommandMsg)]
        d = sm.update(t, [story.truth(t)] if story.person is not None else [], cmds, events, [])
        if d.changed:
            states.append(d.state)
        pl.set(d.behavior, d.params, d.seq)
        objects = {"note": note.copy(), "note_home": NOTE, "handoff": story.handoff}
        first = sm.retries == 0 and d.state == "note_do"
        if first:
            objects["note"] = note + np.array([0, 0, 0.06])
        meas = q.copy()
        phase = pl.cur.phase_name() if hasattr(pl.cur, "phase_name") else ""
        if d.state == "note_do" and not first and phase in ("close", "lift (slow)", "offer", "here you go",
                                                            "wait for the hand") and meas[5] < 0.33:
            meas[5] = 0.33  # the note stops the jaw
            held = True
        gaze = {"person": np.array(sm.p.head) if sm.p.head else HEAD, "note": note}.get(d.gaze)
        q, events = pl.step(dt, meas, gaze, HEAD, objects)
        for e in events:
            if e in ("success", "failure") and d.state == "note_do":
                to_iro.send(EventMsg(name="task_result", source="arm",
                                     data={"task": "hand_note", "result": e, "attempt": sm.retries + 1}))
                replies.append(e)
        if held and story.note_in_hand() is None:
            p_, _, _ = G.point_and_axes(q)
            note = p_ - np.array([0, 0, 0.005])  # carried in the jaws
        story.update(t, d.state, phase, note)
        if story.note_in_hand() is not None:
            note = story.note_in_hand()
            held = False
        t += dt
    print("states:", " -> ".join(states))
    print("arm replies:", replies)
    print("story:", *story.log, sep="\n   ")
    subs = [s[3] for s in story.subs]
    assert replies == ["failure", "success"], replies
    for want in ("note_glance", "note_think", "note_do", "note_failure", "note_retry_think", "note_content"):
        assert want in states, (want, states)
    assert "Oops, one more try" in subs and "There you go!" in subs and "Thanks!" in subs, subs
    assert story.note_in_hand() is not None and np.linalg.norm(story.note_in_hand() - story.read_hand) < 0.06
    assert story.finished(t), t
    print(f"ok: finished at {t:.1f} s, note in the person's hand")


if __name__ == "__main__":
    test_story_with_one_failed_grasp()
