"""'The forgotten note': the person and IRO, scripted around the arm; talks to the arm only via the bus.

IRO -> arm : CommandMsg  {"type": "command", "name": "hand_note", "source": "iro"}   (swarm bus, arm port)
arm -> IRO : EventMsg    {"type": "event", "name": "task_result", "source": "arm",
                          "data": {"task": "hand_note", "result": "success" | "failure", "attempt": n}}
                                                                                  (swarm bus, IRO port)
Storyboard (times in s; after the command everything is event-driven by the arm):
 0   person works at the laptop; arm asleep (curled); IRO idle, half-closed eyes
 3   Person: "Have you seen my note with the meeting time?"
 6   IRO turns its head to the person, eyes open; 7 thinking look, head lifts
 8.5 IRO rolls/turns to face the desk; 10 IRO: "It's on the desk. I'll ask my friend."
 13  IRO sends hand_note on the bus -> the arm wakes, glances, forethought, picks, holds it out
     (failure report -> IRO: "Oops, one more try"; the arm retries by its own rules)
     the person's hand reaches the note when the arm holds it out -> "handoff" -> the arm lets go
 done report -> IRO happy bounce: "There you go!"  Person: "Thanks!"
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..bus import Receiver, Sender
from ..messages import CommandMsg, EventMsg, PerceptionMsg, neutral_emotions
from ..motion.behaviors import seg
from . import note_actors as A

IRO_PORT = 5006


def _ease(u):
    return seg(u, 0.0, 1.0)


def _lerp(a, b, u):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * u


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ForgottenNote:
    T_ASK, T_IRO_TURN, T_THINK, T_ROLL, T_SAY, T_SEND = 3.0, 6.0, 7.0, 8.5, 10.0, 13.0

    def __init__(self, person_head, iro_start, arm_port: int = 5005, iro_port: int = IRO_PORT, iro_face=None):
        self.head0 = np.asarray(person_head, float)
        self.iro0 = iro_start
        self.iro_face = iro_face or (iro_start[0], iro_start[1], math.atan2(-iro_start[1], -iro_start[0]))  # facing the arm
        self.rest_hand = np.array([0.73, -0.10, 0.035])
        self.read_hand = np.array([0.80, -0.13, 0.27])
        self.tx = Sender(("127.0.0.1", arm_port))
        self.rx = Receiver(("127.0.0.1", iro_port))
        self.subs: list[tuple[float, float, str, str]] = [
            (self.T_ASK, self.T_ASK + 3.0, "Person", "Have you seen my note with the meeting time?"),
            (self.T_SAY, self.T_SAY + 3.0, "IRO", "It's on the desk. I'll ask my friend."),
        ]
        self.bus_log: list[tuple[float, str]] = []
        self.sent = False
        self.fail_t: float | None = None
        self.done_t: float | None = None
        self.reach_t: float | None = None
        self.taken_t: float | None = None
        self.attach_t: float | None = None
        self.note_offset = np.zeros(3)
        self.hand_target = self.rest_hand.copy()
        self.hand = self.rest_hand.copy()
        self.lean = 0.0
        self.person: A.PersonPose | None = None
        self.iro = A.IroPose(*iro_start, expr="half")
        self.log: list[str] = []

    # ------------------------------------------------------------------ bus
    def _bus_text(self, direction, msg) -> str:
        d = {"type": msg.type, "name": msg.name}
        if isinstance(msg, EventMsg):
            d["data"] = msg.data
        d["source"] = msg.source
        return f"{direction}  " + json.dumps(d, separators=(", ", ": "))

    def _poll_bus(self, t):
        for m in self.rx.poll():
            if isinstance(m, EventMsg) and m.name == "task_result":
                self.bus_log.append((t, self._bus_text("arm -> IRO", m)))
                res = m.data.get("result")
                if res == "failure" and self.done_t is None:
                    self.fail_t = t
                    self.subs.append((t + 0.4, t + 3.2, "IRO", "Oops, one more try"))
                    self.log.append(f"{t:6.1f}s IRO heard: failure (attempt {m.data.get('attempt')})")
                elif res == "success" and self.done_t is None:
                    self.done_t = t
                    self.subs.append((t + 0.3, t + 2.7, "IRO", "There you go!"))
                    self.subs.append((t + 2.9, t + 4.7, "Person", "Thanks!"))
                    self.log.append(f"{t:6.1f}s IRO heard: success")

    # ------------------------------------------------------------------ main update
    def update(self, t: float, arm_state: str, arm_phase: str, note_pos) -> None:
        if not self.sent and t >= self.T_SEND:
            cmd = CommandMsg(name="hand_note", source="iro", t=t)
            self.tx.send(cmd)
            self.sent = True
            self.bus_log.append((t, self._bus_text("IRO -> arm", cmd)))
            self.log.append(f"{t:6.1f}s IRO -> bus: hand_note")
        self._poll_bus(t)
        self._update_iro(t)
        self._update_person(t, arm_state, arm_phase, np.asarray(note_pos, float))

    def _update_iro(self, t):
        x0, y0, yaw0 = self.iro0
        xf, yf, yawf = self.iro_face
        ip = A.IroPose(x0, y0, yaw0, expr="half", head_lift=0.08 * math.sin(2 * math.pi * t / 4.0))
        if t >= self.T_IRO_TURN:  # head turns to the person, eyes open
            to_person = math.atan2(self.head0[1] - y0, self.head0[0] - x0)
            u = _ease((t - self.T_IRO_TURN) / 0.9)
            ip.head_yaw = _wrap(to_person - yaw0) * u
            ip.expr = "open"
            ip.head_lift = 0.0
        if t >= self.T_THINK:
            ip.expr = "think"
            ip.head_lift = 0.6 * _ease((t - self.T_THINK) / 0.5)
        if t >= self.T_ROLL:  # roll and turn to face the desk; head straightens
            u = _ease((t - self.T_ROLL) / 1.5)
            ip.x, ip.y = _lerp((x0, y0), (xf, yf), u)
            ip.yaw = yaw0 + _wrap(yawf - yaw0) * u
            to_person = math.atan2(self.head0[1] - y0, self.head0[0] - x0)
            ip.head_yaw = _wrap(to_person - yaw0) * (1 - u)
            ip.head_lift = 0.6 * (1 - u) + 0.2 * u
            ip.expr = "open"
        if t >= self.T_SAY:
            ip.head_lift = 0.2 + 0.1 * math.sin(2 * math.pi * (t - self.T_SAY) / 1.2) * (t < self.T_SAY + 3.0)
        if self.fail_t is not None and (self.done_t is None) and t < self.fail_t + 3.4:
            ip.expr = "think" if t < self.fail_t + 1.2 else "open"
            ip.head_lift = 0.45
        if self.done_t is not None:
            dt_ = t - self.done_t
            ip.expr = "happy"
            ip.bounce = 0.028 * abs(math.sin(2 * math.pi * dt_ / 0.55)) if dt_ < 1.65 else 0.0
            ip.head_lift = 0.5
        self.iro = ip

    def _update_person(self, t, arm_state, arm_phase, note_pos):
        head_turn = np.array([-0.01, 0.0, -0.03])  # looking down at the laptop
        typing = self.rest_hand + np.array([0.01 * math.sin(3.1 * t), 0.008 * math.sin(2.3 * t),
                                            0.008 * abs(math.sin(7.0 * t))])
        hand, lean = typing, 0.0
        if self.T_ASK - 0.3 <= t < self.T_SEND:  # talking with IRO: look toward it
            head_turn = np.array([-0.015, 0.035, 0.0])
            hand = self.rest_hand
        if self.sent and arm_state != "sleep":  # watching the arm
            head_turn = np.array([-0.03, 0.02, -0.01])
            hand = self.rest_hand
        # reach for the note when the arm holds it out
        d = self.head0[:2] / np.linalg.norm(self.head0[:2])
        target = note_pos + np.array([A.HAND_ON_NOTE[0] * d[0], A.HAND_ON_NOTE[0] * d[1], A.HAND_ON_NOTE[2]])
        if self.reach_t is None and arm_state == "note_do" and arm_phase in ("here you go", "wait for the hand"):
            self.reach_t = t + 0.6
            self.log.append(f"{t:6.1f}s person reaches for the note")
        if self.reach_t is not None and self.attach_t is None and t >= self.reach_t:
            u = _ease((t - self.reach_t) / 1.4)
            hand = _lerp(self.rest_hand, target, u)
            lean = 0.08 * u
            head_turn = np.array([-0.03, 0.01, -0.02])
            if u >= 1.0 and self.taken_t is None:
                self.taken_t = t
                self.log.append(f"{t:6.1f}s the hand has the note")
        if self.taken_t is not None and self.attach_t is None:
            hand, lean = target, 0.08
            if arm_phase in ("let go", "withdraw") or t > self.taken_t + 1.0:
                self.attach_t = t
                self.hand_at_attach = target.copy()
                self.note_offset = note_pos - target
                self.log.append(f"{t:6.1f}s note attached to the hand")
        if self.attach_t is not None:  # bring it in front of the face and read it
            u = _ease((t - self.attach_t) / 1.4)
            hand = _lerp(self.hand_at_attach, self.read_hand, u)
            lean = 0.08 * (1 - u) + 0.02 * u
            head_turn = np.array([-0.02, 0.0, -0.04])
        self.hand = hand
        self.lean = lean
        self.person = A.person_pose(self.head0, hand, lean=lean, head_turn=head_turn)
        self._hand_now = hand

    # ------------------------------------------------------------------ outputs
    @property
    def handoff(self) -> bool:
        return self.taken_t is not None

    def note_in_hand(self) -> np.ndarray | None:
        return None if self.attach_t is None else self._hand_now + self.note_offset

    def truth(self, t: float) -> PerceptionMsg:
        emo = neutral_emotions()
        if self.done_t is not None and t > self.done_t + 2.6:
            emo = {**{k: 0.0 for k in emo}, "happy": 0.8, "neutral": 0.2}
        return PerceptionMsg(present=True, intent=0.5, emotions=emo, head_pos=[float(v) for v in self.person.head],
                             t=t, source="sim_person").validate()

    def subtitle(self, t: float):
        cur = [s for s in self.subs if s[0] <= t < s[1]]
        return (cur[-1][2], cur[-1][3]) if cur else None

    def bus_lines(self, t: float, show: float = 5.0):
        out = []
        for tb, text in self.bus_log[-3:]:
            age = t - tb
            if 0 <= age < show:
                out.append((text, min(1.0, (show - age) / 1.0)))
        return out

    def finished(self, t: float) -> bool:
        return self.done_t is not None and t > self.done_t + 6.5
