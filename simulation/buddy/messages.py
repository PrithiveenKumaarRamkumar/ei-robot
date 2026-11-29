"""The one message format shared by perception, decision and action (stdlib only).

PerceptionMsg  perception -> decision   (wrist camera, webcam, fake keyboard, fake script)
CommandMsg     task source -> decision  (IRO companion robot, keyboard, script): "do this"
EventMsg       observer -> decision     (IRO over the swarm bus, microphone): "this happened"

Wire format: one JSON object per UDP datagram, e.g.
  {"type": "perception", "t": 12.3, "present": true, "intent": 0.82,
   "emotions": {"angry": 0.0, ..., "neutral": 0.04}, "head_pos": [0.55, 0.10, 0.35], "source": "fake"}
  {"type": "command", "t": 12.3, "name": "bring_cup", "source": "iro"}
  {"type": "event", "t": 12.3, "name": "person_approaching", "source": "iro", "data": {"position": [1.4, 0.2, 0.42]}}
  {"type": "event", "t": 12.3, "name": "voice", "source": "mic", "data": {"text": "hey"}}

head_pos is metres in the buddy frame: origin at the robot base on the desk, x toward the user,
y left, z up. None/null when nobody is present.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")  # DeepFace order


def neutral_emotions() -> dict[str, float]:
    return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}


@dataclass
class PerceptionMsg:
    present: bool = False
    intent: float = 0.0
    emotions: dict[str, float] = field(default_factory=neutral_emotions)
    head_pos: list[float] | None = None
    t: float = field(default_factory=time.time)
    source: str = "unknown"
    in_view: bool | None = None  # seen in this very frame (None = same as present); False = remembered only
    type: str = "perception"

    def validate(self) -> PerceptionMsg:
        self.intent = float(min(1.0, max(0.0, self.intent)))
        emo = {e: float(max(0.0, self.emotions.get(e, 0.0))) for e in EMOTIONS}
        s = sum(emo.values())
        self.emotions = {e: v / s for e, v in emo.items()} if s > 1e-9 else neutral_emotions()
        if not self.present:
            self.head_pos = None
        elif self.head_pos is not None:
            self.head_pos = [float(v) for v in self.head_pos][:3]
        return self


@dataclass
class EventMsg:
    """Something an observer noticed. Names in use:
    person_approaching  (IRO; data.position = [x, y, z] of the person's head in the buddy frame, if known)
    voice               (microphone speech recogniser; data.text = recognised words, lower case)
    """

    name: str = ""
    data: dict = field(default_factory=dict)
    t: float = field(default_factory=time.time)
    source: str = "unknown"
    type: str = "event"


@dataclass
class CommandMsg:
    name: str = ""
    t: float = field(default_factory=time.time)
    source: str = "unknown"
    type: str = "command"


def encode(msg: PerceptionMsg | CommandMsg | EventMsg) -> bytes:
    return json.dumps(asdict(msg)).encode("utf-8")


def decode(data: bytes) -> PerceptionMsg | CommandMsg | EventMsg | None:
    try:
        d = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    kind = d.pop("type", None)
    try:
        if kind == "perception":
            return PerceptionMsg(**{k: v for k, v in d.items() if k in PerceptionMsg.__dataclass_fields__}).validate()
        if kind == "command":
            return CommandMsg(**{k: v for k, v in d.items() if k in CommandMsg.__dataclass_fields__})
        if kind == "event":
            ev = EventMsg(**{k: v for k, v in d.items() if k in EventMsg.__dataclass_fields__})
            ev.data = ev.data if isinstance(ev.data, dict) else {}
            return ev
    except TypeError:
        return None
    return None
