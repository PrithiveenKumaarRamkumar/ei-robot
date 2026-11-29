"""Rule-driven behaviour state machine. Pure Python (+ PyYAML); no simulator dependencies.

Usage:
    sm = StateMachine.from_yaml("config/rules.yaml")
    out = sm.update(now, perception_msgs, command_msgs, task_events)
    out.state, out.behavior, out.gaze, out.params, out.changed
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import yaml

from ..messages import EMOTIONS, CommandMsg, EventMsg, PerceptionMsg, neutral_emotions
from ..perception.voice import DEFAULT_WAKE_WORDS, is_wake_phrase
from .expr import Expr, RuleError


@dataclass
class Perceived:
    """Smoothed view of the person, built from PerceptionMsg stream."""

    present: bool = False
    in_view: bool = False  # seen in the latest frame (False while only remembered)
    intent: float = 0.0
    emotions: dict[str, float] = field(default_factory=neutral_emotions)
    head: list[float] | None = None
    last_head: list[float] | None = None  # where the person was last seen (kept after they leave)
    distance: float = 99.0
    approach_speed: float = 0.0
    present_since: float | None = None
    absent_since: float = 0.0
    last_msg_t: float = -1.0


@dataclass
class Decision:
    state: str
    behavior: str
    gaze: str
    params: dict[str, Any]
    changed: bool
    reason: str = ""
    seq: int = 0  # increments on every state change (so a re-entered state restarts its behaviour)


@dataclass
class _Transition:
    src: set[str] | None  # None = any
    dst: str
    when: Expr
    hold: float = 0.0
    urgent: bool = False
    consume: bool = False
    do: str = ""
    true_since: float | None = None


class StateMachine:
    PERCEPTION_TIMEOUT = 1.5  # s without messages -> treat as nobody present

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        sm = cfg.get("smoothing", {})
        self.a_intent = float(sm.get("intent", 0.25))
        self.a_emotion = float(sm.get("emotion", 0.15))
        self.a_head = float(sm.get("head", 0.4))
        self.command_timeout = float(cfg.get("command_timeout", 15))
        self.event_timeout = float(cfg.get("event_timeout", 3))
        self.wake_mode = str(cfg.get("wake_mode", "iro"))
        if self.wake_mode not in ("iro", "alone"):
            raise RuleError(f"wake_mode must be 'iro' or 'alone', not {self.wake_mode!r}")
        self.wake_words = tuple(cfg.get("wake_words", DEFAULT_WAKE_WORDS))
        self.states: dict[str, dict[str, Any]] = cfg["states"]
        for name, s in self.states.items():
            if "behavior" not in s:
                raise RuleError(f"state {name!r} has no behavior")
            if s.get("then") and s["then"] not in self.states:
                raise RuleError(f"state {name!r}: then -> unknown state {s['then']!r}")
        self.transitions: list[_Transition] = []
        for i, t in enumerate(cfg.get("transitions", [])):
            src = t.get("from", "*")
            src_set = None if src == "*" else set([src] if isinstance(src, str) else src)
            for s in src_set or ():
                if s not in self.states:
                    raise RuleError(f"transition {i}: unknown from-state {s!r}")
            if t["to"] not in self.states:
                raise RuleError(f"transition {i}: unknown to-state {t['to']!r}")
            self.transitions.append(
                _Transition(
                    src=src_set,
                    dst=t["to"],
                    when=Expr(str(t["when"])),
                    hold=float(t.get("hold", 0.0)),
                    urgent=bool(t.get("urgent", False)),
                    consume=bool(t.get("consume", False)),
                    do=str(t.get("do", "")),
                )
            )
        self.p = Perceived()
        self.state = cfg.get("initial", "sleep")
        self.state_since = 0.0
        self.command = ""
        self.command_t = 0.0
        self.event, self.event_t = "", 0.0
        self.voice, self.voice_t = "", 0.0
        self.task_result = ""
        self.retries = 0
        self.seq = 0
        self.behavior_done = False
        self._started = False
        # validate expressions against a sample environment
        env = self._env(0.0)
        for t in self.transitions:
            t.when(env)

    @classmethod
    def from_yaml(cls, path: str) -> StateMachine:
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    # ---------------------------------------------------------------- perception smoothing
    def _ingest(self, msg: PerceptionMsg, now: float) -> None:
        p = self.p
        dt = max(1e-3, now - p.last_msg_t) if p.last_msg_t >= 0 else None
        p.last_msg_t = now
        if msg.present and msg.head_pos is not None:
            if not p.present:
                p.present_since = now
                p.head = list(msg.head_pos)
                p.approach_speed = 0.0
            else:
                p.head = [(1 - self.a_head) * h + self.a_head * m for h, m in zip(p.head, msg.head_pos)]
            dist = math.dist(p.head, (0.0, 0.0, 0.0))
            if dt is not None and p.distance < 50:
                inst = (p.distance - dist) / dt
                p.approach_speed = 0.7 * p.approach_speed + 0.3 * inst
            p.distance = dist
            p.present = True
            p.in_view = msg.in_view if msg.in_view is not None else True
            p.last_head = list(p.head)
        else:
            if p.present:
                p.absent_since = now
            p.present = False
            p.in_view = False
            p.present_since = None
            p.head = None
            p.distance = 99.0
            p.approach_speed = 0.0
        target_intent = msg.intent if msg.present else 0.0
        p.intent += self.a_intent * (target_intent - p.intent)
        target_emo = msg.emotions if msg.present else neutral_emotions()
        for e in EMOTIONS:
            p.emotions[e] += self.a_emotion * (target_emo.get(e, 0.0) - p.emotions[e])

    def _env(self, now: float) -> dict[str, Any]:
        p = self.p
        return {
            "present": p.present,
            "intent": p.intent,
            "emotion": dict(p.emotions),
            "top_emotion": max(p.emotions, key=p.emotions.get),
            "distance": p.distance,
            "approach_speed": p.approach_speed,
            "present_for": (now - p.present_since) if p.present_since is not None else 0.0,
            "absent_for": 0.0 if p.present else now - p.absent_since,
            "in_state_for": now - self.state_since,
            "command": self.command,
            "wake_mode": self.wake_mode,
            "event": self.event,
            "voice": self.voice,
            "wake_word": bool(self.voice) and is_wake_phrase(self.voice, self.wake_words),
            "in_view": p.present and p.in_view,
            "task_result": self.task_result,
            "retries": self.retries,
        }

    # ---------------------------------------------------------------- main update
    def update(
        self,
        now: float,
        perception: list[PerceptionMsg] = (),
        commands: list[CommandMsg] = (),
        events: list[str] = (),
        observations: list[EventMsg] = (),
    ) -> Decision:
        if not self._started:
            self._started = True
            self.state_since = now
            self.p.absent_since = now
        for m in perception:
            self._ingest(m, now)
        if self.p.last_msg_t >= 0 and now - self.p.last_msg_t > self.PERCEPTION_TIMEOUT and self.p.present:
            self._ingest(PerceptionMsg(present=False), now)
        for c in commands:
            if c.name:
                self.command, self.command_t = c.name, now
        for ob in observations:
            if ob.name == "voice":
                self.voice, self.voice_t = str(ob.data.get("text", "")).lower(), now
            elif ob.name:
                self.event, self.event_t = ob.name, now
                pos = ob.data.get("position") if isinstance(ob.data, dict) else None
                if pos is not None and not self.p.present:
                    self.p.last_head = [float(v) for v in pos]  # where to look (e.g. IRO saw them there)
        if self.event and now - self.event_t > self.event_timeout:
            self.event = ""
        if self.voice and now - self.voice_t > self.event_timeout:
            self.voice = ""
        if self.command and now - self.command_t > self.command_timeout:
            print(f"[decision] dropping unhandled command {self.command!r}")
            self.command = ""
        for e in events:
            if e in ("success", "failure"):
                self.task_result = e
            elif e == "done":
                self.behavior_done = True

        st = self.states[self.state]
        env = self._env(now)
        in_state = env["in_state_for"]
        # timed exit
        if st.get("then") and ((st.get("max_time") and in_state >= st["max_time"]) or self.behavior_done):
            return self._go(st["then"], now, "timeout" if not self.behavior_done else "behaviour done")
        min_ok = in_state >= float(st.get("min_time", 0.0))
        for i, t in enumerate(self.transitions):
            if t.src is not None and self.state not in t.src:
                t.true_since = None
                continue
            ok = bool(t.when(env))
            if not ok:
                t.true_since = None
                continue
            if t.true_since is None:
                t.true_since = now
            if now - t.true_since < t.hold:
                continue
            if not (min_ok or t.urgent):
                continue
            if t.consume:
                self.command = ""
                self.event = ""
                self.voice = ""
            if t.do == "start_task":
                self.retries = 0
            elif t.do == "retry":
                self.retries += 1
            return self._go(t.dst, now, f"rule {i}: {t.when.src}")
        return self._decision(changed=False)

    def _go(self, dst: str, now: float, reason: str) -> Decision:
        self.state = dst
        self.state_since = now
        self.task_result = ""
        self.behavior_done = False
        self.seq += 1
        for t in self.transitions:
            t.true_since = None
        return self._decision(changed=True, reason=reason)

    def _decision(self, changed: bool, reason: str = "") -> Decision:
        st = self.states[self.state]
        params = dict(st.get("params", {}) or {})
        params.update((st.get("mode_params", {}) or {}).get(self.wake_mode, {}) or {})  # per wake_mode extras
        return Decision(
            state=self.state,
            behavior=st["behavior"],
            gaze=st.get("gaze", "none"),
            params=params,
            changed=changed,
            reason=reason,
            seq=self.seq,
        )
