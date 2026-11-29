"""Fake perception: scripted timeline and keyboard-driven person (no webcam needed).

Script format (YAML):
    duration: 90
    keyframes:                 # head / intent / emotion interpolate linearly; present holds
      - {t: 0,  present: false}
      - {t: 6,  present: true, head: [1.5, 0.35, 0.38], intent: 0.1, emotion: neutral}
      - {t: 12, head: [0.6, 0.1, 0.38], intent: 0.85}
      - {t: 30, emotion: happy}          # name -> mostly that emotion
      - {t: 40, emotion: {sad: 0.7, neutral: 0.3}}
    commands:
      - {t: 48, name: remind}
"""

from __future__ import annotations

import numpy as np
import yaml

from ..messages import EMOTIONS, CommandMsg, EventMsg, PerceptionMsg, neutral_emotions


def emotion_vec(spec) -> dict[str, float]:
    if spec is None:
        return neutral_emotions()
    if isinstance(spec, str):
        if spec not in EMOTIONS:
            raise ValueError(f"unknown emotion {spec!r}; use one of {EMOTIONS}")
        d = {e: 0.0 for e in EMOTIONS}
        d[spec] = 0.85
        d["neutral"] += 0.15
        return d
    d = {e: float(spec.get(e, 0.0)) for e in EMOTIONS}
    s = sum(d.values()) or 1.0
    return {e: v / s for e, v in d.items()}


class ScriptPerception:
    def __init__(self, cfg: dict):
        self.duration = float(cfg.get("duration", 60))
        kfs = sorted(cfg.get("keyframes", []), key=lambda k: k["t"])
        # forward-fill every channel so each keyframe is complete
        state = {"present": False, "head": [1.5, 0.0, 0.38], "intent": 0.0, "emotion": neutral_emotions()}
        self.kf = []
        for k in kfs:
            state = dict(state)
            if "present" in k:
                state["present"] = bool(k["present"])
            if "head" in k:
                state["head"] = [float(v) for v in k["head"]]
            if "intent" in k:
                state["intent"] = float(k["intent"])
            if "emotion" in k:
                state["emotion"] = emotion_vec(k["emotion"])
            self.kf.append((float(k["t"]), state, set(k)))
        self.cmds = sorted(((float(c["t"]), str(c["name"])) for c in cfg.get("commands", [])))
        self.voice = cfg.get("voice", [])  # [{t, text}] simulated "voice heard" (see perception/voice.py)
        self.events = sorted(((float(e["t"]), e) for e in cfg.get("events", [])), key=lambda x: x[0])  # scripted observer events

    @classmethod
    def from_yaml(cls, path: str) -> ScriptPerception:
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    def _channel(self, t: float, key: str):
        """Linear interpolation toward the next keyframe that sets this channel."""
        prev = None
        for i, (tk, st, keys) in enumerate(self.kf):
            if tk <= t:
                prev = (tk, st)
            else:
                if prev is None:
                    return st[key]
                nxt = next(((tj, sj) for tj, sj, kj in self.kf[i:] if key in kj), None)
                if nxt is None:
                    return prev[1][key]
                (t0, s0), (t1, s1) = prev, nxt
                u = (t - t0) / max(1e-6, t1 - t0)
                a, b = s0[key], s1[key]
                if isinstance(a, dict):
                    return {e: a[e] + (b[e] - a[e]) * u for e in a}
                return list(np.asarray(a) + (np.asarray(b) - np.asarray(a)) * u) if isinstance(a, list) else a + (b - a) * u
        return prev[1][key] if prev else None

    def at(self, t: float) -> PerceptionMsg:
        present = False
        for tk, st, _ in self.kf:
            if tk <= t:
                present = st["present"]
        return PerceptionMsg(
            present=present,
            intent=self._channel(t, "intent") if present else 0.0,
            emotions=self._channel(t, "emotion"),
            head_pos=[float(v) for v in self._channel(t, "head")] if present else None,
            t=t,
            source="fake_script",
        ).validate()

    def commands_between(self, t0: float, t1: float) -> list[CommandMsg]:
        return [CommandMsg(name=n, t=tc, source="fake_script") for tc, n in self.cmds if t0 < tc <= t1]


class KeyboardPerception:
    """State edited by key presses; see HELP."""

    HELP = """keys:  p present on/off | w/s closer/farther | a/d left/right | r/f head up/down
       i/k intent up/down | 1 angry 2 disgust 3 fear 4 happy 5 sad 6 surprise 7 neutral
       c bring_cup | o offer_cup | n dance | m remind | z sleep
       h voice "hey" (mic) | j IRO: person approaching | q quit"""
    EMO_KEYS = {str(i + 1): e for i, e in enumerate(EMOTIONS)}
    CMD_KEYS = {"c": "bring_cup", "o": "offer_cup", "n": "dance", "m": "remind", "z": "sleep"}

    def __init__(self):
        self.present = False
        self.head = np.array([0.9, 0.0, 0.38])
        self.intent = 0.2
        self.emotion = "neutral"

    def key(self, ch: str) -> CommandMsg | None:
        step = 0.05
        if ch == "p":
            self.present = not self.present
        elif ch == "w":
            self.head[0] = max(0.25, self.head[0] - step)
        elif ch == "s":
            self.head[0] += step
        elif ch == "a":
            self.head[1] += step
        elif ch == "d":
            self.head[1] -= step
        elif ch == "r":
            self.head[2] += step
        elif ch == "f":
            self.head[2] = max(0.05, self.head[2] - step)
        elif ch == "i":
            self.intent = min(1.0, self.intent + 0.1)
        elif ch == "k":
            self.intent = max(0.0, self.intent - 0.1)
        elif ch in self.EMO_KEYS:
            self.emotion = self.EMO_KEYS[ch]
        elif ch in self.CMD_KEYS:
            return CommandMsg(name=self.CMD_KEYS[ch], source="keyboard")
        elif ch == "h":
            return EventMsg(name="voice", data={"text": "hey"}, source="keyboard_mic")
        elif ch == "j":
            pos = list(map(float, self.head)) if self.present else None
            return EventMsg(name="person_approaching", data={"position": pos} if pos else {}, source="keyboard_iro")
        return None

    def msg(self) -> PerceptionMsg:
        return PerceptionMsg(
            present=self.present,
            intent=self.intent,
            emotions=emotion_vec(self.emotion),
            head_pos=list(map(float, self.head)) if self.present else None,
            source="fake_keyboard",
        ).validate()

    def status(self) -> str:
        h = self.head
        return (
            f"present={'Y' if self.present else 'n'} head=({h[0]:.2f},{h[1]:+.2f},{h[2]:.2f}) "
            f"intent={self.intent:.1f} emotion={self.emotion:8s}"
        )
