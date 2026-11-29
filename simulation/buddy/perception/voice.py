"""Voice cues for waking the arm: one interface, a simulated source now, Vosk on a USB mic later.

    listener.poll() -> list[EventMsg]      # EventMsg(name="voice", data={"text": "hey"}, source=...)

ScriptedVoice  sim: phrases at scripted times (from the demo YAML `voice:` list).
VoskVoice      real arm: offline speech recognition (Vosk) on a USB microphone near the arm, the
               same approach as IRO. Runs the audio callback on its own thread; poll() is cheap.
               Needs `pip install vosk sounddevice` and a Vosk model folder (e.g.
               vosk-model-small-en-us-0.15) - NOT installed in this project yet; ask before
               installing. A restricted grammar (the wake words + "[unk]") makes small models
               fast and robust.
Either can also run as a separate process and send its events over the bus
(scripts/voice_listener.py), so the arm process doesn't need audio libraries.
"""

from __future__ import annotations

import json
import queue
import time
from typing import Protocol

from ..messages import EventMsg

DEFAULT_WAKE_WORDS = ("hey", "hello", "hi buddy", "buddy")


class VoiceListener(Protocol):
    def poll(self) -> list[EventMsg]: ...


class ScriptedVoice:
    """Simulated "voice heard" events at scripted times: [{t: 12.0, text: hey}, ...]."""

    def __init__(self, items: list[dict] | None):
        self.items = sorted(((float(i["t"]), str(i.get("text", "hey")).lower()) for i in (items or [])))
        self.k = 0

    def at(self, t: float) -> list[EventMsg]:
        out = []
        while self.k < len(self.items) and self.items[self.k][0] <= t:
            tt, text = self.items[self.k]
            out.append(EventMsg(name="voice", data={"text": text}, t=tt, source="sim_mic"))
            self.k += 1
        return out


class VoskVoice:
    """Real microphone + Vosk. Emits an EventMsg for each final recognised phrase."""

    def __init__(self, model_path: str, words=DEFAULT_WAKE_WORDS, device=None, samplerate: int = 16000):
        try:
            import sounddevice as sd  # noqa: F401
            from vosk import KaldiRecognizer, Model
        except ImportError as e:  # pragma: no cover - not installed in the sim env
            raise RuntimeError("VoskVoice needs `pip install vosk sounddevice` (not installed yet; ask first)") from e
        import sounddevice as sd

        self._q: queue.Queue[bytes] = queue.Queue()
        grammar = json.dumps(list(words) + ["[unk]"])
        self.rec = KaldiRecognizer(Model(model_path), samplerate, grammar)
        self.stream = sd.RawInputStream(samplerate=samplerate, blocksize=4000, dtype="int16", channels=1,
                                        device=device, callback=lambda data, *_: self._q.put(bytes(data)))
        self.stream.start()

    def poll(self) -> list[EventMsg]:
        out = []
        while not self._q.empty():
            if self.rec.AcceptWaveform(self._q.get_nowait()):
                text = json.loads(self.rec.Result()).get("text", "").strip()
                if text and text != "[unk]":
                    out.append(EventMsg(name="voice", data={"text": text}, t=time.time(), source="vosk"))
        return out

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


def is_wake_phrase(text: str, words=DEFAULT_WAKE_WORDS) -> bool:
    t = f" {text.lower().strip()} "
    return any(f" {w} " in t for w in words)
