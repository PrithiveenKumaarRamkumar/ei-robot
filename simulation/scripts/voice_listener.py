"""Microphone -> Vosk -> "voice" events on the swarm bus (for the real arm; same idea as IRO).

    python scripts/voice_listener.py --model path\to\vosk-model-small-en-us-0.15 [--device N] [--port 5005]

Runs in its own process/env so the arm process needs no audio libraries. Needs
`pip install vosk sounddevice` and a Vosk model (NOT installed yet - ask before installing).
List microphones with:  python -c "import sounddevice; print(sounddevice.query_devices())"
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buddy.bus import DEFAULT_ADDR, Sender  # noqa: E402
from buddy.perception.voice import DEFAULT_WAKE_WORDS, VoskVoice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", type=int, default=DEFAULT_ADDR[1])
    ap.add_argument("--words", default=",".join(DEFAULT_WAKE_WORDS), help="comma-separated grammar")
    a = ap.parse_args()
    tx = Sender((DEFAULT_ADDR[0], a.port))
    dev = int(a.device) if a.device is not None and a.device.isdigit() else a.device
    vv = VoskVoice(a.model, words=[w.strip() for w in a.words.split(",") if w.strip()], device=dev)
    print("listening... (Ctrl+C to stop)")
    try:
        while True:
            for ev in vv.poll():
                tx.send(ev)
                print(f"heard {ev.data['text']!r} -> bus")
            time.sleep(0.05)
    except KeyboardInterrupt:
        vv.close()


if __name__ == "__main__":
    main()
