"""Send fake perception / commands to the buddy sim over UDP (stdlib + PyYAML only).

    python scripts/fake_perception.py keyboard
    python scripts/fake_perception.py script config/demo_m1.yaml
    python scripts/fake_perception.py command bring_cup        # one-off command (e.g. as IRO would)
    python scripts/fake_perception.py event person_approaching # one-off IRO event (optionally --pos x,y,z)
    python scripts/fake_perception.py event voice --text hey   # one-off "voice heard" event
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buddy.bus import DEFAULT_ADDR, Sender  # noqa: E402
from buddy.messages import CommandMsg, EventMsg  # noqa: E402
from buddy.perception.fake import KeyboardPerception, ScriptPerception  # noqa: E402

RATE_HZ = 15


def run_keyboard(tx: Sender) -> None:
    import msvcrt  # Windows console keyboard

    kp = KeyboardPerception()
    print(kp.HELP)
    while True:
        while msvcrt.kbhit():
            ch = msvcrt.getwch().lower()
            if ch == "q":
                print()
                return
            cmd = kp.key(ch)
            if cmd is not None:
                tx.send(cmd)
                print(f"\n[command] {cmd.name}")
        tx.send(kp.msg())
        print("\r" + kp.status(), end="", flush=True)
        time.sleep(1.0 / RATE_HZ)


def run_script(tx: Sender, path: str) -> None:
    sp = ScriptPerception.from_yaml(path)
    t0 = time.time()
    last = 0.0
    while True:
        t = time.time() - t0
        if t > sp.duration:
            break
        tx.send(sp.at(t))
        for c in sp.commands_between(last, t):
            tx.send(c)
            print(f"[{t:5.1f}s] command {c.name}")
        last = t
        time.sleep(1.0 / RATE_HZ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["keyboard", "script", "command", "event"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--text", default="hey", help="event voice: the words heard")
    ap.add_argument("--pos", default=None, help="event person_approaching: x,y,z of the head (buddy frame)")
    ap.add_argument("--port", type=int, default=DEFAULT_ADDR[1])
    a = ap.parse_args()
    tx = Sender((DEFAULT_ADDR[0], a.port))
    if a.mode == "keyboard":
        run_keyboard(tx)
    elif a.mode == "script":
        run_script(tx, a.arg)
    elif a.mode == "event":
        if a.arg == "voice":
            ev = EventMsg(name="voice", data={"text": a.text.lower()}, source="cli_mic")
        else:
            data = {"position": [float(v) for v in a.pos.split(",")]} if a.pos else {}
            ev = EventMsg(name=a.arg, data=data, source="cli_iro")
        tx.send(ev)
        print(f"sent event {ev.name} {ev.data}")
    else:
        tx.send(CommandMsg(name=a.arg, source="cli"))
        print(f"sent command {a.arg!r}")


if __name__ == "__main__":
    main()
