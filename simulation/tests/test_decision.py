"""Decision-layer checks (no simulator). Run: python tests/test_decision.py"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from buddy.decision.expr import Expr, RuleError  # noqa: E402
from buddy.decision.state_machine import StateMachine  # noqa: E402
from buddy.messages import CommandMsg, PerceptionMsg, decode, encode  # noqa: E402
from buddy.perception.fake import emotion_vec  # noqa: E402

RULES = os.path.join(ROOT, "config", "rules.yaml")


def test_expr_is_safe():
    env = {"present": True, "intent": 0.7, "emotion": {"sad": 0.2}, "command": "dance"}
    assert Expr("present and intent > 0.6")(env)
    assert not Expr("emotion.sad > 0.5")(env)
    assert Expr("command == 'dance'")(env)
    for bad in ("__import__('os')", "open('x')", "intent[0]", "(lambda: 1)()", "emotion.__class__"):
        try:
            Expr(bad)(env)
        except RuleError:
            continue
        raise AssertionError(f"should reject {bad!r}")


def test_message_roundtrip():
    m = PerceptionMsg(present=True, intent=1.4, emotions={"happy": 2, "sad": 2}, head_pos=[0.5, 0, 0.4]).validate()
    assert m.intent == 1.0 and abs(sum(m.emotions.values()) - 1) < 1e-9
    m2 = decode(encode(m))
    assert m2.head_pos == [0.5, 0.0, 0.4] and m2.emotions["happy"] == 0.5
    assert decode(b"not json") is None
    assert decode(encode(CommandMsg(name="bring_cup"))).name == "bring_cup"


def _feed(sm, t0, t1, msg, dt=1 / 15, cmds_at=None, events_at=None):
    t = t0
    out = None
    while t < t1:
        cmds = [CommandMsg(name=cmds_at[1])] if cmds_at and abs(t - cmds_at[0]) < dt / 2 else []
        evs = [events_at[1]] if events_at and abs(t - events_at[0]) < dt / 2 else []
        out = sm.update(t, [msg], cmds, evs)
        t += dt
    return out


def test_wake_listen_sleep():
    sm = StateMachine.from_yaml(RULES)
    nobody = PerceptionMsg(present=False)
    assert _feed(sm, 0, 3, nobody).state == "sleep"
    person = PerceptionMsg(present=True, intent=0.9, head_pos=[0.6, 0, 0.4]).validate()
    assert _feed(sm, 3, 6, person).state in ("notice", "wake")  # forethought before waking
    assert _feed(sm, 6, 9, person).state == "listen"
    assert _feed(sm, 9, 10, nobody).state == "left_alone"  # disappointed reaction
    assert _feed(sm, 10, 15, nobody).state == "sleep"


def test_emotions_and_startle():
    sm = StateMachine.from_yaml(RULES)
    base = dict(present=True, intent=0.9, head_pos=[0.6, 0, 0.4])
    _feed(sm, 0, 10, PerceptionMsg(**base).validate())
    assert _feed(sm, 10, 14, PerceptionMsg(**base, emotions=emotion_vec("happy")).validate()).state == "happy"
    assert _feed(sm, 14, 20, PerceptionMsg(**base, emotions=emotion_vec("sad")).validate()).state == "sad"
    assert _feed(sm, 20, 21.5, PerceptionMsg(**base, emotions=emotion_vec("surprise")).validate()).state == "startle"


def test_comfort_success_reaction():
    sm = StateMachine.from_yaml(RULES)
    base = dict(present=True, intent=0.9, head_pos=[0.6, 0, 0.4])
    _feed(sm, 0, 10, PerceptionMsg(**base).validate())
    assert _feed(sm, 10, 16, PerceptionMsg(**base, emotions=emotion_vec("sad")).validate()).state == "sad"
    assert _feed(sm, 16, 19, PerceptionMsg(**base, emotions=emotion_vec("happy")).validate()).state == "comforted"
    assert _feed(sm, 19, 22, PerceptionMsg(**base, emotions=emotion_vec("happy")).validate()).state == "happy"


def test_bring_cup_failure_retry_once():
    sm = StateMachine.from_yaml(RULES)
    p = PerceptionMsg(present=True, intent=0.9, head_pos=[0.6, 0, 0.4]).validate()
    _feed(sm, 0, 10, p)
    seen = []
    t, dt = 10.0, 1 / 15
    sent = False
    while t < 40:
        cmds = [] if sent else [CommandMsg(name="bring_cup")]
        sent = True
        evs = ["failure"] if sm.state == "cup_pick" and t - sm.state_since > 1.0 else []
        out = sm.update(t, [p], cmds, evs)
        if not seen or seen[-1] != out.state:
            seen.append(out.state)
        t += dt
    expect = ["cup_glance", "cup_think", "cup_pick", "cup_failure", "cup_retry_think", "cup_pick", "cup_failure", "cup_gave_up", "listen"]
    assert seen[: len(expect)] == expect, seen


def _task_flow(command, pick_state, fail_first):
    sm = StateMachine.from_yaml(RULES)
    p = PerceptionMsg(present=True, intent=0.9, head_pos=[0.6, 0, 0.4]).validate()
    _feed(sm, 0, 10, p)
    seen, t, dt, sent, attempts = [], 10.0, 1 / 15, False, 0
    while t < 60:
        cmds = [] if sent else [CommandMsg(name=command)]
        sent = True
        evs = []
        if sm.state == pick_state and t - sm.state_since > 1.0:
            evs = ["failure" if attempts < fail_first else "success"]
            attempts += 1
        out = sm.update(t, [p], cmds, evs)
        if not seen or seen[-1] != out.state:
            seen.append(out.state)
        t += dt
    return seen


def test_offer_cup_flow():
    ok = _task_flow("offer_cup", "offer_do", fail_first=0)
    assert ok[:5] == ["offer_glance", "offer_think", "offer_do", "offer_content", "listen"], ok
    retry = _task_flow("offer_cup", "offer_do", fail_first=1)
    assert retry[:7] == ["offer_glance", "offer_think", "offer_do", "offer_failure", "offer_retry_think", "offer_do",
                         "offer_content"], retry
    give_up = _task_flow("offer_cup", "offer_do", fail_first=9)
    assert give_up[:8] == ["offer_glance", "offer_think", "offer_do", "offer_failure", "offer_retry_think", "offer_do",
                           "offer_failure", "offer_gave_up"], give_up


def test_wake_command_from_curl():
    sm = StateMachine.from_yaml(RULES)
    _feed(sm, 0, 3, PerceptionMsg(present=False))
    out = sm.update(3.0, [], [CommandMsg(name="wake")], [])
    assert out.state == "wake" and sm.command == ""


def _sleeping(mode):
    sm = StateMachine.from_yaml(RULES)
    sm.wake_mode = mode
    _feed(sm, 0, 5, PerceptionMsg(present=False))
    assert sm.state == "sleep"
    return sm


def test_wake_paths_follow_wake_mode():
    from buddy.messages import EventMsg

    iro_ev = EventMsg(name="person_approaching", data={"position": [1.5, 0.3, 0.43]}, source="iro")
    voice = EventMsg(name="voice", data={"text": "hey there"}, source="mic")
    other = EventMsg(name="voice", data={"text": "what time is it"}, source="mic")
    sm = _sleeping("iro")
    assert sm.update(5.0, [], [], [], [voice]).state == "sleep", "voice must not wake in iro mode"
    out = sm.update(5.1, [], [], [], [iro_ev])
    assert out.state == "notice" and sm.p.last_head == [1.5, 0.3, 0.43], "IRO event wakes and says where to look"
    sm = _sleeping("alone")
    assert sm.update(5.0, [], [], [], [iro_ev]).state == "sleep", "IRO events are ignored when alone"
    assert sm.update(5.1, [], [], [], [other]).state == "sleep", "only wake words wake"
    assert sm.update(5.2, [], [], [], [voice]).state == "notice"
    sm = _sleeping("alone")  # a peek sees someone (in view, any intent)
    seen = PerceptionMsg(present=True, intent=0.1, head_pos=[0.65, 0.0, 0.42], in_view=True).validate()
    assert _feed(sm, 5, 5.5, seen).state == "notice"
    sm = _sleeping("alone")  # remembered but not in view: no wake
    remembered = PerceptionMsg(present=True, intent=0.1, head_pos=[0.65, 0.0, 0.42], in_view=False).validate()
    assert _feed(sm, 5, 6, remembered).state == "sleep"


def test_event_roundtrip_and_mode_params():
    from buddy.messages import EventMsg

    e = decode(encode(EventMsg(name="person_approaching", data={"position": [1, 2, 3]}, source="iro")))
    assert isinstance(e, EventMsg) and e.data["position"] == [1, 2, 3]
    sm = _sleeping("alone")
    assert sm._decision(False).params.get("peek") is True
    sm = _sleeping("iro")
    assert not sm._decision(False).params.get("peek")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
