"""Sleep/wake and offer-cup trajectories with an ideal robot: clearance, limits, sequencing."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buddy.motion import grasp as G  # noqa: E402
from buddy.motion import kinematics as K  # noqa: E402
from buddy.motion.player import BehaviorPlayer  # noqa: E402
from buddy.motion.poses import POSES  # noqa: E402

CUP = np.array([0.22, -0.17, 0.035])
PERSON = np.array([0.62, 0.0, 0.42])
DT = 1 / 60


def run(seq, q0, cup_blocks=True, t_max=60.0):
    """seq: list of (behaviour, params, seconds). Returns (log of q, events, player)."""
    pl = BehaviorPlayer()
    q = np.asarray(q0, float).copy()
    qs, events_all = [], []
    for k, (name, params, secs) in enumerate(seq):
        pl.set(name, params, seq=k)
        t = 0.0
        while t < secs:
            meas = q.copy()
            if cup_blocks and name == "offer_cup":
                ph = pl.cur.phase_name()
                if ph in ("close", "lift (slow)", "offer", "here you go", "hold", "back over the spot", "lower (slow)") \
                        and meas[5] < 0.45:
                    meas[5] = 0.45  # the cup stops the jaw
            q, ev = pl.step(DT, meas, PERSON if name != "offer_cup" else None, PERSON, {"cup": CUP, "cup_home": CUP})
            events_all += [(name, e) for e in ev if e != "done"]
            qs.append(q.copy())
            if any(e in ("success", "failure") for e in ev):
                break
            t += DT
    return np.array(qs), events_all, pl


def check_clear(qs, label, min_z=0.015):
    worst = min(G.clearance(q)["min_z"] for q in qs)
    hits = [i for i, q in enumerate(qs) if G.clearance(q)["hits_base"]]
    assert worst > min_z, f"{label}: head {worst * 100:.1f} cm from the table"
    assert not hits, f"{label}: head inside the base column at step {hits[0]}"
    lo, hi = K.LIMITS[:, 0], K.LIMITS[:, 1]
    assert np.all(qs >= lo - 1e-6) and np.all(qs <= hi + 1e-6), label
    return worst


def test_curl_pose():
    q = POSES["curl"]
    h = K.head_pose(q)
    b = K.fk_bodies(q)
    assert h.fwd[2] < -0.95, "head should point down"
    assert 0.02 < h.tcp[2] < 0.06 and h.tcp[0] > 0.09
    assert b["lower_arm"][0, 3] < b["upper_arm"][0, 3] - 0.03, "elbow should be back over the base"
    assert b["lower_arm"][2, 3] > b["wrist"][2, 3], "forearm should angle down toward the front"
    print("curl pose ok")


def test_sleep_wake_clearance():
    qs, _, _ = run([("sleep", {}, 8.0), ("wake", {}, 3.2), ("listen", {}, 3.0)], POSES["curl"])
    w1 = check_clear(qs, "sleep -> wake")
    for start in ("upright", "lean_in", "high", "low"):
        qs, _, _ = run([("listen", {}, 1.0), ("sleep", {}, 5.0)], POSES[start])
        check_clear(qs, f"{start} -> sleep")
    # breathing amplitude is subtle
    qs, _, _ = run([("sleep", {}, 14.0)], POSES["curl"])
    amp = np.ptp(qs[-480:, :5], axis=0).max()
    assert amp < 0.03, amp
    print(f"sleep/wake clearance ok (lowest head point {w1 * 100:.1f} cm), breathing amplitude {np.degrees(amp):.1f} deg")


def test_offer_cup_success_and_failure():
    qs, ev, pl = run([("listen", {}, 1.0), ("offer_cup", {}, 60.0)], POSES["upright"])
    assert ("offer_cup", "success") in ev, (ev, pl.cur.log)
    worst = check_clear(qs, "offer_cup", min_z=0.01)
    qs2, ev2, pl2 = run([("listen", {}, 1.0), ("offer_cup", {}, 60.0)], POSES["upright"], cup_blocks=False)
    assert ("offer_cup", "failure") in ev2 and ("offer_cup", "success") not in ev2, ev2
    print(f"offer_cup ok: success with a cup ({len(qs) * DT:.0f} s, lowest head point {worst * 100:.1f} cm), "
          f"failure when the jaw closes on nothing")
    print("   " + "\n   ".join(pl.cur.log))


def test_peek_clearance_and_timing():
    qs, _, pl = run([("sleep", {"peek": True, "peek_every": [20, 30]}, 32.0)], POSES["curl"])
    check_clear(qs, "sleep with peeks")
    t_first = pl.cur.peek_times[0]
    assert 20 <= t_first <= 30, t_first
    up = [i * DT for i, q in enumerate(qs) if abs(q[3] - POSES["peek"][3]) < 0.05]
    assert up and 1.0 < (up[-1] - up[0]) < 3.0, "head should be up for about 2 s"
    print(f"peek ok: first at {t_first:.1f} s, head up {up[-1] - up[0]:.1f} s, clear of table and base")


def test_bring_cup_handover():
    qs, ev, pl = run([("listen", {}, 1.0), ("offer_cup", {"place": "handover", "hold": 1.0}, 60.0)], POSES["upright"])
    assert ("offer_cup", "success") in ev, pl.cur.log
    check_clear(qs, "bring_cup", min_z=0.01)
    print("bring_cup (real grasp, left in front of the person) ok")


if __name__ == "__main__":
    test_peek_clearance_and_timing()
    test_bring_cup_handover()
    test_curl_pose()
    test_sleep_wake_clearance()
    test_offer_cup_success_and_failure()
