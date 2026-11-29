"""OfferCup behaviour: pick the cup (side grasp), hold it out to the person, put it back.

Pure numpy. Phases run in order; each has a duration (or waits for a condition) and produces
joint targets. Straight-line (Cartesian) segments are pre-sampled with IK at the start. Grasp
success is judged from the MEASURED gripper angle (blocked by the cup vs closed on nothing), which
works the same on the real arm. Slow final approaches + "settle until on target" waits deal with
the realistic (gravity-on, system-identified) actuator lag.

Events: "success" after the cup is back on its spot and the arm has retreated; "failure" (after
backing off) if the jaw closes on nothing or the cup is dropped during the lift.
params: object (cup), home (cup_home), pitch, offer_pitch, offer_dist, offer_height, hold,
        place ("home" = put it back where it was [offer_cup]; "handover" = leave it on the desk in
        front of the person [bring_cup], at `handover` [x, y] or `handover_dist` toward them)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import grasp as G
from . import kinematics as K
from .behaviors import Behavior, Ctx, lerp, seg

PAN, LIFT, ELBOW, WRIST, ROLL, GRIP = range(6)


@dataclass
class Phase:
    name: str
    duration: float
    fn: Callable[[float, Ctx], np.ndarray]  # (u in 0..1, ctx) -> q target
    until: Callable[[Ctx, float], bool] | None = None  # extra condition to leave (t_in_phase) after duration
    timeout: float = 0.0  # max extra wait for `until`
    on_exit: Callable[[Ctx], str | None] | None = None  # may return "abort" to jump to the failure path


def _path(qs: list[np.ndarray], grip: float) -> Callable[[float, Ctx], np.ndarray]:
    """Piecewise-linear joint path through IK samples, min-jerk timed over the whole phase."""
    arr = np.array(qs)

    def fn(u, c):
        s = seg(u, 0.0, 1.0) * (len(arr) - 1)
        i = min(int(s), len(arr) - 2)
        q = lerp(arr[i], arr[i + 1], s - i)
        q = q.copy()
        q[GRIP] = grip
        return q

    return fn


class OfferCup(Behavior):
    name = "offer_cup"
    max_speed = 1.6

    def __init__(self, params=None):
        super().__init__(params)
        self.phases: list[Phase] | None = None
        self.k = 0
        self.t0 = 0.0
        self.q_last: np.ndarray | None = None
        self.result: str | None = None
        self.log: list[str] = []

    # ------------------------------------------------------------------ planning
    def _ik_line(self, a, b, q_seed, pitch, n=8):
        out, q = [], q_seed
        for s in np.linspace(0.0, 1.0, n):
            q, err = G.grasp_ik(lerp(a, b, s), q, pitch=pitch)
            if err > 0.004:
                raise RuntimeError(f"offer_cup: point {np.round(lerp(a, b, s), 3)} unreachable ({err * 1000:.0f} mm)")
            out.append(q.copy())
        return out

    def _plan(self, c: Ctx) -> None:
        p = self.params
        cup = np.asarray(c.objects[p.get("object", "cup")], float)
        home = np.asarray(c.objects.get(p.get("home", "cup_home"), cup), float)
        person = c.person if c.person is not None else np.array([0.62, 0.0, 0.42])
        d = person[:2] / max(1e-6, np.linalg.norm(person[:2]))
        if p.get("place", "home") == "handover":  # bring_cup: leave it on the desk in front of the person
            hv = p.get("handover")
            hv = np.asarray(hv, float) if hv is not None else float(p.get("handover_dist", 0.30)) * d
            home = np.array([hv[0], hv[1], cup[2]])
        pitch = float(p.get("pitch", -0.5))
        # The cup settles ~13 deg into the pinch during the lift; lifting the head ~11 deg for the offer
        # (which also faces the person better) brings it back near upright, and placing at that same
        # pitch sets it down nearly upright. (Measured in the sim with tools/grasp_probe.py.)
        offer_pitch = float(p.get("offer_pitch", -0.3))
        place_pitch = float(p.get("place_pitch", offer_pitch))
        q0 = np.asarray(c.q, float).copy()
        grip_dz = float(p.get("grip_dz", 0.005))
        g = cup + np.array([0.0, 0.0, grip_dz])  # grip point on the cup axis, at its centre of mass
        q_g, err = G.grasp_ik(g, q0, pitch=pitch)
        _, fwd, _ = G.point_and_axes(q_g)
        back = 0.07 * fwd  # approach along the head's forward axis
        pre, above = g - back, g - back + np.array([0, 0, 0.08])
        lift = g + np.array([0, 0, 0.12])
        # hand-off point: in front of the person, comfortable height
        offer = np.array([*(float(p.get("offer_dist", 0.33)) * d), float(p.get("offer_height", 0.22))])
        h_g = home + np.array([0.0, 0.0, grip_dz + float(p.get("place_dz", -0.002))])  # lower until it touches
        q_hg, _ = G.grasp_ik(h_g, q_g, pitch=place_pitch)
        _, fwd_h, _ = G.point_and_axes(q_hg)
        h_above = h_g + np.array([0, 0, 0.12])
        h_back = h_g - 0.07 * fwd_h

        line = self._ik_line
        q_above = line(above, above, q_g, pitch, n=2)[-1]
        approach = line(above, pre, q_above, pitch, n=5)
        slide = line(pre, g, approach[-1], pitch, n=8)
        up = line(g, lift, slide[-1], pitch, n=8)
        q_off, err = G.grasp_ik(offer, up[-1], pitch=offer_pitch)
        if err > 0.004:
            raise RuntimeError("offer_cup: hand-off point unreachable")
        try:
            to_home = line(h_above, h_above, q_off, place_pitch, n=2)
            down = line(h_above, h_g, to_home[-1], place_pitch, n=8)
            retreat = line(h_g, h_back, down[-1], place_pitch, n=6)
            rise = line(h_back, h_back + np.array([0, 0, 0.08]), retreat[-1], place_pitch, n=4)
        except RuntimeError:
            if not p.get("handoff"):
                raise
            # hand-off mode: putting it back is only a fallback; without it, it is held until taken
            self.log.append("put-back path unreachable: hand-off only")
            to_home = down = retreat = rise = [q_off, q_off]
        nudge_q, _ = G.grasp_ik(offer + 0.025 * np.array([*d, 0.0]), q_off, pitch=offer_pitch)

        OPEN, SQ = G.GRIP_OPEN, float(p.get("squeeze", G.GRIP_SQUEEZE))
        settled = lambda c, t: float(np.max(np.abs(np.asarray(c.q[:5]) - self.q_last[:5]))) < np.radians(1.5)  # noqa: E731

        def check_hold(c):
            gq = float(c.q[GRIP])
            ok = G.GRIP_HOLDING_MIN < gq < G.GRIP_HOLDING_MAX
            self.log.append(f"grasp check: gripper {gq:.2f} rad -> {'holding' if ok else 'EMPTY'}")
            return None if ok else "abort"

        def here_you_go(u, c):  # two gentle pushes toward the person with a small nod
            w = np.sin(np.pi * min(1.0, u * 2.0) * 2) ** 2 if u < 0.5 else 0.0
            q = lerp(q_off, nudge_q, w)
            q = q.copy()
            q[WRIST] += 0.05 * w
            q[GRIP] = SQ
            return q

        start = q0.copy()
        ts = float(p.get("transfer_scale", 1.4))  # slower carrying: no inertial jerks on the cup
        self.phases = [
            Phase("reach", 2.2, lambda u, c: _with_grip(lerp(start, q_above, seg(u, 0, 1)), lerp(start[GRIP], OPEN, seg(u, 0.2, 0.7)))),
            Phase("approach", 1.2, _path(approach, OPEN)),
            Phase("slide in (slow)", 2.4, _path(slide, OPEN), until=settled, timeout=1.5),
            Phase("close", float(p.get("close_time", 1.4)), lambda u, c: _with_grip(slide[-1], lerp(OPEN, SQ, seg(u, 0, 0.6))),
                  on_exit=check_hold),
            Phase("lift (slow)", 2.2, _path(up, SQ), until=settled, timeout=1.0, on_exit=check_hold),
            Phase("offer", 2.4 * ts, lambda u, c: _with_grip(lerp(up[-1], q_off, seg(u, 0, 1)), SQ)),
            Phase("here you go", 2.4, here_you_go),
            Phase("hold", float(p.get("hold", 2.5)), lambda u, c: _with_grip(q_off, SQ)),
            Phase("back over the spot", 2.6 * ts, lambda u, c: _with_grip(lerp(q_off, to_home[-1], seg(u, 0, 1)), SQ)),
            Phase("lower (slow)", 2.4, _path(down, SQ), until=settled, timeout=1.5),
            Phase("release", float(p.get("release_time", 1.4)), lambda u, c: _with_grip(down[-1], lerp(SQ, 0.7, seg(u, 0, 1)))),
            Phase("retreat", 1.4, _path(retreat, 0.7)),
            Phase("rise", 1.0, _path(rise, 0.7), on_exit=lambda c: self._finish("success")),
        ]
        self._fail_from = None
        if p.get("handoff"):
            # hand-off: after "here you go", hold it out until a hand takes it (objects["handoff"]
            # becomes true), let go, withdraw, report success. If nobody takes it, put it back.
            q_wd, _ = G.grasp_ik(offer - 0.10 * np.array([*d, 0.0]) + np.array([0, 0, 0.05]), q_off, pitch=offer_pitch)
            put_back = self.phases[8:]  # "back over the spot" ... "rise"

            def after_wait(c):
                if not c.objects.get("handoff"):
                    self.log.append("nobody took it: putting it back")
                    self.phases = self.phases[: self.k + 1] + put_back
                return None

            self.phases = self.phases[:7] + [
                Phase("wait for the hand", 0.2, lambda u, c: _with_grip(q_off, SQ),
                      until=lambda c, t: bool(c.objects.get("handoff")),
                      timeout=float(p.get("handoff_timeout", 20.0)), on_exit=after_wait),
                Phase("let go", 0.8, lambda u, c: _with_grip(q_off, lerp(SQ, 0.8, seg(u, 0, 1)))),
                Phase("withdraw", 1.8, lambda u, c: _with_grip(lerp(q_off, q_wd, seg(u, 0, 1)), 0.8),
                      on_exit=lambda c: self._finish("success")),
            ]

    def _finish(self, result):
        self.result = result
        self.events.append(result)
        self.log.append(f"result: {result}")
        return None

    def _abort(self, c: Ctx) -> None:
        """Jaw missed / cup dropped: open, back off along -forward and up, then report failure."""
        q_now = np.asarray(self.q_last, float).copy()
        try:
            p_now, fwd, _ = G.point_and_axes(q_now)
            q_back, _ = G.grasp_ik(p_now - 0.06 * fwd + np.array([0, 0, 0.08]), q_now, pitch=float(self.params.get("pitch", -0.5)))
        except Exception:  # noqa: BLE001
            q_back = q_now
        self.phases = self.phases[: self.k + 1] + [
            Phase("back off", 1.6, lambda u, c: _with_grip(lerp(q_now, q_back, seg(u, 0, 1)), lerp(q_now[GRIP], G.GRIP_OPEN, seg(u, 0, 0.4))),
                  on_exit=lambda c: self._finish("failure")),
        ]

    # ------------------------------------------------------------------ run
    def target(self, c: Ctx) -> np.ndarray:
        if self.phases is None:
            self._plan(c)
            self.t0 = c.t
        if self.k >= len(self.phases):
            return self.q_last.copy()
        ph = self.phases[self.k]
        t_in = c.t - self.t0
        q = ph.fn(min(1.0, t_in / ph.duration), c)
        self.q_last = q
        if t_in >= ph.duration:
            waiting = ph.until is not None and not ph.until(c, t_in) and t_in < ph.duration + ph.timeout
            if not waiting:
                verdict = ph.on_exit(c) if ph.on_exit else None
                self.log.append(f"{c.t:5.1f}s  done: {ph.name}")
                if verdict == "abort":
                    self._abort(c)
                self.k += 1
                self.t0 = c.t
        return q

    def phase_name(self) -> str:
        if self.phases is None:
            return "plan"
        return self.phases[min(self.k, len(self.phases) - 1)].name

    def done(self, c):
        return False  # the decision layer reacts to the success/failure event


def _with_grip(q, g):
    q = np.asarray(q, float).copy()
    q[GRIP] = g
    return q
