"""Procedural, more realistic IRO (companion robot) for the Newton renderer. No downloaded models.

    %PY% tools\\build_iro_assets.py

Writes assets\\iro_v2\\ (the old mushroom stand-in assets are untouched):
  body.usda           floor frame (origin = floor centre, +x = front): bell body (golden sand), off-white
                      arch panels (front, back, two narrower sides) as thin shells following the surface,
                      chest display (golden frame, maroon glass, amber ring + dot), back port, shoulder
                      band, collar ring, dark base (hidden wheels)
  head.usda           head frame (origin = head base centre, on the collar): off-white cylinder, face
                      plate (darker, with a raised bezel = reads as recessed), two black eye screens, camera
                      hole, golden mushroom cap with an off-white top patch (the cap moves with the head)
  eyes_{open,half,happy,think}.usda   white highlights / eyelids on the eye screens (head frame)
SIZE: 35 cm tall, 30 cm wide at the base (a guess until the real robot is measured).
Matte-satin colours only; the "glow" (amber ring) is a bright colour (Newton: no emissive).
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_room_assets import Builder  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "iro_v2")

HEIGHT, BASE_W = 0.35, 0.30
GOLD = (0.80, 0.64, 0.40)
GOLD_DARK = (0.66, 0.52, 0.32)
OFFWHITE = (0.90, 0.90, 0.87)
PLATE = (0.70, 0.71, 0.72)
SCREEN = (0.02, 0.02, 0.025)
GLASS = (0.24, 0.08, 0.06)
AMBER = (1.00, 0.72, 0.28)
WHITE = (0.98, 0.98, 0.98)

BODY_TOP = 0.200  # body (bell) height; head base sits on the collar just above
HEAD_BASE = 0.205
HEAD_R, HEAD_H = 0.080, 0.078
# bell profile (z, r): flat base, widest near the bottom, rounded shoulders, neck
BELL = [(0.000, 0.140), (0.004, 0.146), (0.012, 0.1495), (0.025, 0.150), (0.050, 0.148), (0.080, 0.141),
        (0.110, 0.130), (0.140, 0.115), (0.165, 0.102), (0.185, 0.093), (0.200, 0.088)]


def catmull(pts, n=12):
    pts = np.asarray(pts, float)
    out = []
    P = np.vstack([pts[0], pts, pts[-1]])
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1])
    return np.array(out)


BELL_DENSE = catmull(BELL, 16)  # (z, r)


def r_of(z):
    return float(np.interp(z, BELL_DENSE[:, 0], BELL_DENSE[:, 1]))


def drdz(z, h=1e-3):
    return (r_of(z + h) - r_of(z - h)) / (2 * h)


def revolve(b, name, prof_zr, mat, seg=128, offset=0.0, theta=(0.0, 2 * math.pi), cap_bottom=False, cap_top=False):
    """Smooth surface of revolution about z from a (z, r) profile (vertex normals from the profile)."""
    prof = np.asarray(prof_zr, float)
    closed = abs(theta[1] - theta[0] - 2 * math.pi) < 1e-9
    nth = seg if closed else seg + 1
    ths = [theta[0] + (theta[1] - theta[0]) * i / seg for i in range(nth)]
    pts, nrm, faces = [], [], []
    for k, (z, r) in enumerate(prof):
        k0, k1 = max(0, k - 1), min(len(prof) - 1, k + 1)
        dz, dr = prof[k1][0] - prof[k0][0], prof[k1][1] - prof[k0][1]
        nr, nz = dz, -dr
        ln = math.hypot(nr, nz) or 1.0
        nr, nz = nr / ln, nz / ln
        for th in ths:
            pts.append(((r + offset * nr) * math.cos(th), (r + offset * nr) * math.sin(th), z + offset * nz))
            nrm.append((nr * math.cos(th), nr * math.sin(th), nz))
    for k in range(len(prof) - 1):
        for i in range(seg):
            j = (i + 1) % nth if closed else i + 1
            a, c = k * nth + i, k * nth + j
            faces.append((a, c, c + nth, a + nth))
    if cap_bottom:
        ci = len(pts)
        pts.append((0, 0, prof[0][0]))
        nrm.append((0, 0, -1))
        for i in range(seg):
            j = (i + 1) % nth if closed else i + 1
            faces.append((ci, j, i))
    if cap_top:
        ci = len(pts)
        base = (len(prof) - 1) * nth
        pts.append((0, 0, prof[-1][0]))
        nrm.append((0, 0, 1))
        for i in range(seg):
            j = (i + 1) % nth if closed else i + 1
            faces.append((ci, base + i, base + j))
    return b.mesh(name, pts, faces, None, mat, normals=nrm)


def arch_panel(b, name, theta_c, half_w, z0, z_spring, z_top, mat, offset=0.0016, rows=40, cols=28):
    """Arch-shaped thin shell on the bell surface: constant width up to z_spring, elliptical top."""
    pts, nrm, faces = [], [], []
    zs = np.concatenate([np.linspace(z0, z_spring, rows // 2, endpoint=False), np.linspace(z_spring, z_top, rows // 2)])
    for z in zs:
        w = half_w if z <= z_spring else half_w * math.sqrt(max(0.0, 1 - ((z - z_spring) / (z_top - z_spring)) ** 2))
        w = max(w, 1e-4)
        r = r_of(z)
        d = drdz(z)
        nr, nz = 1.0 / math.hypot(1, d), -d / math.hypot(1, d)
        for th in np.linspace(theta_c - w, theta_c + w, cols):
            pts.append(((r + offset * nr) * math.cos(th), (r + offset * nr) * math.sin(th), z + offset * nz))
            nrm.append((nr * math.cos(th), nr * math.sin(th), nz))
    for k in range(len(zs) - 1):
        for i in range(cols - 1):
            a = k * cols + i
            faces.append((a, a + 1, a + 1 + cols, a + cols))
    return b.mesh(name, pts, faces, None, mat, normals=nrm)


def surface_frame(theta, z, radius_fn=r_of, slope_fn=drdz, offset=0.0):
    """Point + (u lateral, v up-along-surface, n outward) at azimuth theta, height z on a revolved surface."""
    r = radius_fn(z)
    d = slope_fn(z)
    er = np.array([math.cos(theta), math.sin(theta), 0.0])
    et = np.array([-math.sin(theta), math.cos(theta), 0.0])
    n = (er - d * np.array([0, 0, 1.0])) / math.hypot(1, d)
    v = (d * er + np.array([0, 0, 1.0])) / math.hypot(1, d)
    p = r * er + np.array([0, 0, z]) + offset * n
    return p, et, v, n


def flat_shape(b, name, frame, poly_uv, mat, lift=0.0):
    """Flat polygon (fan-triangulated around its centroid) in a surface frame."""
    p, u, v, n = frame
    c = np.mean(poly_uv, axis=0)
    pts = [p + n * lift + u * c[0] + v * c[1]] + [p + n * lift + u * a + v * bb for a, bb in poly_uv]
    m = len(poly_uv)
    faces = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)]
    return b.mesh(name, pts, faces, None, mat, normals=[tuple(n)] * len(pts))


def circle_uv(r, n=40, c=(0.0, 0.0)):
    return [(c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def annulus(b, name, frame, r_in, r_out, mat, lift=0.0, n=48, a0=0.0, a1=2 * math.pi, center=(0.0, 0.0), taper=False):
    """Ring (or ring segment) in a surface frame; taper narrows the ends (crescents)."""
    p, u, v, nn = frame
    pts, faces = [], []
    k = n + 1
    for i in range(k):
        a = a0 + (a1 - a0) * i / n
        s = math.sin(math.pi * i / n) if taper else 1.0
        rm = (r_in + r_out) / 2
        hw = (r_out - r_in) / 2 * s
        for rr in (rm - hw, rm + hw):
            q = (center[0] + rr * math.cos(a), center[1] + rr * math.sin(a))
            pts.append(p + nn * lift + u * q[0] + v * q[1])
    for i in range(n):
        a_ = 2 * i
        faces.append((a_, a_ + 2, a_ + 3, a_ + 1))
    return b.mesh(name, pts, faces, None, mat, normals=[tuple(nn)] * len(pts))


def bar(b, name, frame, u0, u1, v0, v1, n0, n1, mat):
    """Box in a surface frame (u, v, n ranges)."""
    p, u, v, n = frame
    cs = [p + u * a + v * bb + n * c for c in (n0, n1) for bb in (v0, v1) for a in (u0, u1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return b.mesh(name, cs, faces, None, mat)


def new_stage(name, root):
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        os.remove(path)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    b = Builder(st, root)
    st.SetDefaultPrim(st.GetPrimAtPath(root))
    return st, b


# ----------------------------------------------------------------------------------------- body
def build_body():
    st, b = new_stage("body.usda", "/IroBody")
    m_gold = b.material("gold_sand", color=GOLD, roughness=0.5)
    m_white = b.material("offwhite", color=OFFWHITE, roughness=0.5)
    m_dark = b.material("base_dark", color=(0.16, 0.16, 0.17), roughness=0.6)
    m_glass = b.material("glass", color=GLASS, roughness=0.3)
    m_amber = b.material("amber", color=AMBER, roughness=0.3)
    m_port = b.material("port", color=(0.05, 0.05, 0.06), roughness=0.5)
    m_rim = b.material("port_rim", color=(0.55, 0.55, 0.57), roughness=0.4)
    revolve(b, "bell", BELL_DENSE, m_gold, seg=144, cap_bottom=False)
    b.disk_z("base_plate", 0.139, 0.0005, m_dark, up=False)  # flat base; wheels hidden underneath
    z_top = 0.60 * BODY_TOP
    for th, w, zs, zt in ((0.0, math.radians(40), 0.072, z_top), (math.pi, math.radians(40), 0.072, z_top),
                          (math.pi / 2, math.radians(21), 0.080, z_top - 0.008),
                          (-math.pi / 2, math.radians(21), 0.080, z_top - 0.008)):
        arch_panel(b, "panel", th, w, 0.006, zs, zt, m_white)
    # chest display on the front arch: golden frame (proud), maroon glass (recessed), amber ring + dot
    zc = 0.066
    fr = surface_frame(0.0, zc, offset=0.0016)
    s_out, s_in = 0.026, 0.0205  # half sizes
    for (u0, u1, v0, v1) in ((-s_out, s_out, s_in, s_out), (-s_out, s_out, -s_out, -s_in),
                             (-s_out, -s_in, -s_in, s_in), (s_in, s_out, -s_in, s_in)):
        bar(b, "display_frame", fr, u0, u1, v0, v1, -0.003, 0.0045, m_gold)
    flat_shape(b, "display_glass", fr, [(-s_in, -s_in), (s_in, -s_in), (s_in, s_in), (-s_in, s_in)], m_glass, lift=0.0022)
    annulus(b, "amber_ring", fr, 0.0098, 0.0128, m_amber, lift=0.0026)
    flat_shape(b, "amber_dot", fr, circle_uv(0.0026), m_amber, lift=0.0026)
    # back port
    fb = surface_frame(math.pi, 0.030, offset=0.0016)
    annulus(b, "port_rim", fb, 0.0115, 0.0145, m_rim, lift=0.0006)
    flat_shape(b, "port", fb, circle_uv(0.0118), m_port, lift=0.0004)
    # shoulder band (golden, the body colour) topped by an off-white collar ring
    b.ring_z("collar", r_of(BODY_TOP) - 0.001, 0.0045, BODY_TOP + 0.002, m_white)
    # neck column inside the head: seen only when the head lifts (no gap above the collar)
    m_neck = b.material("neck", color=(0.62, 0.63, 0.64), roughness=0.5)
    b.smooth_tube_z("neck", 0.074, BODY_TOP - 0.002, BODY_TOP + 0.045, m_neck)
    b.disk_z("neck_top", r_of(BODY_TOP), BODY_TOP, m_white, up=True)
    st.GetRootLayer().Save()


# ----------------------------------------------------------------------------------------- head
EYE_Z, EYE_PHI, EYE_R = 0.040, 0.245, 0.0118


def head_r(_z):
    return HEAD_R


def head_slope(_z):
    return 0.0


def eye_frame(side, lift=0.0):
    return surface_frame(side * EYE_PHI, EYE_Z, radius_fn=head_r, slope_fn=head_slope, offset=lift)


def build_head():
    st, b = new_stage("head.usda", "/IroHead")
    m_white = b.material("offwhite", color=OFFWHITE, roughness=0.5)
    m_plate = b.material("face_plate", color=PLATE, roughness=0.5)
    m_screen = b.material("eye_screen", color=SCREEN, roughness=0.2)
    m_gold = b.material("gold_sand", color=GOLD, roughness=0.5)
    m_gold_d = b.material("gold_under", color=GOLD_DARK, roughness=0.6)
    m_cam = b.material("camera", color=(0.03, 0.03, 0.035), roughness=0.3)
    # head cylinder with slightly rounded top edge
    prof = [(0.0, HEAD_R - 0.002), (0.003, HEAD_R)] + [(z, HEAD_R) for z in np.linspace(0.006, HEAD_H - 0.006, 6)] + \
           [(HEAD_H - 0.002, HEAD_R - 0.002), (HEAD_H, HEAD_R - 0.008)]
    revolve(b, "head_shell", prof, m_white, seg=144, cap_top=True)
    # face plate: rounded rectangle (darker), with a raised off-white bezel so it reads as recessed
    half_w, half_h, rc = 0.036, 0.022, 0.010
    def rrect(hw, hh, r, n=10):
        out = []
        for cx, cy, a0 in ((hw - r, hh - r, 0), (-hw + r, hh - r, 90), (-hw + r, -hh + r, 180), (hw - r, -hh + r, 270)):
            for i in range(n + 1):
                a = math.radians(a0 + 90 * i / n)
                out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return out
    # the plate follows the curved head: build it as a grid on the cylinder, masked by the rounded rect
    def on_cyl(uu, vv, lift):
        phi = uu / HEAD_R
        rr = HEAD_R + lift
        return (rr * math.cos(phi), rr * math.sin(phi), EYE_Z + vv)
    def rr_inside(uu, vv, hw, hh, r):
        dx, dy = max(abs(uu) - (hw - r), 0), max(abs(vv) - (hh - r), 0)
        return dx * dx + dy * dy <= r * r
    def curved_poly(name, outline, lift, mat):
        c = (0.0, 0.0)
        pts = [on_cyl(*c, lift)] + [on_cyl(uu, vv, lift) for uu, vv in outline]
        nrm = [(math.cos(c[0] / HEAD_R), math.sin(c[0] / HEAD_R), 0)] + [(math.cos(uu / HEAD_R), math.sin(uu / HEAD_R), 0) for uu, _ in outline]
        m = len(outline)
        return b.mesh(name, pts, [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)], None, mat, normals=nrm)
    # curved face plate: a fine grid on the cylinder, masked by the rounded rectangle
    nu, nv = 96, 60
    us, vs = np.linspace(-half_w, half_w, nu + 1), np.linspace(-half_h, half_h, nv + 1)
    idx, pts, nrm, faces = {}, [], [], []
    def vid(i, j):
        if (i, j) not in idx:
            idx[(i, j)] = len(pts)
            pts.append(on_cyl(us[i], vs[j], 0.0006))
            phi = us[i] / HEAD_R
            nrm.append((math.cos(phi), math.sin(phi), 0.0))
        return idx[(i, j)]
    for i in range(nu):
        for j in range(nv):
            cu, cv = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
            if rr_inside(cu, cv, half_w, half_h, rc):
                faces.append((vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)))
    b.mesh("face_plate", pts, faces, None, m_plate, normals=nrm)
    # bezel: a thin tube along the rounded-rect outline, on the head surface
    outline = rrect(half_w + 0.0022, half_h + 0.0022, rc + 0.0022, n=12)
    loop = np.array(outline + [outline[0]])
    seglen = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    s_acc = np.concatenate([[0], np.cumsum(seglen)])
    s_new = np.linspace(0, s_acc[-1], 240)  # evenly resampled outline: a smooth bezel
    loop = np.stack([np.interp(s_new, s_acc, loop[:, 0]), np.interp(s_new, s_acc, loop[:, 1])], 1)
    b.tube("face_bezel", [on_cyl(uu, vv, 0.0008) for uu, vv in loop], 0.0018, m_white, sides=10, caps=False)
    for side in (-1, 1):  # eye screens
        flat_shape(b, "eye_screen", eye_frame(side), circle_uv(EYE_R, 48), m_screen, lift=0.0012)
    flat_shape(b, "camera_hole", eye_frame(0), circle_uv(0.0024, 24), m_cam, lift=0.0012)
    # golden mushroom cap: flattened rounded dome overhanging the head, off-white patch on top
    cap = catmull([(HEAD_H - 0.004, 0.050), (HEAD_H - 0.003, 0.100), (HEAD_H, 0.114), (HEAD_H + 0.006, 0.1185),
                   (HEAD_H + 0.014, 0.115), (HEAD_H + 0.030, 0.100), (HEAD_H + 0.046, 0.075),
                   (HEAD_H + 0.060, 0.040), (HEAD_H + 0.0665, 0.012), (HEAD_H + 0.067, 0.0)], 8)
    revolve(b, "cap", cap, m_gold, seg=144)
    b.disk_z("cap_under", 0.051, HEAD_H - 0.004, m_gold_d, up=False)
    top = [(z, r) for z, r in cap if r <= 0.027]
    revolve(b, "cap_patch", top, m_white, seg=96, offset=0.0008)
    st.GetRootLayer().Save()


# ----------------------------------------------------------------------------------------- eyes
def build_eyes():
    for expr in ("open", "half", "happy", "think"):
        st, b = new_stage(f"eyes_{expr}.usda", "/IroEyes")
        m_w = b.material("highlight", color=WHITE, roughness=0.2)
        m_lid = b.material("eyelid", color=PLATE, roughness=0.5)
        R = EYE_R
        for side in (-1, 1):
            fr = eye_frame(side)
            L = 0.0016
            if expr == "open":
                annulus(b, "crescent", fr, 0.50 * R, 0.84 * R, m_w, lift=L, a0=math.radians(95), a1=math.radians(205), taper=True)
                flat_shape(b, "glint", fr, circle_uv(0.13 * R, 20, (0.38 * R, -0.36 * R)), m_w, lift=L)
            elif expr == "half":
                lid = [(1.08 * R * math.cos(a), 1.08 * R * math.sin(a)) for a in np.linspace(0, math.pi, 30)]
                lid = [(1.08 * R, -0.05 * R)] + lid + [(-1.08 * R, -0.05 * R)]
                flat_shape(b, "eyelid", fr, lid, m_lid, lift=L + 0.0003)
                annulus(b, "crescent", fr, 0.50 * R, 0.80 * R, m_w, lift=L, a0=math.radians(200), a1=math.radians(250), taper=True)
            elif expr == "happy":  # ^ ^ : an upper arc of light on the dark screen
                annulus(b, "smile_arc", fr, 0.42 * R, 0.66 * R, m_w, lift=L, a0=math.radians(15), a1=math.radians(165),
                        center=(0.0, -0.22 * R), taper=True)
            else:  # thinking: highlights looking up and to the side (both eyes the same way)
                annulus(b, "crescent", fr, 0.28 * R, 0.52 * R, m_w, lift=L, a0=math.radians(30), a1=math.radians(140),
                        center=(0.30 * R, 0.30 * R), taper=True)
                flat_shape(b, "glint", fr, circle_uv(0.11 * R, 20, (0.52 * R, 0.50 * R)), m_w, lift=L)
        st.GetRootLayer().Save()


def main():
    os.makedirs(OUT, exist_ok=True)
    build_body()
    build_head()
    build_eyes()
    print("wrote", OUT, sorted(os.listdir(OUT)))
    print(f"size: height {HEAD_BASE + HEAD_H + 0.067:.3f} m, base width {2 * max(r for _, r in BELL):.3f} m")


if __name__ == "__main__":
    main()
