"""Build the cozy-room assets: procedural textures (PNG) + USD files. No downloads, all procedural.

    %PY% tools\\build_room_assets.py

Writes assets\\:
  textures\\wood_table.png  wood_floor.png  rug.png  plaster.png  sky.png  (procedural, numpy)
  room.usda        floor, back + right wall with a window opening (sky backdrop outside), skirting,
                   wood desk (visual; the physics desk stays a separate collision box), bookshelf
                   with books, potted plant, floor lamp, rug. Visual only (no colliders).
  mug_detail.usda  mug handle + rim + interior, in the cup's local frame (follows the physics cup).
All geometry is static and placed in the env frame (z up, floor z = 0, desk top z = 0.75,
robot base at (0, 0, 0.75)). Materials: UsdPreviewSurface (+ UsdUVTexture), which the Newton
renderer reads (diffuse colour / texture).
"""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")
TEX = os.path.join(OUT, "textures")
RNG = np.random.default_rng(42)

DESK_Z = 0.75
DESK_SIZE = (0.95, 1.1, 0.04)
DESK_CENTER = (0.15, 0.0)
BACK_Y = -1.30
RIGHT_X = -1.30
WALL_H = 2.6
WINDOW = (-0.95, -0.15, 1.00, 1.85)  # x0, x1, z0, z1 of the opening in the back wall


# ----------------------------------------------------------------------------------------- textures
def smooth_noise(h, w, cell, rng=RNG):
    g = rng.random((h // cell + 2, w // cell + 2))
    img = Image.fromarray((g * 255).astype(np.uint8)).resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32)[cell:cell + h, cell:cell + w] / 255.0


def fbm(h, w, cells=(128, 64, 32, 16, 8), rng=RNG):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for c in cells:
        out += amp * smooth_noise(h, w, c, rng)
        tot += amp
        amp *= 0.55
    return out / tot


def wood_planks(size, n_planks, base, var, grain_freq, stagger=False, seam=(0.12, 0.08, 0.05)):
    h = w = size
    img = np.zeros((h, w, 3), np.float32)
    ys = np.arange(h)[:, None].astype(np.float32)
    xs = np.arange(w)[None, :].astype(np.float32)
    plank_h = h / n_planks
    warp = fbm(h, w) * 18.0
    for i in range(n_planks):
        y0, y1 = int(i * plank_h), int((i + 1) * plank_h)
        tint = np.array(base) * (1.0 + RNG.uniform(-var, var))
        phase = RNG.uniform(0, 100)
        # grain: stretched sine rings, distorted by noise; plus fine fibres
        g = 0.5 + 0.5 * np.sin((ys[y0:y1] * 0.9 + warp[y0:y1] + phase) * grain_freq * 2 * np.pi / plank_h * 3)
        fib = smooth_noise(y1 - y0, w, 4) * 0.5 + smooth_noise(y1 - y0, w, 2) * 0.5
        shade = 0.82 + 0.12 * g + 0.10 * (fib - 0.5)
        img[y0:y1] = tint[None, None, :] * shade[..., None]
        img[y0:y0 + 2] = seam  # seam line
        if stagger:  # end joints
            for k in range(3):
                xj = int((RNG.uniform(0.1, 0.9) + k) * w / 3) % w
                img[y0:y1, xj:xj + 2] = seam
    img *= (0.94 + 0.06 * fbm(h, w))[..., None]
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def rug_texture(size=1024):
    h = w = size
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32) / size
    base = np.array([0.55, 0.16, 0.14])
    img = np.ones((h, w, 3), np.float32) * base
    # border bands
    d = np.minimum(np.minimum(xs, 1 - xs), np.minimum(ys, 1 - ys))
    img[d < 0.09] = [0.18, 0.22, 0.38]
    img[(d >= 0.06) & (d < 0.075)] = [0.85, 0.75, 0.55]
    img[(d >= 0.12) & (d < 0.13)] = [0.85, 0.75, 0.55]
    # central diamonds
    cx, cy = np.abs(xs - 0.5), np.abs(ys - 0.5)
    m = (d >= 0.13)
    dia = (np.abs(((xs * 6) % 1) - 0.5) + np.abs(((ys * 4) % 1) - 0.5))
    img[m & (dia < 0.22)] = [0.85, 0.72, 0.45]
    img[m & (dia < 0.12)] = [0.18, 0.22, 0.38]
    img[m & (cx + cy < 0.16)] = [0.9, 0.8, 0.6]
    img[m & (cx + cy < 0.10)] = [0.25, 0.35, 0.3]
    # woven fibre noise
    img *= (0.85 + 0.15 * smooth_noise(h, w, 2))[..., None]
    img *= (0.92 + 0.08 * fbm(h, w))[..., None]
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def plaster_texture(size=512, base=(0.86, 0.82, 0.74)):
    n = 0.93 + 0.07 * fbm(size, size, (64, 32, 16, 8, 4))
    img = np.array(base)[None, None, :] * n[..., None]
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def sky_texture(w=1024, h=768):
    ys = np.linspace(0, 1, h)[:, None]
    top, horizon = np.array([0.45, 0.66, 0.92]), np.array([0.86, 0.92, 0.98])
    img = (top * (1 - ys)[..., None] + horizon * ys[..., None]) * np.ones((h, w, 3))
    clouds = np.clip((fbm(h, w, (256, 128, 64, 32)) - 0.55) * 3.0, 0, 1) * (1 - ys) ** 0.5
    img = img * (1 - clouds[..., None]) + clouds[..., None] * 0.98
    # distant hills and a few trees
    xs = np.linspace(0, 1, w)
    hill = 0.72 + 0.05 * np.sin(xs * 7.0) + 0.03 * np.sin(xs * 17 + 1.0)
    for x in range(w):
        y0 = int(hill[x] * h)
        img[y0:, x] = np.array([0.38, 0.55, 0.32]) * (0.9 + 0.1 * math.sin(x * 0.05))
    for cx in RNG.uniform(0.05, 0.95, 9):
        r = RNG.uniform(0.03, 0.06)
        yy, xx = np.ogrid[0:h, 0:w]
        cy = hill[int(cx * w)] - r * 0.6
        mask = ((xx / w - cx) / r) ** 2 + ((yy / h - cy) / (r * 1.6)) ** 2 < 1
        img[mask] = np.array([0.22, 0.40, 0.22]) * (0.85 + 0.15 * RNG.random())
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------------------- meshes
class Builder:
    def __init__(self, stage: Usd.Stage, root: str):
        self.stage, self.root = stage, root
        self.mats: dict[str, UsdShade.Material] = {}
        UsdGeom.Xform.Define(stage, root)
        UsdGeom.Scope.Define(stage, root + "/Looks")
        self.n = 0

    def material(self, name, color=(0.8, 0.8, 0.8), texture=None, roughness=0.7):
        if name in self.mats:
            return self.mats[name]
        path = f"{self.root}/Looks/{name}"
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, path + "/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        if texture:
            reader = UsdShade.Shader.Define(self.stage, path + "/stReader")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(self.stage, path + "/Tex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.mats[name] = mat
        return mat

    def mesh(self, name, pts, faces, uvs=None, mat=None, color=None, normals=None):
        self.n += 1
        path = f"{self.root}/{name}_{self.n}"
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
        m.CreateSubdivisionSchemeAttr("none")
        if uvs is not None:  # face-varying UVs, one per face corner
            pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            pv.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, uv)) for uv in uvs]))
        if normals is not None:  # per-vertex normals: smooth shading
            m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n_)) for n_ in normals]))
            m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if color is not None:
            m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        return m

    def box(self, name, center, size, mat=None, uv_scale=1.0, color=None):
        cx, cy, cz = center
        sx, sy, sz = (s / 2 for s in size)
        p = [(cx + dx * sx, cy + dy * sy, cz + dz * sz) for dz in (-1, 1) for dy in (-1, 1) for dx in (-1, 1)]
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        dims = [(size[0], size[1]), (size[0], size[1]), (size[0], size[2]), (size[0], size[2]), (size[1], size[2]), (size[1], size[2])]
        uvs = []
        for (a, b) in dims:
            ua, vb = a * uv_scale, b * uv_scale
            uvs += [(0, 0), (ua, 0), (ua, vb), (0, vb)]
        return self.mesh(name, p, faces, uvs, mat, color)

    def cylinder(self, name, center, r0, r1, h, mat=None, seg=32, color=None, caps=True):
        """Frustum (r0 bottom, r1 top) along z, centred on `center`."""
        cx, cy, cz = center
        pts, faces, uvs = [], [], []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            pts.append((cx + r0 * math.cos(a), cy + r0 * math.sin(a), cz - h / 2))
            pts.append((cx + r1 * math.cos(a), cy + r1 * math.sin(a), cz + h / 2))
        for i in range(seg):
            j = (i + 1) % seg
            faces.append((2 * i, 2 * j, 2 * j + 1, 2 * i + 1))
            uvs += [(i / seg, 0), ((i + 1) / seg, 0), ((i + 1) / seg, 1), (i / seg, 1)]
        if caps:
            b = len(pts)
            pts += [(cx, cy, cz - h / 2), (cx, cy, cz + h / 2)]
            for i in range(seg):
                j = (i + 1) % seg
                faces.append((b, 2 * j, 2 * i))
                faces.append((b + 1, 2 * i + 1, 2 * j + 1))
                uvs += [(0.5, 0.5)] * 6
        return self.mesh(name, pts, faces, uvs, mat, color)

    def ellipsoid(self, name, center, radii, mat=None, seg=16, color=None):
        cx, cy, cz = center
        pts, faces = [], []
        rings = seg // 2
        for r in range(rings + 1):
            th = math.pi * r / rings
            for s in range(seg):
                ph = 2 * math.pi * s / seg
                pts.append((cx + radii[0] * math.sin(th) * math.cos(ph), cy + radii[1] * math.sin(th) * math.sin(ph),
                            cz + radii[2] * math.cos(th)))
        for r in range(rings):
            for s in range(seg):
                a, b = r * seg + s, r * seg + (s + 1) % seg
                faces.append((a, b, b + seg, a + seg))
        return self.mesh(name, pts, faces, None, mat, color)

    def tube(self, name, centerline, radius, mat=None, sides=20, color=None, caps=True):
        """Round tube swept along a polyline (rotation-minimising frames), with end caps."""
        c = np.asarray(centerline, float)
        n = len(c)
        T = np.gradient(c, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        ref = np.array([0.0, 1.0, 0.0]) if abs(T[0][1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        N = np.cross(T[0], ref)
        N /= np.linalg.norm(N)
        pts, faces, nrm = [], [], []
        for i in range(n):
            if i > 0:  # parallel transport of the normal
                N = N - np.dot(N, T[i]) * T[i]
                N /= np.linalg.norm(N)
            B = np.cross(T[i], N)
            for j in range(sides):
                a = 2 * math.pi * j / sides
                d = math.cos(a) * N + math.sin(a) * B
                pts.append(c[i] + radius * d)
                nrm.append(d)
        for i in range(n - 1):
            for j in range(sides):
                a_, b_ = i * sides + j, i * sides + (j + 1) % sides
                faces.append((a_, a_ + sides, b_ + sides, b_))
        if caps:
            for k, end in ((0, c[0]), (n - 1, c[-1])):
                ci = len(pts)
                pts.append(end)
                nrm.append(-T[0] if k == 0 else T[-1])
                for j in range(sides):
                    a_, b_ = k * sides + j, k * sides + (j + 1) % sides
                    faces.append((ci, b_, a_) if k == 0 else (ci, a_, b_))
        return self.mesh(name, pts, faces, None, mat, color, normals=nrm)

    def smooth_tube_z(self, name, radius, z0, z1, mat=None, seg=96, color=None, inward=False):
        """Open, smooth-shaded cylinder side along z (radial vertex normals; inward for an inner wall)."""
        pts, nrm, faces = [], [], []
        sgn = -1.0 if inward else 1.0
        for i in range(seg):
            a = 2 * math.pi * i / seg
            d = (sgn * math.cos(a), sgn * math.sin(a), 0.0)
            pts += [(radius * math.cos(a), radius * math.sin(a), z0), (radius * math.cos(a), radius * math.sin(a), z1)]
            nrm += [d, d]
        for i in range(seg):
            j = (i + 1) % seg
            faces.append((2 * i, 2 * j, 2 * j + 1, 2 * i + 1) if not inward else (2 * i, 2 * i + 1, 2 * j + 1, 2 * j))
        return self.mesh(name, pts, faces, None, mat, color, normals=nrm)

    def disk_z(self, name, radius, z, mat=None, seg=96, up=True):
        pts = [(0.0, 0.0, z)] + [(radius * math.cos(2 * math.pi * i / seg), radius * math.sin(2 * math.pi * i / seg), z)
                                 for i in range(seg)]
        faces = [(0, 1 + i, 1 + (i + 1) % seg) if up else (0, 1 + (i + 1) % seg, 1 + i) for i in range(seg)]
        n_ = (0.0, 0.0, 1.0 if up else -1.0)
        return self.mesh(name, pts, faces, None, mat, normals=[n_] * len(pts))

    def ring_z(self, name, R, r, z, mat=None, seg=96, tube=16):
        """Smooth torus around the z axis (a rounded rim)."""
        pts, nrm, faces = [], [], []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            radial = np.array([math.cos(a), math.sin(a), 0.0])
            for j in range(tube):
                b_ = 2 * math.pi * j / tube
                d = math.cos(b_) * radial + math.sin(b_) * np.array([0, 0, 1.0])
                pts.append(R * radial + r * d + np.array([0, 0, z]))
                nrm.append(d)
        for i in range(seg):
            for j in range(tube):
                a_, b2 = i * tube + j, i * tube + (j + 1) % tube
                c_, d_ = ((i + 1) % seg) * tube + j, ((i + 1) % seg) * tube + (j + 1) % tube
                faces.append((a_, c_, d_, b2))
        return self.mesh(name, pts, faces, None, mat, normals=nrm)

    def torus_arc(self, name, R, r, a0, a1, mat=None, seg=24, tube=12, transform=None, color=None):
        """Torus section in the local x-z plane (handle), angles a0..a1 around the y axis."""
        pts, faces = [], []
        for i in range(seg + 1):
            a = a0 + (a1 - a0) * i / seg
            c = np.array([R * math.cos(a), 0.0, R * math.sin(a)])
            nrm = np.array([math.cos(a), 0.0, math.sin(a)])
            for j in range(tube):
                b = 2 * math.pi * j / tube
                p = c + r * (math.cos(b) * nrm + math.sin(b) * np.array([0, 1.0, 0]))
                pts.append(transform(p) if transform else p)
        for i in range(seg):
            for j in range(tube):
                a_, b_ = i * tube + j, i * tube + (j + 1) % tube
                faces.append((a_, b_, b_ + tube, a_ + tube))
        return self.mesh(name, pts, faces, None, mat, color)


# ----------------------------------------------------------------------------------------- room
def build_room(path, variant="default"):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    b = Builder(stage, "/Room")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Room"))
    t = lambda n: f"./textures/{n}"  # noqa: E731
    m_floor = b.material("floor", texture=t("wood_floor.png"), roughness=0.5)
    m_wall = b.material("wall", texture=t("plaster.png"), roughness=0.9)
    m_wall2 = b.material("wall_accent", color=(0.56, 0.66, 0.58), roughness=0.9)  # sage accent wall
    m_trim = b.material("trim", color=(0.95, 0.94, 0.90), roughness=0.5)
    m_table = b.material("table", texture=t("wood_table.png"), roughness=0.45)
    m_leg = b.material("table_leg", color=(0.36, 0.22, 0.13), roughness=0.5)
    m_shelf = b.material("shelf", color=(0.42, 0.27, 0.16), roughness=0.55)
    m_rug = b.material("rug", texture=t("rug.png"), roughness=1.0)
    m_sky = b.material("sky", texture=t("sky.png"), roughness=1.0)
    m_pot = b.material("pot", color=(0.70, 0.36, 0.22), roughness=0.8)
    m_soil = b.material("soil", color=(0.22, 0.15, 0.10), roughness=1.0)
    m_leaf = [b.material(f"leaf{i}", color=c, roughness=0.6)
              for i, c in enumerate([(0.18, 0.42, 0.18), (0.25, 0.52, 0.22), (0.14, 0.34, 0.16)])]
    m_metal = b.material("lamp_metal", color=(0.15, 0.14, 0.13), roughness=0.35)
    m_shade = b.material("lamp_shade", color=(0.96, 0.90, 0.76), roughness=0.9)
    book_cols = [(0.62, 0.15, 0.13), (0.15, 0.28, 0.48), (0.83, 0.66, 0.24), (0.20, 0.42, 0.30), (0.88, 0.86, 0.80),
                 (0.40, 0.22, 0.40), (0.12, 0.12, 0.14), (0.70, 0.40, 0.18), (0.30, 0.50, 0.62)]
    m_books = [b.material(f"book{i}", color=c, roughness=0.7) for i, c in enumerate(book_cols)]

    # floor (slightly above the physics ground plane), plank texture ~ 1 tile per 1.2 m
    fx0, fx1, fy0, fy1 = RIGHT_X, 3.2, BACK_Y, 2.4
    b.mesh("floor", [(fx0, fy0, 0.002), (fx1, fy0, 0.002), (fx1, fy1, 0.002), (fx0, fy1, 0.002)], [(0, 1, 2, 3)],
           [(0, 0), ((fx1 - fx0) / 1.2, 0), ((fx1 - fx0) / 1.2, (fy1 - fy0) / 1.2), (0, (fy1 - fy0) / 1.2)], m_floor)
    # back wall with a window opening (4 boxes)
    th = 0.06
    wy = BACK_Y - th / 2
    x0, x1, z0, z1 = WINDOW
    wl, wr = RIGHT_X, 3.2
    b.box("wall_back", ((wl + x0) / 2, wy, WALL_H / 2), (x0 - wl, th, WALL_H), m_wall, 0.8)
    b.box("wall_back", ((x1 + wr) / 2, wy, WALL_H / 2), (wr - x1, th, WALL_H), m_wall, 0.8)
    b.box("wall_back", ((x0 + x1) / 2, wy, z0 / 2), (x1 - x0, th, z0), m_wall, 0.8)
    b.box("wall_back", ((x0 + x1) / 2, wy, (z1 + WALL_H) / 2), (x1 - x0, th, WALL_H - z1), m_wall, 0.8)
    # right wall (sage accent)
    b.box("wall_right", (RIGHT_X - th / 2, (BACK_Y + 2.4) / 2, WALL_H / 2), (th, 2.4 - BACK_Y, WALL_H), m_wall2, 0.8)
    # skirting boards
    b.box("skirting", ((wl + wr) / 2, BACK_Y + 0.01, 0.05), (wr - wl, 0.02, 0.10), m_trim)
    b.box("skirting", (RIGHT_X + 0.01, (BACK_Y + 2.4) / 2, 0.05), (0.02, 2.4 - BACK_Y, 0.10), m_trim)
    # window: frame, cross bars, sill; sky backdrop outside
    fw = 0.05
    for (cx, cz, sx, sz) in [((x0 + x1) / 2, z0, x1 - x0 + 2 * fw, fw), ((x0 + x1) / 2, z1, x1 - x0 + 2 * fw, fw),
                             (x0, (z0 + z1) / 2, fw, z1 - z0), (x1, (z0 + z1) / 2, fw, z1 - z0),
                             ((x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, 0.03), ((x0 + x1) / 2, (z0 + z1) / 2, 0.03, z1 - z0)]:
        b.box("window_frame", (cx, BACK_Y - 0.01, cz), (sx, 0.08, sz), m_trim)
    b.box("window_sill", ((x0 + x1) / 2, BACK_Y + 0.05, z0 - 0.03), (x1 - x0 + 0.2, 0.14, 0.03), m_trim)
    # sky view just behind the opening, facing into the room (+y) so the daylight reaches it
    sy_ = BACK_Y - 0.12
    b.mesh("sky", [(x0 - 0.25, sy_, z0 - 0.2), (x0 - 0.25, sy_, z1 + 0.2), (x1 + 0.25, sy_, z1 + 0.2),
                   (x1 + 0.25, sy_, z0 - 0.2)], [(0, 1, 2, 3)], [(0, 1), (0, 0), (1, 0), (1, 1)], m_sky)

    # walls on the open sides (behind the person's path, behind the study camera): the robot's own
    # camera sees a room instead of empty space; outside the study camera's field of view
    FRONT_X, CAM_Y = 3.2, 2.4
    door_y0, door_y1, door_h = 0.55, 1.45, 2.05
    b.box("wall_front", (FRONT_X + th / 2, (BACK_Y + door_y0) / 2, WALL_H / 2), (th, door_y0 - BACK_Y, WALL_H), m_wall, 0.8)
    b.box("wall_front", (FRONT_X + th / 2, (door_y1 + CAM_Y) / 2, WALL_H / 2), (th, CAM_Y - door_y1, WALL_H), m_wall, 0.8)
    b.box("wall_front", (FRONT_X + th / 2, (door_y0 + door_y1) / 2, (door_h + WALL_H) / 2), (th, door_y1 - door_y0, WALL_H - door_h), m_wall, 0.8)
    m_door = b.material("door", color=(0.55, 0.38, 0.24), roughness=0.5)
    b.box("door", (FRONT_X + 0.3, door_y0 + 0.05, door_h / 2), (0.62, 0.04, door_h - 0.02), m_door)  # open door
    for (cy, sy2) in [(door_y0, 0.06), (door_y1, 0.06)]:
        b.box("door_frame", (FRONT_X - 0.01, cy, door_h / 2), (0.08, sy2, door_h), m_trim)
    b.box("door_frame", (FRONT_X - 0.01, (door_y0 + door_y1) / 2, door_h), (0.08, door_y1 - door_y0 + 0.06, 0.06), m_trim)
    b.box("wall_cam", ((RIGHT_X + FRONT_X) / 2, CAM_Y + th / 2, WALL_H / 2), (FRONT_X - RIGHT_X, th, WALL_H), m_wall, 0.8)
    b.box("skirting", (FRONT_X - 0.01, (BACK_Y + door_y0) / 2, 0.05), (0.02, door_y0 - BACK_Y, 0.10), m_trim)
    b.box("skirting", ((RIGHT_X + FRONT_X) / 2, CAM_Y - 0.01, 0.05), (FRONT_X - RIGHT_X, 0.02, 0.10), m_trim)

    # desk (visual): textured top + 4 legs. (Physics: an invisible collision box in scene.py.)
    dcx, dcy = DESK_CENTER if variant == "default" else NOTE_DESK_CENTER
    desk_size = DESK_SIZE if variant == "default" else NOTE_DESK_SIZE
    sx, sy, sz = desk_size
    b.box("desk_top", (dcx, dcy, DESK_Z - sz / 2), desk_size, m_table, 1.0)
    for ux in (-1, 1):
        for uy in (-1, 1):
            b.box("desk_leg", (dcx + ux * (sx / 2 - 0.06), dcy + uy * (sy / 2 - 0.06), (DESK_Z - sz) / 2),
                  (0.05, 0.05, DESK_Z - sz), m_leg)

    # rug under the desk / person
    rx, ry, rw, rh = (0.55, 0.30, 2.3, 1.6) if variant == "default" else (0.75, -0.20, 2.4, 1.7)
    b.mesh("rug", [(rx - rw / 2, ry - rh / 2, 0.006), (rx + rw / 2, ry - rh / 2, 0.006),
                   (rx + rw / 2, ry + rh / 2, 0.006), (rx - rw / 2, ry + rh / 2, 0.006)], [(0, 1, 2, 3)],
           [(0, 0), (1, 0), (1, 1), (0, 1)], m_rug)

    # bookshelf against the back wall (left side of the study view), well out of the arm's reach
    shx0, shx1, shd, shh = 1.05, 1.90, 0.30, 1.75
    shy = BACK_Y + shd / 2 + 0.005
    for x in (shx0, shx1):
        b.box("shelf_side", (x, shy, shh / 2), (0.03, shd, shh), m_shelf)
    b.box("shelf_back", ((shx0 + shx1) / 2, BACK_Y + 0.012, shh / 2), (shx1 - shx0, 0.015, shh), m_shelf)
    levels = [0.05, 0.45, 0.85, 1.25, shh - 0.015]
    for z in levels:
        b.box("shelf_board", ((shx0 + shx1) / 2, shy, z), (shx1 - shx0, shd, 0.03), m_shelf)
    for z in levels[:-1]:
        x = shx0 + 0.04
        while x < shx1 - 0.06:
            if RNG.random() < 0.12:  # gap
                x += RNG.uniform(0.04, 0.1)
                continue
            bw, bh, bd = RNG.uniform(0.02, 0.045), RNG.uniform(0.2, 0.32), RNG.uniform(0.17, 0.24)
            if x + bw > shx1 - 0.03:
                break
            b.box("book", (x + bw / 2, shy, z + 0.015 + bh / 2), (bw, bd, bh), m_books[RNG.integers(len(m_books))])
            x += bw + 0.002
    # a small plant on the top shelf
    b.cylinder("shelf_pot", (shx0 + 0.15, shy, shh + 0.06), 0.045, 0.06, 0.1, m_pot)
    for k in range(5):
        b.ellipsoid("shelf_leaf", (shx0 + 0.15 + RNG.uniform(-0.05, 0.05), shy + RNG.uniform(-0.05, 0.05),
                                    shh + 0.15 + RNG.uniform(0, 0.08)), (0.05, 0.04, 0.07), m_leaf[k % 3])

    # potted plant in the back-right corner
    px, py = RIGHT_X + 0.32, BACK_Y + 0.32
    b.cylinder("pot", (px, py, 0.17), 0.13, 0.17, 0.34, m_pot)
    b.cylinder("soil", (px, py, 0.335), 0.16, 0.16, 0.01, m_soil, caps=True)
    for k in range(26):
        a = RNG.uniform(0, 2 * math.pi)
        rr = RNG.uniform(0.0, 0.22)
        hz = RNG.uniform(0.5, 1.25)
        b.ellipsoid("leaf", (px + rr * math.cos(a), py + rr * math.sin(a), hz),
                    (RNG.uniform(0.07, 0.13), RNG.uniform(0.07, 0.13), RNG.uniform(0.12, 0.2)), m_leaf[k % 3])
    b.cylinder("stem", (px, py, 0.7), 0.015, 0.012, 0.7, m_soil)

    # floor lamp near the right wall, behind the desk
    lx, ly = -0.78, -0.95
    b.cylinder("lamp_base", (lx, ly, 0.015), 0.16, 0.15, 0.03, m_metal)
    b.cylinder("lamp_pole", (lx, ly, 0.78), 0.012, 0.012, 1.5, m_metal)
    b.cylinder("lamp_shade", (lx, ly, 1.58), 0.22, 0.13, 0.26, m_shade, caps=False)

    if variant == "note":
        add_work_desk_props(b)
    stage.GetRootLayer().Save()
    return {"lamp": (lx, ly, 1.50), "window": WINDOW}


# ----------------------------------------------------------------------------------------- mug
def build_mug_detail(path, r=0.022, h=0.07, color=(0.93, 0.89, 0.80)):
    """Handle + rim + interior around the physics cylinder (radius r, height h), in its local frame
    (origin at the cylinder centre, z up). The handle points along local +x."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    b = Builder(stage, "/MugDetail")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/MugDetail"))
    m_cer = b.material("ceramic", color=color, roughness=0.25)
    m_in = b.material("interior", color=(0.16, 0.09, 0.05), roughness=0.15)  # coffee
    # handle: a D / ear-shaped loop in the vertical x-z plane on the +x side. Round section about as
    # thick as a mug wall; both ends sunk into the body (no gap); sticks out ~1/3 of the diameter.
    rt = 0.0028  # tube radius (5.6 mm thick)
    reach = 2 * r / 3  # outer edge of the handle beyond the body surface
    z_top, z_bot = h / 2 - 0.011, -h / 2 + 0.014
    sink = 0.0016  # ends start inside the body
    w = reach - rt + sink  # how far the centreline swings out
    cl = []
    for s_ in np.linspace(0.0, 1.0, 40):
        x = r - sink + w * math.sin(math.pi * s_) ** 0.55  # full width early: a "D", not a "C"
        z = z_top - (z_top - z_bot) * (s_ - 0.10 * math.sin(2 * math.pi * s_))  # fuller at the top: ear-shaped
        cl.append((x, 0.0, z))
    b.tube("handle", cl, rt, m_cer)
    b.smooth_tube_z("body", r + 0.0004, -h / 2, h / 2 - 0.0012, m_cer)
    # the whole visible mug is drawn here; the physics cylinder (radius r) is invisible in the room.
    # Outer wall 0.4 mm proud of the physics surface, 2.6 mm wall, rounded rim, coffee 7 mm down.
    r_out, r_in, rim_z = r + 0.0004, r - 0.0022, h / 2 - 0.0012
    b.disk_z("bottom", r_out, -h / 2, m_cer, up=False)
    b.smooth_tube_z("inner_wall", r_in, h / 2 - 0.009, rim_z, m_cer, inward=True)
    b.disk_z("coffee", r_in + 0.0002, h / 2 - 0.007, m_in)
    b.ring_z("rim", (r_out + r_in) / 2, (r_out - r_in) / 2, rim_z, m_cer)
    stage.GetRootLayer().Save()


# ----------------------------------------------------------------------------------------- "forgotten note"
NOTE_DESK_CENTER = (0.35, -0.25)  # arm (origin) sits 15 cm from the back edge, 25 cm from the side edge
NOTE_DESK_SIZE = (1.0, 1.0, 0.04)
PERSON_SEAT = (1.02, -0.25)  # chair centre (the person sits facing -x, toward the arm); knees under the desk
NOTE_SIZE = (0.030, 0.040, 0.065)  # notepad: depth (approach axis), width (jaw axis), height


def _smooth_ellipsoid(b, name, center, radii, mat, seg=48, zmin=-1.0):
    """Smooth ellipsoid (vertex normals); zmin in [-1, 1] cuts the bottom (0 = upper half dome)."""
    cx, cy, cz = center
    pts, nrm, faces = [], [], []
    rings = seg // 2
    th0 = math.acos(max(-1.0, min(1.0, zmin)))
    for r in range(rings + 1):
        th = th0 * r / rings
        for s_ in range(seg):
            ph = 2 * math.pi * s_ / seg
            d = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
            pts.append((cx + radii[0] * d[0], cy + radii[1] * d[1], cz + radii[2] * d[2]))
            n_ = d / np.array(radii)
            nrm.append(n_ / np.linalg.norm(n_))
    for r in range(rings):
        for s_ in range(seg):
            a, c = r * seg + s_, r * seg + (s_ + 1) % seg
            faces.append((a, a + seg, c + seg, c))
    return b.mesh(name, pts, faces, None, mat, normals=nrm)


def _disk_x(b, name, center, radius, mat, seg=40, half=None, normal_sign=1.0):
    """Disk in the y-z plane facing +x. half='lower' keeps only the lower half (a half-closed eye)."""
    cx, cy, cz = center
    if half == "lower":
        angles = [math.pi + math.pi * i / (seg // 2) for i in range(seg // 2 + 1)]
    else:
        angles = [2 * math.pi * i / seg for i in range(seg)]
    ring = [(cx, cy + radius * math.cos(a), cz + radius * math.sin(a)) for a in angles]
    pts = [(cx, cy, cz)] + ring
    n = len(ring)
    faces = []
    for i in range(n if half is None else n - 1):
        j = (i + 1) % n
        faces.append((0, 1 + j, 1 + i) if normal_sign > 0 else (0, 1 + i, 1 + j))
    return b.mesh(name, pts, faces, None, mat, normals=[(normal_sign, 0, 0)] * len(pts))


def _quad(b, name, p0, p1, p2, p3, mat, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    return b.mesh(name, [p0, p1, p2, p3], [(0, 1, 2, 3)], list(uv), mat)


def _limb(b, name, a, c, radius, mat, sides=16):
    """A capsule-like limb between points a and c (tube + rounded ends)."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    b.tube(name, [a + (c - a) * s_ for s_ in np.linspace(0, 1, 6)], radius, mat, sides=sides)
    _smooth_ellipsoid(b, name + "_end", tuple(a), (radius, radius, radius), mat, seg=16)
    _smooth_ellipsoid(b, name + "_end", tuple(c), (radius, radius, radius), mat, seg=16)


def add_work_desk_props(b):
    """Chair, the seated person's legs and resting left arm, laptop, papers, pen cup (all static)."""
    m_chair = b.material("chair", color=(0.20, 0.22, 0.26), roughness=0.6)
    m_chair_leg = b.material("chair_leg", color=(0.55, 0.56, 0.58), roughness=0.35)
    m_trousers = b.material("trousers", color=(0.17, 0.19, 0.26), roughness=0.8)
    m_shoe = b.material("shoe", color=(0.12, 0.10, 0.09), roughness=0.5)
    m_shirt = b.material("person_shirt", color=(0.25, 0.42, 0.68), roughness=0.7)
    m_skin = b.material("person_skin", color=(0.93, 0.76, 0.62), roughness=0.6)
    m_laptop = b.material("laptop", color=(0.62, 0.63, 0.66), roughness=0.35)
    m_screen = b.material("laptop_screen", color=(0.42, 0.55, 0.70), roughness=0.2)
    m_keys = b.material("laptop_keys", color=(0.15, 0.15, 0.17), roughness=0.5)
    m_paper = b.material("paper", color=(0.96, 0.96, 0.93), roughness=0.9)
    m_penc = b.material("pen_cup", color=(0.30, 0.45, 0.42), roughness=0.5)
    pens = [b.material(f"pen{i}", color=c, roughness=0.4)
            for i, c in enumerate([(0.8, 0.1, 0.1), (0.1, 0.2, 0.7), (0.1, 0.1, 0.1)])]
    px, py = PERSON_SEAT
    z = DESK_Z
    # chair: seat, back, 4 legs
    b.box("chair_seat", (px, py, 0.46), (0.44, 0.44, 0.05), m_chair)
    b.box("chair_back", (px + 0.21, py, 0.74), (0.04, 0.42, 0.50), m_chair)
    for ux in (-1, 1):
        for uy in (-1, 1):
            b.cylinder("chair_leg", (px + ux * 0.18, py + uy * 0.18, 0.22), 0.015, 0.015, 0.44, m_chair_leg)
    # seated legs (thighs forward under the desk, shins down), shoes
    for side in (-1, 1):
        hip = (px - 0.02, py + side * 0.10, 0.54)
        knee = (px - 0.40, py + side * 0.11, 0.56)
        foot = (px - 0.44, py + side * 0.12, 0.09)
        _limb(b, "thigh", hip, knee, 0.075, m_trousers)
        _limb(b, "shin", knee, foot, 0.055, m_trousers)
        b.box("shoe", (foot[0] - 0.05, foot[1], 0.04), (0.26, 0.10, 0.08), m_shoe)
    # resting left arm (the person's left = -y side): upper arm down, forearm on the desk, hand
    sh = (px - 0.05, py - 0.19, 1.13)
    el = (px - 0.12, py - 0.24, 0.86)
    ha = (px - 0.42, py - 0.17, z + 0.035)
    _limb(b, "l_upper_arm", sh, el, 0.045, m_shirt)
    _limb(b, "l_forearm", el, ha, 0.037, m_shirt)
    _smooth_ellipsoid(b, "l_hand", ha, (0.05, 0.035, 0.022), m_skin, seg=20)
    # laptop in front of the person (screen on the far side, facing the person)
    lx, ly = 0.66, -0.36
    b.box("laptop_base", (lx, ly, z + 0.008), (0.22, 0.31, 0.016), m_laptop)
    b.box("laptop_keys", (lx - 0.015, ly, z + 0.0165), (0.12, 0.26, 0.002), m_keys)
    b.box("laptop_lid", (lx - 0.115, ly, z + 0.11), (0.012, 0.31, 0.21), m_laptop)
    _quad(b, "laptop_screen", (lx - 0.108, ly - 0.14, z + 0.025), (lx - 0.108, ly + 0.14, z + 0.025),
          (lx - 0.108, ly + 0.14, z + 0.20), (lx - 0.108, ly - 0.14, z + 0.20), m_screen)
    # papers and a pen cup on the person's side of the desk (away from the arm)
    b.box("paper", (0.62, -0.66, z + 0.001), (0.21, 0.15, 0.002), m_paper)
    b.box("paper", (0.66, -0.63, z + 0.003), (0.21, 0.15, 0.002), m_paper)
    b.cylinder("pen_cup", (0.78, -0.62, z + 0.05), 0.035, 0.035, 0.10, m_penc)
    for i, (dx, dy) in enumerate([(-0.01, 0.0), (0.012, 0.01), (0.0, -0.012)]):
        b.cylinder("pen", (0.78 + dx, -0.62 + dy, z + 0.11), 0.004, 0.004, 0.14, pens[i])


def note_cover_texture(path, w=400, h=640):
    """Notepad cover: pastel yellow card with a handwritten-ish note."""
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (w, h), (246, 222, 120))
    d = ImageDraw.Draw(img)
    for y in range(160, h - 40, 48):  # ruled lines
        d.line((24, y, w - 24, y), fill=(206, 186, 110), width=3)
    font_path = None
    for f in ("segoesc.ttf", "segoepr.ttf", "comic.ttf", "arial.ttf"):
        fp = os.path.join("C:/Windows/Fonts", f)
        if os.path.exists(fp):
            font_path = fp
            break
    f_big = ImageFont.truetype(font_path, 74) if font_path else ImageFont.load_default()
    f_med = ImageFont.truetype(font_path, 64) if font_path else ImageFont.load_default()
    d.text((34, 120), "Meeting", font=f_big, fill=(40, 40, 120))
    d.text((44, 250), "3:00 pm", font=f_med, fill=(170, 30, 40))
    d.text((40, 380), "room 2B", font=f_med, fill=(40, 40, 120))
    img.save(path)


def page_edge_texture(path, w=64, h=256):
    a = np.ones((h, w, 3), np.float32) * np.array([0.97, 0.96, 0.92])
    for x in range(0, w, 3):
        a[:, x] *= 0.86
    Image.fromarray((a * 255).astype(np.uint8)).save(path)


def build_note_detail(path):
    """Visual notepad in the physics box's local frame (x = depth/approach, y = width/jaws, z up)."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    b = Builder(stage, "/NoteDetail")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/NoteDetail"))
    m_cover = b.material("cover", texture="./textures/note_cover.png", roughness=0.8)
    m_back = b.material("back", color=(0.60, 0.48, 0.32), roughness=0.9)
    m_pages = b.material("pages", texture="./textures/note_pages.png", roughness=0.9)
    m_wire = b.material("wire", color=(0.70, 0.71, 0.74), roughness=0.3)
    dx, dy, dz = (s_ / 2 + 0.0003 for s_ in NOTE_SIZE)
    # +x: cover (faces away from the arm), -x: card back, +-y: page edges, top: pages
    _quad(b, "cover", (dx, -dy, -dz), (dx, dy, -dz), (dx, dy, dz), (dx, -dy, dz), m_cover,
          uv=((1, 0), (0, 0), (0, 1), (1, 1)))
    _quad(b, "back", (-dx, dy, -dz), (-dx, -dy, -dz), (-dx, -dy, dz), (-dx, dy, dz), m_back)
    _quad(b, "edge", (-dx, -dy, -dz), (dx, -dy, -dz), (dx, -dy, dz), (-dx, -dy, dz), m_pages)
    _quad(b, "edge", (dx, dy, -dz), (-dx, dy, -dz), (-dx, dy, dz), (dx, dy, dz), m_pages)
    _quad(b, "top", (-dx, -dy, dz), (dx, -dy, dz), (dx, dy, dz), (-dx, dy, dz), m_pages)
    _quad(b, "bottom", (-dx, dy, -dz), (dx, dy, -dz), (dx, -dy, -dz), (-dx, -dy, -dz), m_back)
    for k in range(7):  # spiral binding along the top
        y = -dy + 0.004 + k * (2 * dy - 0.008) / 6
        b.torus_arc("ring", 0.0045, 0.0007, 0, 2 * math.pi, m_wire, seg=16, tube=6,
                    transform=lambda p_, y=y: np.array([p_[0], y + p_[1], dz + p_[2]]))
    stage.GetRootLayer().Save()


def fabric_texture(path, size=512):
    """Soft cream knit/felt for IRO's body."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    weave = 0.5 + 0.25 * np.sin(xs * 0.9) * np.sin(ys * 0.9) + 0.25 * np.sin((xs + ys) * 0.45)
    n = 0.88 + 0.06 * weave + 0.06 * fbm(size, size, (32, 16, 8, 4))
    img = np.array([0.93, 0.88, 0.78])[None, None, :] * n[..., None]
    Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(path)


IRO_HEIGHT = 0.35  # m. User's placeholder until IRO is measured.
IRO_K = IRO_HEIGHT / 0.35  # everything is designed at 35 cm and scaled
IRO_BODY_TOP = 0.20 * IRO_K  # head frame origin (neck band bottom) above the floor


def build_iro(out_dir):
    """IRO stand-in: body (floor frame), head (neck-band-bottom frame, faces +x), 4 eye overlays."""
    k = IRO_K

    def stage_for(name, root):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            os.remove(p)
        st = Usd.Stage.CreateNew(p)
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        bb = Builder(st, root)
        st.SetDefaultPrim(st.GetPrimAtPath(root))
        return st, bb

    st, b = stage_for("iro_body.usda", "/IroBody")
    m_fab = b.material("fabric", texture="./textures/iro_fabric.png", roughness=1.0)
    m_skirt = b.material("skirt", color=(0.30, 0.31, 0.33), roughness=0.6)
    b.cylinder("skirt", (0, 0, 0.012 * k), 0.100 * k, 0.102 * k, 0.024 * k, m_skirt)  # hides the wheels
    b.cylinder("body", (0, 0, (0.024 * k + IRO_BODY_TOP) / 2), 0.104 * k, 0.086 * k, IRO_BODY_TOP - 0.024 * k,
               m_fab, seg=48)
    st.GetRootLayer().Save()

    st, b = stage_for("iro_head.usda", "/IroHead")
    m_band = b.material("band", color=(0.46, 0.47, 0.50), roughness=0.4)
    m_screen = b.material("screen", color=(0.03, 0.04, 0.06), roughness=0.1)
    m_cap = b.material("cap", color=(0.96, 0.96, 0.94), roughness=0.3)
    m_under = b.material("cap_under", color=(0.86, 0.85, 0.82), roughness=0.6)
    b.smooth_tube_z("band", 0.088 * k, 0.0, 0.046 * k, m_band)
    b.disk_z("band_bottom", 0.088 * k, 0.0, m_band, up=False)
    for side in (-1, 1):
        _disk_x(b, "eye_screen", (0.0886 * k, side * 0.032 * k, 0.023 * k), 0.0175 * k, m_screen)
    b.disk_z("cap_under", 0.132 * k, 0.046 * k, m_under, up=False)
    _smooth_ellipsoid(b, "cap", (0, 0, 0.046 * k), (0.132 * k, 0.132 * k, 0.104 * k), m_cap, seg=56, zmin=0.0)
    st.GetRootLayer().Save()

    glow = (0.70, 0.95, 1.00)
    for expr in ("open", "half", "happy", "think"):
        st, b = stage_for(f"iro_eyes_{expr}.usda", "/IroEyes")
        m = b.material("glow", color=glow, roughness=0.1)
        x = 0.0893 * k
        for side in (-1, 1):
            cy, cz = side * 0.032 * k, 0.023 * k
            if expr == "open":
                _disk_x(b, "eye", (x, cy, cz), 0.0105 * k, m)
            elif expr == "half":
                _disk_x(b, "eye", (x, cy, cz + 0.002 * k), 0.0105 * k, m, half="lower")
            elif expr == "think":  # looking up and to the side
                _disk_x(b, "eye", (x, cy + 0.005 * k, cz + 0.006 * k), 0.0078 * k, m)
            else:  # happy: upside-down U arcs (^ ^)
                arc = [(x, cy + 0.009 * k * math.cos(a), cz - 0.003 * k + 0.009 * k * math.sin(a))
                       for a in np.linspace(0.15, math.pi - 0.15, 14)]
                b.tube("eye", arc, 0.0022 * k, m, sides=10)
        st.GetRootLayer().Save()


def main():
    os.makedirs(TEX, exist_ok=True)
    wood_planks(1024, 6, (0.56, 0.35, 0.19), 0.10, 1.0, seam=(0.20, 0.12, 0.07)).save(os.path.join(TEX, "wood_table.png"))
    wood_planks(1024, 8, (0.72, 0.53, 0.33), 0.12, 0.8, stagger=True, seam=(0.30, 0.20, 0.12)).save(os.path.join(TEX, "wood_floor.png"))
    rug_texture().save(os.path.join(TEX, "rug.png"))
    plaster_texture().save(os.path.join(TEX, "plaster.png"))
    sky_texture().save(os.path.join(TEX, "sky.png"))
    for f in ("room.usda", "mug_detail.usda"):
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            os.remove(p)
    info = build_room(os.path.join(OUT, "room.usda"))
    build_mug_detail(os.path.join(OUT, "mug_detail.usda"))
    print("wrote", OUT, info)
    # "forgotten note" scenario assets (built after the default room so its random books are unchanged)
    note_cover_texture(os.path.join(TEX, "note_cover.png"))
    page_edge_texture(os.path.join(TEX, "note_pages.png"))
    fabric_texture(os.path.join(TEX, "iro_fabric.png"))
    for f in ("room_note.usda", "note_detail.usda"):
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            os.remove(p)
    build_room(os.path.join(OUT, "room_note.usda"), variant="note")
    build_note_detail(os.path.join(OUT, "note_detail.usda"))
    build_iro(OUT)
    print("wrote note-scenario assets: room_note.usda, note_detail.usda, iro_*.usda")


if __name__ == "__main__":
    main()
