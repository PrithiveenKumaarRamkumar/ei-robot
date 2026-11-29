"""Visual polish for the Newton renderer: the robot's real colours and the room's lights.

Robot colours: the SO-101 USD binds OmniPBR materials (yellow 3D-printed parts, near-black STS3215
servos, silver/PCB/lens on the camera mount), but Isaac Lab's colour hand-over to Newton doesn't
resolve them through the asset's instance proxies, so everything rendered 18 % grey. We resolve
each robot visual shape's bound material on the stage and write its colour into
`model.shape_color`, which the Newton renderer reads directly.

Lights: the Newton Warp renderer supports directional lights and spotlights (white, unit
intensity, optional shadows) on top of a hemispheric ambient term. Isaac Lab only exposes "one
default light", so we set the light arrays on the renderer's render context.
"""

from __future__ import annotations

import numpy as np

# linear RGB fallback per material name (from the asset's materials.usda)
MATERIAL_COLORS = {
    "material_a_d_printed": (1.0, 0.82, 0.12),
    "material_a_3d_printed": (1.0, 0.82, 0.12),
    "material_sts3215": (0.10, 0.10, 0.10),
    "Silver": (0.62, 0.62, 0.64),
    "PCB": (0.03, 0.20, 0.08),
    "Lens": (0.02, 0.02, 0.03),
}


def _srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _material_color(material_prim) -> tuple[float, float, float] | None:
    for prim in [material_prim, *material_prim.GetAllChildren()]:
        a = prim.GetAttribute("inputs:diffuse_color_constant")
        if a and a.HasAuthoredValue():
            v = a.Get()
            if v is not None:
                return tuple(float(x) for x in v)
    return MATERIAL_COLORS.get(material_prim.GetName())


def apply_robot_colors(model, stage, robot_path_part: str = "/Robot/") -> int:
    """Colour the robot's visual shapes from their bound USD materials. Returns #shapes coloured."""
    from pxr import UsdShade

    labels = list(model.shape_label)
    colors = model.shape_color.numpy()
    n = 0
    for i, lab in enumerate(labels):
        if robot_path_part not in lab or "/visuals/" not in lab:
            continue
        prim = stage.GetPrimAtPath(lab)
        if not prim.IsValid():
            continue
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat:
            continue
        rgb = _material_color(mat.GetPrim())
        if rgb is None:
            continue
        colors[i] = [_srgb(c) for c in rgb]
        n += 1
    model.shape_color.assign(colors)
    return n


def _render_context(camera):
    renderer = getattr(camera, "_renderer", None)
    sensor = getattr(renderer, "newton_sensor", None)
    utils = getattr(sensor, "utils", None)
    return getattr(utils, "_Utils__render_context", None) if utils is not None else None


def set_lights(camera, lights: list[dict]) -> bool:
    """lights: [{"type": "directional"|"spot", "dir": (x,y,z), "pos": (x,y,z), "shadow": bool}],
    world frame. Returns False if the camera's renderer isn't a ready Newton Warp renderer."""
    import warp as wp

    rc = _render_context(camera)
    if rc is None:
        return False
    dev = rc.device
    types = [1 if L["type"] == "directional" else 0 for L in lights]
    dirs = [wp.vec3f(*(np.asarray(L.get("dir", (0, 0, -1)), float) / np.linalg.norm(L.get("dir", (0, 0, -1))))) for L in lights]
    rc.lights_active = wp.array([True] * len(lights), dtype=wp.bool, device=dev)
    rc.lights_type = wp.array(types, dtype=wp.int32, device=dev)
    rc.lights_cast_shadow = wp.array([bool(L.get("shadow", True)) for L in lights], dtype=wp.bool, device=dev)
    rc.lights_position = wp.array([wp.vec3f(*L.get("pos", (0, 0, 0))) for L in lights], dtype=wp.vec3f, device=dev)
    rc.lights_orientation = wp.array(dirs, dtype=wp.vec3f, device=dev)
    return True


def room_lights(env_origin=(0.0, 0.0, 0.0), lamp=(-0.78, -0.95, 1.50)) -> list[dict]:
    """Daylight from the open (camera) side, high and slightly from the window side, plus the floor
    lamp's warm pool of light (white only in this renderer)."""
    ox, oy, oz = env_origin
    return [
        {"type": "directional", "dir": (-0.25, -0.55, -0.80), "shadow": True},  # sun / sky light
        {"type": "spot", "pos": (lamp[0] + ox, lamp[1] + oy, lamp[2] + oz), "dir": (0.15, 0.1, -1.0), "shadow": False},
        # soft fill from the robot's side toward the door (no shadows, so the side wall doesn't block
        # it): lights the person's face as the robot sees it, and the far wall
        {"type": "directional", "dir": (0.85, 0.25, -0.45), "shadow": False},
    ]
