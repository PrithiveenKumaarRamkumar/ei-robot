"""Compose the display frame: [sidebar: mode, perception, wrist camera] + study camera (PIL)."""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..messages import EMOTIONS

# overlay fonts: BUDDY_FONT_DIR, else the Windows fonts folder; falls back to PIL's default font
_FONT_DIR = os.environ.get("BUDDY_FONT_DIR") or os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
SIDEBAR_W = 300


def _font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        path = os.path.join(_FONT_DIR, name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_MODE = _font(36, bold=True)
F_MED = _font(17)
F_SMALL = _font(14)
BG = (20, 22, 28)
TXT = (225, 225, 230)
DIM = (150, 155, 165)

MODE_COLORS = {
    "sleep": (130, 140, 175),
    "wake": (240, 200, 90),
    "listen": (90, 180, 240),
    "happy": (250, 200, 40),
    "sad": (120, 150, 230),
    "think": (190, 150, 240),
    "failure": (240, 100, 90),
    "startle": (255, 140, 40),
    "dance": (240, 110, 200),
    "remind": (100, 220, 160),
    "glance": (150, 210, 250),
    "pick_place": (200, 200, 200),
}


def output_size(study_w: int, study_h: int, minimal: bool = False) -> tuple[int, int]:
    return (study_w, study_h) if minimal else (study_w + SIDEBAR_W, study_h)


F_MIN = _font(17)
INSET_W = 210


def _mono(size):
    for name in ("consola.ttf", "cour.ttf"):
        p = os.path.join(_FONT_DIR, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_SUB = _font(26)
F_SUB_B = _font(26, bold=True)
F_BUS = _mono(13)
SPEAKER_COLORS = {"Person": (255, 214, 140), "IRO": (150, 225, 255)}


def compose_minimal(study: np.ndarray, wrist: np.ndarray | None, present: bool, state: str,
                    subtitle: tuple[str, str] | None = None, bus: list[tuple[str, float]] | None = None,
                    wrist_rot: int = 0) -> Image.Image:
    """Study camera with two small static lines top-left and the wrist-camera inset top-right.
    Optional: a dialogue subtitle (speaker, text) bottom-left, and recent bus messages as small
    monospace lines under the label ([(text, alpha 0..1)])."""
    img = Image.fromarray(study[..., :3]).convert("RGB")
    W, H = img.size
    lines = ["Person present" if present else "No one", f"State: {state}"]
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    tw = max(int(d.textlength(s, font=F_MIN)) for s in lines)
    d.rounded_rectangle((10, 10, 10 + tw + 20, 10 + 2 * 24 + 10), radius=6, fill=(0, 0, 0, 120))
    for i, s in enumerate(lines):
        d.text((20, 14 + 24 * i), s, font=F_MIN, fill=(255, 255, 255, 255))
    if bus:
        y = 76
        for text, alpha in bus:
            a = int(255 * max(0.0, min(1.0, alpha)))
            bw = int(d.textlength(text, font=F_BUS))
            d.rounded_rectangle((10, y, 10 + bw + 16, y + 20), radius=4, fill=(10, 30, 40, int(150 * alpha)))
            d.text((18, y + 3), text, font=F_BUS, fill=(170, 240, 200, a))
            y += 24
    if subtitle:
        speaker, text = subtitle
        label = f"{speaker}: "
        lw = int(d.textlength(label, font=F_SUB_B))
        tw2 = int(d.textlength(text, font=F_SUB))
        x0, y0 = 24, H - 62
        d.rounded_rectangle((x0 - 12, y0 - 8, x0 + lw + tw2 + 14, y0 + 40), radius=8, fill=(0, 0, 0, 165))
        d.text((x0, y0), label, font=F_SUB_B, fill=(*SPEAKER_COLORS.get(speaker, (255, 255, 255)), 255))
        d.text((x0 + lw, y0), text, font=F_SUB, fill=(255, 255, 255, 255))
    if wrist is not None:
        # the raw wrist image is upright (camera on top at the neutral head roll); shown as-is
        ins = Image.fromarray(wrist[..., :3]).rotate(wrist_rot, expand=True)
        bw, bh = 280, 210  # landscape, like the camera
        sc = min(bw / ins.width, bh / ins.height)
        ins = ins.resize((int(ins.width * sc), int(ins.height * sc)), Image.LANCZOS)
        x0, y0 = W - bw - 12, 12
        d.rectangle((x0 - 2, y0 - 2, x0 + bw + 1, y0 + bh + 1), fill=(0, 0, 0, 200))
        over.paste(ins.convert("RGBA"), (x0 + (bw - ins.width) // 2, y0 + (bh - ins.height) // 2))
    img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    return img


def compose(study: np.ndarray, wrist: np.ndarray | None, info: dict) -> Image.Image:
    scene = Image.fromarray(study[..., :3])
    W, H = scene.size
    img = Image.new("RGB", (W + SIDEBAR_W, H), BG)
    img.paste(scene, (SIDEBAR_W, 0))
    d = ImageDraw.Draw(img)
    x = 18
    # --- mode
    beh = info.get("behavior", "?")
    col = MODE_COLORS.get(beh, TXT)
    d.text((x, 10), beh.upper().replace("_", " "), font=F_MODE, fill=col)
    d.text((x, 56), f"state  {info.get('state', '')}", font=F_SMALL, fill=DIM)
    d.text((x, 74), f"gaze   {info.get('gaze', '')}", font=F_SMALL, fill=DIM)
    y = 102
    d.line((x, y - 6, SIDEBAR_W - 18, y - 6), fill=(55, 58, 68))
    present = info.get("present", False)
    d.text((x, y), "person present" if present else "nobody", font=F_MED, fill=TXT if present else DIM)
    y += 28

    def bar(label, v, color, y):
        d.text((x, y - 3), label, font=F_SMALL, fill=TXT)
        x0, x1 = x + 72, SIDEBAR_W - 58
        d.rectangle((x0, y + 2, x1, y + 13), fill=(55, 58, 68))
        d.rectangle((x0, y + 2, x0 + int((x1 - x0) * max(0.0, min(1.0, v))), y + 13), fill=color)
        d.text((x1 + 8, y - 3), f"{v:.2f}", font=F_SMALL, fill=TXT)

    bar("intent", info.get("intent", 0.0), (90, 200, 120), y)
    y += 24
    emo = info.get("emotions", {})
    top = max(emo, key=emo.get) if emo else ""
    for e in EMOTIONS:
        bar(e, emo.get(e, 0.0), (240, 170, 60) if e == top else (120, 128, 148), y)
        y += 19
    y += 6
    cmd = info.get("command", "")
    d.text((x, y), f"command  {cmd}" if cmd else "command  —", font=F_SMALL, fill=(250, 220, 120) if cmd else DIM)
    y += 26

    # --- wrist camera, rotated so world-up is up at neutral head roll
    if wrist is not None:
        d.line((x, y - 6, SIDEBAR_W - 18, y - 6), fill=(55, 58, 68))
        d.text((x, y), "wrist camera (the head's eye)", font=F_SMALL, fill=DIM)
        y += 22
        ins = Image.fromarray(wrist[..., :3])  # upright as delivered by the camera
        iw = SIDEBAR_W - 2 * x
        ih = min(H - y - 34, int(ins.height * iw / ins.width))
        ins = ins.resize((iw, int(ins.height * iw / ins.width))).crop((0, 0, iw, ih))
        img.paste(ins, (x, y))

    # --- footer
    foot = f"t = {info.get('t', 0.0):5.1f} s    perception: {info.get('source', '')}"
    d.text((x, H - 26), foot, font=F_SMALL, fill=DIM)
    if info.get("note"):
        nd = ImageDraw.Draw(img)
        tw = int(nd.textlength(info["note"], font=F_MED))
        nd.rounded_rectangle((SIDEBAR_W + 14, H - 42, SIDEBAR_W + 30 + tw, H - 12), radius=8, fill=BG)
        nd.text((SIDEBAR_W + 22, H - 40), info["note"], font=F_MED, fill=(250, 220, 120))
    return img
