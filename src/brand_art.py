"""Stylised, parameter-driven brand art (neon terminal / synthwave helmet look).

Pure Pillow + numpy, deterministic (seeded). Everything is driven by a palette dict
(``bg``, ``primary``, ``secondary``, ``accent``, ``danger`` as RGB tuples) and the brand
name/tagline, so any brand profile gets the same richness with its own colours.

Public API: ``render_mark``, ``render_wordmark``, ``render_logo``, ``render_avatar``,
``render_banner``. Layers are drawn supersampled and composited with additive glow, then
finished with CRT scanlines, chromatic split, grain and vignette.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

_FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
RGB = tuple[int, int, int]

DEFAULT_PALETTE: dict[str, RGB] = {
    "bg": (0, 3, 8), "primary": (0, 255, 65), "secondary": (0, 255, 249),
    "accent": (255, 0, 255), "danger": (255, 60, 60),
}


def palette(pal: dict[str, Any] | None) -> dict[str, RGB]:
    out = dict(DEFAULT_PALETTE)
    for k, v in (pal or {}).items():
        if k in out and v is not None:
            out[k] = tuple(int(c) for c in v)  # type: ignore[assignment]
    return out


def _font(size: float, mono: bool = True, path: str | None = None) -> ImageFont.FreeTypeFont:
    if path and Path(path).is_file():
        return ImageFont.truetype(path, int(size))
    f = _FONTS / ("ShareTechMono-Regular.ttf" if mono else "VT323-Regular.ttf")
    if f.is_file():
        return ImageFont.truetype(str(f), int(size))
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", int(size))


def _mix(a: RGB, b: RGB, t: float) -> RGB:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def _screen(base: Image.Image, layer: Image.Image) -> Image.Image:
    return ImageChops.screen(base.convert("RGB"), layer.convert("RGB"))


def _glow(layer: Image.Image, radii: tuple[tuple[float, float], ...]) -> Image.Image:
    """Additive glow of a bright RGB layer: sum of blurred copies."""
    acc = np.zeros((layer.height, layer.width, 3), dtype=np.float32)
    for r, k in radii:
        acc += np.asarray(layer.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) * k
    return Image.fromarray(np.clip(acc, 0, 255).astype("uint8"))


def _neon(layer: Image.Image, radii=((3, 0.9), (10, 0.7), (28, 0.5))) -> Image.Image:
    """Layer + glow (still RGB on black)."""
    return ImageChops.add(layer.convert("RGB"), _glow(layer.convert("RGB"), radii))


def to_rgba(rgb_on_black: Image.Image, solid: Image.Image | None = None) -> Image.Image:
    """Turn a neon-on-black render into RGBA: alpha from luminance (and a solid mask)."""
    a = np.asarray(rgb_on_black, dtype=np.float32)
    alpha = a.max(axis=2) / 255.0
    if solid is not None:
        alpha = np.maximum(alpha, np.asarray(solid.convert("L"), dtype=np.float32) / 255.0)
    alpha = np.clip(alpha * 1.15, 0, 1)
    safe = np.where(alpha[..., None] > 1e-3, alpha[..., None], 1.0)
    rgb = np.clip(a / safe, 0, 255)
    out = np.dstack([rgb, alpha * 255]).astype("uint8")
    return Image.fromarray(out, "RGBA")


def _circle_mask(size: tuple[int, int], cx: float, cy: float, r: float) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return m


def _superellipse_mask(size, cx, cy, a, b, n=3.2) -> Image.Image:
    pts = []
    for i in range(361):
        t = math.radians(i)
        c, s = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(c) ** (2 / n), c)
        y = b * math.copysign(abs(s) ** (2 / n), s)
        pts.append((cx + x, cy + y))
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m


# --------------------------------------------------------------------------- helmet mark
def render_mark(size: int = 800, pal: dict | None = None, prompt: str = ">_",
                with_antenna: bool = True) -> Image.Image:
    """Detailed neon astronaut helmet with a terminal visor, RGBA with transparent background."""
    p = palette(pal)
    S = 3
    C = size * S
    W = (C, C)
    cx, cy = C / 2, C * 0.52
    R = C * 0.36
    prim, sec, acc = p["primary"], p["secondary"], p["accent"]
    yy, xx = np.mgrid[0:C, 0:C].astype(np.float32)

    # --- shell: dark metal with a rim light from the upper right
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / R
    lit = np.clip(((xx - cx) * 0.55 - (yy - cy) * 0.75) / R * 0.5 + 0.5, 0, 1)
    base = np.array(_mix((6, 9, 15), (36, 46, 62), 1.0), dtype=np.float32)
    shell = np.zeros((C, C, 3), dtype=np.float32)
    shell[:] = base * (0.35 + 0.65 * lit[..., None] ** 1.6)
    rim = np.clip(1 - np.abs(d - 0.93) / 0.07, 0, 1) * np.clip(lit * 1.3 - 0.2, 0, 1)
    shell += rim[..., None] * np.array(sec, dtype=np.float32) * 0.55
    shell_img = Image.fromarray(np.clip(shell, 0, 255).astype("uint8"))
    shell_mask = _circle_mask(W, cx, cy, R)

    canvas = Image.new("RGB", W, (0, 0, 0))
    canvas.paste(shell_img, (0, 0), shell_mask)
    alpha_solid = shell_mask.copy()

    bright = Image.new("RGB", W, (0, 0, 0))
    bd = ImageDraw.Draw(bright)
    # outer neon ring + thin inner ring + bolts
    bd.ellipse([cx - R, cy - R, cx + R, cy + R], outline=prim, width=int(C * 0.012))
    r2 = R * 0.9
    bd.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=_mix(prim, (0, 0, 0), 0.55),
               width=max(2, int(C * 0.003)))
    for k in range(10):
        a = math.radians(k * 36 + 18)
        bx, by = cx + math.cos(a) * R * 0.955, cy + math.sin(a) * R * 0.955
        br = C * 0.0075
        bd.ellipse([bx - br, by - br, bx + br, by + br], fill=_mix(prim, (0, 0, 0), 0.35))

    # --- visor
    vcx, vcy = cx, cy - R * 0.06
    va, vb = R * 0.70, R * 0.47
    vmask = _superellipse_mask(W, vcx, vcy, va, vb, 3.0)
    t = np.clip((yy - (vcy - vb)) / (2 * vb), 0, 1)[..., None]
    glass = np.array((2, 8, 18), dtype=np.float32) * (1 - t) + np.array((26, 4, 44), dtype=np.float32) * t
    # reflected perspective grid + low sun inside the visor
    refl = Image.new("RGB", W, (0, 0, 0))
    rd = ImageDraw.Draw(refl)
    hz = vcy + vb * 0.18
    for i in range(-9, 10):
        rd.line([(vcx + i * va * 0.03, hz), (vcx + i * va * 0.34, vcy + vb)],
                fill=_mix((0, 0, 0), sec, 0.55), width=max(1, int(C * 0.0025)))
    k, gy = 0, hz
    while gy < vcy + vb:
        rd.line([(vcx - va, gy), (vcx + va, gy)], fill=_mix((0, 0, 0), sec, 0.5),
                width=max(1, int(C * 0.0022)))
        k += 1
        gy += (vb * 0.05) * (1 + k * 0.55)
    sun_r = vb * 0.33
    rd.ellipse([vcx + va * 0.38 - sun_r, hz - sun_r * 1.4, vcx + va * 0.38 + sun_r, hz + sun_r * 0.6],
               fill=_mix((0, 0, 0), acc, 0.55))
    rd.rectangle([0, hz, C, C], fill=None)
    refl_arr = np.asarray(refl.filter(ImageFilter.GaussianBlur(C * 0.0015)), dtype=np.float32)
    glass = glass + refl_arr * 0.55
    # specular streaks
    spec = Image.new("L", W, 0)
    sd = ImageDraw.Draw(spec)
    sd.polygon([(vcx - va * 0.15, vcy - vb), (vcx + va * 0.02, vcy - vb),
                (vcx - va * 0.42, vcy + vb), (vcx - va * 0.60, vcy + vb)], fill=70)
    sd.polygon([(vcx + va * 0.10, vcy - vb), (vcx + va * 0.16, vcy - vb),
                (vcx - va * 0.26, vcy + vb), (vcx - va * 0.32, vcy + vb)], fill=40)
    spec_arr = np.asarray(spec.filter(ImageFilter.GaussianBlur(C * 0.002)), dtype=np.float32)[..., None] / 255
    glass = glass + spec_arr * np.array((200, 255, 255), dtype=np.float32) * 0.5
    glass_img = Image.fromarray(np.clip(glass, 0, 255).astype("uint8"))
    canvas.paste(glass_img, (0, 0), vmask)
    alpha_solid.paste(255, (0, 0), vmask)
    # visor rim (neon) + inner bevel
    vpts = []
    for i in range(361):
        tt = math.radians(i)
        c, s = math.cos(tt), math.sin(tt)
        vpts.append((vcx + va * math.copysign(abs(c) ** (2 / 3.0), c),
                     vcy + vb * math.copysign(abs(s) ** (2 / 3.0), s)))
    bd.line(vpts + [vpts[0]], fill=sec, width=int(C * 0.011), joint="curve")
    sp = [(x * 0.965 + vcx * 0.035, y * 0.94 + vcy * 0.06) for x, y in vpts]
    bd.line(sp + [sp[0]], fill=_mix((0, 0, 0), sec, 0.35), width=max(2, int(C * 0.0028)))

    # prompt
    fnt = _font(C * 0.21)
    tw = bd.textlength(prompt, font=fnt)
    pl = Image.new("RGB", W, (0, 0, 0))
    ImageDraw.Draw(pl).text((vcx - tw / 2, vcy - C * 0.115), prompt, font=fnt, fill=prim)
    bright = ImageChops.add(bright, pl)
    bd = ImageDraw.Draw(bright)

    # antenna with signal arcs
    if with_antenna:
        a0 = math.radians(-52)
        ax0, ay0 = cx + math.cos(a0) * R, cy + math.sin(a0) * R
        ax1, ay1 = cx + math.cos(a0) * R * 1.32, cy + math.sin(a0) * R * 1.32
        bd.line([(ax0, ay0), (ax1, ay1)], fill=acc, width=int(C * 0.009))
        br = C * 0.018
        bd.ellipse([ax1 - br, ay1 - br, ax1 + br, ay1 + br], fill=acc)
        for rr, al in ((C * 0.05, 0.75), (C * 0.085, 0.5)):
            bd.arc([ax1 - rr, ay1 - rr, ax1 + rr, ay1 + rr], start=-110, end=-10,
                   fill=_mix((0, 0, 0), acc, al), width=max(2, int(C * 0.005)))
        ant_mask = Image.new("L", W, 0)
        ImageDraw.Draw(ant_mask).line([(ax0, ay0), (ax1, ay1)], fill=255, width=int(C * 0.009))
        alpha_solid = ImageChops.lighter(alpha_solid, ant_mask)

    # collar: two dark segments under the shell with neon edge
    col = Image.new("RGB", W, (0, 0, 0))
    cd = ImageDraw.Draw(col)
    for off, wdt in ((0.0, 0.62), (0.07, 0.50)):
        y0 = cy + R * (0.97 + off)
        cd.rounded_rectangle([cx - R * wdt, y0, cx + R * wdt, y0 + R * 0.075], radius=int(C * 0.012),
                             outline=_mix((0, 0, 0), prim, 0.55), width=max(2, int(C * 0.004)),
                             fill=(12, 16, 24))
    col_mask = Image.new("L", W, 0)
    ImageDraw.Draw(col_mask).rounded_rectangle(
        [cx - R * 0.62, cy + R * 0.97, cx + R * 0.62, cy + R * 1.045], radius=int(C * 0.012), fill=255)
    ImageDraw.Draw(col_mask).rounded_rectangle(
        [cx - R * 0.50, cy + R * 1.04, cx + R * 0.50, cy + R * 1.115], radius=int(C * 0.012), fill=255)
    canvas = ImageChops.lighter(canvas, col)
    alpha_solid = ImageChops.lighter(alpha_solid, col_mask)

    lit_layer = _neon(bright, ((C * 0.003, 0.9), (C * 0.012, 0.7), (C * 0.035, 0.45)))
    out = ImageChops.add(canvas, lit_layer)
    rgba = to_rgba(out, alpha_solid)
    return rgba.resize((size, size), Image.LANCZOS)


# --------------------------------------------------------------------------- wordmark
def _spaced(d: ImageDraw.ImageDraw, xy, text, font, fill, spacing, **kw) -> float:
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=font, fill=fill, **kw)
        x += d.textlength(ch, font=font) + spacing
    return x - spacing


def render_wordmark(first: str, second: str, tagline: str = "", height: int = 300,
                    pal: dict | None = None, font_path: str | None = None) -> Image.Image:
    """Two-line wordmark: hollow neon first word, gradient-filled second word, glitch slice,
    chromatic split and a spaced tagline. RGBA, transparent background."""
    p = palette(pal)
    prim, sec, acc = p["primary"], p["secondary"], p["accent"]
    S = 3
    H = height * S
    f1 = _font(H * 0.36, path=font_path)
    f2 = _font(H * 0.36, path=font_path)
    ft = _font(H * 0.085, mono=False)
    sp = H * 0.012
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def width(t, f):
        return sum(tmp.textlength(c, font=f) + sp for c in t) - sp

    w1, w2 = width(first.upper(), f1), width(second.upper(), f2)
    wt = (sum(tmp.textlength(c, font=ft) + H * 0.02 for c in tagline.upper()) - H * 0.02) if tagline else 0
    pad = int(H * 0.12)
    Wd = int(max(w1, w2, wt) + pad * 2)
    W = (Wd, H)
    y1, y2 = int(H * 0.04), int(H * 0.40)

    layer = Image.new("RGB", W, (0, 0, 0))
    ld = ImageDraw.Draw(layer)
    # first word: hollow (stroke only) in the secondary colour
    mask1 = Image.new("L", W, 0)
    _spaced(ImageDraw.Draw(mask1), (pad, y1), first.upper(), f1, 255, sp)
    edge = ImageChops.subtract(mask1.filter(ImageFilter.MaxFilter(5)), mask1.filter(ImageFilter.MinFilter(5)))
    layer.paste(Image.new("RGB", W, sec), (0, 0), edge)
    # second word: solid with vertical gradient prim -> sec
    mask2 = Image.new("L", W, 0)
    _spaced(ImageDraw.Draw(mask2), (pad, y2), second.upper(), f2, 255, sp)
    grad = np.zeros((H, Wd, 3), dtype=np.float32)
    t = np.clip((np.arange(H)[:, None] - y2) / (H * 0.36), 0, 1)
    for i in range(3):
        grad[..., i] = (prim[i] * (1 - t) + _mix(prim, sec, 0.22)[i] * t)
    layer.paste(Image.fromarray(grad.astype("uint8")), (0, 0), mask2)
    # tagline + accent bar
    if tagline:
        ty = int(H * 0.82)
        _spaced(ld, (pad, ty), tagline.upper(), ft, _mix((0, 0, 0), sec, 0.9), H * 0.02)
    ld.rectangle([pad, int(H * 0.775), pad + int(Wd * 0.18), int(H * 0.775) + max(3, int(H * 0.012))],
                 fill=acc)

    # chromatic split + a horizontal glitch slice
    arr = np.asarray(layer, dtype=np.float32)
    split = np.zeros_like(arr)
    dx = max(2, int(H * 0.006))
    split[..., 0] = np.roll(arr[..., 0], dx, axis=1)
    split[..., 1] = arr[..., 1]
    split[..., 2] = np.roll(arr[..., 2], -dx, axis=1)
    rng = random.Random(7)
    for _ in range(1):  # one subtle glitch slice (more reads as strike-through lines)
        y0 = rng.randint(int(H * 0.05), int(H * 0.30))
        hgt = rng.randint(int(H * 0.008), int(H * 0.014))
        split[y0:y0 + hgt] = np.roll(split[y0:y0 + hgt], rng.choice((-1, 1)) * int(H * 0.012), axis=1)
    layer2 = Image.fromarray(np.clip(split * 0.55 + arr * 0.75, 0, 255).astype("uint8"))
    neon = _neon(layer2, ((H * 0.004, 0.8), (H * 0.015, 0.55), (H * 0.04, 0.35)))
    solid = ImageChops.lighter(mask2, edge)
    rgba = to_rgba(neon, solid)
    return rgba.resize((Wd // S, height), Image.LANCZOS)


def render_logo(name: str, tagline: str = "", pal: dict | None = None, height: int = 440,
                font_path: str | None = None) -> Image.Image:
    """Horizontal lockup: helmet mark + wordmark, transparent background."""
    parts = name.strip().split()
    first = parts[0] if parts else name
    second = " ".join(parts[1:]) if len(parts) > 1 else ""
    if not second:
        first, second = "", first
    mark = render_mark(height, pal)
    wm = render_wordmark(first or " ", second, tagline, int(height * 0.82), pal, font_path)
    gap = int(height * 0.02)
    out = Image.new("RGBA", (mark.width + gap + wm.width, height), (0, 0, 0, 0))
    out.alpha_composite(mark, (0, 0))
    out.alpha_composite(wm, (mark.width + gap, int(height * 0.10)))
    return out


# --------------------------------------------------------------------------- scene pieces
def _starfield(arr: np.ndarray, rng: random.Random, n: int, pal: dict[str, RGB]) -> None:
    H, W = arr.shape[:2]
    for _ in range(n):
        x, y = rng.randrange(W), rng.randrange(H)
        b = rng.random() ** 3
        col = rng.choice([(255, 255, 255), pal["secondary"], pal["accent"], (255, 255, 255)])
        v = np.array(col, dtype=np.float32) * (0.25 + 0.75 * b)
        arr[y, x] = np.maximum(arr[y, x], v)
        if b > 0.7:
            for d in (1, 2, 3):
                for ax, ay in ((x - d, y), (x + d, y), (x, y - d), (x, y + d)):
                    if 0 <= ax < W and 0 <= ay < H:
                        arr[ay, ax] = np.maximum(arr[ay, ax], v * (0.5 / d))


def _planet(size, cx, cy, r, pal) -> tuple[Image.Image, Image.Image]:
    """Banded, scanlined planet with a ring. Returns (rgb layer, solid mask)."""
    W, H = size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    inside = d <= 1.0
    lit = np.clip(((xx - cx) * -0.6 + (yy - cy) * -0.5) / r * 0.5 + 0.55, 0, 1)
    top, bot = np.array(pal["accent"], np.float32), np.array(pal["secondary"], np.float32)
    t = np.clip((yy - (cy - r)) / (2 * r), 0, 1)[..., None]
    base = (top * (1 - t) + bot * t) * 0.22
    bands = (0.75 + 0.25 * np.sin((yy - cy) / r * 22.0))[..., None]
    arr = base * bands * (0.4 + 0.6 * lit[..., None])
    scan = ((yy.astype(int) % 6) < 2)[..., None]
    arr = np.where(scan, arr * 0.55, arr)
    arr = np.where(inside[..., None], arr, 0)
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    mask = Image.fromarray((inside * 255).astype("uint8"))
    ring = Image.new("RGB", size, (0, 0, 0))
    rd = ImageDraw.Draw(ring)
    for k, al in ((1.45, 0.9), (1.58, 0.55), (1.72, 0.35)):
        rd.ellipse([cx - r * k, cy - r * k * 0.24, cx + r * k, cy + r * k * 0.24],
                   outline=_mix((0, 0, 0), pal["secondary"], al), width=3)
    # hide the ring part behind the planet's upper half
    behind = Image.new("L", size, 0)
    ImageDraw.Draw(behind).rectangle([0, 0, W, cy], fill=255)
    ring.paste((0, 0, 0), (0, 0), ImageChops.multiply(behind, mask))
    out = ImageChops.add(img, ring)
    rim = Image.new("RGB", size, (0, 0, 0))
    ImageDraw.Draw(rim).ellipse([cx - r, cy - r, cx + r, cy + r], outline=_mix((0, 0, 0), pal["accent"], 0.85), width=4)
    out = ImageChops.add(out, _glow(rim, ((6, 1.0), (22, 0.7))))
    return ImageChops.add(out, rim), mask


def _grid_floor(size, horizon: int, pal) -> Image.Image:
    W, H = size
    g = Image.new("RGB", size, (0, 0, 0))
    gd = ImageDraw.Draw(g)
    col = _mix((0, 0, 0), pal["secondary"], 0.55)
    vx = W / 2
    for i in range(-40, 41):
        gd.line([(vx + i * 22, horizon), (vx + i * 150, H)], fill=col, width=2)
    y, k = horizon, 0
    while y < H:
        gd.line([(0, y), (W, y)], fill=col, width=2)
        k += 1
        y += int(5 * (1 + k * 0.62))
    fade = np.zeros((H, W), np.float32)
    ys = np.arange(H)[:, None]
    fade[:] = np.clip((ys - horizon) / (H - horizon), 0, 1) ** 0.7 * 0.95 + 0.05
    fade[:horizon] = 0
    arr = np.asarray(g, np.float32) * fade[..., None]
    return Image.fromarray(arr.astype("uint8"))


def _terminal_panel(w: int, h: int, title: str, lines: list[tuple[str, str]], pal) -> Image.Image:
    """Floating terminal window with traffic dots and coloured status lines. RGBA."""
    S = 2
    img = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=14 * S, fill=(4, 10, 18, 215),
                        outline=_mix((0, 0, 0), pal["secondary"], 0.75) + (255,), width=2 * S)
    d.rounded_rectangle([0, 0, w * S - 1, 34 * S], radius=14 * S, fill=(10, 24, 36, 235))
    for i, c in enumerate((pal["danger"], (255, 200, 0), pal["primary"])):
        d.ellipse([(16 + i * 20) * S, 11 * S, (28 + i * 20) * S, 23 * S], fill=c + (255,))
    d.text((88 * S, 7 * S), title, font=_font(17 * S), fill=_mix((0, 0, 0), pal["secondary"], 0.8) + (255,))
    f = _font(19 * S)
    y = 50 * S
    cmap = {"ok": pal["primary"], "run": pal["secondary"], "warn": (255, 200, 0), "dim": (90, 130, 140),
            "acc": pal["accent"]}
    for kind, text in lines:
        d.text((18 * S, y), text, font=f, fill=cmap.get(kind, pal["primary"]) + (255,))
        y += 27 * S
    return img.resize((w, h), Image.LANCZOS)


def _finish(img: Image.Image, seed: int = 3, scan: float = 0.14, vig: float = 0.42,
            grain: float = 5.0, chroma: int = 2) -> Image.Image:
    """CRT finish: scanlines, edge chromatic split, grain and vignette."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = a.shape[:2]
    a[::3] *= 1 - scan
    if chroma:
        edge = np.clip((np.abs(np.linspace(-1, 1, W)) - 0.35) / 0.65, 0, 1)[None, :, None]
        r_shift = np.roll(a[..., 0], chroma, axis=1)[..., None]
        b_shift = np.roll(a[..., 2], -chroma, axis=1)[..., None]
        a[..., 0:1] = a[..., 0:1] * (1 - edge) + r_shift * edge
        a[..., 2:3] = a[..., 2:3] * (1 - edge) + b_shift * edge
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = 1 - vig * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    a *= v[..., None]
    rng = np.random.default_rng(seed)
    a += rng.normal(0, grain, a.shape[:2])[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def _backdrop(size: tuple[int, int], pal: dict[str, RGB], seed: int = 11,
              planet: bool = True, floor: bool = True) -> Image.Image:
    W, H = size
    rng = random.Random(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.zeros((H, W, 3), np.float32)
    bg[:] = np.array(pal["bg"], np.float32)
    for col, cx, cy, r, k in ((pal["accent"], 0.88, 0.05, 0.6, 0.34), (pal["secondary"], 0.06, 1.0, 0.65, 0.28),
                              (pal["primary"], 0.5, 0.62, 0.5, 0.10)):
        d = np.sqrt((xx / W - cx) ** 2 + ((yy / H - cy) * H / W) ** 2) / r
        bg += np.array(col, np.float32)[None, None, :] * (np.clip(1 - d, 0, 1) ** 2 * k)[..., None]
    _starfield(bg, rng, int(W * H / 2600), pal)
    img = Image.fromarray(np.clip(bg, 0, 255).astype("uint8"))
    if planet:
        pimg, _pmask = _planet(size, W * 0.80, H * 0.30, H * 0.215, pal)
        img = _screen(img, pimg)
    if floor:
        hz = int(H * 0.70)
        fl = _grid_floor(size, hz, pal)
        img = _screen(img, _glow(fl, ((3, 0.8), (14, 0.6))))
        img = _screen(img, fl)
        horizon = Image.new("RGB", size, (0, 0, 0))
        ImageDraw.Draw(horizon).line([(0, hz), (W, hz)], fill=pal["secondary"], width=3)
        img = _screen(img, _neon(horizon, ((4, 1.0), (16, 0.8), (40, 0.5))))
    return img


# --------------------------------------------------------------------------- avatar / banner
def render_avatar(pal: dict | None = None, size: int = 800, prompt: str = ">_") -> Image.Image:
    p = palette(pal)
    S = size
    base = _backdrop((S, S), p, seed=5, planet=False, floor=True)
    mark = render_mark(int(S * 0.94), p, prompt)
    base = base.convert("RGBA")
    base.alpha_composite(mark, ((S - mark.width) // 2, int(S * 0.045)))
    # corner brackets (kept inside the circular crop)
    br = Image.new("RGB", (S, S), (0, 0, 0))
    d = ImageDraw.Draw(br)
    off, ln, w = int(S * 0.115), int(S * 0.085), max(3, int(S * 0.008))
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        x0 = off if sx == 1 else S - off
        y0 = off if sy == 1 else S - off
        d.line([(x0, y0), (x0 + sx * ln, y0)], fill=p["accent"], width=w)
        d.line([(x0, y0), (x0, y0 + sy * ln)], fill=p["accent"], width=w)
    out = _screen(base.convert("RGB"), _neon(br, ((2, 0.8), (8, 0.6))))
    return _finish(out, seed=2, scan=0.10, vig=0.5, grain=4.0, chroma=1)


def _place(img: Image.Image, cut: Image.Image, cx: float, cy: float, height: int, angle: float,
           color: RGB, label: str = "", pal: dict | None = None, flip: bool = False,
           fade_bottom: float = 0.0, label_left: bool = False) -> Image.Image:
    """Rim-lit cut-out floating at (cx, cy), rotated, with a HUD leader label. Returns RGBA."""
    from src import thumb_style

    cut = cut.convert("RGBA")
    bb = cut.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    if bb:
        cut = cut.crop(bb)
    if flip:
        cut = cut.transpose(Image.FLIP_LEFT_RIGHT)
    cut = thumb_style.fit(cut, int(height * 1.6), height)
    if fade_bottom:  # a hard photo crop at the bottom dissolves into the scene
        a = np.asarray(cut.getchannel("A"), dtype=np.float32)
        n = max(int(cut.height * fade_bottom), 1)
        a[-n:] *= np.linspace(1, 0, n)[:, None]
        cut.putalpha(Image.fromarray(a.astype("uint8")))
    lit = thumb_style.rim_light(cut, color)
    lit = lit.rotate(angle, expand=True, resample=Image.BICUBIC)
    img = img.convert("RGBA")
    x, y = int(cx - lit.width / 2), int(cy - lit.height / 2)
    shadow = Image.new("RGBA", lit.size, (0, 0, 0, 0))
    shadow.putalpha(lit.getchannel("A").point(lambda v: int(v * 0.55)))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(18)), (x + 14, y + 22))
    img.alpha_composite(lit, (x, y))
    if label and pal:
        d = ImageDraw.Draw(img)
        f = _font(22)
        sx = -1 if label_left else 1
        lx = x + lit.width * (0.10 if label_left else 0.82)
        ly = y + lit.height * 0.10
        tw = d.textlength(label, font=f)
        end = lx + sx * (tw + 12)
        d.line([(lx - sx * 26, ly + 26), (lx, ly), (end, ly)], fill=pal["secondary"] + (255,), width=2)
        d.ellipse([lx - sx * 26 - 7, ly + 19, lx - sx * 26 + 7, ly + 33], outline=pal["accent"] + (255,),
                  width=3)
        d.text((min(lx, end) + 6, ly - 28), label, font=f, fill=pal["secondary"] + (255,))
    return img


def _orbits(size: tuple[int, int], pal: dict[str, RGB]) -> Image.Image:
    """Thin dashed orbit ellipses with glowing nodes, glowed (RGB, screen-blend)."""
    W, H = size
    layer = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (cx, cy, rx, ry, col, a0) in ((0.55, 0.62, 0.62, 0.20, pal["secondary"], 200),
                                      (0.50, 0.58, 0.48, 0.30, pal["accent"], 20)):
        box = [W * (cx - rx), H * (cy - ry), W * (cx + rx), H * (cy + ry)]
        for k in range(0, 360, 6):
            d.arc(box, a0 + k, a0 + k + 3, fill=_mix((0, 0, 0), col, 0.7), width=2)
        for ang in (a0 + 40, a0 + 190):
            t = np.radians(ang)
            x, y = W * cx + W * rx * np.cos(t), H * cy + H * ry * np.sin(t)
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=col)
    return _glow(layer, ((2, 1.0), (9, 0.8), (22, 0.5)))


def render_banner(name: str, tagline: str = "", pal: dict | None = None,
                  size: tuple[int, int] = (2048, 1152), panels: bool = True,
                  font_path: str | None = None, subjects: dict[str, Image.Image] | None = None
                  ) -> Image.Image:
    """YouTube banner: full-bleed synthwave scene; the lockup stays inside the 1235x338 safe area.

    ``subjects`` (optional RGBA cut-outs keyed astronaut / hero / object) float around the lockup,
    rim-lit in the palette, over dashed orbit paths."""
    p = palette(pal)
    W, H = size
    subjects = subjects or {}
    if not subjects:  # channel-theme scene: Wi-Fi radar, device nodes, scope, post-mortem log
        from src import brand_scene

        img = _backdrop(size, p, seed=17, planet=False, floor=False).convert("RGBA")
        img = brand_scene.compose(size, p).apply(img)
        pm = _terminal_panel(700, 150, "postmortem.log", [
            ("dim", "hypothesis  this should work"),
            ("acc", "result      it did not"),
            ("ok", "lesson      logged.  cost: $0")], p)
        img.alpha_composite(pm, ((W - pm.width) // 2, int(H * 0.14)))
        panels = False
    else:
        img = _backdrop(size, p, seed=17, planet=True, floor=True).convert("RGBA")
    if subjects:
        img = _screen(img, _orbits(size, p)).convert("RGBA")
        panels = False
    if panels:
        a = _terminal_panel(520, 232, "pipeline.log", [
            ("ok", "[ OK ] transcribe   4.5s"), ("ok", "[ OK ] index        45 assets"),
            ("ok", "[ OK ] plan        47 beats"), ("run", "[RUN] render       NVENC"),
            ("dim", "       ########-- 82%")], p)
        b = _terminal_panel(470, 205, "gpu", [
            ("dim", "vram  10.3/12 GB"), ("ok", "cuda  ready"), ("acc", "mode  100% local"),
            ("dim", "cloud 0")], p)
        img.alpha_composite(a, (int(W * 0.035), int(H * 0.06)))
        img.alpha_composite(b, (int(W * 0.80), int(H * 0.77)))
    if subjects.get("hero") is not None:
        img = _place(img, subjects["hero"], W * 0.915, H * 0.50, 600, -16, p["secondary"],
                     "OBJ_01 // HST", p, fade_bottom=0.22)
    if subjects.get("object") is not None:
        img = _place(img, subjects["object"], W * 0.70, H * 0.88, 210, 8, p["primary"],
                     "PRIMARY MIRROR", p, label_left=True)
    if subjects.get("astronaut") is not None:
        img = _place(img, subjects["astronaut"], W * 0.115, H * 0.56, 560, 14, p["accent"],
                     "EVA // 01", p)
        a = _terminal_panel(440, 150, "status", [("ok", "[ OK ] voice chain"),
                                                  ("run", "[RUN] render  NVENC")], p)
        img.alpha_composite(a, (int(W * 0.03), int(H * 0.05)))
    # lockup inside the safe area (x 406..1641, y 407..745)
    safe_w, safe_h = 1235, 338
    logo = render_logo(name, tagline, p, height=safe_h - 6, font_path=font_path)
    if logo.width > safe_w:
        k = safe_w / logo.width
        logo = logo.resize((safe_w, int(logo.height * k)), Image.LANCZOS)
    img.alpha_composite(logo, ((W - logo.width) // 2, (H - logo.height) // 2 - int(H * 0.005)))
    return _finish(img.convert("RGB"), seed=9, scan=0.12, vig=0.45, grain=4.5, chroma=2)
