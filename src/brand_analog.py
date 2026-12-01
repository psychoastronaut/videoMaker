"""Analog, imperfect brand art: a dark workbench with torn paper notes, tape, pen sketches and
hand-written post-mortem scribbles; plus a volumetric cracked-visor helmet avatar.

Everything is procedural (Pillow + numpy) and seeded, so it is deterministic. The idea is a lab
notebook / bench photo: crooked lines, paper grain, shadows, tape, crossed-out hypotheses. Only the
brand lockup stays neon, like a monitor glowing on the bench.
"""

from __future__ import annotations

import itertools
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from src import brand_art as ba

RGB = tuple[int, int, int]
_FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
INK: RGB = (28, 36, 64)
RED: RGB = (196, 44, 58)
PENCIL: RGB = (88, 92, 104)


def hand(size: int) -> ImageFont.FreeTypeFont:
    f = _FONTS / "ReenieBeanie.ttf"
    return ImageFont.truetype(str(f), size) if f.is_file() else ba._font(size)


# --------------------------------------------------------------------------- pen strokes


def wobble(pts: list[tuple[float, float]], rng: random.Random, amp: float = 1.6, step: float = 10
           ) -> list[tuple[float, float]]:
    """Subdivide a polyline and push points sideways a little: a hand-drawn line."""
    out: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(int(L / step), 1)
        nx, ny = (-(y1 - y0) / L, (x1 - x0) / L) if L else (0, 0)
        for i in range(n):
            t = i / n
            j = rng.gauss(0, amp)
            out.append((x0 + (x1 - x0) * t + nx * j, y0 + (y1 - y0) * t + ny * j))
    out.append(pts[-1])
    return out


def pen(d: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color: RGB, rng: random.Random,
        width: int = 3, amp: float = 1.4) -> None:
    d.line(wobble(pts, rng, amp), fill=color + (255,), width=width, joint="curve")


def pen_circle(d: ImageDraw.ImageDraw, cx: float, cy: float, rx: float, ry: float, color: RGB,
               rng: random.Random, width: int = 3, turns: float = 1.12) -> None:
    pts = []
    n = 40
    a0 = rng.uniform(0, 6.28)
    for i in range(int(n * turns) + 1):
        t = a0 + 2 * math.pi * i / n
        k = 1 + 0.05 * math.sin(i * 0.7) + i * 0.002
        pts.append((cx + math.cos(t) * rx * k, cy + math.sin(t) * ry * k))
    d.line(wobble(pts, rng, 1.0, 14), fill=color + (255,), width=width, joint="curve")


def ink(img: Image.Image, xy: tuple[float, float], text: str, size: int, color: RGB = INK,
        angle: float = 0.0, strike: bool = False, underline: bool = False,
        rng: random.Random | None = None) -> tuple[int, int]:
    """Hand-written text (per-glyph jitter), optionally crossed out / underlined. Returns size."""
    rng = rng or random.Random(5)
    f = hand(size)
    w = int(f.getlength(text)) + 20
    h = int(size * 1.5)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    x = 6.0
    for ch in text:
        d.text((x, 6 + rng.uniform(-1.8, 1.8)), ch, font=f, fill=color + (235,))
        x += f.getlength(ch) + rng.uniform(-0.6, 0.8)
    if strike:
        y = h * 0.52
        d.line(wobble([(2, y), (x + 4, y - 3)], rng, 1.2, 8), fill=RED + (255,), width=max(size // 12, 3))
    if underline:
        y = h * 0.86
        d.line(wobble([(4, y), (x, y + 2)], rng, 1.2, 8), fill=color + (230,), width=max(size // 16, 2))
    if angle:
        lay = lay.rotate(angle, expand=True, resample=Image.BICUBIC)
    img.alpha_composite(lay, (int(xy[0]), int(xy[1])))
    return lay.size


# --------------------------------------------------------------------------- surfaces


def desk(size: tuple[int, int], pal: dict[str, RGB], seed: int = 1) -> Image.Image:
    """Dark bench: tinted base, wood-grain streaks, scratches, a cool lamp glow and film grain."""
    W, H = size
    rng = np.random.default_rng(seed)
    base = np.array(ba._mix((0, 0, 0), pal["bg"], 0.9), np.float32) + np.array([10, 12, 14], np.float32)
    a = np.zeros((H, W, 3), np.float32) + base
    streak = rng.normal(0, 1, (H // 6 + 1, W)).astype(np.float32)
    streak = np.repeat(streak, 6, axis=0)[:H]
    streak = np.asarray(Image.fromarray(((streak + 3) * 40).clip(0, 255).astype("uint8")).filter(
        ImageFilter.GaussianBlur(2.2)), np.float32) / 40 - 3
    a += streak[..., None] * np.array([2.2, 2.0, 1.8], np.float32)
    big = np.asarray(Image.fromarray(rng.integers(0, 255, (H // 90 + 2, W // 90 + 2)).astype("uint8")
                                     ).resize((W, H), Image.BICUBIC), np.float32) / 255
    a += (big[..., None] - 0.5) * np.array([14, 12, 11], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for col, cx, cy, r, k in ((pal["secondary"], 0.5, 0.45, 0.6, 0.20), (pal["accent"], 0.95, 0.05, 0.5, 0.18)):
        d = np.sqrt((xx / W - cx) ** 2 + ((yy / H - cy) * H / W) ** 2) / r
        a += np.array(col, np.float32)[None, None, :] * (np.clip(1 - d, 0, 1) ** 2 * k * 255 / 255)[..., None] * 0.5
    img = Image.fromarray(np.clip(a, 0, 255).astype("uint8")).convert("RGBA")
    d = ImageDraw.Draw(img)
    r = random.Random(seed)
    for _ in range(26):  # scratches
        x, y = r.uniform(0, W), r.uniform(0, H)
        L, t = r.uniform(20, 70), r.uniform(0, 3.14)
        d.line([(x, y), (x + math.cos(t) * L, y + math.sin(t) * L)], fill=(255, 255, 255, r.randint(5, 12)), width=1)
    return img


def paper(w: int, h: int, kind: str = "plain", seed: int = 1, tint: RGB = (236, 230, 212)) -> Image.Image:
    """A sheet: grain, fibres, optional graph/lined rules, torn top edge and a curled corner."""
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w, 3), np.float32) + np.array(tint, np.float32)
    a += rng.normal(0, 3.2, (h, w))[..., None]
    blot = np.asarray(Image.fromarray(rng.integers(0, 255, (h // 40 + 2, w // 40 + 2)).astype("uint8")
                                      ).resize((w, h), Image.BICUBIC), np.float32) / 255
    a -= (blot[..., None]) * np.array([14, 15, 18], np.float32)
    im = Image.fromarray(np.clip(a, 0, 255).astype("uint8")).convert("RGBA")
    d = ImageDraw.Draw(im)
    if kind == "graph":
        for x in range(0, w, 22):
            d.line([(x, 0), (x, h)], fill=(150, 176, 204, 130 if x % 110 else 200), width=1)
        for y in range(0, h, 22):
            d.line([(0, y), (w, y)], fill=(150, 176, 204, 130 if y % 110 else 200), width=1)
    elif kind == "lined":
        for y in range(70, h, 40):
            d.line([(0, y), (w, y)], fill=(140, 160, 196, 170), width=1)
        d.line([(58, 0), (58, h)], fill=(214, 120, 128, 190), width=2)
    # fibres
    r = random.Random(seed)
    for _ in range(int(w * h / 900)):
        x, y = r.uniform(0, w), r.uniform(0, h)
        d.line([(x, y), (x + r.uniform(-6, 6), y + r.uniform(-3, 3))], fill=(120, 110, 90, 26), width=1)
    # edge darkening + torn top
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    e = np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / 18
    shade = 0.82 + 0.18 * np.clip(e, 0, 1)
    arr = np.asarray(im, np.float32)
    arr[..., :3] *= shade[..., None]
    mask = np.full((h, w), 255, np.uint8)
    rr = np.random.default_rng(seed + 9)
    edge = np.clip(np.cumsum(rr.normal(0, 1.6, w)) * 0.6, -6, 6) + 5
    for x in range(w):
        mask[: max(int(edge[x]), 0), x] = 0
    out = Image.fromarray(arr.clip(0, 255).astype("uint8"))
    out.putalpha(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(0.6)))
    return out


def put(img: Image.Image, sheet: Image.Image, cx: float, cy: float, angle: float,
        shadow: float = 0.6) -> Image.Image:
    """Rotate + drop-shadow + paste a sheet centred at (cx, cy)."""
    rot = sheet.rotate(angle, expand=True, resample=Image.BICUBIC)
    x, y = int(cx - rot.width / 2), int(cy - rot.height / 2)
    sh = Image.new("RGBA", rot.size, (0, 0, 0, 0))
    sh.putalpha(rot.getchannel("A").point(lambda v: int(v * shadow)))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14)), (x + 10, y + 16))
    img.alpha_composite(rot, (x, y))
    return img


def tape(img: Image.Image, cx: float, cy: float, angle: float, w: int = 130, h: int = 40,
         seed: int = 1) -> None:
    r = random.Random(seed)
    t = Image.new("RGBA", (w, h), (232, 222, 170, 170))
    d = ImageDraw.Draw(t)
    for _ in range(40):
        x = r.uniform(0, w)
        d.line([(x, 0), (x + r.uniform(-4, 4), h)], fill=(255, 255, 255, 24), width=1)
    m = Image.new("L", (w, h), 255)
    md = ImageDraw.Draw(m)
    for y in range(0, h, 7):  # torn ends
        md.line([(0, y), (r.randint(2, 7), y)], fill=0, width=7)
        md.line([(w - r.randint(2, 7), y), (w, y)], fill=0, width=7)
    t.putalpha(ImageChops.multiply(t.getchannel("A"), m))
    put(img, t, cx, cy, angle, 0.25)


def ring_stain(img: Image.Image, cx: float, cy: float, r: float, seed: int = 3) -> None:
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    rng = random.Random(seed)
    for k in range(2):
        pts = [(cx + math.cos(t / 30 * 6.28) * (r + rng.uniform(-2, 2) + k * 3),
                cy + math.sin(t / 30 * 6.28) * (r + rng.uniform(-2, 2) + k * 3)) for t in range(31)]
        d.line(pts, fill=(150, 98, 52, 70 - k * 25), width=5 - k * 2)
    img.alpha_composite(lay.filter(ImageFilter.GaussianBlur(1.2)))


# --------------------------------------------------------------------------- note contents


def note_plot(w: int = 470, h: int = 380, seed: int = 11) -> Image.Image:
    sh = paper(w, h, "graph", seed)
    rng = random.Random(seed)
    d = ImageDraw.Draw(sh)
    pen(d, [(52, 40), (52, h - 52), (w - 36, h - 52)], INK, rng, 4)
    pen(d, [(52, h - 56), (w - 60, 78)], PENCIL, rng, 3)                   # prediction line
    for i in range(1, 10):
        x = 52 + i * (w - 130) / 10
        yp = h - 56 - i * (h - 140) / 10
        y = yp + (0 if i < 5 else (i - 4) ** 1.7 * 5) + rng.gauss(0, 4)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=INK + (255,))
    ink(sh, (w - 220, 38), "theory", 40, PENCIL, -4)
    ink(sh, (w - 230, h - 150), "reality", 42, INK, 3)
    pen_circle(d, w - 120, h - 95, 46, 34, RED, rng, 4)
    ink(sh, (w - 188, h - 62), "why??", 46, RED, -6)
    ink(sh, (62, h - 42), "t", 30, PENCIL)
    return sh


def note_postmortem(w: int = 480, h: int = 400, seed: int = 21) -> Image.Image:
    sh = paper(w, h, "lined", seed, (240, 232, 214))
    r = random.Random(seed)
    ink(sh, (72, 18), "post-mortem", 56, INK, -1, underline=True, rng=r)
    ink(sh, (74, 76), "hypothesis:", 42, PENCIL, rng=r)
    ink(sh, (230, 76), "this works", 42, INK, strike=True, rng=r)
    ink(sh, (74, 118), "result:", 42, PENCIL, rng=r)
    ink(sh, (190, 114), "it did not.", 50, RED, -2, rng=r)
    ink(sh, (74, 160), "[x] fire    [x] smoke", 40, INK, rng=r)
    ink(sh, (74, 198), "[x] it worked once", 40, INK, rng=r)
    ink(sh, (74, 236), "[ ] understood why", 40, INK, rng=r)
    ink(sh, (74, 306), "cost: $0", 56, INK, -2, underline=True, rng=r)
    d = ImageDraw.Draw(sh)
    pen_circle(d, 240, 330, 110, 36, RED, r, 3)
    return sh


def note_schematic(w: int = 440, h: int = 330, seed: int = 31) -> Image.Image:
    sh = paper(w, h, "plain", seed, (226, 232, 238))
    r = random.Random(seed)
    d = ImageDraw.Draw(sh)
    pen(d, [(60, 80), (60, 250), (380, 250), (380, 80), (300, 80)], INK, r, 4)
    pen(d, [(60, 80), (130, 80)], INK, r, 4)
    zz = [(130, 80)] + [(140 + i * 14, 80 + (22 if i % 2 else -22)) for i in range(8)] + [(260, 80), (300, 80)]
    pen(d, zz, INK, r, 4)
    pen(d, [(200, 250), (200, 220)], INK, r, 4)
    for k in range(3):
        pen(d, [(168, 220 - k * 11), (232, 220 - k * 11)], INK, r, 4 if k % 2 == 0 else 2)
    pen(d, [(380, 120), (380, 175)], INK, r, 4)
    d.ellipse([368, 175, 392, 199], outline=INK + (255,), width=4)
    ink(sh, (100, 26), "???", 56, RED, -5, rng=r)
    ink(sh, (240, 262), "(trust me)", 38, PENCIL, 3, rng=r)
    ink(sh, (36, 258), "draft 7", 34, PENCIL, rng=r)
    return sh


def sticky(text: str, w: int = 230, h: int = 210, color: RGB = (240, 214, 90), seed: int = 41,
           size: int = 74, ink_col: RGB = RED) -> Image.Image:
    sh = paper(w, h, "plain", seed, color)
    lines = text.split("\n")
    y0 = h // 2 - int(size * 0.75 * len(lines)) + 6
    for i, ln in enumerate(lines):
        ink(sh, (22, y0 + i * int(size * 1.05)), ln, size, ink_col, -4, rng=random.Random(seed + i))
    return sh


# --------------------------------------------------------------------------- banner / social


def finish(img: Image.Image, seed: int = 5, vig: float = 0.5, grain: float = 5.0) -> Image.Image:
    return ba._finish(img.convert("RGB"), seed=seed, scan=0.0, vig=vig, grain=grain, chroma=1)


def _backglow(img: Image.Image, box: tuple[int, int, int, int], blur: int = 60, alpha: int = 170) -> None:
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(lay).ellipse(box, fill=(0, 0, 0, alpha))
    img.alpha_composite(lay.filter(ImageFilter.GaussianBlur(blur)))


def render_banner(name: str, tagline: str, pal: dict | None, size: tuple[int, int] = (2048, 1152),
                  font_path: str | None = None) -> Image.Image:
    p = ba.palette(pal)
    W, H = size
    img = desk(size, p, seed=17)
    ring_stain(img, W * 0.31, H * 0.86, 62)
    ring_stain(img, W * 0.90, H * 0.60, 44, 8)
    put(img, note_plot(), 236, 305, -5)
    tape(img, 170, 120, -18, seed=1)
    tape(img, 330, 128, 12, seed=2)
    put(img, note_schematic(), 270, 820, 4)
    tape(img, 170, 668, 10, seed=3)
    put(img, note_postmortem(), 1790, 310, 4)
    tape(img, 1700, 105, 14, seed=4)
    put(img, sticky("FAIL\n#14", size=84), 1790, 770, 6)
    tape(img, 1790, 668, -8, 100, 34, seed=5)
    put(img, sticky("it works\non my bench", 250, 210, (150, 210, 200), 52, 46, INK), 1560, 905, -5)
    tape(img, 1560, 805, 6, 100, 34, seed=6)
    _backglow(img, (360, 320, W - 360, H - 330))
    safe_w, safe_h = 1235, 338
    logo = ba.render_logo(name, tagline, p, height=safe_h - 6, font_path=font_path)
    if logo.width > safe_w:
        logo = logo.resize((safe_w, int(logo.height * safe_w / logo.width)), Image.LANCZOS)
    img.alpha_composite(logo, ((W - logo.width) // 2, (H - logo.height) // 2 - 6))
    return finish(img, 9, 0.55, 5.0)


def render_social(name: str, tagline: str, pal: dict | None, wordmark: Image.Image,
                  mark: Image.Image, size: tuple[int, int] = (1280, 640)) -> Image.Image:
    p = ba.palette(pal)
    _W, H = size
    img = desk(size, p, seed=23)
    put(img, note_postmortem(), 1030, 250, 5)
    put(img, note_plot(390, 310), 1010, 470, -6)
    tape(img, 1040, 40, 10, seed=2)
    tape(img, 950, 330, -14, 100, 34, seed=3)
    put(img, sticky("FAIL\n#14", 190, 190, size=60), 1175, 560, 8)
    _backglow(img, (0, 120, 800, H), 60, 170)
    img.alpha_composite(wordmark, (50, (H - wordmark.height) // 2 + 20))
    img.alpha_composite(mark, (50, 40))
    return finish(img, 9, 0.5, 4.5)


# --------------------------------------------------------------------------- avatar


def _radial(S: int, cx: float, cy: float, r: float, c0: RGB, c1: RGB, power: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    d = np.clip(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r, 0, 1) ** power
    return np.array(c0, np.float32) * (1 - d[..., None]) + np.array(c1, np.float32) * d[..., None]


def _crack(d: ImageDraw.ImageDraw, p0: tuple[float, float], p1: tuple[float, float], rng: random.Random,
           width: int, color: RGB, depth: int = 1) -> None:
    pts = [p0]
    n = 7
    for i in range(1, n):
        t = i / n
        pts.append((p0[0] + (p1[0] - p0[0]) * t + rng.gauss(0, 5), p0[1] + (p1[1] - p0[1]) * t + rng.gauss(0, 5)))
    pts.append(p1)
    d.line(pts, fill=color + (255,), width=width, joint="curve")
    if depth:
        for _ in range(2):
            i = rng.randint(2, n - 2)
            bx, by = pts[i]
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) + rng.choice([-1, 1]) * rng.uniform(0.6, 1.1)
            L = rng.uniform(30, 70)
            _crack(d, (bx, by), (bx + math.cos(ang) * L, by + math.sin(ang) * L), rng, max(width - 1, 1),
                   color, depth - 1)


def _light(img: Image.Image, layer: Image.Image, mask: Image.Image) -> Image.Image:
    """Screen-blend an RGB light layer onto ``img`` inside ``mask`` (black adds nothing)."""
    lit = ImageChops.multiply(layer.convert("RGB"), mask.convert("RGB"))
    return ba._screen(img.convert("RGB"), lit).convert("RGBA")


def render_avatar(pal: dict | None = None, size: int = 800, prompt: str = ">_") -> Image.Image:
    """Cracked-visor helmet with volume: metal shell, taped patch, jury-rigged antenna, $0 sticker."""
    p = ba.palette(pal)
    S = size
    rng = random.Random(7)
    hs = S / 800
    # bench-dark background with a cool lamp glow
    bg = _radial(S, S * 0.5, S * 0.46, S * 0.62, ba._mix((0, 0, 0), p["secondary"], 0.20),
                 ba._mix((0, 0, 0), p["bg"], 0.9), 0.9)
    img = Image.fromarray(np.clip(bg, 0, 255).astype("uint8")).convert("RGBA")
    cx, cy, R = S * 0.5, S * 0.56, S * 0.355
    # collar / neck ring
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([cx - R * 0.78, cy + R * 0.80, cx + R * 0.78, cy + R * 1.18], radius=int(26 * hs),
                        fill=(58, 66, 80, 255), outline=(150, 160, 176, 255), width=max(int(3 * hs), 2))
    for k in range(-3, 4):
        x = cx + k * R * 0.2
        d.line([(x, cy + R * 0.86), (x, cy + R * 1.12)], fill=(30, 36, 46, 255), width=max(int(5 * hs), 2))
    # antenna: bent wire, resistor blob, LED
    ax, ay = cx + R * 0.72, cy - R * 0.62
    wire = [(ax, ay), (ax + 22 * hs, ay - 40 * hs), (ax + 6 * hs, ay - 78 * hs), (ax + 44 * hs, ay - 112 * hs)]
    d.line(wire, fill=(40, 44, 54, 255), width=max(int(9 * hs), 3), joint="curve")
    d.line(wire, fill=(170, 176, 190, 255), width=max(int(4 * hs), 2), joint="curve")
    bx, by = wire[-1]
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([bx - 26 * hs, by - 26 * hs, bx + 26 * hs, by + 26 * hs], fill=p["accent"] + (210,))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(14 * hs)))
    d.ellipse([bx - 10 * hs, by - 10 * hs, bx + 10 * hs, by + 10 * hs], fill=p["accent"] + (255,),
              outline=(255, 255, 255, 220), width=2)
    # shell: radial shading, light from upper-left
    shell = _radial(S, cx - R * 0.38, cy - R * 0.45, R * 1.75, (238, 242, 247), (74, 84, 102), 0.85)
    m = ba._circle_mask((S, S), cx, cy, R).filter(ImageFilter.GaussianBlur(1.2))
    shell_img = Image.fromarray(np.clip(shell, 0, 255).astype("uint8")).convert("RGBA")
    shell_img.putalpha(m)
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sh.putalpha(m.point(lambda v: int(v * 0.6)))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(22 * hs)), (int(10 * hs), int(18 * hs)))
    img.alpha_composite(shell_img)
    # rim light (cyan, right) and specular highlight (top-left)
    rim = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(rim).arc([cx - R, cy - R, cx + R, cy + R], -50, 40, fill=p["secondary"] + (255,),
                            width=max(int(8 * hs), 3))
    img.alpha_composite(rim.filter(ImageFilter.GaussianBlur(5 * hs)))
    hl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(hl).ellipse([cx - R * 0.78, cy - R * 0.86, cx - R * 0.18, cy - R * 0.5], fill=(255, 255, 255, 120))
    img.alpha_composite(hl.filter(ImageFilter.GaussianBlur(16 * hs)))
    # visor
    va, vb = R * 0.72, R * 0.52
    vm = ba._superellipse_mask((S, S), cx, cy + R * 0.04, va, vb, 3.0)
    glass = _radial(S, cx + va * 0.25, cy - vb * 0.5, va * 1.5, ba._mix((0, 0, 0), p["secondary"], 0.30),
                    (2, 6, 12), 0.8)
    gi = Image.fromarray(np.clip(glass, 0, 255).astype("uint8")).convert("RGBA")
    gi.putalpha(vm)
    ring = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(ring).rounded_rectangle([cx - va - 12 * hs, cy + R * 0.04 - vb - 12 * hs, cx + va + 12 * hs,
                                            cy + R * 0.04 + vb + 12 * hs], radius=int(vb * 0.9),
                                           fill=(36, 42, 54, 255))
    img.alpha_composite(ring)
    img.alpha_composite(gi)
    # inside the visor: prompt + a flatlined waveform that spikes once
    vd = ImageDraw.Draw(img)
    f = ba._font(R * 0.5)
    txt = ">_"
    tw = vd.textlength(txt, font=f)
    ty = cy - R * 0.52
    lay = Image.new("RGB", (S, S), (0, 0, 0))
    ImageDraw.Draw(lay).text((cx - tw / 2 - R * 0.30, ty), txt, font=f, fill=p["primary"])
    wy = cy + R * 0.40
    wp = [(cx - va * 0.85 + i * va * 1.7 / 60, wy - (R * 0.2 * math.sin(i * 0.9) * math.exp(-((i - 30) / 7) ** 2)
                                                     if abs(i - 30) < 20 else 0)) for i in range(61)]
    ImageDraw.Draw(lay).line(wp, fill=p["accent"], width=max(int(4 * hs), 2))
    gl = ba._glow(lay, ((2, 1.0), (8, 0.8), (20, 0.5)))
    img = _light(img, ba._screen(gl, lay), vm)
    # glass reflection band
    refl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(refl).polygon([(cx - va * 0.7, cy - vb * 0.9), (cx - va * 0.35, cy - vb * 0.9),
                                  (cx - va * 0.75, cy + vb * 0.9), (cx - va * 1.05, cy + vb * 0.9)],
                                 fill=(255, 255, 255, 38))
    refl.putalpha(ImageChops.multiply(refl.getchannel("A"), vm))
    img.alpha_composite(refl.filter(ImageFilter.GaussianBlur(3)))
    # crack across the glass (it failed)
    cr = Image.new("RGB", (S, S), (0, 0, 0))
    _crack(ImageDraw.Draw(cr), (cx + va * 0.62, cy - vb * 0.98), (cx - va * 0.1, cy + vb * 0.55), rng,
           max(int(4 * hs), 2), (235, 250, 255))
    crg = ba._glow(cr, ((1.5, 1.0), (6, 0.7)))
    img = _light(img, ba._screen(crg, cr), vm)
    # duct tape patch (diagonal) on the shell + sticker
    tp = Image.new("RGBA", (int(R * 0.62), int(R * 0.22)), (176, 182, 192, 255))
    tr = np.random.default_rng(3)
    tpa = np.asarray(tp, np.float32)
    tpa[..., :3] += tr.normal(0, 7, tpa.shape[:2])[..., None]
    for x in range(0, tp.width, 6):
        tpa[:, x, :3] -= 9
    tp = Image.fromarray(np.clip(tpa, 0, 255).astype("uint8"))
    tm = Image.new("L", tp.size, 255)
    tdm = ImageDraw.Draw(tm)
    for y in range(0, tp.height, 6):
        tdm.line([(0, y), (tr.integers(2, 9), y)], fill=0, width=6)
        tdm.line([(tp.width - tr.integers(2, 9), y), (tp.width, y)], fill=0, width=6)
    tp.putalpha(tm)
    for ang, (tx, ty2) in ((38, (cx - R * 0.62, cy - R * 0.58)), (-30, (cx - R * 0.66, cy - R * 0.5))):
        put(img, tp, tx, ty2, ang, 0.5)
    st = Image.new("RGBA", (int(R * 0.42),) * 2, (0, 0, 0, 0))
    ImageDraw.Draw(st).ellipse([0, 0, st.width - 1, st.height - 1], fill=(244, 214, 80, 255),
                               outline=(40, 30, 10, 255), width=max(int(3 * hs), 2))
    ink(st, (st.width * 0.2, st.height * 0.1), "$0", int(R * 0.30), (150, 30, 40), -8, rng=rng)
    put(img, st, cx + R * 0.60, cy + R * 0.62, 10, 0.5)
    # frame brackets + grain
    out = ba._finish(img.convert("RGB"), seed=2, scan=0.0, vig=0.55, grain=5.0, chroma=1)
    return out
