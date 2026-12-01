"""Channel-identity scene pieces for the brand art, independent of any single project: the
experiment method (hypothesis > build > test > fail > post-mortem), a field made visible, a
prediction-vs-measurement plot, an oscilloscope strip and hazard tape ("gambiarra").

All drawing is procedural (Pillow + numpy, deterministic). Strokes go on a black RGB layer that is
glowed and screen-blended; dark device bodies go on an RGBA layer first so they occlude the scene.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src import brand_art as ba

RGB = tuple[int, int, int]


class Neon:
    """A stroke layer (RGB on black) + a body layer (RGBA) that composite onto a scene."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size
        self.strokes = Image.new("RGB", size, (0, 0, 0))
        self.bodies = Image.new("RGBA", size, (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.strokes)
        self.b = ImageDraw.Draw(self.bodies)
        self.texts: list[tuple[tuple[float, float], str, RGB, int]] = []

    def text(self, xy: tuple[float, float], s: str, color: RGB, size: int = 20) -> None:
        self.texts.append((xy, s, color, size))

    def apply(self, img: Image.Image, glow: tuple = ((2, 1.0), (8, 0.8), (22, 0.45))) -> Image.Image:
        img = img.convert("RGBA")
        img.alpha_composite(self.bodies)
        out = ba._screen(img, ba._glow(self.strokes, glow))
        out = ba._screen(out, self.strokes).convert("RGBA")
        td = ImageDraw.Draw(out)
        for xy, s, col, size in self.texts:
            td.text(xy, s, font=ba._font(size), fill=col + (255,))
        return out


def dashed(d: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color: RGB, width: int = 2,
           dash: float = 14, gap: float = 10) -> None:
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        L = math.hypot(x1 - x0, y1 - y0)
        if L == 0:
            continue
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        t = 0.0
        while t < L:
            e = min(t + dash, L)
            d.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * e, y0 + uy * e)], fill=color, width=width)
            t += dash + gap


def packets(n: Neon, pts: list[tuple[float, float]], pal: dict[str, RGB], count: int = 4,
            seed: int = 1) -> None:
    rng = random.Random(seed)
    segs = list(itertools.pairwise(pts))
    for _ in range(count):
        (x0, y0), (x1, y1) = rng.choice(segs)
        t = rng.random()
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        n.d.rectangle([x - 6, y - 6, x + 6, y + 6], fill=rng.choice([pal["accent"], pal["primary"]]))


# --------------------------------------------------------------------------- oscilloscope


def scope_strip(n: Neon, box: tuple[int, int, int, int], pal: dict[str, RGB], seed: int = 4) -> None:
    """Oscilloscope graticule with a noisy two-tone signal and a spectrum bar row."""
    x0, y0, x1, y1 = box
    sec, pri, acc = pal["secondary"], pal["primary"], pal["accent"]
    n.b.rectangle(box, fill=(2, 8, 12, 215))
    dimc = ba._mix((0, 0, 0), sec, 0.28)
    for i in range(13):
        x = x0 + (x1 - x0) * i / 12
        n.d.line([(x, y0), (x, y1)], fill=dimc, width=1)
    for j in range(5):
        y = y0 + (y1 - y0) * j / 4
        n.d.line([(x0, y), (x1, y)], fill=dimc, width=1)
    n.d.rectangle(box, outline=sec, width=3)
    rng = np.random.default_rng(seed)
    N = 520
    xs = np.linspace(x0, x1, N)
    mid, amp = (y0 + y1) / 2, (y1 - y0) * 0.30
    for k, (col, f, ph) in enumerate(((pri, 9.0, 0.0), (acc, 23.0, 1.3))):
        env = 0.45 + 0.55 * np.abs(np.sin(np.linspace(0, 3.1, N) + ph))
        ys = mid + amp * env * np.sin(np.linspace(0, f * 2 * np.pi, N) + ph) * (1 - 0.35 * k) \
            + rng.normal(0, 1.4, N)
        n.d.line(list(zip(xs.tolist(), ys.tolist(), strict=False)), fill=col, width=3 - k)
    for i in range(48):  # spectrum bars
        bh = (y1 - y0) * 0.22 * (0.25 + 0.75 * abs(math.sin(i * 0.37 + 0.6)) * (1 - i / 80))
        bx = x0 + 12 + i * ((x1 - x0 - 24) / 48)
        n.d.rectangle([bx, y1 - 8 - bh, bx + (x1 - x0 - 24) / 48 - 4, y1 - 8], fill=ba._mix((0, 0, 0), sec, 0.7))
    n.text((x0 + 12, y0 + 8), "CH1  signal", sec, 18)


# --------------------------------------------------------------------------- bus


def bus(n: Neon, pts: list[tuple[float, float]], pal: dict[str, RGB], seed: int = 3) -> None:
    dashed(n.d, pts, pal["secondary"], 3)
    packets(n, pts, pal, 5, seed)
    for (x, y) in (pts[0], pts[-1]):
        n.d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=pal["accent"], width=3)


# --------------------------------------------------------------------------- concept pieces


def field(n: Neon, cx: float, cy: float, R: float, pal: dict[str, RGB], seed: int = 2,
          labels: bool = True) -> None:
    """An invisible field made visible: a vector-arrow grid bending around a source, a probe
    reticle with a readout, and dashed iso-lines."""
    sec, pri, acc = pal["secondary"], pal["primary"], pal["accent"]
    n.b.ellipse([cx - R, cy - R, cx + R, cy + R], fill=ba._mix(pal["bg"], (0, 0, 0), 0.3) + (150,))
    for k in (0.35, 0.6, 0.85, 1.0):
        r = R * k
        for a0 in range(0, 360, 14):
            n.d.arc([cx - r, cy - r, cx + r, cy + r], a0, a0 + 7,
                    fill=ba._mix((0, 0, 0), sec, 0.5 if k < 1 else 0.9), width=2 if k < 1 else 4)
    step = R / 7.5
    nx = int(R * 2 / step)
    for i in range(nx + 1):
        for j in range(nx + 1):
            x, y = cx - R + i * step, cy - R + j * step
            dx, dy = x - cx, y - cy
            r = math.hypot(dx, dy)
            if r > R * 0.97 or r < R * 0.12:
                continue
            ang = math.atan2(dy, dx) + math.pi / 2 + 1.1 * math.exp(-r / (R * 0.5))
            mag = 0.3 + 0.7 * math.exp(-r / (R * 0.6))
            ln = step * 0.62 * mag
            ex, ey = x + math.cos(ang) * ln, y + math.sin(ang) * ln
            col = ba._mix((0, 0, 0), pri if mag > 0.55 else sec, 0.35 + 0.65 * mag)
            n.d.line([(x, y), (ex, ey)], fill=col, width=2)
            h = ln * 0.35
            for da in (2.6, -2.6):
                n.d.line([(ex, ey), (ex + math.cos(ang + da) * h, ey + math.sin(ang + da) * h)],
                         fill=col, width=2)
    n.d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=acc)
    for r in (26, 44):
        n.d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=acc, width=2)
    px, py = cx + R * 0.42, cy - R * 0.5                       # probe
    n.d.line([(px - 22, py), (px + 22, py)], fill=acc, width=3)
    n.d.line([(px, py - 22), (px, py + 22)], fill=acc, width=3)
    n.d.rectangle([px - 14, py - 14, px + 14, py + 14], outline=acc, width=2)
    if labels:
        n.text((px + 30, py - 40), "probe 01", acc, 20)
        n.text((px + 30, py - 16), "B = ?.?? (unverified)", sec, 18)


def plot(n: Neon, box: tuple[int, int, int, int], pal: dict[str, RGB], seed: int = 7) -> None:
    """Prediction (dashed) vs measurement (dots with error bars) that stop agreeing; FAIL marker."""
    x0, y0, x1, y1 = box
    sec, pri, acc, bad = pal["secondary"], pal["primary"], pal["accent"], pal["danger"]
    n.b.rounded_rectangle(box, radius=14, fill=(3, 9, 14, 225))
    n.d.rounded_rectangle(box, radius=14, outline=ba._mix((0, 0, 0), sec, 0.75), width=2)
    px0, py0, px1, py1 = x0 + 46, y0 + 56, x1 - 26, y1 - 46
    n.d.line([(px0, py0), (px0, py1), (px1, py1)], fill=sec, width=3)
    for i in range(1, 6):
        gx = px0 + (px1 - px0) * i / 6
        n.d.line([(gx, py0), (gx, py1)], fill=ba._mix((0, 0, 0), sec, 0.2), width=1)
        gy = py1 - (py1 - py0) * i / 6
        n.d.line([(px0, gy), (px1, gy)], fill=ba._mix((0, 0, 0), sec, 0.2), width=1)
    pred = [(px0 + (px1 - px0) * t / 20, py1 - (py1 - py0) * (0.08 + 0.78 * (t / 20) ** 0.9)) for t in range(21)]
    dashed(n.d, pred, pri, 3, 12, 8)
    rng = np.random.default_rng(seed)
    last = None
    for t in range(1, 15):
        x = px0 + (px1 - px0) * t / 20
        yp = py1 - (py1 - py0) * (0.08 + 0.78 * (t / 20) ** 0.9)
        drift = 0 if t < 6 else (t - 5) ** 1.6 * 3.0
        y = yp + rng.normal(0, 5) + drift
        e = 9 + t
        col = acc if t < 12 else bad
        n.d.line([(x, y - e), (x, y + e)], fill=col, width=2)
        n.d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col)
        last = (x, y)
    if last:
        lx, ly = last
        n.d.ellipse([lx - 26, ly - 26, lx + 26, ly + 26], outline=bad, width=3)
        n.text((x1 - 215, py1 + 10), "result != theory", bad, 20)
    n.text((x0 + 18, y0 + 14), "expected vs measured", sec, 20)
    n.text((px0 + 8, py1 + 10), "time", ba._mix((0, 0, 0), sec, 0.8), 17)


def method_rail(n: Neon, cx: float, y: float, pal: dict[str, RGB]) -> None:
    """HYPOTHESIS > BUILD > TEST > FAIL > POST-MORTEM, the channel's loop; FAIL lit in the danger colour."""
    sec, pri, bad = pal["secondary"], pal["primary"], pal["danger"]
    steps = ["HYPOTHESIS", "BUILD", "TEST", "FAIL", "POST-MORTEM"]
    f = ba._font(24)
    pad, gap, h = 20, 34, 46
    widths = [int(f.getlength(s)) + 2 * pad for s in steps]
    total = sum(widths) + gap * (len(steps) - 1)
    x = cx - total / 2
    for i, (s, w) in enumerate(zip(steps, widths, strict=True)):
        col = bad if s == "FAIL" else (pri if s == "POST-MORTEM" else sec)
        n.b.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=(3, 9, 14, 235))
        n.d.rounded_rectangle([x, y, x + w, y + h], radius=8, outline=col, width=3 if s == "FAIL" else 2)
        n.text((x + pad, y + 8), s, col, 24)
        if i < len(steps) - 1:
            ax = x + w + 6
            n.d.line([(ax, y + h / 2), (ax + gap - 12, y + h / 2)], fill=sec, width=2)
            n.d.polygon([(ax + gap - 12, y + h / 2 - 6), (ax + gap - 12, y + h / 2 + 6),
                         (ax + gap - 3, y + h / 2)], fill=sec)
        x += w + gap


def hazard(n: Neon, box: tuple[int, int, int, int], pal: dict[str, RGB]) -> None:
    """Diagonal caution tape: the 'gambiarra' stripe."""
    x0, y0, x1, y1 = box
    col = pal["danger"]
    h = y1 - y0
    k = x0 - h
    while k < x1:
        poly = [(k, y1), (k + h * 0.5, y1), (k + h * 1.5, y0), (k + h, y0)]
        poly = [(min(max(px, x0), x1), py) for px, py in poly]
        n.d.polygon(poly, fill=ba._mix((0, 0, 0), col, 0.8))
        k += h * 1.0
    n.d.rectangle(box, outline=col, width=2)


def compose(size: tuple[int, int], pal: dict[str, Any], compact: bool = False) -> Neon:
    """Banner (compact=False) or social-preview (compact=True) scene."""
    W, H = size
    n = Neon(size)
    if not compact:
        hazard(n, (0, int(H * 0.835), W, int(H * 0.855)), pal)
        scope_strip(n, (0, int(H * 0.855), W, H), pal)
        field(n, 120, H * 0.46, 340, pal)
        plot(n, (1680, 150, 2010, 450), pal)
        method_rail(n, W / 2, 56, pal)
    else:
        field(n, W * 0.82, H * 0.47, 215, pal, labels=False)
        method_rail(n, W / 2, 24, pal)
        hazard(n, (0, int(H * 0.90), W, int(H * 0.93)), pal)
    return n
