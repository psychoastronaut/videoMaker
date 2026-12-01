"""Collage-style brand art: real public-domain/CC0 photos (astronaut visor, Moon, circuit boards, a
mug) pushed through print-style effects (gradient maps, halftone, RGB mis-registration, torn paper
edges, tape, grain, scanlines) and combined with neon pixel typography and circuit traces.

No generative model: every pixel comes from a photo, a drawing primitive or a deterministic filter.
Photos live in ``brands/art/<profile>/collage/`` (see its SOURCES.md for the licences).
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from src import brand_analog as an
from src import brand_art as ba
from src import brand_scene as bs

RGB = tuple[int, int, int]
NEEDED = ("visor.jpg", "moon.jpg", "pcb_a.jpg", "pcb_b.jpg", "mug.jpg")

INVADER = ["00100000100", "00010001000", "00111111100", "01101110110", "11111111111",
           "10111111101", "10100000101", "00011011000"]


def available(folder: Path) -> bool:
    return all((folder / n).is_file() for n in NEEDED)


# --------------------------------------------------------------------------- effects


def gradient_map(gray: Image.Image, stops: list[tuple[float, RGB]]) -> Image.Image:
    """Map luminance through colour stops (a duotone/tritone like a printed poster)."""
    xs = [s[0] for s in stops]
    lut = np.zeros((256, 3), np.float32)
    for c in range(3):
        lut[:, c] = np.interp(np.linspace(0, 1, 256), xs, [s[1][c] for s in stops])
    g = np.asarray(gray.convert("L"))
    return Image.fromarray(lut[g].astype("uint8"))


def autolevel(gray: Image.Image, lo: float = 2, hi: float = 98) -> Image.Image:
    a = np.asarray(gray.convert("L"), np.float32)
    p0, p1 = np.percentile(a, [lo, hi])
    return Image.fromarray(np.clip((a - p0) / max(p1 - p0, 1) * 255, 0, 255).astype("uint8"))


def halftone(gray: Image.Image, cell: int = 7, angle: float = 45.0, ss: int = 3) -> Image.Image:
    """Round-dot halftone screen of ``gray`` (white dots on black, dot area ~ brightness)."""
    w, h = gray.size
    big = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(big)
    g = np.asarray(gray.convert("L"), np.float32) / 255
    t = math.radians(angle)
    ct, st = math.cos(t), math.sin(t)
    R = int(math.hypot(w, h) / cell) + 2
    for i in range(-R, R):
        for j in range(-R, R):
            x = (i * ct - j * st) * cell + w / 2
            y = (i * st + j * ct) * cell + h / 2
            if 0 <= x < w and 0 <= y < h:
                v = g[int(y), int(x)]
                r = cell * 0.72 * math.sqrt(v) * ss
                if r > 0.6:
                    d.ellipse([x * ss - r, y * ss - r, x * ss + r, y * ss + r], fill=255)
    return big.resize((w, h), Image.LANCZOS)


def misregister(img: Image.Image, dx: int = 3, dy: int = 1) -> Image.Image:
    """Offset the colour channels like a badly registered print run."""
    r, g, b = img.convert("RGB").split()
    r = ImageChops.offset(r, dx, dy)
    b = ImageChops.offset(b, -dx, -dy)
    return Image.merge("RGB", (r, g, b))


def torn_mask(size: tuple[int, int], seed: int = 1, rough: float = 6, inset: int = 10,
              circle: bool = False) -> Image.Image:
    """Irregular torn-paper outline (rectangle or disc), soft 1px edge."""
    w, h = size
    rng = random.Random(seed)
    pts: list[tuple[float, float]] = []
    if circle:
        r0 = min(w, h) / 2 - inset
        for i in range(160):
            t = i / 160 * 2 * math.pi
            r = r0 + rng.gauss(0, rough * 0.6) + math.sin(t * 7 + seed) * rough * 0.5
            pts.append((w / 2 + math.cos(t) * r, h / 2 + math.sin(t) * r))
    else:
        edges = [((inset, inset), (w - inset, inset)), ((w - inset, inset), (w - inset, h - inset)),
                 ((w - inset, h - inset), (inset, h - inset)), ((inset, h - inset), (inset, inset))]
        for (x0, y0), (x1, y1) in edges:
            L = math.hypot(x1 - x0, y1 - y0)
            n = max(int(L / 9), 2)
            nx, ny = (-(y1 - y0) / L, (x1 - x0) / L)
            for i in range(n):
                t = i / n
                j = rng.gauss(0, rough)
                pts.append((x0 + (x1 - x0) * t + nx * j, y0 + (y1 - y0) * t + ny * j))
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m.filter(ImageFilter.GaussianBlur(0.8))


def cutout_piece(img: Image.Image, mask: Image.Image, border: int = 9) -> Image.Image:
    """Photo + mask -> RGBA with a white paper border (sticker/cut-paper look)."""
    img = img.convert("RGB")
    rim = mask.filter(ImageFilter.MaxFilter(border * 2 + 1)).filter(ImageFilter.GaussianBlur(1.0))
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    paper = Image.new("RGB", img.size, (238, 234, 222))
    out.paste(paper, (0, 0), rim)
    out.paste(img, (0, 0), mask)
    return out


def light(base: Image.Image, layer: Image.Image, mask: Image.Image | None = None) -> Image.Image:
    """Screen-blend a neon (black-background) RGB layer onto ``base``."""
    if mask is not None:
        layer = ImageChops.multiply(layer.convert("RGB"), mask.convert("RGB"))
    return ba._screen(base.convert("RGB"), layer).convert("RGBA")


def sprite(rows: list[str], cell: int, color: RGB) -> Image.Image:
    w, h = len(rows[0]) * cell, len(rows) * cell
    lay = Image.new("RGB", (w, h), (0, 0, 0))
    d = ImageDraw.Draw(lay)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == "1":
                d.rectangle([x * cell + 1, y * cell + 1, (x + 1) * cell - 1, (y + 1) * cell - 1], fill=color)
    return lay


# --------------------------------------------------------------------------- pieces


def _crop_to(img: Image.Image, cx: float, cy: float, w: int, h: int) -> Image.Image:
    box = (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))
    return img.crop(box)


def astronaut_print(folder: Path, w: int, h: int, box: tuple[int, int, int, int],
                    visor: tuple[int, int, int], pal: dict[str, RGB], seed: int = 3,
                    circle: bool = False) -> Image.Image:
    """Apollo 11 astronaut as a magenta/cyan print. ``box`` is the crop and ``visor`` the visor
    (cx, cy, width) in 1920-px source coordinates; a green pixel invader is lit on the visor."""
    src = Image.open(folder / "visor.jpg").convert("RGB")
    sc = src.width / 1920
    bx = tuple(int(v * sc) for v in box)
    crop = src.crop(bx).resize((w, h), Image.LANCZOS)
    g = autolevel(crop.convert("L"), 1, 99.5)
    mag, cy = pal["accent"], pal["secondary"]
    col = gradient_map(g, [(0, (4, 0, 16)), (0.30, ba._mix((0, 0, 0), mag, 0.42)), (0.60, mag),
                           (0.85, ba._mix(mag, cy, 0.85)), (1, (240, 255, 255))])
    ht = halftone(g, 6, 45)
    col = ImageChops.multiply(col, Image.merge("RGB", (ImageChops.invert(ht).point(lambda v: 170 + v // 4),) * 3))
    col = misregister(col, 3, 1)
    kx, ky = w / (box[2] - box[0]), h / (box[3] - box[1])
    vcx, vcy = (visor[0] - box[0]) * kx, (visor[1] - box[1]) * ky
    vw = visor[2] * kx
    cell = max(int(vw / 13), 4)
    inv = sprite(INVADER, cell, pal["primary"])
    dark = Image.new("L", (w, h), 0)
    ImageDraw.Draw(dark).ellipse([vcx - vw * 0.42, vcy - vw * 0.5, vcx + vw * 0.42, vcy + vw * 0.5], fill=170)
    col = ImageChops.multiply(col, Image.merge("RGB", (ImageChops.invert(dark.filter(ImageFilter.GaussianBlur(4))),) * 3))
    layer = Image.new("RGB", (w, h), (0, 0, 0))
    layer.paste(inv, (int(vcx - inv.width / 2), int(vcy - inv.height / 2)))
    col = ba._screen(ba._screen(col, ba._glow(layer, ((2, 1.0), (9, 0.9), (22, 0.6)))), layer)
    return cutout_piece(col, torn_mask((w, h), seed, 6, 10, circle=circle), 10)


def moon_piece(folder: Path, d: int, pal: dict[str, RGB], seed: int = 5) -> Image.Image:
    src = Image.open(folder / "moon.jpg").convert("L")
    w, h = src.size
    side = int(min(w, h) * 0.97)
    sq = src.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((d, d), Image.LANCZOS)
    g = autolevel(sq, 1, 99.5)
    col = gradient_map(g, [(0, (2, 8, 6)), (0.5, ba._mix((0, 0, 0), pal["primary"], 0.35)),
                           (1, ba._mix(pal["primary"], (255, 255, 255), 0.82))])
    ht = halftone(g, 5, 30).point(lambda v: v // 3)
    col = ImageChops.add(col, Image.merge("RGB", (Image.new("L", col.size, 0), ht, Image.new("L", col.size, 0))))
    m = torn_mask((d, d), seed, 4, 6, circle=True)
    return cutout_piece(misregister(col, 2, 0), m, 6)


def pcb_piece(folder: Path, name: str, w: int, h: int, pal: dict[str, RGB], seed: int,
              wave: bool = False) -> Image.Image:
    src = Image.open(folder / name).convert("RGB")
    k = max(w / src.width, h / src.height)
    src = src.resize((int(src.width * k) + 1, int(src.height * k) + 1), Image.LANCZOS)
    box = ((src.width - w) // 2, (src.height - h) // 2)
    g = autolevel(src.crop((*box, box[0] + w, box[1] + h)).convert("L"))
    col = gradient_map(g, [(0, (0, 10, 6)), (0.45, ba._mix((0, 0, 0), pal["primary"], 0.55)),
                           (0.85, ba._mix(pal["primary"], pal["secondary"], 0.5)), (1, (230, 255, 240))])
    if wave:  # printed oscilloscope trace + graticule over the board photo
        lay = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(lay)
        for i in range(1, 10):
            d.line([(w * i / 10, 0), (w * i / 10, h)], fill=(0, 50, 22), width=1)
        for j in range(1, 6):
            d.line([(0, h * j / 6), (w, h * j / 6)], fill=(0, 50, 22), width=1)
        rng = np.random.default_rng(seed)
        xs = np.linspace(0, w, 400)
        ys = h / 2 + h * 0.30 * np.sin(xs / w * 6 * np.pi) * (0.5 + 0.5 * np.sin(xs / w * 2.2 * np.pi)) \
            + rng.normal(0, 1.3, 400)
        d.line(list(zip(xs.tolist(), ys.tolist(), strict=False)), fill=pal["primary"], width=4)
        col = ba._screen(ba._screen(col, ba._glow(lay, ((2, 1.0), (8, 0.8), (18, 0.5)))), lay)
    m = torn_mask((w, h), seed, 6, 9)
    return cutout_piece(misregister(col, 2, 0), m, 8)


def mug_piece(folder: Path, size: int, pal: dict[str, RGB], cache: Path) -> Image.Image | None:
    from src import thumb_style

    cut = thumb_style.cutout_for(folder / "mug.jpg", cache)
    if cut is None:
        return None
    cut = thumb_style.fit(cut, size, size)
    a = cut.getchannel("A")
    rgb = np.asarray(cut.convert("RGB"), np.int16)
    al = np.asarray(a) > 128
    yy = np.mgrid[0:cut.height, 0:cut.width][0]
    lab = al & (rgb[..., 0] > rgb[..., 2] + 10) & (rgb[..., 0] > rgb[..., 1] + 20) & (yy > cut.height * 0.5)
    ys, xs = np.nonzero(lab)
    cx_, cy_, lw = cut.width * 0.4, cut.height * 0.7, cut.width * 0.3
    if len(xs) > 50:  # erase the printed label: fill with the mug's own body colour
        x0, x1 = np.percentile(xs, [1, 99])
        y0, y1 = np.percentile(ys, [1, 99])
        body = al & (rgb[..., 2] > rgb[..., 0] + 10)
        fill = tuple(int(np.median(rgb[..., c][body])) for c in range(3)) if body.sum() > 100 else (120, 190, 200)
        padx, pady = (x1 - x0) * 0.18, (y1 - y0) * 0.18
        patch = Image.new("L", cut.size, 0)
        ImageDraw.Draw(patch).ellipse([x0 - padx, y0 - pady, x1 + padx, y1 + pady], fill=255)
        patch = ImageChops.multiply(patch.filter(ImageFilter.GaussianBlur(3)), a)
        base = cut.convert("RGB")
        base.paste(Image.new("RGB", cut.size, fill), (0, 0), patch)
        cut = base.convert("RGBA")
        cut.putalpha(a)
        cx_, cy_, lw = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0
    g = autolevel(cut.convert("L"), 1, 99)
    col = gradient_map(g, [(0, (8, 0, 24)), (0.5, ba._mix((0, 0, 0), pal["accent"], 0.7)),
                           (0.85, ba._mix(pal["accent"], pal["secondary"], 0.8)), (1, (235, 255, 255))])
    inv = sprite(INVADER, max(int(lw / 22), 4), pal["primary"])
    lay = Image.new("RGB", col.size, (0, 0, 0))
    lay.paste(inv, (int(cx_ - inv.width / 2), int(cy_ - inv.height / 2)))
    col = ba._screen(ba._screen(col, ba._glow(lay, ((2, 1.0), (8, 0.7)))), lay)
    m = a.filter(ImageFilter.MinFilter(3))
    return cutout_piece(misregister(col, 3, 1), m, 7)


def rocket(size: int, pal: dict[str, RGB]) -> Image.Image:
    """Cut-paper rocket (flat magenta shapes with print grain)."""
    s = size
    im = Image.new("RGBA", (s * 2, s * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx, cy = s, s
    mag = pal["accent"]
    d.polygon([(cx - s * 0.55, cy + s * 0.15), (cx - s * 0.95, cy + s * 0.55), (cx - s * 0.35, cy + s * 0.3)],
              fill=ba._mix((0, 0, 0), mag, 0.7) + (255,))
    d.polygon([(cx - s * 0.55, cy - s * 0.15), (cx - s * 0.95, cy - s * 0.55), (cx - s * 0.35, cy - s * 0.3)],
              fill=ba._mix((0, 0, 0), mag, 0.7) + (255,))
    d.polygon([(cx - s * 0.7, cy), (cx - s * 1.25, cy - s * 0.18), (cx - s * 1.05, cy), (cx - s * 1.25, cy + s * 0.18)],
              fill=(255, 190, 40, 255))
    d.rounded_rectangle([cx - s * 0.7, cy - s * 0.3, cx + s * 0.55, cy + s * 0.3], radius=int(s * 0.3), fill=mag + (255,))
    d.polygon([(cx + s * 0.3, cy - s * 0.28), (cx + s * 0.95, cy), (cx + s * 0.3, cy + s * 0.28)], fill=mag + (255,))
    d.ellipse([cx - s * 0.1, cy - s * 0.16, cx + s * 0.2, cy + s * 0.14], fill=(235, 255, 255, 255),
              outline=(20, 10, 30, 255), width=max(s // 28, 2))
    a = np.asarray(im, np.float32)
    a[..., :3] += np.random.default_rng(2).normal(0, 9, a.shape[:2])[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    m = im.getchannel("A")
    return cutout_piece(im.convert("RGB"), m, 5)


# --------------------------------------------------------------------------- typography


def pixel_text(text: str, width: int, color: RGB, cell: int = 10, alt: RGB | None = None) -> Image.Image:
    """Chunky 'brick' pixel type (rounded cells with a seam), RGB on black, sized to ``width``."""
    f = ba._font(400, mono=False)
    tw = f.getlength(text)
    size = int(400 * width / max(tw, 1))
    f = ba._font(size, mono=False)
    bb = f.getbbox(text)
    mask = Image.new("L", (bb[2] + 8, bb[3] + 8), 0)
    ImageDraw.Draw(mask).text((4, 4), text, font=f, fill=255)
    mask = mask.crop(mask.getbbox())
    cw, ch = max(mask.width // cell, 1), max(mask.height // cell, 1)
    small = np.asarray(mask.resize((cw, ch), Image.BOX)) > 110
    out = Image.new("RGB", (cw * cell, ch * cell), (0, 0, 0))
    d = ImageDraw.Draw(out)
    dark = ba._mix((0, 0, 0), color, 0.72)
    for y in range(ch):
        for x in range(cw):
            if small[y, x]:
                x0, y0 = x * cell, y * cell
                d.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], fill=color)
                d.rectangle([x0 + 1, y0 + cell - 4, x0 + cell - 2, y0 + cell - 2], fill=dark)
                d.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + 2], fill=ba._mix(color, (255, 255, 255), 0.35))
    return out


def lockup(pal: dict[str, RGB], first: str, second: str, width: int = 1000) -> tuple[Image.Image, Image.Image]:
    a = pixel_text(first, int(width * 0.82), pal["primary"], 9)
    b = pixel_text(second, width, pal["secondary"], 9)
    return a, b


def traces(size: tuple[int, int], pal: dict[str, RGB], seed: int = 4) -> bs.Neon:
    """Neon right-angle circuit traces with nodes, hugging the frame."""
    W, H = size
    n = bs.Neon(size)
    rng = random.Random(seed)
    col = pal["primary"]
    paths = [
        [(0, 70), (160, 70), (200, 110), (360, 110)], [(0, 1060), (300, 1060), (350, 1010), (700, 1010)],
        [(W, 110), (W - 260, 110), (W - 300, 150), (W - 520, 150)], [(W, 1040), (W - 220, 1040), (W - 260, 1000), (W - 640, 1000)],
        [(1100, 0), (1100, 38), (1180, 38), (1220, 70), (1500, 70)], [(520, H), (520, H - 40), (800, H - 40)],
    ]
    for pts in paths:
        n.d.line(pts, fill=col, width=3, joint="curve")
        for (x, y) in (pts[0], pts[-1]):
            n.d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=col, width=3)
    for _ in range(14):
        x, y = rng.randrange(0, W, 48), rng.randrange(0, H, 48)
        n.d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=pal["accent"])
    return n


# --------------------------------------------------------------------------- scene


def grid_overlay(size: tuple[int, int], pal: dict[str, RGB], step: int = 48) -> Image.Image:
    W, H = size
    lay = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(lay)
    for i, x in enumerate(range(0, W, step)):
        d.line([(x, 0), (x, H)], fill=ba._mix((0, 0, 0), pal["primary"], 0.20 if i % 4 else 0.38), width=1)
    for i, y in enumerate(range(0, H, step)):
        d.line([(0, y), (W, y)], fill=ba._mix((0, 0, 0), pal["primary"], 0.20 if i % 4 else 0.38), width=1)
    return lay


def render_banner(name: str, tagline: str, pal: dict | None, folder: Path, cache: Path,
                  size: tuple[int, int] = (2048, 1152)) -> Image.Image:
    p = ba.palette(pal)
    W, H = size
    # 1. board-photo background, graded very dark green, with the neon grid on top
    bgsrc = Image.open(folder / "pcb_a.jpg").convert("L")
    k = max(W / bgsrc.width, H / bgsrc.height)
    bgsrc = bgsrc.resize((int(bgsrc.width * k) + 1, int(bgsrc.height * k) + 1), Image.LANCZOS).crop((0, 0, W, H))
    bg = gradient_map(autolevel(bgsrc), [(0, (0, 4, 3)), (0.6, ba._mix((0, 0, 0), p["primary"], 0.10)),
                                         (1, ba._mix((0, 0, 0), p["primary"], 0.30))])
    img = bg.convert("RGBA")
    img = light(img, grid_overlay(size, p))
    # soft dark pool behind the lockup for legibility
    pool = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(pool).ellipse([W * 0.22, H * 0.18, W * 0.80, H * 0.86], fill=(0, 2, 2, 215))
    img.alpha_composite(pool.filter(ImageFilter.GaussianBlur(90)))
    # 2. collage pieces
    img = an.put(img, pcb_piece(folder, "pcb_b.jpg", 440, 340, p, 4, wave=True), 1830, 560, -4)
    an.tape(img, 1680, 410, -12, 120, 40, seed=3)
    an.tape(img, 1990, 700, 16, 110, 38, seed=4)
    moon = moon_piece(folder, 420, p)
    img = an.put(img, moon, 1830, 170, 8, 0.7)
    img = an.put(img, astronaut_print(folder, 470, 660, (700, 0, 1340, 900), (990, 160, 200), p), 245, 560, -4, 0.8)
    an.tape(img, 70, 370, -30, 140, 42, seed=5)
    mug = mug_piece(folder, 330, p, cache)
    if mug is not None:
        img = an.put(img, mug, 1800, 930, 4, 0.7)
    img = an.put(img, rocket(120, p), 1560, 250, -38, 0.7)
    if (folder / "moon_craters.jpg").is_file():
        img = an.put(img, pcb_piece(folder, "moon_craters.jpg", 480, 270, p, 9), 1000, 985, 3, 0.7)
        an.tape(img, 800, 860, -10, 110, 38, seed=7)
        lab = an.sticky("fig. 1: it worked once", 330, 100, (236, 230, 212), 11, 38, an.INK)
        img = an.put(img, lab, 1110, 1082, -3, 0.6)
    # 3. neon: traces, EKG, wordmark
    neon = traces(size, p)
    ekg = [(1590, 392 - 40)]
    pts = [(1486, 405), (1520, 405), (1532, 372), (1548, 438), (1562, 336), (1576, 430), (1590, 398), (1640, 405)]
    neon.d.line(pts, fill=p["primary"], width=4, joint="curve")
    del ekg
    img = neon.apply(img)
    parts = name.split()
    first, second = (parts[0], " ".join(parts[1:])) if len(parts) > 1 else (name, "")
    first = first.upper().replace("O", "0") if first.upper() == "PSYCHO" else first.upper()
    a, b = lockup(p, first, second.upper() or " ", 880)
    gl = ba._glow(a, ((3, 0.9), (12, 0.7), (30, 0.5)))
    top = int(H * 0.30)
    img = light(img, gl, None) if False else img
    layer = Image.new("RGB", size, (0, 0, 0))
    layer.paste(a, ((W - a.width) // 2, top))
    layer.paste(b, ((W - b.width) // 2, top + a.height + 18), None)
    glow = ba._glow(layer, ((3, 0.9), (12, 0.6), (30, 0.4)))
    img = light(light(img, glow), layer)
    d = ImageDraw.Draw(img)
    ty = top + a.height + 18 + b.height + 26
    d.line([(W // 2 - 470, ty), (W // 2 + 470, ty)], fill=p["primary"] + (255,), width=2)
    f = ba._font(32, mono=True)
    tw = d.textlength(tagline, font=f)
    d.text(((W - tw) / 2, ty + 14), tagline, font=f, fill=ba._mix(p["primary"], (255, 255, 255), 0.55) + (255,))
    # status bar
    by = ty + 78
    d.rounded_rectangle([W // 2 - 470, by, W // 2 + 470, by + 50], radius=8, outline=p["primary"] + (255,), width=2,
                        fill=(0, 6, 4, 220))
    sf = ba._font(22, mono=True)
    x = W // 2 - 450
    for tag, tcol, txt in (("[ OK ]", p["primary"], "HYPOTHESIS LOGGED"), ("[FAIL]", p["danger"], "AS EXPECTED"),
                           ("[ OK ]", p["primary"], "COST: $0")):
        d.text((x, by + 12), tag, font=sf, fill=tcol + (255,))
        x += d.textlength(tag, font=sf) + 10
        d.text((x, by + 12), txt, font=sf, fill=p["secondary"] + (255,))
        x += d.textlength(txt, font=sf) + 34
    # handle bar bottom-left
    d.rounded_rectangle([60, H - 120, 420, H - 60], radius=6, outline=p["primary"] + (255,), width=2, fill=(0, 6, 4, 230))
    d.text((84, H - 108), ">_ @psychoastronaut", font=ba._font(28, mono=True), fill=p["primary"] + (255,))
    # 4. print finish: scanline hint, grain, vignette, slight chroma
    out = ba._finish(img.convert("RGB"), seed=6, scan=0.05, vig=0.5, grain=6.0, chroma=2)
    return out


def render_social(pal: dict | None, folder: Path, cache: Path, name: str, tagline: str) -> Image.Image:
    full = render_banner(name, tagline, pal, folder, cache, (2048, 1152))
    crop = full.crop((0, 64, 2048, 1088))
    return crop.resize((1280, 640), Image.LANCZOS)


def render_avatar(pal: dict | None, folder: Path, cache: Path, size: int = 800) -> Image.Image:
    """Square avatar (circle-crop safe): torn-paper helmet print on a board-photo background."""
    p = ba.palette(pal)
    S = size
    k = S / 800
    bgsrc = Image.open(folder / "pcb_a.jpg").convert("L")
    f = max(S / bgsrc.width, S / bgsrc.height)
    bgsrc = bgsrc.resize((int(bgsrc.width * f) + 1, int(bgsrc.height * f) + 1), Image.LANCZOS).crop((0, 0, S, S))
    bg = gradient_map(autolevel(bgsrc), [(0, (0, 4, 3)), (0.6, ba._mix((0, 0, 0), p["primary"], 0.12)),
                                         (1, ba._mix((0, 0, 0), p["primary"], 0.34))])
    img = light(bg.convert("RGBA"), grid_overlay((S, S), p, int(40 * k)))
    d = int(640 * k)
    piece = astronaut_print(folder, d, d, (730, 0, 1290, 560), (990, 160, 200), p, 3)
    img = an.put(img, piece, S * 0.5, S * 0.52, -4, 0.8)
    an.tape(img, S * 0.22, S * 0.22, -35, int(130 * k), int(40 * k), seed=5)
    img = an.put(img, moon_piece(folder, int(190 * k), p), S * 0.80, S * 0.22, 10, 0.7)
    img = an.put(img, rocket(int(62 * k), p), S * 0.17, S * 0.80, 30, 0.7)
    img = an.put(img, an.sticky("$0", int(130 * k), int(110 * k), (240, 214, 90), 61, int(70 * k), an.RED),
                 S * 0.78, S * 0.78, 8, 0.7)
    n = bs.Neon((S, S))
    for a0 in range(0, 360, 20):  # dashed neon ring + ticks, inside the circular crop
        n.d.arc([S * 0.04, S * 0.04, S * 0.96, S * 0.96], a0, a0 + 11, fill=p["primary"], width=max(int(3 * k), 2))
    img = n.apply(img.convert("RGBA"), ((2, 1.0), (8, 0.7), (18, 0.4)))
    return ba._finish(img.convert("RGB"), seed=4, scan=0.05, vig=0.5, grain=6.0, chroma=2)
