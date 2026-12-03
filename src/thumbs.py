"""Thumbnail generator for the ``package`` stage (1280x720 JPG < 2 MB, several distinct layouts).

Images come from the episode itself (``raw/images``, rembg cut-outs in ``work/cutouts``); a
heuristic (contrast, central subject, resolution, sharpness) and, when available, SigLIP choose
them.  Layouts: ``before_after``, ``big_number``, ``stamp`` and ``hero``.  Text, palette, fonts and
the corner tag come from the active brand profile.  Every thumbnail is checked for contrast, minimum
text size, safe margins and legibility at 170 px width; ``thumbs_report.json`` records where each
image came from.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance

from src import brand as brandmod
from src import theme, thumb_style

W, H = 1280, 720
MAX_BYTES = 2_000_000
MARGIN = 48
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
LAYOUTS = ("before_after", "big_number", "stamp", "hero", "analog")
MIN_MAIN_PX = 72          # smallest main text (at 1280 wide); ~9.6 px when shown 170 px wide
MIN_CONTRAST = 4.5


# --------------------------------------------------------------------------- candidates


@dataclass
class Cand:
    path: Path
    origin: str                       # raw/images | work/cutouts (rembg) | ...
    size: tuple[int, int] = (0, 0)
    contrast: float = 0.0
    sharp: float = 0.0
    center: float = 0.0
    bright: float = 0.5
    heur: float = 0.0
    siglip: float | None = None
    source: Path | None = None        # cutouts: the photo it was cut from
    bad: bool = False                 # captioned poster / drawing: last resort only
    emb: np.ndarray | None = field(default=None, repr=False)

    @property
    def score(self) -> float:
        v = self.heur if self.siglip is None else 0.5 * self.heur + 0.5 * self.siglip
        return v - (0.6 if self.bad else 0.0)

    def info(self, ep: Path) -> dict[str, Any]:
        try:
            rel = str(self.path.relative_to(ep))
        except ValueError:
            rel = str(self.path)
        return {"path": rel, "origin": self.origin, "size": list(self.size),
                "heuristic": round(self.heur, 3),
                "siglip": None if self.siglip is None else round(self.siglip, 3)}


def analyze(path: Path) -> Cand | None:
    """Heuristic features of one image (None when unreadable or too small)."""
    try:
        with Image.open(path) as im:
            im.load()
            size = im.size
            rgba = im.convert("RGBA")
    except (OSError, ValueError):
        return None
    if min(size) < 360:
        return None
    alpha = np.asarray(rgba.getchannel("A").resize((128, 128)), dtype=np.float32) / 255
    g = np.asarray(rgba.convert("L").resize((256, int(256 * size[1] / size[0]) or 1)),
                   dtype=np.float32) / 255
    contrast = float(np.clip(g.std() * 3.2, 0, 1))
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    h, w = mag.shape
    c = mag[h // 3: 2 * h // 3, w // 3: 2 * w // 3].mean()
    center = float(np.clip(c / (mag.mean() + 1e-6) / 2.0, 0, 1))
    sharp = float(np.clip(mag.mean() * 12, 0, 1))
    bright = float(g.mean())
    res = float(np.clip(min(size) / 1080, 0, 1))
    aspect = size[0] / size[1]
    pen = 0.0
    if bright < 0.07 or bright > 0.93:
        pen += 0.25
    if aspect < 0.6 or aspect > 3.2:
        pen += 0.25
    bad = bool(re.search(r"poster|cutaway|labell?ed|diagram|chart|artwork|concept|black_corner",
                         path.stem.lower()))
    if bad:
        pen += 0.3   # captioned posters / drawings make poor thumbnail backgrounds
    if alpha.mean() < 0.999:  # cut-out: judge by the visible subject
        pen -= 0.05
    heur = 0.4 * contrast + 0.25 * center + 0.2 * res + 0.15 * sharp - pen
    return Cand(path, "", size, contrast, sharp, center, bright, float(np.clip(heur, 0, 1)),
                bad=bad)


def collect(ep: Path) -> list[Cand]:
    """Episode images (and cached rembg cut-outs) with features, best heuristic first."""
    out: list[Cand] = []
    imgs = ep / "raw" / "images"
    if imgs.is_dir():
        for p in sorted(imgs.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                c = analyze(p)
                if c:
                    c.origin = "raw/images"
                    out.append(c)
    cdir = ep / "work" / "cutouts"
    if cdir.is_dir():
        seen: set[str] = set()
        for p in sorted(cdir.glob("cutout_*.png")):
            key = re.sub(r"^cutout_\d+_|(-\d+)?_[0-9a-f]{8}$", "", p.stem)
            if key in seen:
                continue
            seen.add(key)
            c = analyze(p)
            if c:
                c.origin = "work/cutouts (rembg)"
                src = next((x for x in out if x.path.stem.startswith(key[:24])), None)
                c.source = src.path if src else None
                out.append(c)
    out.sort(key=lambda c: -c.heur)
    return out


def score_siglip(cands: list[Cand], queries: list[str], cfg: dict[str, Any],
                 limit: int = 40) -> bool:
    """Blend SigLIP similarity to the thumbnail concept into ``Cand.siglip``; False if unavailable."""
    try:
        from src import semantic

        be = semantic.get_backend(cfg, quiet=True)
        if be is None:
            return False
        top = [c for c in cands if c.origin == "raw/images"][:limit]
        if not top or not queries:
            return False
        vecs, _ = be.embed_frames([c.path for c in top])
        q = semantic.normalize(be.embed_queries(queries))
        v = semantic.normalize(vecs)
        sims = (v @ q.T).max(axis=1)
        lo, hi = float(sims.min()), float(sims.max())
        for c, e, s in zip(top, v, sims, strict=True):
            c.siglip = float((s - lo) / (hi - lo + 1e-6))
            c.emb = e
        be.free()
        return True
    except Exception:  # noqa: BLE001 - optional model: any failure means heuristics only
        return False


def find_pair(cands: list[Cand]) -> tuple[Cand, Cand, str] | None:
    """(before, after, how): a composite before/after image, two images named that way, or two
    near-identical subjects that differ clearly in sharpness (needs SigLIP embeddings)."""
    raw = [c for c in cands if c.origin == "raw/images"]
    for c in raw:
        n = c.path.stem.lower()
        if re.search(r"before.?after|vs|versus", n) and c.size[0] / c.size[1] >= 1.3:
            return c, c, "composite split"
    bef = [c for c in raw if re.search(r"(^|_)(before|old|blurry)(_|$)", c.path.stem.lower())]
    aft = [c for c in raw if re.search(r"(^|_)(after|new|sharp)(_|$)", c.path.stem.lower())]
    if bef and aft:
        return bef[0], aft[0], "named before/after"
    emb = [c for c in raw if c.emb is not None]
    best: tuple[float, Cand, Cand] | None = None
    for i, a in enumerate(emb):
        for b in emb[i + 1:]:
            sim = float(a.emb @ b.emb)  # type: ignore[operator]
            ratio = (max(a.sharp, b.sharp) + 1e-3) / (min(a.sharp, b.sharp) + 1e-3)
            if sim > 0.85 and ratio > 1.6:
                sc = sim * min(ratio, 3)
                lo, hi = (a, b) if a.sharp < b.sharp else (b, a)
                if best is None or sc > best[0]:
                    best = (sc, lo, hi)
    return (best[1], best[2], "siglip look-alikes, sharpness differs") if best else None


# --------------------------------------------------------------------------- drawing helpers


def content_box(im: Image.Image, thresh: float = 0.88, frac: float = 0.3
                ) -> tuple[int, int, int, int]:
    """Bounding box of the photo area of an image with light margins/captions (rows and columns
    where more than ``frac`` of the pixels are not near-white)."""
    g = np.asarray(im.convert("L").resize((200, max(int(200 * im.height / im.width), 1))),
                   dtype=np.float32) / 255
    dark = g < thresh

    def run(frac_axis: np.ndarray) -> tuple[int, int]:
        best, cur0, bs = (0, 0), None, 0
        for k, v in enumerate([*list(frac_axis > frac), False]):
            if v and cur0 is None:
                cur0 = k
            if not v and cur0 is not None:
                if k - cur0 > bs:
                    best, bs = (cur0, k), k - cur0
                cur0 = None
        return best

    r0, r1 = run(dark.mean(axis=1))
    cm = dark.mean(axis=0) > frac
    idx = np.where(cm)[0]
    c0, c1 = (int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0)   # all side-by-side photos
    if r1 - r0 < 5 or c1 - c0 < 5:
        return 0, 0, im.width, im.height
    sx, sy = im.width / g.shape[1], im.height / g.shape[0]
    ix, iy = round((c1 - c0) * 0.02), round((r1 - r0) * 0.02)   # drop frame/edge pixels
    return (round((c0 + 1) * sx) + ix, round((r0 + 1) * sy) + iy, round((c1 - 1) * sx) - ix,
            round((r1 - 1) * sy) - iy)


def fill_crop(im: Image.Image, w: int, h: int, focus: tuple[float, float] = (0.5, 0.5)
              ) -> Image.Image:
    im = im.convert("RGB")
    s = max(w / im.width, h / im.height)
    r = im.resize((max(round(im.width * s), w), max(round(im.height * s), h)), Image.LANCZOS)
    x = round((r.width - w) * focus[0])
    y = round((r.height - h) * focus[1])
    return r.crop((x, y, x + w, y + h))


def gradient(w: int, h: int, direction: str, alpha: int = 200, rgb: tuple[int, int, int] = (0, 0, 0)
             ) -> Image.Image:
    """RGBA fade from ``alpha`` (at ``direction`` edge: left|right|bottom|top) to 0."""
    n = w if direction in ("left", "right") else h
    ramp = np.linspace(alpha, 0, n, dtype=np.float32)
    if direction in ("right", "bottom"):
        ramp = ramp[::-1]
    a = np.tile(ramp[None, :], (h, 1)) if direction in ("left", "right") else \
        np.tile(ramp[:, None], (1, w))
    out = Image.new("RGBA", (w, h), rgb + (0,))
    out.putalpha(Image.fromarray(a.astype(np.uint8)))
    return out


def _wh(draw: ImageDraw.ImageDraw, text: str, fnt: Any, stroke: int) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text, font=fnt, stroke_width=stroke)


@dataclass
class TextBlock:
    lines: list[str]
    size: int
    bbox: tuple[int, int, int, int]
    color: tuple[int, int, int]
    kind: str = "main"


def fit_lines(lines: list[str], max_w: int, max_h: int, max_px: int, min_px: int,
              display: bool = True, tracking_stroke: float = 0.07) -> tuple[int, int, int, int]:
    """Largest font size (``max_px`` .. ``min_px``) at which all ``lines`` fit in max_w x max_h.
    Returns (size, block_w, block_h, line_h); size 0 when even ``min_px`` does not fit."""
    probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    size = max_px
    while size >= min_px:
        fnt = theme.font(size, display)
        stroke = max(round(size * tracking_stroke), 2)
        boxes = [_wh(probe, ln, fnt, stroke) for ln in lines]
        lh = round(size * 0.95)
        bw = max(b[2] - b[0] for b in boxes)
        bh = lh * (len(lines) - 1) + max(b[3] - b[1] for b in boxes)
        if bw <= max_w and bh <= max_h:
            return size, bw, bh, lh
        size -= 4
    return 0, 0, 0, 0


def fit_wrapped(lines: list[str], max_w: int, max_h: int, max_px: int, min_px: int,
                max_lines: int = 4, display: bool = True
                ) -> tuple[list[str], int, int, int, int]:
    """Like ``fit_lines`` but re-wraps the words into more (shorter) lines when the text does
    not fit at ``min_px``. Returns (lines, size, block_w, block_h, line_h); size 0 = no fit."""
    cur = list(lines)
    while True:
        size, bw, bh, lh = fit_lines(cur, max_w, max_h, max_px, min_px, display)
        if size:
            return cur, size, bw, bh, lh
        if len(cur) >= max_lines:
            return cur, 0, 0, 0, 0
        k = max(range(len(cur)), key=lambda x: len(cur[x]))
        w = cur[k].split()
        if len(w) < 2:
            return cur, 0, 0, 0, 0
        half = max(1, round(len(w) / 2))
        cur[k:k + 1] = [" ".join(w[:half]), " ".join(w[half:])]


def draw_block(base: Image.Image, lines: list[str], x: int, y: int, size: int,
               colors: list[tuple[int, int, int]], align: str = "left", scrim: int = 150,
               display: bool = True, block_w: int | None = None, kind: str = "main"
               ) -> TextBlock:
    """Outlined text lines over a soft scrim; returns the block (with its bounding box)."""
    d = ImageDraw.Draw(base, "RGBA")
    fnt = theme.font(size, display)
    stroke = max(round(size * 0.07), 2)
    lh = round(size * 0.95)
    boxes = [_wh(d, ln, fnt, stroke) for ln in lines]
    bw = block_w or max(b[2] - b[0] for b in boxes)
    bh = lh * (len(lines) - 1) + max(b[3] - b[1] for b in boxes)
    pad = round(size * 0.22)
    if scrim:
        layer = Image.new("RGBA", (bw + 2 * pad, bh + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle((0, 0, layer.width - 1, layer.height - 1),
                                                radius=pad, fill=(0, 0, 0, scrim))
        base.alpha_composite(layer, (x - pad, y - pad)) if base.mode == "RGBA" else \
            base.paste(layer, (x - pad, y - pad), layer)
    for i, ln in enumerate(lines):
        b = boxes[i]
        lw = b[2] - b[0]
        ox = x - b[0] + ({"left": 0, "center": (bw - lw) // 2, "right": bw - lw}[align])
        oy = y - b[1] + i * lh
        d.text((ox, oy), ln, font=fnt, fill=colors[min(i, len(colors) - 1)] + (255,),
               stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    return TextBlock(lines, size, (x, y, x + bw, y + bh), colors[0], kind)


def draw_tag(base: Image.Image, b: dict[str, Any]) -> TextBlock | None:
    """Brand tag (and avatar) in a corner (``thumbnail.tag_position``)."""
    text = brandmod.tag_text(b).upper()
    if not text:
        return None
    pos = str((b.get("thumbnail", {}) or {}).get("tag_position") or "bottom-left")
    d = ImageDraw.Draw(base, "RGBA")
    fnt = theme.font(34, False)
    tb = d.textbbox((0, 0), text, font=fnt)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    av = _avatar(b, 52)
    pad = 14
    bw = tw + 2 * pad + (av.width + 10 if av else 0)
    bh = max(th, av.height if av else 0) + 2 * pad - 4
    x = MARGIN if "left" in pos else W - MARGIN - bw
    y = H - 36 - bh if "bottom" in pos else 30
    d.rounded_rectangle((x, y, x + bw, y + bh), radius=6, fill=(0, 0, 0, 205),
                        outline=theme.GREEN + (255,), width=2)
    tx = x + pad
    if av:
        base.paste(av, (tx, y + (bh - av.height) // 2), av)
        tx += av.width + 10
    d.text((tx - tb[0], y + (bh - th) // 2 - tb[1]), text, font=fnt, fill=theme.GREEN + (255,))
    return TextBlock([text], 34, (x, y, x + bw, y + bh), theme.GREEN, "tag")


def _avatar(b: dict[str, Any], size: int) -> Image.Image | None:
    from src import brand_assets

    path = brand_assets.resolve(b, "avatar")
    if path is None:
        return None
    try:
        im = fill_crop(Image.open(path), size, size).convert("RGBA")
    except (OSError, ValueError):
        return None
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    im.putalpha(mask)
    return im


def _chip(base: Image.Image, text: str, x: int, y: int, size: int, color: tuple[int, int, int]
          ) -> TextBlock:
    return draw_block(base, [text], x, y, size, [color], scrim=190, kind="label")


def _bg(img: Image.Image | None = None) -> Image.Image:
    return theme.grid_background(W, H, step=48, strength=1.4).convert("RGBA") if img is None \
        else img.convert("RGBA")


# --------------------------------------------------------------------------- layouts


@dataclass
class Thumb:
    layout: str
    image: Image.Image
    blocks: list[TextBlock]
    images: list[dict[str, Any]]
    texts: list[str]
    note: str = ""


def _open(c: Cand) -> Image.Image:
    return Image.open(c.path).convert("RGBA")


def _photographic(path: Path) -> bool:
    """True for a real photograph, False for a flat graphic (diagram, icon, screenshot): the taped
    print in an analog thumbnail must be a photo, never a schematic. Photos carry thousands of fine
    colour gradations; vector art and UI screenshots posterise to a few dozen even when downscaled."""
    try:
        im = Image.open(path).convert("RGB").resize((96, 96))
    except (OSError, ValueError):
        return False
    a = np.asarray(im, np.int32) >> 3  # 5 bits per channel
    distinct = len(np.unique(a[..., 0] * 1024 + a[..., 1] * 32 + a[..., 2]))
    return distinct >= 300


def layout_before_after(pair: tuple[Cand, Cand, str], copy: dict[str, Any], b: dict[str, Any],
                        ep: Path, variant: int = 0) -> Thumb:
    left, right, how = pair
    if how == "composite split":
        im = _open(left).convert("RGB")
        im = im.crop(content_box(im))
        a, z = im.crop((0, 0, im.width // 2, im.height)), im.crop((im.width // 2, 0, im.width,
                                                                   im.height))
    else:
        a, z = _open(left).convert("RGB"), _open(right).convert("RGB")
    if variant % 2:
        a, z = z, a
        copy = {**copy, "before": copy.get("after"), "after": copy.get("before")}
    base = Image.new("RGBA", (W, H))
    base.paste(fill_crop(a, W // 2, H), (0, 0))
    base.paste(fill_crop(z, W // 2, H), (W // 2, 0))
    base.alpha_composite(gradient(W, 300, "bottom", 215).resize((W, 300)), (0, H - 300))
    d = ImageDraw.Draw(base)
    d.rectangle((W // 2 - 5, 0, W // 2 + 4, H), fill=theme.GREEN)
    blocks = [_chip(base, str(copy.get("before", "BEFORE")).upper(), MARGIN, 40, 96, theme.RED),
              _chip(base, str(copy.get("after", "AFTER")).upper(), W // 2 + MARGIN, 40, 96,
                    theme.GREEN)]
    lines = (copy.get("headline") or [])[:2]
    if lines:
        lines, size, bw, bh, _ = fit_wrapped(lines, W - 2 * MARGIN - 40, 170, 110, MIN_MAIN_PX, 2)
        if size:
            blocks.append(draw_block(base, lines, (W - bw) // 2, H - 130 - bh, size,
                                     [(255, 255, 255)], "center", scrim=120, block_w=bw))
    imgs = [{"role": "left", **left.info(ep), "how": how},
            {"role": "right", **right.info(ep), "how": how}]
    return Thumb("before_after", base, blocks, imgs, lines)


def layout_big_number(c: Cand, copy: dict[str, Any], b: dict[str, Any], ep: Path,
                      variant: int = 0) -> Thumb | None:
    fig = copy.get("figure") or {}
    value = str(fig.get("value") or "").strip()
    if not value:
        return None
    pal = thumb_style.palette(b)
    px = W - 640 if variant % 2 == 0 else 0
    cut = thumb_style.cutout_for(c.path, ep / "work" / "thumb_cutouts")
    if cut is not None:
        base = thumb_style.scene((W, H), b, seed=21 + variant, planet=False)
        subj = thumb_style.rim_light(thumb_style.fit(cut, 600, H - 60), pal["secondary"])
        base.alpha_composite(subj, (px + (640 - subj.width) // 2, H - subj.height + 30))
    else:
        base = thumb_style.scene((W, H), b, seed=21 + variant, planet=False)
        photo = thumb_style.duotone(fill_crop(_open(c), 640, H, (0.5, 0.4)).convert("RGB"),
                                    pal["bg"], pal["secondary"], 0.45).convert("RGBA")
        base.paste(photo, (px, 0))
        base.alpha_composite(gradient(640, H, "left" if px else "right", 235), (px, 0))
    cap = fig.get("caption_lines") or []
    colors = [theme.GREEN]
    size, _bw, bh, _ = fit_lines([value], 700, 300, 320, 140)
    if not size:
        return None
    x0 = MARGIN if px else 640 + MARGIN   # text on the side opposite to the photo
    y0 = 150 if cap else 230
    blocks = [draw_block(base, [value], x0, y0, size, colors, scrim=110)]
    if cap:
        cap, cs, _cw, _ch, _ = fit_wrapped(cap, 560, 190, 100, MIN_MAIN_PX, 3)
        if cs:
            blocks.append(draw_block(base, cap, x0, y0 + bh + 50, cs, [(255, 255, 255)],
                                     scrim=110))
    return Thumb("big_number", base, blocks, [{"role": "photo", **c.info(ep)}],
                 [value, *cap])


def layout_stamp(c: Cand, copy: dict[str, Any], b: dict[str, Any], ep: Path,
                 variant: int = 0) -> Thumb | None:
    words = copy.get("contrast") or []
    if len(words) < 2:
        return None
    im = fill_crop(_open(c), W, H, (0.5, 0.4))
    pal = thumb_style.palette(b)
    im = thumb_style.duotone(ImageEnhance.Brightness(im.convert("RGB")).enhance(0.6),
                             pal["bg"], pal["secondary"], 0.7)
    sc = thumb_style.scene((W, H), b, seed=33, planet=False).convert("RGB")
    im = ImageChops.screen(im, Image.eval(sc, lambda v: int(v * 0.5)))
    base = im.convert("RGBA")
    size, bw, bh, _ = fit_lines([w.upper() for w in words[:2]], 700, 330, 200, 110)
    if not size:
        return None
    layer = Image.new("RGBA", (bw + 120, bh + 120), (0, 0, 0, 0))
    blocks_tmp = draw_block(layer, [w.upper() for w in words[:2]], 60, 60, size,
                            [(255, 255, 255), theme.RED], "center", scrim=170, block_w=bw)
    ImageDraw.Draw(layer).rounded_rectangle((8, 8, layer.width - 9, layer.height - 9), radius=18,
                                            outline=theme.RED + (255,), width=8)
    rot = layer.rotate(7 if variant % 2 else -7, expand=True, resample=Image.BICUBIC)
    x = (W - rot.width) // 2
    y = max(MARGIN, (H - 130 - rot.height) // 2)
    base.alpha_composite(rot, (x, y))
    # the rotated block's axis-aligned box (conservative bound for the checks)
    blocks = [TextBlock(blocks_tmp.lines, size, (x, y, x + rot.width, y + rot.height),
                        (255, 255, 255))]
    return Thumb("stamp", base, blocks, [{"role": "background", **c.info(ep)}],
                 [w.upper() for w in words[:2]])


def layout_hero(c: Cand, copy: dict[str, Any], b: dict[str, Any], ep: Path,
                variant: int = 0) -> Thumb | None:
    lines = [ln.upper() for ln in (copy.get("headline") or [])][:3]
    if not lines:
        return None
    pal = thumb_style.palette(b)
    base = thumb_style.scene((W, H), b, seed=11 + variant, planet=variant % 2 == 1)
    cut = c.origin.startswith("work/cutouts")
    glow_x = W - 400 if variant % 2 == 0 else 400
    base.alpha_composite(thumb_style.glow_blob((W, H), glow_x, 340, 300, pal["accent"], 120))
    im = _open(c)
    if not cut:
        auto = thumb_style.cutout_for(c.path, ep / "work" / "thumb_cutouts")
        if auto is not None:
            im, cut = auto, True
    if cut:
        bb = im.getchannel("A").getbbox()
        if bb:
            im = im.crop(bb)
        im = thumb_style.rim_light(thumb_style.fit(im, 580, 640), pal["secondary"])
        base.alpha_composite(im, (glow_x - im.width // 2, H - im.height + 20))
    else:
        ph = fill_crop(im, 560, 560, (0.5, 0.4)).convert("RGBA")
        m = Image.new("L", ph.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, ph.width - 1, ph.height - 1), radius=24,
                                            fill=255)
        ph.putalpha(m)
        base.alpha_composite(ph, (glow_x - 280, 70))
        ImageDraw.Draw(base).rounded_rectangle(
            (glow_x - 280, 70, glow_x + 279, 629), radius=24, outline=pal["secondary"] + (255,),
            width=4)
    text_w = 640
    lines, size, bw, bh, _ = fit_wrapped(lines, text_w, 460, 170, MIN_MAIN_PX)
    if not size:
        return None
    x = MARGIN if variant % 2 == 0 else W - MARGIN - bw
    cols = [(255, 255, 255)] * (len(lines) - 1) + [theme.GREEN]
    blocks = [draw_block(base, lines, x, (H - 110 - bh) // 2 + 20, size, cols, scrim=90,
                         align="left" if variant % 2 == 0 else "right", block_w=bw)]
    return Thumb("hero", base, blocks, [{"role": "subject", **c.info(ep)}], lines,
                 note="cut-out" if cut else "photo card (no cached cut-out)")


def layout_analog(c: Cand | None, copy: dict[str, Any], b: dict[str, Any], ep: Path,
                  variant: int = 0) -> Thumb | None:
    """Brand 'analog post-mortem' thumbnail: a dark bench with a torn paper note carrying the
    headline in dark ink, a taped print of the subject, a sticky, tape and film grain. It matches
    the channel's analog banner/avatar and skips the terminal HUD frame (its own ``finish`` instead).
    """
    from src import brand_analog as ban
    from src import brand_assets

    lines = [str(s).upper() for s in (copy.get("headline") or [])[:3] if str(s).strip()]
    if not lines:
        return None
    pal = brand_assets.art_palette(b)
    seed = 17 + variant * 13
    rng = random.Random(seed)
    base = ban.desk((W, H), pal, seed=seed).convert("RGBA")
    left_note = variant % 2 == 0  # headline note left, print right (alternated per variant)

    # the "subject" on one side: a real photo (taped print) when the episode has one, otherwise the
    # big brand visor as a hero — so a photo-less thumbnail is still a balanced card, never empty.
    images: list[dict[str, Any]] = []
    side_x = W - 320 if left_note else 320
    filled = False
    if c is not None:
        try:
            photo: Image.Image | None = fill_crop(_open(c).convert("RGB"), 500, 400, (0.5, 0.42))
        except (OSError, ValueError):
            photo = None
        if photo is not None:
            pr = Image.new("RGBA", (photo.width + 36, photo.height + 70), (236, 230, 212, 255))
            pr.paste(photo, (18, 18))
            cap = str((copy.get("figure") or {}).get("caption") or "fig. observed")[:22]
            ban.ink(pr, (22, photo.height + 26), cap, 30, ban.PENCIL, rng=rng)
            ban.put(base, pr, side_x, 300, rng.uniform(-6, 6))
            ban.tape(base, side_x - pr.width * 0.26, 300 - pr.height * 0.52, rng.uniform(-20, -8), seed=seed)
            ban.tape(base, side_x + pr.width * 0.26, 300 - pr.height * 0.52, rng.uniform(8, 20), seed=seed + 1)
            images.append({"role": "subject", **c.info(ep)})
            filled = True
    if not filled:
        hero = _avatar(b, 380)  # the visor stands in for a subject on photo-less episodes
        if hero is not None:
            base.alpha_composite(hero, (side_x - hero.width // 2, 150))
            ban.ink(base, (side_x - 118, 150 + hero.height + 2), str(b.get("name") or "").upper()[:18],
                    36, (214, 218, 228), rng=rng)
            filled = True

    # headline on a torn paper note (flat dark ink on light paper, so it always reads)
    note_w, note_h = (700, 470) if filled else (900, 540)
    note = ban.paper(note_w, note_h, "graph", seed=seed + 2)
    lines, size, bw, bh, lh = fit_wrapped(lines, note_w - 120, note_h - 150, 190, 56, max_lines=3)
    if not size:
        return None
    nd = ImageDraw.Draw(note, "RGBA")
    fnt = theme.font(size, True)
    stroke = max(round(size * 0.04), 1)
    ink_col = (26, 32, 58)
    tx0, ty0 = (note_w - bw) // 2, (note_h - bh) // 2 - 10  # centre the headline in the sheet
    for i, ln in enumerate(lines):
        bb = nd.textbbox((0, 0), ln, font=fnt, stroke_width=stroke)
        nd.text((tx0 - bb[0], ty0 - bb[1] + i * lh), ln, font=fnt, fill=ink_col + (255,),
                stroke_width=stroke, stroke_fill=ink_col + (255,))
    accent = str((copy.get("figure") or {}).get("value")
                 or (copy.get("contrast") or [""])[-1] or "").strip()
    if accent and ty0 + bh + 18 + 56 < note_h - 16:
        ban.ink(note, (tx0, ty0 + bh + 18), accent[:24], max(size // 2, 40), ban.RED,
                underline=True, rng=rng)
    ncx = (360 if left_note else W - 360) if filled else W // 2
    ncy = H // 2 + 20
    ban.put(base, note, ncx, ncy, 0.0)
    ban.tape(base, ncx - note_w * 0.30, ncy - note_h * 0.5, rng.uniform(-10, -4), seed=seed + 3)
    ban.tape(base, ncx + note_w * 0.30, ncy - note_h * 0.5, rng.uniform(4, 10), seed=seed + 4)
    bx, by = int(ncx - note_w / 2 + tx0), int(ncy - note_h / 2 + ty0)
    blocks = [TextBlock(lines, size, (bx, by, bx + bw, by + bh), ink_col, "main")]

    # a sticky (only for a real contrast word, never a filler), a ring stain and tape fill the bench
    contrast = [w for w in (copy.get("contrast") or []) if str(w).strip()]
    if contrast:
        st = ban.sticky(str(contrast[0]).upper()[:10], 220, 200, seed=seed + 5, size=46)
        scx = 170 if left_note else W - 170
        ban.put(base, st, scx, H - 150, rng.uniform(-8, 8))
        ban.tape(base, scx, H - 245, rng.uniform(-10, 10), 90, 34, seed=seed + 6)
    ban.ring_stain(base, W * (0.80 if left_note else 0.20), H * 0.80, 54, seed=seed + 7)

    # with a photo hero, add the small brand visor in a corner; the photo-less layout already shows
    # the big visor, so it needs no corner mark.
    if images:
        corner = _avatar(b, 108)
        if corner is not None:
            ax = W - 150 if left_note else 42
            base.alpha_composite(corner, (ax, 28))
            if not left_note:  # label only under a left-side avatar, where it will not run off-frame
                ban.ink(base, (ax, 148), str(b.get("name") or "").upper()[:16], 28, (210, 214, 224),
                        rng=rng)

    out = ban.finish(base, seed, vig=0.52, grain=5.0).convert("RGBA")
    return Thumb("analog", out, blocks, images, lines,
                 note="analog photo" if images else "analog visor hero")


# --------------------------------------------------------------------------- checks / output


def _lin(v: np.ndarray) -> np.ndarray:
    v = v / 255.0
    return np.where(v <= 0.03928, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _lum(rgb: np.ndarray) -> float:
    r = _lin(np.asarray(rgb, dtype=np.float32))
    return float(0.2126 * r[..., 0] + 0.7152 * r[..., 1] + 0.0722 * r[..., 2])


def block_contrast(img: Image.Image, blk: TextBlock) -> float:
    """WCAG contrast between the block's text colour and its median surrounding pixel."""
    x0, y0, x1, y1 = (max(v, 0) for v in blk.bbox)
    crop = np.asarray(img.convert("RGB").crop((x0, y0, min(x1, W), min(y1, H))),
                      dtype=np.float32).reshape(-1, 3)
    if len(crop) == 0:
        return 0.0
    col = np.array(blk.color, dtype=np.float32)
    far = crop[np.abs(crop - col).sum(axis=1) > 120]
    bg = np.median(far if len(far) else crop, axis=0)
    la, lb = sorted((_lum(col), _lum(bg)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def check(img: Image.Image, blocks: list[TextBlock]) -> dict[str, Any]:
    """Legibility checks: contrast, minimum text size at 170 px width, margins, tag overlap."""
    mains = [b for b in blocks if b.kind != "tag"]
    tag = next((b for b in blocks if b.kind == "tag"), None)
    inside = all(b.bbox[0] >= 30 and b.bbox[1] >= 20 and b.bbox[2] <= W - 30
                 and b.bbox[3] <= H - 20 for b in blocks)
    overlap = False
    if tag:
        tx0, ty0, tx1, ty1 = tag.bbox
        overlap = any(not (m.bbox[2] <= tx0 or m.bbox[0] >= tx1 or m.bbox[3] <= ty0
                           or m.bbox[1] >= ty1) for m in mains)
    cons = [round(block_contrast(img, m), 2) for m in mains]
    min_px = min((m.size for m in mains), default=0)
    small = img.convert("RGB").resize((170, 96), Image.LANCZOS)
    return {"in_bounds": inside, "tag_overlap": overlap, "min_font_px": min_px,
            "min_font_px_at_170": round(min_px * 170 / W, 1), "min_contrast": min(cons, default=0),
            "contrasts": cons, "small_rms": round(float(np.asarray(small.convert("L"),
                                                                    dtype=np.float32).std()), 1),
            "ok": bool(inside and not overlap and min_px >= 64
                       and min(cons, default=0) >= MIN_CONTRAST)}


def thumb_issues(chk: dict[str, Any]) -> list[str]:
    """Human-readable legibility problems from a ``check`` result (empty = the thumbnail is fine);
    the build logs these so a weak thumbnail is flagged rather than shipped silently."""
    out: list[str] = []
    if not chk.get("in_bounds", True):
        out.append("text outside the safe margin")
    if chk.get("tag_overlap"):
        out.append("brand tag overlaps the headline")
    px = chk.get("min_font_px", 999)
    if px < 64:
        out.append(f"headline too small ({px}px, want >=64)")
    con = chk.get("min_contrast", 99)
    if con < MIN_CONTRAST:
        out.append(f"low headline contrast ({con}, want >={MIN_CONTRAST})")
    return out


def save_jpeg_under(img: Image.Image, path: Path, max_bytes: int = MAX_BYTES) -> dict[str, int]:
    """Save ``img`` as JPG, lowering the quality until the file fits ``max_bytes``."""
    rgb = img.convert("RGB")
    for q in (92, 88, 84, 80, 75, 70, 65, 60, 50, 40, 30, 20):
        rgb.save(path, "JPEG", quality=q, optimize=True)
        if path.stat().st_size <= max_bytes:
            return {"quality": q, "bytes": path.stat().st_size}
    for scale in (0.9, 0.8, 0.7):  # pathological noise: shrink as a last resort
        rgb.resize((round(W * scale), round(H * scale)), Image.LANCZOS).save(
            path, "JPEG", quality=60, optimize=True)
        if path.stat().st_size <= max_bytes:
            break
    return {"quality": 60, "bytes": path.stat().st_size}


def contact_sheet(thumbs: list[tuple[str, Image.Image]], out: Path) -> Path:
    """PNG with every thumbnail at 640 px plus the 170 px phone-feed versions."""
    cw, ch = 640, 360
    cols = 2 if len(thumbs) > 1 else 1
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cw + 20) + 20, rows * (ch + 130) + 20), (14, 14, 18))
    d = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(thumbs):
        x, y = 20 + (i % cols) * (cw + 20), 20 + (i // cols) * (ch + 130)
        sheet.paste(im.convert("RGB").resize((cw, ch), Image.LANCZOS), (x, y))
        small = im.convert("RGB").resize((170, 96), Image.LANCZOS)
        sheet.paste(small, (x, y + ch + 10))
        d.text((x + 190, y + ch + 14), label, fill=(230, 230, 230), font=theme.font(26))
        d.text((x + 190, y + ch + 56), "170 px preview (phone feed)", fill=(150, 150, 150),
               font=theme.font(20))
    sheet.save(out)
    return out


# --------------------------------------------------------------------------- orchestration


def _pick(cands: list[Cand], used: set[Path], pred=None) -> Cand | None:
    for c in sorted(cands, key=lambda c: -c.score):
        if c.path in used or (c.source and c.source in used) or (pred and not pred(c)):
            continue
        return c
    return None


def build(ep: Path, out: Path, copy: dict[str, Any], b: dict[str, Any], n: int = 3,
          cfg: dict[str, Any] | None = None, use_siglip: bool = True) -> dict[str, Any]:
    """Render ``n`` distinct thumbnails into ``out`` and return the report dict."""
    theme._sync_brand()  # palette/fonts of the active brand
    n = max(1, min(int(n), 6))
    cands = collect(ep)
    queries = [q for q in ([" ".join(copy.get("headline") or [])] + list(copy.get("concepts") or [])
                           + ["a striking high-contrast photo with one clear central subject"])
               if q.strip()]
    siglip = bool(use_siglip and cfg is not None and score_siglip(cands, queries, cfg))
    cands.sort(key=lambda c: -c.score)
    photos = [c for c in cands if c.origin == "raw/images"]
    cuts = [c for c in cands if c.origin != "raw/images"]
    used: set[Path] = set()
    style = str((b.get("thumbnail", {}) or {}).get("style") or "classic").lower()
    layouts: list[tuple[str, Any, int]] = []
    if style == "analog":  # brand analog-bench look: n seeded variants of the one layout
        layouts = [("analog", None, v) for v in range(n)]
    else:
        pair = find_pair(photos)
        plan: list[tuple[str, Any]] = []
        if pair:
            plan.append(("before_after", pair))
        if (copy.get("figure") or {}).get("value"):
            plan.append(("big_number", None))
        if len(copy.get("contrast") or []) >= 2:
            plan.append(("stamp", None))
        plan.append(("hero", None))
        for kind, extra in plan:
            layouts.append((kind, extra, 0))
        i = 0
        while len(layouts) < n and plan:  # pad with variants (mirrored, other image)
            kind, extra = plan[i % len(plan)]
            layouts.append((kind, extra, 1 + i // len(plan)))
            i += 1
        layouts = layouts[:max(n, 1)]
    for old in out.glob("thumb_*.jpg"):
        old.unlink()
    items: list[dict[str, Any]] = []
    sheet: list[tuple[str, Image.Image]] = []
    for kind, extra, variant in layouts:
        thumb: Thumb | None = None
        for attempt in range(2):
            if kind == "analog":  # real photos only: a flat schematic print clashes with the bench
                c = _pick(photos, used, lambda c: c.origin == "raw/images" and _photographic(c.path))
                thumb = layout_analog(c, copy, b, ep, variant)
            elif kind == "before_after":
                thumb = layout_before_after(extra, copy, b, ep, variant)
            elif kind == "big_number":
                c = _pick(photos, used, lambda c: c.center >= 0.0)
                thumb = layout_big_number(c, copy, b, ep, variant) if c else None
            elif kind == "stamp":
                c = _pick(photos, used, lambda c: c.contrast >= 0.2) or _pick(photos, used)
                thumb = layout_stamp(c, copy, b, ep, variant) if c else None
            else:
                c = _pick(cuts, used) or _pick(photos, used)
                thumb = layout_hero(c, copy, b, ep, variant) if c else None
            if thumb is not None:
                break
            variant += 1
        if thumb is None:
            from rich.console import Console

            Console().print(f"  [yellow]thumbnail layout {kind!r} skipped (missing text/image)[/]")
            continue
        for im in thumb.images:
            used.add(ep / im["path"] if not Path(im["path"]).is_absolute() else Path(im["path"]))
        if thumb.layout == "analog":  # analog style brings its own finish; no terminal HUD/tag
            blocks = thumb.blocks
        else:
            thumb.image = thumb_style.hud_frame(thumb.image, thumb_style.palette(b))
            tag = draw_tag(thumb.image, b)
            blocks = thumb.blocks + ([tag] if tag else [])
        chk = check(thumb.image, blocks)
        name = f"thumb_{len(items) + 1}_{thumb.layout}.jpg"
        chk["issues"] = thumb_issues(chk)
        if chk["issues"]:
            from rich.console import Console

            Console().print(f"  [yellow]{name}: {'; '.join(chk['issues'])}[/]")
        saved = save_jpeg_under(thumb.image, out / name)
        items.append({"file": name, "layout": thumb.layout, "texts": thumb.texts,
                      "images": thumb.images, "note": thumb.note, "checks": chk, **saved})
        sheet.append((f"{len(items)}  {thumb.layout}", thumb.image))
    if sheet:
        contact_sheet(sheet, out / "thumbs_sheet.png")
    report = {"size": [W, H], "max_bytes": MAX_BYTES, "siglip": siglip,
              "candidates": len(cands), "brand": b.get("name"), "thumbnails": items}
    from src.common import write_json

    write_json(out / "thumbs_report.json", report)
    return report
