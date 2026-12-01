"""Brand-synced art direction for thumbnails/posters: scene backdrop, rim-lit cut-outs, HUD frame.

Reuses ``brand_art`` (starfield, planet, grid floor, CRT finish) so covers match the banner.
Cut-outs of photos come from rembg through the same cache/model chain as stage 5; if rembg is
unavailable the caller gets ``None`` and falls back to a framed photo card.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from src import brand_art, brand_assets

RGB = tuple[int, int, int]


def palette(b: dict[str, Any]) -> dict[str, RGB]:
    return brand_assets.art_palette(b)


def _key(pal: dict[str, RGB]) -> tuple:
    return tuple(sorted(pal.items()))


@lru_cache(maxsize=8)
def _scene_cached(size: tuple[int, int], key: tuple, seed: int, planet: bool) -> Image.Image:
    pal = dict(key)
    img = brand_art._backdrop(size, pal, seed=seed, planet=planet, floor=True)
    return Image.eval(img, lambda v: int(v * 0.85))


def scene(size: tuple[int, int], b: dict[str, Any], seed: int = 11, planet: bool = True
          ) -> Image.Image:
    """Starfield + nebula glow + planet + neon grid floor in the brand palette (RGBA)."""
    return _scene_cached(size, _key(palette(b)), seed, planet).copy().convert("RGBA")


def rim_light(cut: Image.Image, color: RGB, strength: float = 1.0) -> Image.Image:
    """Cut-out with an outer neon halo and a thin coloured contour (RGBA, padded)."""
    pad = 70
    cut = cut.convert("RGBA")
    canvas = Image.new("RGBA", (cut.width + 2 * pad, cut.height + 2 * pad), (0, 0, 0, 0))
    canvas.alpha_composite(cut, (pad, pad))
    a = canvas.getchannel("A")
    halo = a.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(26))
    halo = halo.point(lambda v: int(min(255, v * 0.9 * strength)))
    out = Image.new("RGBA", canvas.size, color + (0,))
    out.putalpha(halo)
    edge = ImageChops.subtract(a.filter(ImageFilter.MaxFilter(5)), a.filter(ImageFilter.MinFilter(3)))
    edge = edge.filter(ImageFilter.GaussianBlur(1.2))
    contour = Image.new("RGBA", canvas.size, color + (0,))
    contour.putalpha(edge.point(lambda v: int(min(255, v * 1.4))))
    out.alpha_composite(contour)
    out.alpha_composite(canvas)
    return out


def cutout_for(path: Path, cache_dir: Path, cfg: dict[str, Any] | None = None) -> Image.Image | None:
    """RGBA cut-out of a photo (cached on disk); ``None`` if rembg is unavailable or matte is bad."""
    try:
        from src import stage5_cutouts as s5
    except Exception:  # noqa: BLE001
        return None
    cfg = cfg or {}
    key = hashlib.md5(str(Path(path).resolve()).encode()).hexdigest()[:10]
    cached = cache_dir / f"thumbcut_{key}.png"
    if cached.is_file():
        return Image.open(cached).convert("RGBA")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        image = s5._load_limited(Path(path), int(cfg.get("max_input_px", 1600)))
        raw, _model = s5._cached_matte(image, Path(path), key, cache_dir, cfg)
        res, _stats, bad = s5.clean_cutout(raw, cfg)
    except Exception:  # noqa: BLE001
        return None
    if bad:
        return None
    bb = res.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    if bb:
        res = res.crop(bb)
    res.save(cached)
    return res


def fit(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
    s = min(max_w / im.width, max_h / im.height)
    return im.resize((max(round(im.width * s), 1), max(round(im.height * s), 1)), Image.LANCZOS)


def glow_blob(size: tuple[int, int], cx: int, cy: int, r: int, color: RGB, alpha: int = 120
              ) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse((cx - r, cy - r, cx + r, cy + r), fill=color + (alpha,))
    return layer.filter(ImageFilter.GaussianBlur(r * 0.35))


def duotone(im: Image.Image, shadow: RGB, light: RGB, mix: float = 0.75) -> Image.Image:
    """Tint a photo with the brand colours (keeps detail, kills the stock look)."""
    g = np.asarray(im.convert("L"), dtype=np.float32)[..., None] / 255
    tone = np.array(shadow, np.float32) * (1 - g) + np.array(light, np.float32) * g
    orig = np.asarray(im.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip(orig * (1 - mix) + tone * mix, 0, 255).astype("uint8"))


def hud_frame(img: Image.Image, pal: dict[str, RGB], brackets: bool = True) -> Image.Image:
    """Neon inner border, corner brackets, tick marks and a CRT finish (RGBA out)."""
    w, h = img.size
    img = brand_art._finish(img, seed=5, scan=0.10, vig=0.38, grain=3.0, chroma=2).convert("RGB")
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    m = 14
    d.rectangle((m, m, w - m, h - m), outline=pal["primary"], width=3)
    if brackets:
        L, t, o = 70, 8, 26
        for (x, y, sx, sy) in ((o, o, 1, 1), (w - o, o, -1, 1), (o, h - o, 1, -1),
                               (w - o, h - o, -1, -1)):
            d.line((x, y, x + sx * L, y), fill=pal["accent"], width=t)
            d.line((x, y, x, y + sy * L), fill=pal["accent"], width=t)
    for i in range(12):
        x = w // 2 - 110 + i * 20
        d.line((x, m, x, m + (14 if i % 3 == 0 else 7)), fill=pal["secondary"], width=2)
    glow = brand_art._glow(layer, ((3, 0.9), (10, 0.6)))
    out = ImageChops.screen(ImageChops.screen(img, glow), layer)
    return out.convert("RGBA")
