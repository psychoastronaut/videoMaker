"""Brand asset generators: everything visual a channel needs, built from the brand profile.

``branding/<profile>/`` holds avatar.png (800x800), logo.png + logo_mark.png (transparent),
banner.png (YouTube 2048x1152, safe area 1235x338), social-preview.png (1280x640), the boot cards
(intro/outro .mp4 + .wav, see ``brand_cards``), meta.json (input hashes) and a short README.
All generators are deterministic functions of the profile (name, tagline, handle, colours, fonts,
theme, ``avatar_style``); a profile may point at its own ``avatar:``, ``logo:``, ``banner:``,
``social_preview:``, ``intro_video:``, ``outro_video:`` files, which win over the generated ones.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageFont

from src import brand as brandmod
from src import theme
from src.common import PROJECT_ROOT

ENV_DIR = "VIDEOMAKER_BRANDING_DIR"
KINDS = ("avatar", "logo", "banner", "social", "cards")
FILES = {"avatar": ["avatar.png"], "logo": ["logo.png", "logo_mark.png"],
         "banner": ["banner.png"], "social": ["social-preview.png"],
         "cards": ["intro.mp4", "intro.wav", "outro.mp4", "outro.wav"]}
PROFILE_KEYS = {"avatar": "avatar", "logo": "logo", "banner": "banner", "social": "social_preview"}
SAFE_BANNER = (1235, 338)
RGB = tuple[int, int, int]


# --------------------------------------------------------------------------- paths / meta


def branding_root() -> Path:
    env = os.environ.get(ENV_DIR)
    return Path(env).expanduser() if env else PROJECT_ROOT / "branding"


def profile_name(b: dict[str, Any]) -> str:
    ref = str(b.get("_ref") or "default")
    return Path(ref).stem if ("/" in ref or ref.endswith((".yaml", ".yml"))) else ref


def brand_dir(b: dict[str, Any] | None = None, create: bool = False) -> Path:
    b = b or brandmod.active()
    d = branding_root() / profile_name(b)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def read_meta(d: Path) -> dict[str, Any]:
    try:
        return json.loads((d / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_meta(d: Path, meta: dict[str, Any]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")


def user_file(b: dict[str, Any], kind: str) -> Path | None:
    p = str(b.get(PROFILE_KEYS.get(kind, kind)) or "").strip()
    if not p:
        return None
    path = Path(p).expanduser()
    path = path if path.is_absolute() else PROJECT_ROOT / path
    return path if path.is_file() else None


def resolve(b: dict[str, Any] | None, kind: str) -> Path | None:
    """The file to use for ``kind`` (avatar|logo|banner|social): the profile's own file, else the
    generated one in ``branding/<profile>/``; None when neither exists."""
    b = b or brandmod.active()
    u = user_file(b, kind)
    if u:
        return u
    name = FILES[kind][0]
    p = brand_dir(b) / name
    return p if p.is_file() else None


def _sig(path: Path | str | None) -> str:
    try:
        return hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()[:12]
    except OSError:
        return ""


def input_hash(b: dict[str, Any]) -> str:
    fonts = [_sig(PROJECT_ROOT / str(f)) for f in (b.get("fonts", {}) or {}).values() if f]
    blob = {k: v for k, v in b.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps([blob, fonts, _sig(__file__), _sig(Path(__file__).with_name("brand_art.py")),
                                      _sig(Path(__file__).with_name("brand_analog.py")),
                                      _sig(Path(__file__).with_name("brand_collage.py")),
                                      _sig(Path(__file__).with_name("brand_scene.py")), _sig(theme.FONT_TEXT),
                                      _sig(theme.FONT_DISPLAY)], sort_keys=True,
                                     default=str).encode()).hexdigest()[:20]


# --------------------------------------------------------------------------- palette / fonts


def palette(b: dict[str, Any]) -> dict[str, RGB]:
    c = b.get("colors", {}) or {}
    bg = brandmod.to_rgb(c.get("bg"), (6, 10, 16))
    p = brandmod.to_rgb(c.get("primary"), (0, 220, 130))
    s = brandmod.to_rgb(c.get("secondary"), (80, 200, 255))
    a = brandmod.to_rgb(c.get("accent"), (255, 170, 0))
    return {"bg": bg, "p": p, "s": s, "a": a,
            "dim": brandmod.to_rgb(c.get("primary_dim"), theme._scale(p, 0.545)),
            "mid": brandmod.to_rgb(c.get("primary_mid"), theme._scale(p, 0.667)),
            "label": brandmod.to_rgb(c.get("label"), theme._mix(p, (255, 255, 255), 0.82)),
            "grid": theme._mix(bg, s, 0.09)}


def font(b: dict[str, Any], size: float, display: bool = False) -> ImageFont.FreeTypeFont:
    fonts = b.get("fonts", {}) or {}
    cand = [fonts.get("display" if display else "text"),
            "assets/fonts/VT323-Regular.ttf" if display else "assets/fonts/ShareTechMono-Regular.ttf",
            theme.FONT_FALLBACK]
    for f in cand:
        if not f:
            continue
        p = Path(str(f)).expanduser()
        p = p if p.is_absolute() else PROJECT_ROOT / p
        try:
            return ImageFont.truetype(str(p), max(int(size), 4))
        except OSError:
            continue
    return ImageFont.load_default(max(int(size), 4))


def _initials(name: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", name)
    return ("".join(w[0] for w in words[:2]) or name[:2] or "?").upper()


# --------------------------------------------------------------------------- generators (brand_art)


def art_palette(b: dict[str, Any]) -> dict[str, RGB]:
    """Palette handed to ``brand_art``: bg / primary / secondary / accent / danger."""
    c = b.get("colors", {}) or {}
    pal = {"bg": (6, 10, 16), "primary": (0, 220, 130), "secondary": (80, 200, 255),
           "accent": (255, 170, 0), "danger": (255, 105, 130)}
    return {k: brandmod.to_rgb(c.get(k), v) for k, v in pal.items()}


def _font_path(b: dict[str, Any], display: bool = True) -> str | None:
    f = (b.get("fonts", {}) or {}).get("display" if display else "text")
    if not f:
        return None
    p = Path(str(f)).expanduser()
    p = p if p.is_absolute() else PROJECT_ROOT / p
    return str(p) if p.is_file() else None


def _prompt(b: dict[str, Any]) -> str:
    return ">_" if str(b.get("avatar_style") or "monogram").lower() == "helmet" \
        else _initials(str(b.get("name", "")))


def _analog(b: dict[str, Any]) -> bool:
    """``art_style: analog`` (default: hand-made bench look) or ``neon`` (synthwave vector look)."""
    return str(b.get("art_style") or "analog").lower() != "neon"


def collage_dir(b: dict[str, Any]) -> Path | None:
    """``art_style: collage`` + photos in ``brands/art/<profile>/collage/`` (see its SOURCES.md)."""
    if str(b.get("art_style") or "").lower() != "collage":
        return None
    from src import brand_collage

    d = PROJECT_ROOT / "brands" / "art" / profile_name(b) / "collage"
    return d if brand_collage.available(d) else None


def avatar(b: dict[str, Any]) -> Image.Image:
    """800x800; everything important lies inside the centred circle (circular crop safe)."""
    from src import brand_analog, brand_art

    cd = collage_dir(b)
    if cd is not None and _prompt(b) == ">_":
        from src import brand_collage

        return brand_collage.render_avatar(art_palette(b), cd, brand_dir(b, True) / ".cache", 800)
    if _analog(b) and _prompt(b) == ">_":
        return brand_analog.render_avatar(art_palette(b), 800, ">_")
    return brand_art.render_avatar(art_palette(b), 800, _prompt(b))


def mark(b: dict[str, Any], size: int = 512) -> Image.Image:
    from src import brand_art

    return brand_art.render_mark(size, art_palette(b), _prompt(b))


def logo(b: dict[str, Any], height: int = 440) -> Image.Image:
    """Mark + wordmark + tagline, transparent background (works on light and dark)."""
    from src import brand_art

    return brand_art.render_logo(str(b.get("name", "")), str(b.get("tagline") or ""),
                                 art_palette(b), height, _font_path(b))


def art_subjects(b: dict[str, Any]) -> dict[str, Image.Image]:
    """Cut-outs from the profile's ``art:`` map (roles astronaut / hero / object -> PNG path)."""
    out: dict[str, Image.Image] = {}
    for role, ref in ((b.get("art") or {}).items()):
        p = Path(str(ref)).expanduser()
        p = p if p.is_absolute() else PROJECT_ROOT / p
        try:
            out[str(role)] = Image.open(p).convert("RGBA")
        except (OSError, ValueError):
            continue
    return out


def banner(b: dict[str, Any]) -> Image.Image:
    """2048x1152 synthwave scene; the lockup is inside the 1235x338 safe area."""
    from src import brand_analog, brand_art, brand_collage

    cd = collage_dir(b)
    if cd is not None:
        return brand_collage.render_banner(str(b.get("name", "")), str(b.get("tagline") or ""),
                                           art_palette(b), cd, brand_dir(b, True) / ".cache")
    if _analog(b) and not art_subjects(b):
        return brand_analog.render_banner(str(b.get("name", "")), str(b.get("tagline") or ""),
                                          art_palette(b), (2048, 1152), _font_path(b))
    return brand_art.render_banner(str(b.get("name", "")), str(b.get("tagline") or ""),
                                   art_palette(b), (2048, 1152), True, _font_path(b),
                                   art_subjects(b)).convert("RGB")


def social(b: dict[str, Any]) -> Image.Image:
    """1280x640 repository / Open Graph preview in the banner's style (scene + wordmark + mark)."""
    from src import brand_art

    W, H = 1280, 640
    p = brand_art.palette(art_palette(b))
    subj = art_subjects(b)
    cd = collage_dir(b)
    if cd is not None:
        from src import brand_collage

        return brand_collage.render_social(art_palette(b), cd, brand_dir(b, True) / ".cache",
                                           str(b.get("name", "")), str(b.get("tagline") or ""))
    if _analog(b) and not subj:
        from src import brand_analog

        parts = str(b.get("name", "")).split()
        first, second = (parts[0], " ".join(parts[1:])) if len(parts) > 1 else ("", parts[0] if parts else "")
        wm = brand_art.render_wordmark(first or " ", second, str(b.get("tagline") or ""), 400, p,
                                       _font_path(b))
        if wm.width > 700:
            wm = wm.resize((700, round(wm.height * 700 / wm.width)), Image.LANCZOS)
        return brand_analog.render_social(str(b.get("name", "")), str(b.get("tagline") or ""), p, wm,
                                          brand_art.render_mark(150, p, _prompt(b)))
    if subj:
        img = brand_art._backdrop((W, H), p, seed=23, planet=True, floor=True).convert("RGBA")
    else:  # channel-identity scene (method rail, field, hazard tape)
        from src import brand_scene

        img = brand_art._backdrop((W, H), p, seed=23, planet=False, floor=False).convert("RGBA")
        img = brand_scene.compose((W, H), p, compact=True).apply(img)
    parts = str(b.get("name", "")).split()
    first, second = (parts[0], " ".join(parts[1:])) if len(parts) > 1 else ("", parts[0] if parts
                                                                            else "")
    wm = brand_art.render_wordmark(first or " ", second, str(b.get("tagline") or ""), 400, p,
                                   _font_path(b))
    if wm.width > 760:
        wm = wm.resize((760, round(wm.height * 760 / wm.width)), Image.LANCZOS)
    img.alpha_composite(wm, (50, (H - wm.height) // 2 + (40 if not subj else 0)))
    if subj.get("astronaut") is not None:
        img = brand_art._place(img, subj["astronaut"], W - 250, H * 0.54, 470, 12, p["accent"])
        mk = brand_art.render_mark(150, p, _prompt(b))
        img.alpha_composite(mk, (50, 36))
    elif not subj:
        mk = brand_art.render_mark(150, p, _prompt(b))
        img.alpha_composite(mk, (50, 96))
    else:
        mk = brand_art.render_mark(430, p, _prompt(b))
        img.alpha_composite(mk, (W - 430 - 50, (H - 430) // 2))
    return brand_art._finish(img.convert("RGB"), seed=9, scan=0.12, vig=0.45, grain=4.5, chroma=2)


GENERATORS = {"avatar": lambda b: {"avatar.png": avatar(b)},
              "logo": lambda b: {"logo.png": logo(b), "logo_mark.png": mark(b)},
              "banner": lambda b: {"banner.png": banner(b)},
              "social": lambda b: {"social-preview.png": social(b)}}


# --------------------------------------------------------------------------- build


README = """# {name}: brand assets

Generated from `brands/{profile}.yaml` by `python -m src.cli brand build` (deterministic; the
hashes of the inputs are in `meta.json`). Edit the profile, not these files. A file named in the
profile (`avatar:`, `logo:`, `banner:`, `social_preview:`, `intro_video:`, `outro_video:`) wins over
the generated one.

| File | Use |
|---|---|
| `avatar.png` | 800x800 profile picture (important parts inside the circular crop) |
| `logo.png`, `logo_mark.png` | wordmark + mark / mark only, transparent background |
| `banner.png` | YouTube banner 2048x1152; keep text inside the central 1235x338 |
| `social-preview.png` | 1280x640 repository / link preview |
| `intro.mp4/.wav`, `outro.mp4/.wav` | boot cards used by the render (rebuilt when the profile changes; old ones go to `archive/`) |
"""


def build(b: dict[str, Any] | None = None, only: list[str] | None = None, force: bool = False,
          log=print) -> dict[str, str]:
    """Generate the requested assets; returns {kind: 'built'|'cached'|'user file'}."""
    b = b or brandmod.active()
    theme._sync_brand()
    d = brand_dir(b, create=True)
    meta = read_meta(d)
    meta.setdefault("assets", {})
    h = input_hash(b)
    status: dict[str, str] = {}
    for kind in only or list(KINDS):
        if kind not in KINDS:
            raise ValueError(f"unknown asset {kind!r}; use {', '.join(KINDS)}")
        if kind == "cards":
            from src import brand_cards
            from src import stage6_render as r
            from src.common import load_config

            s = r.RenderSettings.from_config(load_config())
            if s.codec == "h264_nvenc" and not r.nvenc_usable():
                s.codec = "libx264"
            cards = brand_cards.render_cards(s, force=force)
            status[kind] = "cached" if all(c.cached for c in cards) else "built"
            continue
        if user_file(b, kind):
            status[kind] = "user file"
            continue
        files = FILES[kind]
        if not force and meta["assets"].get(kind) == h and all((d / f).is_file() for f in files):
            status[kind] = "cached"
            continue
        for name, im in GENERATORS[kind](b).items():
            im.save(d / name, optimize=True)
        meta = read_meta(d) or meta
        meta.setdefault("assets", {})[kind] = h
        write_meta(d, meta)
        status[kind] = "built"
        log(f"  {kind}: {', '.join(files)}")
    meta = read_meta(d) or meta
    meta["profile"] = profile_name(b)
    write_meta(d, meta)
    (d / "README.md").write_text(README.format(name=b.get("name", ""), profile=profile_name(b)),
                                 encoding="utf-8")
    return status


def listing() -> list[dict[str, Any]]:
    """Profiles in ``brands/`` and the assets that exist in ``branding/<profile>/``."""
    rows = []
    for p in sorted(brandmod.BRANDS_DIR.glob("*.y*ml")):
        d = branding_root() / p.stem
        have = [f for fs in FILES.values() for f in fs if (d / f).is_file()]
        rows.append({"profile": p.stem, "dir": str(d), "files": have,
                     "missing": [k for k, fs in FILES.items() if not all((d / f).is_file()
                                                                        for f in fs)]})
    return rows


def archive_files(d: Path, names: list[str], tag: str) -> Path | None:
    """Move ``names`` from ``d`` into ``d/archive/<tag>/`` (None when nothing existed)."""
    moved = [n for n in names if (d / n).is_file()]
    if not moved:
        return None
    dest = d / "archive" / tag
    dest.mkdir(parents=True, exist_ok=True)
    for n in moved:
        shutil.move(str(d / n), str(dest / n))
    return dest
