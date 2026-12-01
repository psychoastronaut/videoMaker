"""Brand profiles: channel identity (name, links, palette, boot texts, thumbnail tag, title style).

A profile is a YAML file in ``brands/`` (or any path). ``brand: <name|path>`` in the config (or
``brand: {profile: <name>, ...overrides}``) selects it; env ``VIDEOMAKER_BRAND`` wins over the config.
Resolution order (later wins): ``brands/default.yaml`` < profile (and its ``extends`` chain) <
inline overrides in the config. Nothing channel-specific lives in the code.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from src.common import PROJECT_ROOT, deep_merge

BRANDS_DIR = PROJECT_ROOT / "brands"
ENV_BRAND = "VIDEOMAKER_BRAND"
DEFAULT = "default"

# Used only when brands/default.yaml is missing (broken checkout); keeps the code usable.
_FALLBACK: dict[str, Any] = {
    "name": "Your Channel", "handle": "@yourchannel", "tagline": "",
    "links": {"website": "", "github": "", "support": ""},
    "colors": {"bg": [6, 10, 16], "primary": [0, 220, 130], "secondary": [80, 200, 255],
               "accent": [255, 170, 0], "danger": [255, 105, 130]},
    "fonts": {"text": "", "display": ""}, "theme": "terminal", "logo_text": "",
    "editor_style": "fast, brisk, engineering-focused",
    "boot": {"intro": {"subtitle": "SYSTEM ONLINE",
                       "status": "[OK] CONNECTION ESTABLISHED   |   [OK] SIGNAL LOCKED"},
             "outro": {"line1": "> END OF TRANSMISSION", "line2": "[OK] SIGNAL RELEASED",
                       "line3": "// EOF // {website}", "button": ">_ SUBSCRIBE"}},
    "sounds": {"enabled": True}, "thumbnail": {"tag": "", "tag_position": "bottom-left"},
    "avatar": "", "description": {"credits_footer": "", "hashtags": [], "footer": ""},
    "dashboard_title": "AGENT PIPELINE", "manifesto": "",
    "title_style": {"max_chars": 60, "allow_caps": False, "allow_exclamation": False,
                    "rules": [], "examples": []},
}

_cache: dict[tuple, dict[str, Any]] = {}


def profile_path(ref: str | os.PathLike | None) -> Path | None:
    """File for a profile reference: a path (contains a separator or ends with .yaml/.yml) or a
    name looked up in ``brands/``. None when it does not exist."""
    ref = str(ref or DEFAULT).strip()
    if os.sep in ref or "/" in ref or ref.endswith((".yaml", ".yml")):
        p = Path(ref).expanduser()
        if not p.is_absolute():
            for base in (Path.cwd(), PROJECT_ROOT):
                if (base / p).is_file():
                    return base / p
        return p if p.is_file() else None
    for ext in (".yaml", ".yml"):
        p = BRANDS_DIR / f"{ref}{ext}"
        if p.is_file():
            return p
    return None


def _read(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"brand profile {path}: top level must be a mapping")
    return data


def _load_chain(ref: str, seen: tuple[str, ...] = ()) -> dict[str, Any]:
    path = profile_path(ref)
    if path is None:
        if str(ref) == DEFAULT:
            return {}
        raise FileNotFoundError(f"Brand profile not found: {ref!r} (looked in {BRANDS_DIR})")
    key = str(path.resolve())
    if key in seen:
        raise ValueError(f"brand profile 'extends' loop at {path}")
    data = _read(path)
    parent = data.pop("extends", None)
    if parent is None and path.stem != DEFAULT and path.parent == BRANDS_DIR:
        parent = DEFAULT
    base = _load_chain(str(parent), (*seen, key)) if parent else {}
    return deep_merge(base, data)


def _selection(config: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """(profile ref, inline overrides) from env and config (``brand: name`` or ``brand: {...}``)."""
    raw = (config or {}).get("brand")
    overrides: dict[str, Any] = {}
    ref = DEFAULT
    if isinstance(raw, str):
        ref = raw
    elif isinstance(raw, dict):
        overrides = {k: v for k, v in raw.items() if k != "profile"}
        ref = str(raw.get("profile") or DEFAULT)
    elif raw:
        ref = str(raw)
    env = os.environ.get(ENV_BRAND, "").strip()
    return (env or ref), overrides


def to_rgb(value: Any, fallback: tuple[int, int, int] = (0, 0, 0)) -> tuple[int, int, int]:
    """``[r, g, b]`` or ``"#rrggbb"`` -> clamped tuple."""
    try:
        if isinstance(value, str):
            m = re.fullmatch(r"#?([0-9a-fA-F]{6})", value.strip())
            if not m:
                return fallback
            h = m.group(1)
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        r, g, b = (max(0, min(255, int(c))) for c in list(value)[:3])
        return (r, g, b)
    except (TypeError, ValueError):
        return fallback


def load(ref: str | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merged profile (default < profile chain < overrides), plus ``_ref`` / ``_path``."""
    ref = ref or DEFAULT
    data = deep_merge(_FALLBACK, _load_chain(DEFAULT))
    if ref != DEFAULT:
        data = deep_merge(data, _load_chain(ref))
    if overrides:
        data = deep_merge(data, overrides)
    ts = data.get("title_style")
    if isinstance(ts, str):  # free text form
        data["title_style"] = deep_merge(_FALLBACK["title_style"], {"text": ts})
    p = profile_path(ref)
    data["_ref"], data["_path"] = ref, str(p) if p else ""
    return data


def active(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Profile selected by ``config`` (default: the active pipeline config); cached by file mtimes."""
    if config is None:
        from src.common import load_config

        try:
            config = load_config()
        except (OSError, ValueError):
            config = {}
    ref, overrides = _selection(config)
    mt = []
    for r in {DEFAULT, ref}:
        p = profile_path(r)
        mt.append((str(p), p.stat().st_mtime) if p else (r, 0.0))
    key = (ref, repr(sorted(overrides.items(), key=lambda kv: kv[0])), tuple(sorted(mt)))
    if key not in _cache:
        if len(_cache) > 16:
            _cache.clear()
        try:
            _cache[key] = load(ref, overrides)
        except FileNotFoundError:
            _cache[key] = load(DEFAULT, overrides)
            _cache[key]["_missing"] = ref
    return _cache[key]


def host(url: str) -> str:
    """``https://example.com/x`` -> ``example.com/x``."""
    return re.sub(r"^https?://", "", (url or "").strip()).rstrip("/")


def logo_word(b: dict[str, Any]) -> str:
    """Text for the pixel logo: ``logo_text`` or the name in capitals (A-Z, 0-9 only, max 12)."""
    raw = (b.get("logo_text") or b.get("name") or "").upper()
    word = re.sub(r"[^A-Z0-9 ]", "", raw).strip()
    return (word or "LOGO")[:12]


def outro_line3(b: dict[str, Any]) -> str:
    t = str((b.get("boot", {}).get("outro", {}) or {}).get("line3", ""))
    out = t.replace("{website}", host(b.get("links", {}).get("website", ""))) \
           .replace("{name}", str(b.get("name", ""))).replace("{handle}", str(b.get("handle", "")))
    return out.strip()


def tag_text(b: dict[str, Any]) -> str:
    return str((b.get("thumbnail", {}) or {}).get("tag") or b.get("handle") or b.get("name") or "")


def name_words(b: dict[str, Any] | None = None) -> frozenset[str]:
    """Lower-case words of the channel name (filtered out of stock-search queries)."""
    b = b or active()
    return frozenset(w for w in re.findall(r"[a-z0-9]+", str(b.get("name", "")).lower()) if len(w) > 2)
