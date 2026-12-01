"""Area 7: publication pack (titles, description, chapters, thumbnails, tags)."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from src.validate.core import Ctx, rule
from src.validate.script import clean_script, num_words, tokens
from src.validate.visual import dhash, frame_edge_text, hamming

rule("PKG-001", "error", "Publication files exist (youtube_pack.md, description, tags, thumbs)", "-",
     "run `package <ep>`", "regen_package")
rule("PKG-002", "error", "Title length", "title_max (60) characters",
     "`package <ep>` (rules choose <= 60) or shorten in out/titles.md", "regen_package")
rule("PKG-003", "warn", "No screaming caps / clickbait in titles", "caps words, '!!', clickbait phrases",
     "`package <ep>` or rewrite the title", "regen_package")
rule("PKG-004", "error", "Numbers/facts in titles exist in the script (grounding)", "number+unit in script",
     "rewrite the title with a number the script says, or `package <ep>`", "regen_package")
rule("PKG-005", "error", "Chapters: start 0:00, >= 3, >= 10 s each, inside the duration", "chapters_min / chapter_min_seconds",
     "`package <ep>` regenerates chapters from the final duration", "regen_package")
rule("PKG-006", "warn", "Description has credits/licences and links", "Credits + http link",
     "`package <ep>`; fill brand links in branding/", "regen_package")
rule("PKG-007", "error", "Thumbs are 1280x720 and under 2 MB", "thumb_max_bytes",
     "`package <ep>` (re-encodes) ", "regen_package")
rule("PKG-008", "warn", "Thumbs legible at 170 px (contrast, text size)", "thumb_contrast_min, min_font_px_at_170",
     "`package <ep>` picks bolder layouts; shorten the thumb text", "regen_package")
rule("PKG-009", "warn", "Thumbs differ from each other", "thumb_hash_min_dist (dHash)",
     "`package <ep> --thumbs 3` with different layouts", "regen_package")
rule("PKG-010", "warn", "No text cut at the thumb border", "edge energy + package_report",
     "shorter thumb text; `package <ep>`", "regen_package")
rule("PKG-011", "warn", "Tags present and within 500 characters", "tags_max_chars",
     "`package <ep>` rewrites tags.txt", "regen_package")

_CLICK = re.compile(r"(you won'?t believe|shocking|insane|mind[- ]?blowing|gone wrong|"
                    r"\bomg\b|what happens next|secret they|!!|\?!)", re.IGNORECASE)


def titles_of(out: Path) -> list[str]:
    rep = out / "package_report.json"
    if rep.is_file():
        try:
            t = [x["title"] for x in json.loads(rep.read_text()).get("titles_ranked", [])]
            if t:
                return t
        except (ValueError, KeyError, TypeError):
            pass
    p = out / "titles.md"
    if p.is_file():
        return [m.group(1).strip() for m in re.finditer(r"^\s*\d+\.\s*\**(.+?)\**(?:\s*\(\d+\))?\s*$",
                                                        p.read_text(encoding="utf-8"), re.MULTILINE)]
    return []


def parse_chapters(desc: str) -> list[tuple[float, str]]:
    out = []
    for m in re.finditer(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{2})\s+(.+?)\s*$", desc, re.MULTILINE):
        h, mi, s, label = m.groups()
        out.append((int(h or 0) * 3600 + int(mi) * 60 + int(s), label))
    return out


def grounded(title: str, script_tokens: list[str]) -> list[str]:
    """Numbers in the title (with the word after them) that the script never says."""
    bad = []
    abbr = {"mm": "mill", "µm": "micr", "um": "micr", "nm": "nano", "km": "kilo", "cm": "cent",
            "kg": "kilo", "ghz": "giga", "mhz": "mega", "khz": "kilo", "hz": "hert", "m": "mete"}
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)[\s-]*([A-Za-zµ]+)?", title):
        try:
            nw = num_words(m.group(1))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        stem = abbr.get(unit, unit[:4])
        ok = False
        for i in range(len(script_tokens) - len(nw) + 1):
            if script_tokens[i:i + len(nw)] == nw:
                nxt = script_tokens[i + len(nw)] if i + len(nw) < len(script_tokens) else ""
                if not stem or nxt.startswith(stem) or nxt[:4] == stem:
                    ok = True
                    break
        if not ok:
            bad.append(f"{m.group(1)} {unit}".strip())
    return bad


def check(c: Ctx) -> None:
    v, out = c.v, c.out
    if not (c.cfg.get("package") or {}).get("enabled", True):
        c.skip("PKG: package.enabled is false")
        return
    thumbs = sorted(out.glob("thumb_*.jpg"))
    desc_p, tags_p = out / "description.txt", out / "tags.txt"
    missing = [n for n, ok in (("youtube_pack.md", (out / "youtube_pack.md").is_file()),
                               ("description.txt", desc_p.is_file()), ("tags.txt", tags_p.is_file()),
                               ("thumb_*.jpg", bool(thumbs))) if not ok]
    if missing:
        c.emit("PKG-001", "missing: " + ", ".join(missing))
    titles = titles_of(out)
    ref = tokens(clean_script(c.script_text)) if c.script_text else []
    if not ref and c.words:
        ref = [t for w in c.words for t in tokens(w["word"])]
    for i, t in enumerate(titles[:8]):
        if len(t) > int(v["title_max"]):
            c.emit("PKG-002", f"title {i + 1} has {len(t)} characters: \"{t}\"", title=t)
        caps = [w for w in re.findall(r"[A-Za-z]{4,}", t) if w.isupper()]
        if caps or _CLICK.search(t):
            c.emit("PKG-003", f"title \"{t}\" shouts or baits ({caps or _CLICK.search(t).group(0)})", title=t)
        if ref:
            bad = grounded(t, ref)
            if bad:
                c.emit("PKG-004", f"title \"{t}\": {', '.join(bad)} is not said in the script", title=t)
    dur = c.video_dur or c.plan_total
    if desc_p.is_file():
        desc = desc_p.read_text(encoding="utf-8", errors="ignore")
        ch = parse_chapters(desc)
        if not ch or ch[0][0] != 0:
            c.emit("PKG-005", "chapters must start with 0:00")
        elif len(ch) < int(v["chapters_min"]):
            c.emit("PKG-005", f"{len(ch)} chapter(s), at least {v['chapters_min']} needed")
        else:
            ends = [x[0] for x in ch[1:]] + [dur]
            for (s, label), e in zip(ch, ends, strict=True):
                if s >= dur:
                    c.emit("PKG-005", f"chapter \"{label}\" at {s}s is outside the {dur:.0f}s video", t=s)
                elif e - s < float(v["chapter_min_seconds"]):
                    c.emit("PKG-005", f"chapter \"{label}\" lasts {e - s:.0f}s (< {v['chapter_min_seconds']})", t=s)
            if any(b[0] <= a[0] for a, b in itertools.pairwise(ch)):
                c.emit("PKG-005", "chapter times are not increasing")
        low = desc.lower()
        if "credit" not in low and "licen" not in low:
            c.emit("PKG-006", "description has no Credits/licence section")
        if not re.search(r"https?://", desc):
            c.emit("PKG-006", "description has no links", sev="info")
    if tags_p.is_file():
        tags = tags_p.read_text(encoding="utf-8", errors="ignore").strip()
        if len(tags) > int(v["tags_max_chars"]) or len([x for x in tags.split(",") if x.strip()]) < 3:
            c.emit("PKG-011", f"tags: {len(tags)} characters, "
                              f"{len([x for x in tags.split(',') if x.strip()])} tag(s)")
    rep = {}
    if (out / "package_report.json").is_file():
        try:
            rep = json.loads((out / "package_report.json").read_text())
        except ValueError:
            rep = {}
    checks = {t.get("file"): t.get("checks") or {} for t in rep.get("thumbnails", [])}
    hashes = []
    for tp in thumbs:
        im = Image.open(tp)
        if im.size != (1280, 720) or tp.stat().st_size > int(v["thumb_max_bytes"]):
            c.emit("PKG-007", f"{tp.name}: {im.size[0]}x{im.size[1]}, {tp.stat().st_size / 1e6:.2f} MB",
                   thumb=tp.name)
        small = np.asarray(im.convert("L").resize((170, 96), Image.LANCZOS), dtype=np.float32)
        rng = float(np.percentile(small, 95) - np.percentile(small, 5))
        f170 = (checks.get(tp.name) or {}).get("min_font_px_at_170")
        if rng < float(v["thumb_contrast_min"]) or (f170 is not None and f170 < 9):
            c.emit("PKG-008", f"{tp.name} is hard to read at 170 px (contrast range {rng:.0f}"
                              f"{'' if f170 is None else f', text {f170:.1f}px'})", thumb=tp.name)
        sides = frame_edge_text(np.asarray(im.convert("L").resize((640, 360))))
        if sides or (checks.get(tp.name) or {}).get("in_bounds") is False:
            c.emit("PKG-010", f"{tp.name}: text touches/crosses the {'/'.join(sides) or 'border'}",
                   thumb=tp.name)
        hashes.append((tp.name, dhash(im)))
    for i, (a, ha) in enumerate(hashes):
        for b, hb in hashes[i + 1:]:
            if hamming(ha, hb) < int(v["thumb_hash_min_dist"]):
                c.emit("PKG-009", f"{a} and {b} are almost the same picture", thumb=b)
