"""Area 5: visual checks on sampled frames of the final video and on generated cards."""

from __future__ import annotations

import base64
import json
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.validate.core import Ctx, fmt_t, frame_at, rule

rule("VIS-001", "warn", "Text not cut or touching the frame/card border", "edge energy + card ring",
     "regenerate the card (`cutouts <ep>`) with a shorter callout, or `fix <ep>` to rewrite it",
     "regen_cards")
rule("VIS-002", "warn", "Badge/lower-third contrast (WCAG)", "contrast_min 4.5",
     "change the theme colours or shorten the text; `cutouts <ep>` then render", "regen_cards")
rule("VIS-003", "warn", "No burned-in captions/watermarks on the used assets", "asset scan / caption band / VLM",
     "`fix <ep> --review --apply` (crop or swap), or set_crop on the beat", "replace_asset")
rule("VIS-004", "warn", "No letterbox / black bars in the picture", "letterbox_frac",
     "`letterbox` crop for that asset (assets.letterbox) or swap it", "replace_asset")
rule("VIS-005", "warn", "Image large enough for its place (not pixelated)", "upscale_warn / upscale_error",
     "`upscale <ep>` (AI upscaling) or `fix <ep>` to use a sharper asset", "replace_asset")
rule("VIS-006", "warn", "Few cutout/stock fallback cards", "fallback_share_max",
     "better subjects/stock queries; `fix <ep> --review`")
rule("VIS-007", "info", "No near-identical pictures in different beats close together", "dup_hash_dist",
     "swap one of the beats (`fix <ep>`)", "replace_asset")
rule("VIS-008", "error", "No black/empty frame inside a beat", "mean luma",
     "the media is missing or failed: replace the asset", "replace_asset")


def _lum(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def contrast_ratio(l1: float, l2: float) -> float:
    a, b = max(l1, l2), min(l1, l2)
    return (a + 0.05) / (b + 0.05)


def png_contrast(path: Path) -> float | None:
    """Plate-vs-text contrast of an RGBA card, or None when it has no two-tone structure."""
    a = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)
    px = a[a[..., 3] > 200][:, :3]
    if px.shape[0] < 50:
        return None
    lum = _lum(px)
    t = float(np.median(lum))
    for _ in range(8):  # iterative 2-means on luminance
        lo, hi = lum[lum <= t], lum[lum > t]
        if not lo.size or not hi.size:
            return None
        t = (lo.mean() + hi.mean()) / 2
    lo, hi = lum[lum <= t], lum[lum > t]
    minor = min(lo.size, hi.size) / lum.size
    if minor < 0.02 or minor > 0.6:
        return None
    return contrast_ratio(float(np.median(hi)), float(np.median(lo)))


def ring_cut(path_or_img: Any, ring: int = 2) -> list[str]:
    """Sides of an RGBA card where ink (differs from the plate colour) touches the edge only in
    part of the side: the signature of a glyph cut by the border."""
    im = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    a = np.asarray(im.convert("RGBA"), dtype=np.float32)
    lum = _lum(a[..., :3])
    ok = a[..., 3] > 200
    sides = {"left": (lum[:, :ring], ok[:, :ring]), "right": (lum[:, -ring:], ok[:, -ring:]),
             "top": (lum[:ring].T, ok[:ring].T), "bottom": (lum[-ring:].T, ok[-ring:].T)}
    out = []
    for name, (l, m) in sides.items():
        col = l.mean(axis=1)[m.all(axis=1)]
        if col.size < 20:
            continue
        diff = np.abs(col - np.median(col)) > 0.25
        frac = float(diff.mean())
        if 0.03 < frac < 0.7:
            out.append(name)
    return out


def frame_edge_text(g: np.ndarray) -> list[str]:
    """Sides of a gray frame (H,W) where high-contrast, glyph-like marks sit on the border."""
    _h, _w = g.shape
    g = g.astype(np.float32)
    bands = {"left": (g[:, :3], g[:, 14:17]), "right": (g[:, -3:], g[:, -17:-14]),
             "top": (g[:3].T, g[14:17].T), "bottom": (g[-3:].T, g[-17:-14].T)}
    out = []
    for name, (o, i) in bands.items():
        n = o.shape[0] // 24 * 24
        if n == 0:
            continue
        oo, ii = o[:n].reshape(24, -1, o.shape[1]), i[:n].reshape(24, -1, i.shape[1])
        d = np.abs(oo.mean(axis=2) - ii.mean(axis=2)).mean(axis=1)
        sd = oo.mean(axis=2).std(axis=1)
        hit = (d > 80) & (sd > 45)
        if hit.sum() >= 2 and hit.sum() <= 12:
            out.append(name)
    return out


def caption_band(g: np.ndarray) -> bool:
    """Light text strip on a dark band in the bottom 22% (burned-in caption heuristic)."""
    h, _w = g.shape
    band = g[int(h * 0.78):].astype(np.float32)
    bright, dark = band > 200, band < 70
    rows = (bright.mean(axis=1) > 0.02) & (bright.mean(axis=1) < 0.30) & (dark.mean(axis=1) > 0.6)
    if not rows.any():
        return False
    cols = bright[rows].any(axis=0)
    return 6 <= int(rows.sum()) <= 70 and cols.mean() > 0.25


def dhash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def letterbox_bars(g: np.ndarray, frac: float) -> str | None:
    h, w = g.shape
    gf = g.astype(np.float32)
    if gf.mean() < 10:
        return None

    def bar(a: np.ndarray) -> int:  # leading rows of pure black
        n = 0
        for row in a:
            if row.mean() < 6 and row.std() < 4:
                n += 1
            else:
                break
        return n
    tb, bb = bar(gf), bar(gf[::-1])
    lb, rb = bar(gf.T), bar(gf.T[::-1])
    if tb / h >= frac and bb / h >= frac:
        return f"black bars top {tb} px / bottom {bb} px"
    if lb / w >= frac and rb / w >= frac:
        return f"black bars left {lb} px / right {rb} px"
    return None


def vlm_text(frame: Path, cfg: dict[str, Any]) -> str | None:
    """Ask the local VLM (Ollama, qwen2.5vl:3b) for burned-in captions; None when unavailable."""
    host = ((cfg.get("llm") or {}).get("host") or "http://localhost:11434").rstrip("/")
    body = json.dumps({"model": "qwen2.5vl:3b", "stream": False, "prompt":
                       "Is there subtitle, caption or watermark text burned into this picture? "
                       "Answer with the text, or NONE.",
                       "images": [base64.b64encode(frame.read_bytes()).decode()]}).encode()
    try:
        req = urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ans = json.loads(r.read()).get("response", "").strip()
    except (OSError, ValueError):
        return None
    return None if not ans or ans.upper().startswith("NONE") else ans[:80]


def check(c: Ctx) -> None:
    v = c.v
    beats = c.beats
    if not beats:
        c.skip("VIS: no scene_plan.json")
        return
    _cards(c)
    _assets(c)
    if not c.video.is_file():
        c.skip("VIS: final video missing (frame checks skipped)")
        return
    n = int(v["frame_samples"])
    step = max(len(beats) // n, 1)
    chosen = beats[::step][:n]
    hashes: list[tuple[float, int, int, str]] = []
    with tempfile.TemporaryDirectory(prefix="valframes_") as td:
        for b in chosen:
            mid = c.final_t((b["start_time"] + b["end_time"]) / 2)
            fp = frame_at(c.video, mid, Path(td) / f"b{b['id']}.png")
            if not fp:
                continue
            im = Image.open(fp)
            g = np.asarray(im.convert("L"))
            bid = int(b["id"])
            if g.mean() < 8 and g.std() < 3:
                c.emit("VIS-008", f"beat {bid} shows a black frame at {fmt_t(mid)}", beat=bid, t=mid)
                continue
            sides = frame_edge_text(g)
            if sides:
                c.emit("VIS-001", f"text-like marks on the {'/'.join(sides)} border at {fmt_t(mid)} "
                                  "(heuristic, check the frame)", beat=bid, t=mid, sev="info",
                       fix={"action": "regen_cards"})
            lb = letterbox_bars(g, float(v["letterbox_frac"]))
            if lb:
                c.emit("VIS-004", f"{lb} at {fmt_t(mid)}", beat=bid, t=mid)
            asset = c.assets.get(b.get("source_id") or "") or {}
            if asset.get("asset_type") != "schematic" and caption_band(g):
                c.emit("VIS-003", f"caption-like text strip at the bottom at {fmt_t(mid)}", beat=bid,
                       t=mid, sev="info")
            if c.vlm and asset.get("asset_type") != "schematic":
                txt = vlm_text(fp, c.cfg)
                if txt:
                    c.emit("VIS-003", f"VLM sees burned-in text \"{txt}\" at {fmt_t(mid)}", beat=bid, t=mid)
            hashes.append((mid, bid, dhash(im), str(b.get("source_id"))))
    for i, (t1, b1, h1, a1) in enumerate(hashes):
        for t2, b2, h2, a2 in hashes[i + 1:]:
            if t2 - t1 > 25:
                break
            if a1 != a2 and hamming(h1, h2) <= int(v["dup_hash_dist"]):
                c.emit("VIS-007", f"beats {b1} and {b2} look the same ({fmt_t(t1)} / {fmt_t(t2)})",
                       beat=b2, t=t2)
                break


def _cards(c: Ctx) -> None:
    v = c.v
    seen: set[str] = set()
    for b in c.beats:
        for key in ("badge_path", "lower_third_path", "cutout_path"):
            p = b.get(key)
            if not p or p in seen or not Path(p).is_file():
                continue
            seen.add(p)
            cut = ring_cut(p) if key != "cutout_path" else []
            if cut:
                c.emit("VIS-001", f"{Path(p).name}: text touches the {'/'.join(cut)} edge of the card",
                       beat=b["id"], t=c.final_t(b["start_time"]), card=Path(p).name)
            if key != "cutout_path":
                cr = png_contrast(Path(p))
                if cr is not None and cr < float(v["contrast_min"]):
                    c.emit("VIS-002", f"{Path(p).name}: contrast {cr:.1f}:1 < {v['contrast_min']}",
                           beat=b["id"], t=c.final_t(b["start_time"]), contrast=round(cr, 2))


def _assets(c: Ctx) -> None:
    v = c.v
    cut = (json.loads((c.work / "cutouts_manifest.json").read_text())
           if (c.work / "cutouts_manifest.json").is_file() else {})
    decisions = cut.get("cutout_decisions") or []
    used_cut = [d for d in decisions if d.get("mode")]
    cards = [d for d in used_cut if d.get("mode") in ("card", "fallback")]
    stock_missing = [b for b in c.beats if b.get("primary_source") == "stock"
                     and not b.get("stock_asset_id") and not b.get("media_path")]
    tot = len(used_cut) + len(stock_missing)
    nfall = len(cards) + len(stock_missing)
    if tot >= 3 and nfall / tot > float(v["fallback_share_max"]):
        c.emit("VIS-006", f"{nfall} of {tot} cutout/stock beats fell back to a card")
    for b in c.beats:
        a = c.assets.get(b.get("source_id") or "") or {}
        bt = c.final_t(b["start_time"])
        if a.get("burned_text") and not a.get("crop_box"):
            c.emit("VIS-003", f"{a['id']} has burned-in text {a['burned_text'].get('text', '')!r} "
                              "and no crop", beat=b["id"], t=bt,
                   fix={"action": "replace_asset", "beat": b["id"], "avoid": [a["id"]]})
        if a.get("asset_type") in ("image", "clip") and a.get("width") and a.get("height"):
            x0, y0, x1, y1 = a.get("crop_box") or [0, 0, a["width"], a["height"]]
            ew, eh = max(x1 - x0, 1), max(y1 - y0, 1)
            full = b.get("visual_template") in ("fullscreen_clip", "punch_in_emphasis", "cutout_callout")
            need_w, need_h = (1920, 1080) if full else (912, 1080)
            scale = max(need_w / ew, need_h / eh) if full else need_w / ew
            if scale > float(v["upscale_warn"]):
                c.emit("VIS-005", f"{a['id']} {ew}x{eh} is stretched {scale:.1f}x", beat=b["id"], t=bt,
                       sev="error" if scale > float(v["upscale_error"]) else "warn", scale=round(scale, 2),
                       fix={"action": "replace_asset", "beat": b["id"], "avoid": [a["id"]]})
