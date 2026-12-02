"""Stage 2c: local vision description + 0-100 quality score for candidate assets.

Every asset that can end up on screen (local photos/clips, the stock pool, the stock the plan
picked) is shown to a LOCAL vision model (Ollama, same ``/api/chat`` + ``images`` call as
``src/locate.py``; no cloud) which returns a structured description and six sub-scores. The
final score is a weighted combination against an explicit rubric. Results are cached by content
hash in ``work/vision_scores.json`` so re-runs are free.

Rubric (each sub-score 0-100; weights in ``vision.weights``, default in parentheses)
    sharpness (0.20)         focus/detail; blur, motion smear, compression mush score low
    exposure (0.10)          brightness and contrast; crushed blacks / blown highlights score low
    composition (0.15)       framing, balance, a landscape-friendly crop with room for captions
    subject_clarity (0.20)   one readable subject; clutter, tiny or ambiguous subjects score low
    relevance (0.20)         how well it illustrates the narration line (only when one is given;
                             otherwise its weight is redistributed over the other five)
    production_value (0.15)  professional look and resolution; clipart, stock-cheese, collages,
                             watermarks, UI screenshots of low quality score low
    score = sum(weight * subscore) / sum(weight)  -  sum(flag penalties)   (clamped to 0-100)
    flags: watermark, clipart, lowres, blurry, text_overlay, nsfw, collage (penalties in
    ``vision.flag_penalties``).

Sharpness and exposure are measured objectively (Laplacian variance, luma histogram) and
averaged with the model's opinion. ``vision.enabled`` is ``auto`` (use the VLM when Ollama and
the model are reachable), ``true`` (always try; a failure still degrades per asset) or
``false`` (stage off). Without a VLM a DETERMINISTIC heuristic (resolution, blur, exposure,
aspect) still yields a score and a minimal description, so the pipeline never depends on it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from rich.console import Console

from src.common import is_offline, load_config, read_json, write_json

console = Console()

SCORES_FILE = "vision_scores.json"
SUBSCORES = ("sharpness", "exposure", "composition", "subject_clarity", "relevance",
             "production_value")
FLAGS = ("watermark", "clipart", "lowres", "blurry", "text_overlay", "nsfw", "collage")
DEFAULTS: dict[str, Any] = {
    "enabled": "auto",
    "model": "qwen2.5vl:3b",
    "base_url": "http://localhost:11434",
    "timeout": 90,
    "min_asset_score": 45,
    "selection_weight": 0.10,
    "weights": {"sharpness": 0.20, "exposure": 0.10, "composition": 0.15,
                "subject_clarity": 0.20, "relevance": 0.20, "production_value": 0.15},
    "flag_penalties": {"watermark": 25, "clipart": 20, "lowres": 15, "blurry": 15,
                       "text_overlay": 8, "nsfw": 60, "collage": 10},
}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

_SCHEMA = {
    "type": "object",
    "required": ["caption", "subjects", "setting", "subscores", "flags"],
    "properties": {
        "caption": {"type": "string"},
        "subjects": {"type": "array", "items": {"type": "string"}},
        "setting": {"type": "string"},
        "subscores": {"type": "object", "properties": {k: {"type": "integer"} for k in SUBSCORES}},
        "flags": {"type": "array", "items": {"type": "string", "enum": list(FLAGS)}},
    },
}


def settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``vision:`` block merged over the module defaults."""
    cfg = (config if config is not None else load_config()).get("vision") or {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in cfg.items() if k not in ("weights", "flag_penalties")})
    out["weights"] = {**DEFAULTS["weights"], **(cfg.get("weights") or {})}
    out["flag_penalties"] = {**DEFAULTS["flag_penalties"], **(cfg.get("flag_penalties") or {})}
    return out


# --------------------------------------------------------------------------- scoring maths


def _clamp(v: Any, lo: float = 0.0, hi: float = 100.0) -> float:
    try:
        return min(max(float(v), lo), hi)
    except (TypeError, ValueError):
        return lo


def combine(subscores: dict[str, float | None], flags: list[str], cfg: dict[str, Any]) -> int:
    """Weighted rubric score (0-100). Missing/None sub-scores drop out and their weight is
    redistributed; flags subtract their penalty."""
    weights = cfg["weights"]
    num = den = 0.0
    for k in SUBSCORES:
        v = subscores.get(k)
        w = float(weights.get(k, 0.0))
        if v is None or w <= 0:
            continue
        num += w * _clamp(v)
        den += w
    base = num / den if den else 50.0
    pen = sum(float(cfg["flag_penalties"].get(f, 0.0)) for f in dict.fromkeys(flags))
    return round(_clamp(base - pen))


# --------------------------------------------------------------------------- frames / heuristic


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXT


def _video_size(path: Path) -> tuple[int, int] | None:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
                           capture_output=True, text=True, check=False, timeout=30)
        w, h = r.stdout.strip().split("x")[:2]
        return int(w), int(h)
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def load_frame(path: Path, tmp: Path) -> tuple[Image.Image, tuple[int, int]] | None:
    """The picture (images) or a representative mid-frame (videos) plus its ORIGINAL size."""
    from src.common import probe_duration
    from src.semantic_index import extract_frame

    try:
        if is_image(path):
            with Image.open(path) as im:
                return im.convert("RGB").copy(), im.size
        dur = probe_duration(path) or 0.0
        out = tmp / f"{hashlib.sha1(str(path).encode()).hexdigest()[:10]}.jpg"
        if not extract_frame(path, max(dur / 2, 0.0), out):
            return None
        with Image.open(out) as im:
            frame = im.convert("RGB").copy()
        return frame, _video_size(path) or frame.size
    except (OSError, ValueError):
        return None


def measure(img: Image.Image, size: tuple[int, int]) -> dict[str, float]:
    """Objective sub-scores (0-100) of a picture: sharpness, exposure, composition,
    subject_clarity, production_value. Deterministic (numpy only)."""
    g = img.convert("L")
    g.thumbnail((640, 640))
    a = np.asarray(g, dtype=np.float32)
    lap = (4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]) \
        if min(a.shape) > 2 else np.zeros((1, 1), np.float32)
    var = float(lap.var())
    sharp = 100.0 * (1.0 - float(np.exp(-var / 120.0)))
    mean, std = float(a.mean()), float(a.std())
    clipped = float(((a < 6) | (a > 249)).mean())
    exposure = 100.0 - abs(mean - 125.0) * 0.5 - clipped * 120.0 - max(0.0, 35.0 - std) * 1.2
    w, h = size
    ratio = w / max(h, 1)
    comp = 100.0 if ratio >= 1.5 else 100.0 - (1.5 - ratio) * 70.0  # portrait/square crop badly
    contrast = _clamp(std * 2.2)
    longside = max(w, h)
    prod = _clamp(longside / 1920.0 * 100.0)
    return {"sharpness": _clamp(sharp), "exposure": _clamp(exposure),
            "composition": _clamp(comp), "subject_clarity": contrast, "production_value": prod}


def heuristic_flags(sub: dict[str, float], size: tuple[int, int]) -> list[str]:
    flags = []
    if max(size) < 1280:
        flags.append("lowres")
    if sub["sharpness"] < 25:
        flags.append("blurry")
    return flags


def heuristic_result(img: Image.Image, size: tuple[int, int], cfg: dict[str, Any]
                     ) -> dict[str, Any]:
    """Deterministic fallback used when no VLM is available."""
    sub = measure(img, size)
    flags = heuristic_flags(sub, size)
    kind = "landscape" if size[0] >= size[1] else "portrait"
    return {"caption": f"{size[0]}x{size[1]} {kind} picture (no vision model)",
            "subjects": [], "setting": "", "subscores": {**sub, "relevance": None},
            "flags": flags, "score": combine(sub, flags, cfg), "model": "heuristic"}


# --------------------------------------------------------------------------- VLM


def vlm_available(cfg: dict[str, Any]) -> bool:
    """Ollama reachable and the configured model pulled (never raises, never in offline mode)."""
    if is_offline() or str(cfg.get("enabled", "auto")).lower() in ("false", "0", "off"):
        return False
    try:
        r = httpx.get(f"{str(cfg['base_url']).rstrip('/')}/api/tags", timeout=3.0)
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError):
        return False
    want = str(cfg["model"])
    return want in names or f"{want}:latest" in names or any(n.split(":")[0] == want for n in names)


def build_prompt(beat_text: str) -> str:
    rel = (f' The narration line this picture should illustrate is: "{beat_text}". Score '
           "relevance against it." if beat_text else " There is no narration line: set "
           "relevance to 50.")
    return (
        "You are a strict photo editor for a technical YouTube channel. Look at the picture and "
        "reply with JSON only: caption (one sentence), subjects (up to 5 short nouns), setting "
        "(short phrase), subscores (integers 0-100: sharpness, exposure, composition, "
        "subject_clarity, relevance, production_value) and flags (any of: "
        f"{', '.join(FLAGS)}). Be harsh: 50 is mediocre, 80+ is excellent. Flag watermark for "
        "visible watermarks/stock logos, clipart for illustrations/icons, collage for "
        f"multi-image montages.{rel}")


def _ask_vlm(base: str, model: str, img: Image.Image, prompt: str, timeout: float
             ) -> dict[str, Any] | None:
    """One local VLM call (reuses src/locate.py's Ollama chat-with-image helper)."""
    from src.locate import _b64, _vlm

    b64, _ = _b64(img, 1024)
    return _vlm(base, model, b64, prompt, _SCHEMA, timeout=timeout, num_predict=500)


def parse_vlm(raw: Any) -> dict[str, Any] | None:
    """Defensive normalisation of the model's JSON; None when it is unusable."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(raw, dict):
        return None
    subs_in = raw.get("subscores") if isinstance(raw.get("subscores"), dict) else {}
    subs: dict[str, float | None] = {}
    for k in SUBSCORES:
        v = subs_in.get(k, raw.get(k))
        try:
            subs[k] = _clamp(float(v))
        except (TypeError, ValueError):
            subs[k] = None
    flags_in = raw.get("flags")
    flags = [str(f).lower().strip() for f in flags_in] if isinstance(flags_in, list) else []
    subjects = raw.get("subjects")
    subjects = [str(s).strip() for s in subjects if str(s).strip()][:5] \
        if isinstance(subjects, list) else []
    caption = str(raw.get("caption") or "").strip()
    if not caption and not subjects and all(v is None for v in subs.values()):
        return None
    return {"caption": caption, "subjects": subjects, "setting": str(raw.get("setting") or ""),
            "subscores": subs, "flags": [f for f in dict.fromkeys(flags) if f in FLAGS]}


# --------------------------------------------------------------------------- cache


def content_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:20]


class VisionCache:
    """``work/vision_scores.json``: ``entries`` keyed by content hash (+ model + narration
    line) and ``assets`` (asset id -> latest summary) for planner/validator lookups."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.assets: dict[str, dict[str, Any]] = {}
        if path is not None and path.is_file():
            try:
                data = read_json(path)
                self.entries = dict(data.get("entries") or {})
                self.assets = dict(data.get("assets") or {})
            except (ValueError, OSError):
                pass

    @staticmethod
    def key(digest: str, model: str, beat_text: str) -> str:
        line = hashlib.sha1(beat_text.strip().lower().encode()).hexdigest()[:8] if beat_text else ""
        return f"{digest}|{model}|{line}"

    def get(self, key: str) -> dict[str, Any] | None:
        return self.entries.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.entries[key] = value

    def save(self) -> None:
        if self.path is not None:
            write_json(self.path, {"version": 1, "entries": self.entries, "assets": self.assets})


# --------------------------------------------------------------------------- scorer


class VisionScorer:
    """Scores pictures with the local VLM when reachable, else the deterministic heuristic."""

    def __init__(self, config: dict[str, Any] | None = None, cache: VisionCache | None = None,
                 use_vlm: bool | None = None) -> None:
        self.cfg = settings(config)
        self.cache = cache if cache is not None else VisionCache()
        self.use_vlm = vlm_available(self.cfg) if use_vlm is None else use_vlm
        self.fails = 0
        self.model = str(self.cfg["model"]) if self.use_vlm else "heuristic"

    def score(self, path: str | Path, beat_text: str = "") -> dict[str, Any] | None:
        """Description + score of one image/video file; None when it cannot be decoded."""
        p = Path(path)
        if not p.is_file():
            return None
        key = VisionCache.key(content_hash(p), self.model, beat_text)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        with tempfile.TemporaryDirectory(prefix="vision_") as td:
            loaded = load_frame(p, Path(td))
        if loaded is None:
            return None
        img, size = loaded
        result = None
        if self.use_vlm:
            result = self._vlm_result(img, size, beat_text)
        if result is None:
            key = VisionCache.key(content_hash(p), "heuristic", beat_text)
            hit = self.cache.get(key)
            if hit is not None:
                return hit
            result = heuristic_result(img, size, self.cfg)
        self.cache.put(key, result)
        return result

    def _vlm_result(self, img: Image.Image, size: tuple[int, int], beat_text: str
                    ) -> dict[str, Any] | None:
        raw = _ask_vlm(str(self.cfg["base_url"]), self.model, img, build_prompt(beat_text),
                       float(self.cfg["timeout"]))
        parsed = parse_vlm(raw)
        if parsed is None:
            self.fails += 1
            if self.fails >= 3:
                console.print("  [yellow]vision model unresponsive; heuristic scoring for the "
                              "rest[/]")
                self.use_vlm = False
            return None
        self.fails = 0
        obj = measure(img, size)
        subs = parsed["subscores"]
        for k in ("sharpness", "exposure"):  # objective measurement + the model's opinion
            subs[k] = obj[k] if subs.get(k) is None else (obj[k] + subs[k]) / 2
        for k in ("composition", "subject_clarity", "production_value"):
            if subs.get(k) is None:
                subs[k] = obj[k]
        if not beat_text:
            subs["relevance"] = None
        flags = list(dict.fromkeys([*parsed["flags"], *heuristic_flags(obj, size)]))
        return {**parsed, "subscores": {k: (None if v is None else round(v, 1))
                                        for k, v in subs.items()},
                "flags": flags, "score": combine(subs, flags, self.cfg), "model": self.model}


def describe_and_score(image_path: str | Path, beat_text: str, cfg: dict[str, Any],
                       cache: VisionCache | None = None, use_vlm: bool | None = None
                       ) -> dict[str, Any]:
    """Description + 0-100 quality score of an image or video (mid-frame).

    Returns ``{"caption", "subjects", "setting", "score", "subscores", "flags", "model"}``;
    ``model`` is ``"heuristic"`` when no VLM was used. ``cfg`` is the full config (or just the
    ``vision`` block's parent). An unreadable file yields score 0 with flag ``unreadable``."""
    scorer = VisionScorer(cfg, cache, use_vlm)
    res = scorer.score(image_path, beat_text)
    if res is None:
        return {"caption": "", "subjects": [], "setting": "", "score": 0, "subscores": {},
                "flags": ["unreadable"], "model": "heuristic"}
    return res


# --------------------------------------------------------------------------- stage


def load_asset_scores(work: Path) -> dict[str, int]:
    """{asset id: score} from ``work/vision_scores.json`` (empty when absent)."""
    p = work / SCORES_FILE
    if not p.is_file():
        return {}
    try:
        assets = read_json(p).get("assets") or {}
    except (ValueError, OSError):
        return {}
    return {k: int(v["score"]) for k, v in assets.items() if isinstance(v, dict) and "score" in v}


def load_asset_details(work: Path) -> dict[str, dict[str, Any]]:
    p = work / SCORES_FILE
    if not p.is_file():
        return {}
    try:
        return dict(read_json(p).get("assets") or {})
    except (ValueError, OSError):
        return {}


def _beat_text(beat: dict[str, Any], transcript: dict[str, Any]) -> str:
    words = [w["word"].strip() for s in transcript.get("segments", [])
             for w in (s.get("words") or [])
             if beat["start_time"] <= (w["start"] + w["end"]) / 2 < beat["end_time"]]
    if words:
        return " ".join(words)
    return str(beat.get("visual_query") or " ".join(beat.get("search_queries") or []))


def candidates(work: Path) -> dict[str, Path]:
    """Every asset id -> file that can be shown: local photos/clips, stock pool, plan stock."""
    out: dict[str, Path] = {}
    la = work / "local_assets.json"
    if la.is_file():
        for a in read_json(la).get("assets", []):
            if a.get("asset_type") in ("clip", "image") and a.get("filepath"):
                out[a["id"]] = Path(a["filepath"])
    pp = work / "stock_pool.json"
    if pp.is_file():
        for a in read_json(pp).get("assets", []):
            if a.get("local_path"):
                out[a["id"]] = Path(a["local_path"])
    sp = work / "scene_plan.json"
    if sp.is_file():
        for b in read_json(sp).get("beats", []):
            if b.get("stock_asset_id") and b.get("media_path"):
                out[b["stock_asset_id"]] = Path(b["media_path"])
    return {k: v for k, v in out.items() if v.is_file()}


def vision_signature(work: Path, config: dict[str, Any] | None = None) -> str:
    """What the scores depend on: config and the candidate file set."""
    cfg = settings(config)
    parts = [json.dumps(cfg, sort_keys=True, default=str),
             sorted((k, str(v)) for k, v in candidates(work).items())]
    return hashlib.sha1(json.dumps(parts).encode()).hexdigest()


def enabled(config: dict[str, Any] | None = None) -> bool:
    return str(settings(config)["enabled"]).lower() not in ("false", "0", "off", "no")


def run(episode_id: str, work_dir: Path) -> dict[str, Any]:
    """Score every candidate asset (generic pass), then stamp the plan's beats with the score
    of their chosen asset against the beat's narration (relevance included)."""
    config = load_config()
    cfg = settings(config)
    if not enabled(config):
        console.print("  [dim]Vision scoring disabled (vision.enabled: false)[/]")
        return {}
    cache = VisionCache(work_dir / SCORES_FILE)
    scorer = VisionScorer(config, cache)
    mode = f"VLM {scorer.model}" if scorer.use_vlm else "heuristic (no vision model reachable)"
    cands = candidates(work_dir)
    console.print(f"  Vision scoring {len(cands)} asset(s) with {mode}")
    for aid, path in cands.items():
        res = scorer.score(path)
        if res is not None:
            cache.assets[aid] = {"score": res["score"], "flags": res["flags"],
                                 "caption": res["caption"], "model": res["model"],
                                 "subscores": res["subscores"]}
    plan_path = work_dir / "scene_plan.json"
    stamped = 0
    if plan_path.is_file():
        plan = read_json(plan_path)
        tr_path = work_dir / "transcript.json"
        transcript = read_json(tr_path) if tr_path.is_file() else {}
        for beat in plan.get("beats", []):
            aid = beat.get("stock_asset_id") if beat.get("primary_source") == "stock" \
                else beat.get("source_id")
            path = cands.get(aid or "")
            if path is None:
                continue
            res = scorer.score(path, _beat_text(beat, transcript))
            if res is not None:
                beat["asset_score"] = res["score"]
                beat["asset_flags"] = res["flags"]
                stamped += 1
        if stamped:
            write_json(plan_path, plan)
    cache.save()
    low = sum(1 for v in cache.assets.values() if v["score"] < float(cfg["min_asset_score"]))
    console.print(f"  Vision scores saved: {work_dir / SCORES_FILE} ({len(cache.assets)} assets, "
                  f"{low} below {cfg['min_asset_score']}, {stamped} beat(s) stamped)")
    return {"assets": len(cache.assets), "below_min": low, "stamped": stamped,
            "model": scorer.model}
