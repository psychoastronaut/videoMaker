"""Global cache of the boot intro/outro cards (video + sound), shared by every episode.

The cards depend only on the brand profile, theme, resolution, fps, texts, sounds, encoder and the
card code, never on the episode.  They are rendered once into
``~/.cache/videomaker/brand/<hash>/`` (``VIDEOMAKER_BRAND_CACHE`` overrides the root) and the render
just concatenates the ready file.  A brand profile may point at the user's own videos
(``intro_video`` / ``outro_video``): ffmpeg normalises resolution, fps and pixel format once, keeps
the video's audio as the card sound, and the result is cached the same way.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src import brand as brandmod
from src import brand_assets, branding_sound, theme
from src.common import PROJECT_ROOT, probe_duration

ENV_CACHE = "VIDEOMAKER_BRAND_CACHE"
KINDS = ("intro", "outro")


@dataclass
class Card:
    kind: str
    video: Path
    audio: Path | None
    seconds: float
    cached: bool


def cache_root() -> Path:
    env = os.environ.get(ENV_CACHE)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "videomaker" / "brand"


def _profile_blob(b: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in b.items() if not k.startswith("_")}


def brand_signature(b: dict[str, Any] | None = None) -> str:
    """Short hash of the active brand profile (used by the beat render cache key)."""
    b = b or brandmod.active()
    return hashlib.sha256(json.dumps(_profile_blob(b), sort_keys=True, default=str).encode()
                          ).hexdigest()[:12]


def _file_sig(path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return "missing"


def _code_hash() -> str:
    h = hashlib.sha256()
    for mod in (theme.__file__, branding_sound.__file__):
        h.update(Path(mod).read_bytes())
    return h.hexdigest()[:12]


def user_video(b: dict[str, Any], kind: str) -> Path | None:
    p = str(b.get(f"{kind}_video") or "").strip()
    if not p:
        return None
    path = Path(p).expanduser()
    path = path if path.is_absolute() else PROJECT_ROOT / path
    return path if path.is_file() else None


def card_seconds(b: dict[str, Any], intro: float, outro: float, fps: int) -> tuple[float, float]:
    """Intro/outro lengths: the user's video duration when one is set, else the settings."""
    out = []
    for kind, default in (("intro", intro), ("outro", outro)):
        u = user_video(b, kind)
        d = probe_duration(u) if u else None
        out.append(round((d or default) * fps) / fps)
    return out[0], out[1]


def card_key(s: Any, b: dict[str, Any] | None = None) -> str:
    """Cache key of the pair of cards for these settings and brand."""
    b = b or brandmod.active()
    theme._sync_brand()
    fonts = b.get("fonts", {}) or {}
    parts = {
        "brand": _profile_blob(b), "theme": theme.normalize(s.theme),
        "res": [s.width, s.height, s.fps], "secs": [s.intro_seconds, s.outro_seconds],
        "fade": [s.intro_fade, s.outro_fade, s.outro], "enc": s.encoder_args(),
        "ar": s.audio_rate, "code": _code_hash(),
        "fonts": [_file_sig(PROJECT_ROOT / str(f)) if f else "" for f in fonts.values()],
        "user": [_file_sig(user_video(b, k)) for k in KINDS],
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _run(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _write_pcm(path: Path, pcm: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype("<i2").tobytes())


def _read_pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return data.reshape(-1, w.getnchannels())


def render_generated(kind: str, seconds: float, s: Any, out: Path, frames_dir: Path) -> bool:
    """Render the themed boot card to ``out`` (video only). Returns False if ffmpeg failed."""
    fade_in = s.intro_fade if kind == "intro" else 0.0
    fade_out = s.outro_fade if kind == "outro" and s.outro else 0.0
    n = theme.write_boot_frames(kind, frames_dir, s.fps, seconds, s.width, s.height,
                                fade_in, fade_out)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(s.fps),
           "-i", str(frames_dir / "f%04d.png"), "-frames:v", str(n),
           "-vf", "setsar=1,format=yuv420p", "-r", str(s.fps), "-fps_mode", "cfr",
           *s.encoder_args(), "-an", "-video_track_timescale", "15360", str(out)]
    return _run(cmd, 300).returncode == 0


def normalize_user_video(src: Path, s: Any, out: Path, wav: Path) -> bool:
    """User video -> card video (resolution, fps, pixel format of the run) + its audio as WAV."""
    vf = (f"scale={s.width}:{s.height}:force_original_aspect_ratio=decrease,"
          f"pad={s.width}:{s.height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={s.fps},format=yuv420p")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf", vf,
           "-r", str(s.fps), "-fps_mode", "cfr", *s.encoder_args(), "-an",
           "-video_track_timescale", "15360", str(out)]
    if _run(cmd, 900).returncode != 0:
        return False
    _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "2",
          "-ar", str(s.audio_rate), "-c:a", "pcm_s16le", str(wav)], 300)
    return True


def _generated_audio(b: dict[str, Any], s: Any, intro: float, outro: float) -> dict[str, np.ndarray]:
    if not (b.get("sounds", {}) or {}).get("enabled", True):
        return {}
    sr = s.audio_rate
    mono = branding_sound.render(intro, 0.0, outro, sr)
    pcm = (np.clip(mono, -1, 1) * 32767).astype("<i2")
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    cut = round(intro * sr)
    return {"intro": stereo[:cut], "outro": stereo[cut:]}


def _legacy() -> bool:
    return bool(os.environ.get(ENV_CACHE))


def _dir_for(b: dict[str, Any], key: str) -> Path:
    """``VIDEOMAKER_BRAND_CACHE`` (if set) keeps the old hash-per-directory cache; otherwise the
    cards live in ``branding/<profile>/``."""
    return cache_root() / key if _legacy() else brand_assets.brand_dir(b, create=True)


def _valid(d: Path, key: str, kind: str) -> bool:
    if _legacy():
        return (d / f"{kind}.mp4").is_file() and (d / f"{kind}.mp4").stat().st_size > 0
    c = brand_assets.read_meta(d).get("cards", {})
    return c.get("key") == key and bool(c.get(kind)) and (d / f"{kind}.mp4").is_file()


def _archive_stale(d: Path, key: str, warnings: list[str] | None) -> None:
    """Profile/settings changed: archive the previous cards into ``archive/<date>/``."""
    import time as _t

    meta = brand_assets.read_meta(d)
    old = meta.get("cards", {})
    if _legacy() or not old.get("key") or old.get("key") == key:
        return
    dest = brand_assets.archive_files(d, ["intro.mp4", "intro.wav", "outro.mp4", "outro.wav"],
                                      _t.strftime("%Y-%m-%d_%H%M%S"))
    meta["cards"] = {}
    brand_assets.write_meta(d, meta)
    if dest:
        msg = (f"brand profile or render settings changed: regenerating intro/outro "
               f"(previous cards archived in {dest})")
        print("  WARNING: " + msg)
        if warnings is not None:
            warnings.append(msg)


def get_card(kind: str, s: Any, warnings: list[str] | None = None, force: bool = False,
             tmp_dir: Path | None = None) -> Card:
    """The ready intro/outro card (video + optional sound), rendered once and stored in
    ``branding/<profile>/`` (matching ``meta.json`` hash), shared by every episode."""
    b = brandmod.active()
    theme._sync_brand()
    intro_s, outro_s = card_seconds(b, s.intro_seconds, s.outro_seconds, s.fps)
    seconds = intro_s if kind == "intro" else outro_s
    for attempt in range(2):
        key = card_key(s, b)
        d = _dir_for(b, key)
        video, audio = d / f"{kind}.mp4", d / f"{kind}.wav"
        if _valid(d, key, kind) and not force:
            return Card(kind, video, audio if audio.is_file() else None, seconds, True)
        d.mkdir(parents=True, exist_ok=True)
        _archive_stale(d, key, warnings)
        tmp = Path(str(video) + ".part.mp4")
        work = tmp_dir or d
        user = user_video(b, kind)
        if user:
            ok = normalize_user_video(user, s, tmp, audio)
        else:
            ok = render_generated(kind, seconds, s, tmp, work / f"frames_{kind}")
            shutil.rmtree(work / f"frames_{kind}", ignore_errors=True)
            if ok:
                pcm = _generated_audio(b, s, intro_s, outro_s).get(kind)
                if pcm is not None and len(pcm):
                    _write_pcm(audio, pcm, s.audio_rate)
                elif audio.exists():
                    audio.unlink()
        if ok:
            os.replace(tmp, video)
            meta = brand_assets.read_meta(d)
            cards = meta.get("cards", {}) if meta.get("cards", {}).get("key") == key else {}
            cards.update({"key": key, kind: True, "brand": b.get("name"), "theme": s.theme,
                          "size": [s.width, s.height, s.fps], "codec": s.codec})
            meta["cards"] = cards
            brand_assets.write_meta(d, meta)
            return Card(kind, video, audio if audio.is_file() else None, seconds, False)
        tmp.unlink(missing_ok=True)
        if attempt == 0 and s.codec == "h264_nvenc":
            s.codec = "libx264"      # the run falls back as the beats do; new key, retry once
            if warnings is not None:
                warnings.append("NVENC failed on the boot card; used libx264")
            continue
        break
    raise RuntimeError(f"Could not render the {kind} boot card")


def build_sfx(intro: Card | None, outro: Card | None, intro_dur: float, body: float,
              outro_dur: float, path: Path, sr: int) -> Path | None:
    """Card sounds around ``body`` seconds of silence (the voice-over window); None if no sound."""
    pieces = []
    any_audio = False
    for card, dur in ((intro, intro_dur), (None, body), (outro, outro_dur)):
        n = round(dur * sr)
        pcm = np.zeros((n, 2), dtype="<i2")
        if card is not None and card.audio is not None:
            data = _read_pcm(card.audio)
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            data = data[:n]
            pcm[:len(data)] = data
            any_audio = True
        pieces.append(pcm)
    if not any_audio:
        return None
    _write_pcm(path, np.concatenate(pieces), sr)
    return path


def render_cards(s: Any, force: bool = False) -> list[Card]:
    return [get_card(k, s, force=force) for k in KINDS]


def clear_cache() -> int:
    """Delete the stored cards of the active profile (and the legacy hash cache); returns the
    number of files removed."""
    n = 0
    if _legacy() and cache_root().is_dir():
        for d in cache_root().iterdir():
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        return n
    d = brand_assets.brand_dir()
    for name in ("intro.mp4", "intro.wav", "outro.mp4", "outro.wav"):
        if (d / name).is_file():
            (d / name).unlink()
            n += 1
    meta = brand_assets.read_meta(d)
    if meta.get("cards"):
        meta["cards"] = {}
        brand_assets.write_meta(d, meta)
    return n
