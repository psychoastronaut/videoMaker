"""Optional motion graphics rendered with ManimGX (https://github.com/academa-labs/manimgx).

The pipeline stays usable without ManimGX: when the package is missing (or rendering fails) the
callers keep the static Pillow cards.  The generated scenes are plain Python files rendered by
the ``manimgx`` CLI in a temporary directory, so importing this module never imports or starts
the GPU engine.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src import graphics, theme

DEFAULT_SETTINGS: Mapping[str, Any] = MappingProxyType({
    "enabled": "auto",       # auto = render when ManimGX is importable; false/off = never
    "title_cards": True,     # animate generated fallback cards (MP4 instead of PNG)
    "timeout": 240.0,        # seconds for one card
    "crf": 20.0,
    "preset": "veryfast",
})


def _settings(settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_SETTINGS)
    if settings:
        merged.update(settings)
    return merged


def _command(settings: Mapping[str, Any] | None = None) -> list[str] | None:
    """How to run the ManimGX CLI with the current interpreter, or None when unavailable."""
    cfg = _settings(settings)
    binary = str(cfg.get("binary") or "").strip()
    if binary:
        return [binary]
    local = Path(sys.executable).with_name("manimgx")
    if local.is_file():
        return [str(local)]
    found = shutil.which("manimgx")
    if found:
        return [found]
    if importlib.util.find_spec("manimgx") is not None:
        return [sys.executable, "-c", "from manimgx.cli import main; main()"]
    return None


def available(settings: Mapping[str, Any] | None = None) -> bool:
    """True when a ManimGX CLI can be launched from this process."""
    return _command(settings) is not None


def enabled(settings: Mapping[str, Any] | None = None) -> bool:
    cfg = _settings(settings)
    mode = str(cfg.get("enabled", "auto")).strip().lower()
    if mode in {"off", "false", "no", "0", "never", "disabled"}:
        return False
    return available(cfg)


def title_cards_enabled(settings: Mapping[str, Any] | None = None) -> bool:
    cfg = _settings(settings)
    return bool(cfg.get("title_cards", True)) and enabled(cfg)


def _hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _display_lines(text: str) -> str:
    words = (graphics.display_case((text or "").strip()) or "Key Point").upper().split()[:6]
    if len(words) <= 2:
        return " ".join(words)
    mid = len(words) // 2 + 1
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def _accent_span(text: str) -> tuple[str, str]:
    """The last word and the ``[a:b]`` key that selects only its final occurrence."""
    last = text.split()[-1] if text.split() else ""
    if not last:
        return "", ""
    start = text.rfind(last)
    return last, f"[{start}:{start + len(last)}]"


def _literal(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def title_scene_source(text: str, style: str = "normal", seconds: float = 4.0,
                       width: int = 1920, height: int = 1080, fps: int = 30) -> str:
    """Python source for a ManimGX scene: brand-coloured animated title card."""
    title_text = _display_lines(text)
    _, accent_span = _accent_span(title_text)
    accent = _hex(graphics.accent_for(style))
    bg = _hex(theme.bg())
    rule = _hex(theme.RULE)
    mint = _hex(theme.MINT)
    tag = f"[{theme.tag_for(style)}] SIGNAL LOCKED"

    intro = min(0.4, max(seconds * 0.12, 0.05))
    write = min(1.0, max(seconds * 0.36, 0.15))
    tag_t = min(0.35, max(seconds * 0.10, 0.05))
    hold = max(seconds - intro - write - tag_t, 0.1)
    accent_map = f"{{{_literal(accent_span)}: {_literal(accent)}}}" if accent_span else "{}"

    return f'''import manimgx as m

m.config.pixel_width, m.config.pixel_height = {int(width)}, {int(height)}
m.config.frame_rate = {int(fps)}
m.config.background_color = {_literal(bg)}


class MotionCard(m.Scene):
    def construct(self) -> None:
        fw, fh = m.config.frame_width, m.config.frame_height
        frame = fw / 2 - 0.55, fh / 2 - 0.55

        corners = m.VGroup()
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * frame[0], sy * frame[1]
                corners.add(m.Line([cx, cy, 0], [cx - sx * 0.55, cy, 0],
                                   color={_literal(accent)}, stroke_width=4))
                corners.add(m.Line([cx, cy, 0], [cx, cy - sy * 0.55, 0],
                                   color={_literal(accent)}, stroke_width=4))
        rule = m.Line([-frame[0], frame[1], 0], [frame[0], frame[1], 0],
                      color={_literal(rule)}, stroke_width=2)

        bar = m.Rectangle(width=0.16, height=min(2.6, fh * 0.42),
                          color={_literal(accent)}, fill_opacity=1, stroke_width=0)
        bar.move_to([-fw / 2 + 1.05, 0, 0])
        title = m.Text({_literal(title_text)}, font="monospace", weight=m.BOLD,
                       font_size=92, color={_literal(mint)}, t2c={accent_map})
        if title.width > fw - 2.6:
            title.scale_to_fit_width(fw - 2.6)
        title.move_to([0.55, 0.05, 0])
        tag = m.Text({_literal(tag)}, font="monospace", font_size=28,
                     color={_literal(accent)})
        tag.next_to(title, m.UP, buff=0.55)
        tag.align_to(title, m.LEFT)

        self.add(rule)
        self.play(m.FadeIn(corners), m.Create(bar), run_time={intro:.3f})
        self.play(m.Write(title), run_time={write:.3f})
        self.play(m.FadeIn(tag, shift=0.18 * m.DOWN), run_time={tag_t:.3f})
        self.wait({hold:.3f})
'''


def render_title_card(output: Path, text: str, style: str = "normal", seconds: float = 4.0,
                      width: int = 1920, height: int = 1080, fps: int = 30,
                      settings: Mapping[str, Any] | None = None) -> str | None:
    """Render an animated title card to ``output``; return an error message, or None on success."""
    cfg = _settings(settings)
    if not enabled(cfg):
        return "ManimGX is not installed"
    cmd = _command(cfg)
    if cmd is None:  # enabled() already checked; kept for type narrowing
        return "ManimGX CLI not found"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = title_scene_source(text, style, seconds, width, height, fps)
    timeout = float(cfg.get("timeout", 240.0))
    error: str | None = None
    with tempfile.TemporaryDirectory(prefix="videomaker-manim-") as tmp:
        scene = Path(tmp) / "title_card.py"
        rendered = Path(tmp) / "card.mp4"
        scene.write_text(source, encoding="utf-8")
        args = [*cmd, "render", str(scene), "MotionCard", "-o", str(rendered),
                "-r", f"{int(width)}x{int(height)}", "--fps", str(int(fps)),
                "--crf", str(cfg.get("crf", 20.0)), "--preset", str(cfg.get("preset", "veryfast"))]
        try:
            proc = subprocess.run(args, cwd=tmp, capture_output=True, text=True,
                                  timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            proc = None
            error = f"ManimGX render failed: {type(e).__name__}: {e}"
        if proc is not None and proc.returncode != 0:
            detail = [line.strip() for line in (proc.stderr or proc.stdout).splitlines()
                      if line.strip()]
            error = (f"ManimGX exited {proc.returncode}"
                     + (f": {detail[-1][:300]}" if detail else ""))
        if error is None and (not rendered.is_file() or rendered.stat().st_size == 0):
            error = "ManimGX produced no video"
        if error is None:  # keep the storyboard/subtitles out of the pipeline cache
            output.unlink(missing_ok=True)
            shutil.move(str(rendered), str(output))
    return error
