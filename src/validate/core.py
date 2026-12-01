"""Validation core: Finding, rule registry, lazy episode context, ffmpeg helpers."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SEV_ORDER = {"error": 0, "warn": 1, "info": 2}
AREAS = ["technical", "audio", "script", "edit", "visual", "content", "package"]
AREA_PREFIX = {"technical": "TEC", "audio": "AUD", "script": "SCR", "edit": "EDT",
               "visual": "VIS", "content": "CNT", "package": "PKG"}


@dataclass(frozen=True)
class Rule:
    id: str
    sev: str
    what: str
    threshold: str
    hint: str
    action: str = "manual"      # default fix_action name, "manual" when only a human can fix it

    @property
    def area(self) -> str:
        return next(a for a, p in AREA_PREFIX.items() if self.id.startswith(p))


RULES: dict[str, Rule] = {}


def rule(id: str, sev: str, what: str, threshold: str, hint: str, action: str = "manual") -> None:
    RULES[id] = Rule(id, sev, what, threshold, hint, action)


@dataclass
class Finding:
    id: str
    severity: str
    message: str
    area: str
    evidence: dict[str, Any] = field(default_factory=dict)
    hint: str = ""
    fix_action: dict[str, Any] | None = None
    manual: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "area": self.area, "severity": self.severity, "message": self.message,
                "evidence": self.evidence, "hint": self.hint, "fix_action": self.fix_action,
                "manual": self.manual}


def score(findings: list[Finding]) -> float:
    return sum({"error": 10.0, "warn": 2.0, "info": 0.0}[f.severity] for f in findings)


def fmt_t(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


class Ctx:
    """Everything a validator may need; files load lazily and are cached."""

    def __init__(self, ep: Path, cfg: dict[str, Any], video: Path | None = None,
                 vlm: bool = False) -> None:
        from src.common import deep_merge
        from src.validate import DEFAULT_VALIDATE

        self.ep, self.work, self.out = ep, ep / "work", ep / "out"
        self.cfg = cfg
        self.v: dict[str, Any] = deep_merge(DEFAULT_VALIDATE, cfg.get("validate") or {})
        self.video = video or self.out / "final_cut.mp4"
        self.vlm = vlm
        self.findings: list[Finding] = []
        self.skipped: list[str] = []
        self._c: dict[str, Any] = {}

    # ----- emit
    def emit(self, rid: str, message: str, *, sev: str | None = None,
             beat: int | None = None, t: float | None = None, fix: dict[str, Any] | None = None,
             manual: bool | None = None, **evidence: Any) -> Finding:
        r = RULES[rid]
        ev: dict[str, Any] = dict(evidence)
        if beat is not None:
            ev["beat"] = beat
        if t is not None:
            ev["time"] = round(float(t), 2)
        if fix is None and r.action != "manual":
            fix = {"action": r.action}
            if beat is not None and r.action in {"set_transition", "replace_asset", "trim", "set_crop"}:
                fix["beat"] = beat
            if r.action == "set_transition":
                fix["value"] = "none"
        is_manual = (fix is None) if manual is None else manual
        if is_manual:
            fix = None
        f = Finding(rid, sev or r.sev, message, r.area, ev, r.hint, fix, is_manual)
        self.findings.append(f)
        return f

    def skip(self, why: str) -> None:
        self.skipped.append(why)

    def cached(self, key: str, fn: Any) -> Any:
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    # ----- data
    def _rj(self, path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    @property
    def plan(self) -> dict[str, Any]:
        return self.cached("plan", lambda: self._rj(self.work / "scene_plan.json") or {})

    @property
    def beats(self) -> list[dict[str, Any]]:
        return self.plan.get("beats") or []

    @property
    def transcript(self) -> dict[str, Any]:
        return self.cached("tr", lambda: self._rj(self.work / "transcript.json") or {})

    @property
    def words(self) -> list[dict[str, Any]]:
        return [w for s in self.transcript.get("segments", []) for w in (s.get("words") or [])]

    @property
    def assets(self) -> dict[str, dict[str, Any]]:
        def load() -> dict[str, dict[str, Any]]:
            d = self._rj(self.work / "local_assets.json") or {}
            return {a["id"]: a for a in (d.get("assets", []) if isinstance(d, dict) else d)}
        return self.cached("assets", load)

    @property
    def qa(self) -> dict[str, Any]:
        return self.cached("qa", lambda: self._rj(self.out / "qa_report.json") or {})

    @property
    def music(self) -> dict[str, Any]:
        return self.cached("music", lambda: self._rj(self.work / "music.json") or {})

    @property
    def lead(self) -> float:
        """Intro-card length: work/music.json knows it; else inferred from the final length."""
        if self.music.get("lead") is not None:
            return float(self.music["lead"])
        diff = self.video_dur - self.plan_total if self.video.is_file() else 0.0
        if diff >= 2.0:
            return float((self.cfg.get("render") or {}).get("intro_seconds", 3.0))
        return 0.0

    @property
    def plan_total(self) -> float:
        b = self.beats
        return float(b[-1]["end_time"]) if b else 0.0

    @property
    def video_dur(self) -> float:
        from src.common import probe_duration
        return self.cached("vdur", lambda: probe_duration(self.video) or 0.0)

    @property
    def tail(self) -> float:
        return max(self.video_dur - self.lead - self.plan_total, 0.0)

    def final_t(self, plan_t: float) -> float:
        return plan_t + self.lead

    def beat_at(self, final_time: float) -> int | None:
        t = final_time - self.lead
        for b in self.beats:
            if b["start_time"] - 1e-6 <= t < b["end_time"]:
                return int(b["id"])
        return None

    def speech(self, b: dict[str, Any], pad: float = 0.0) -> str:
        return " ".join(w["word"].strip() for w in self.words
                        if b["start_time"] - pad <= (w["start"] + w["end"]) / 2 < b["end_time"] + pad)

    @property
    def voice(self) -> Path:
        from src.common import voice_path
        return voice_path(self.ep)

    @property
    def script_text(self) -> str:
        for n in ("script.md", "script.txt", "script_gravacao.md", "script_leitura.txt"):
            p = self.ep / "raw" / n
            if p.is_file():
                return p.read_text(encoding="utf-8", errors="ignore")
        return ""

    @property
    def static_spans(self) -> list[tuple[float, float]]:
        out = []
        for b in self.beats:
            a = self.assets.get(b.get("source_id") or "") or {}
            ov = self.assets.get(b.get("overlay_asset") or "") or {}
            if b.get("visual_template") == "split_schematic" or b.get("hold_diagram") \
                    or "schematic" in (a.get("asset_type"), ov.get("asset_type")):
                out.append((self.final_t(b["start_time"]), self.final_t(b["end_time"])))
        return out

    # ----- ffmpeg-derived (cached)
    @property
    def probe(self) -> dict[str, Any]:
        def go() -> dict[str, Any]:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of",
                                "json", str(self.video)], capture_output=True, text=True, check=False)
            try:
                return json.loads(r.stdout)
            except ValueError:
                return {}
        return self.cached("probe", go)

    def stream(self, kind: str) -> dict[str, Any] | None:
        return next((s for s in self.probe.get("streams", []) if s.get("codec_type") == kind), None)

    @property
    def tiny(self) -> np.ndarray:
        """Every frame as 32x18 gray (N,18,32) uint8."""
        return self.cached("tiny", lambda: tiny_frames(self.video))

    @property
    def fps(self) -> float:
        s = self.stream("video") or {}
        try:
            a, b = s.get("r_frame_rate", "30/1").split("/")
            return float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            return 30.0

    def pcm(self, path: Path | None = None, sr: int = 16000) -> np.ndarray:
        p = path or self.video
        return self.cached(f"pcm:{p}:{sr}", lambda: decode_audio(p, sr))


def tiny_frames(video: Path, w: int = 32, h: int = 18) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf",
                        f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"],
                       capture_output=True, check=False)
    a = np.frombuffer(r.stdout, np.uint8)
    n = a.size // (w * h)
    return a[: n * w * h].reshape(n, h, w) if n else np.zeros((0, h, w), np.uint8)


def decode_audio(path: Path, sr: int = 16000) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True, check=False)
    return np.frombuffer(r.stdout, np.float32).copy()


def frame_at(video: Path, t: float, out: Path, width: int = 960) -> Path | None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t, 0):.3f}", "-i", str(video),
                    "-frames:v", "1", "-vf", f"scale={width}:-2", str(out)], check=False,
                   capture_output=True)
    return out if out.is_file() and out.stat().st_size > 0 else None


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is True."""
    if not mask.size:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist(), strict=True))


_NUM = re.compile(r"\d+(?:[.,]\d+)?")
