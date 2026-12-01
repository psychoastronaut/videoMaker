"""Quality validators (docs/QUALITY.md). ``run_validation`` returns a ``Report``."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.common import DEFAULT_CONFIG_PATH
from src.validate.core import AREAS, RULES, Ctx, Finding, score


def _defaults() -> dict[str, Any]:
    try:
        return (yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}).get("validate") or {}
    except OSError:
        return {}


DEFAULT_VALIDATE: dict[str, Any] = _defaults()


@dataclass
class Report:
    episode: str
    findings: list[Finding] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    areas: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warns(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warn"]

    @property
    def score(self) -> float:
        return score(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {"episode": self.episode, "areas": self.areas, "seconds": round(self.seconds, 1),
                "errors": len(self.errors), "warnings": len(self.warns),
                "infos": sum(f.severity == "info" for f in self.findings), "score": self.score,
                "skipped": self.skipped, "findings": [f.to_dict() for f in self.findings]}


def _modules() -> dict[str, Any]:
    from src.validate import audio, content, edit, pack, script, technical, visual
    return {"technical": technical, "audio": audio, "script": script, "edit": edit,
            "visual": visual, "content": content, "package": pack}


def run_validation(ep: Path, cfg: dict[str, Any], only: list[str] | None = None, *,
                   video: Path | None = None, vlm: bool = False) -> Report:
    """Run the selected areas (default all); a crashing validator becomes a skip note."""
    t0 = time.time()
    mods = _modules()
    areas = [a for a in AREAS if not only or a in only]
    c = Ctx(ep, cfg, video=video, vlm=vlm)
    for a in areas:
        try:
            mods[a].check(c)
        except Exception as e:  # noqa: BLE001 - one broken validator must not hide the others
            c.skip(f"{a}: crashed ({type(e).__name__}: {e})")
    order = {"error": 0, "warn": 1, "info": 2}
    c.findings.sort(key=lambda f: (order[f.severity], f.id, f.evidence.get("time", 0)))
    return Report(ep.name, c.findings, c.skipped, areas, time.time() - t0)


_modules()   # importing the area modules registers every rule id in RULES

__all__ = ["AREAS", "DEFAULT_VALIDATE", "RULES", "Finding", "Report", "run_validation"]
