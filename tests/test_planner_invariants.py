"""Planner final-pass invariants: a kept cutout always keeps a background (no empty source ->
grid), and the same diagram is not shown twice within a few beats (stuck-slide look).

Regressions from ep-hubble: beat 36 (cutout_callout, overlay set, source_id '' -> grid) and
beats 17/21 (the same null-corrector diagram shown fullscreen four beats apart)."""

from __future__ import annotations

from types import SimpleNamespace

from src import semantic_planner as sp
from src.schemas import VisualTemplate


def beat(i: int, tmpl: VisualTemplate = VisualTemplate.FULLSCREEN_CLIP,
         source_id: str = "", overlay: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=i, visual_template=tmpl, source_id=source_id, overlay_asset=overlay,
                           callout_text="x", media_start=1.0, media_end=2.0)


def hit(aid: str, score: float = 0.5, rank: float = 0.5) -> SimpleNamespace:
    return SimpleNamespace(asset_id=aid, score=score, rank=rank)


def ctx(types: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(assets_by_id={k: {"asset_type": v} for k, v in types.items()})


# --------------------------------------------------------------------------- cutout background

def test_ensure_cutout_bg_fills_empty_source() -> None:
    b = beat(1, VisualTemplate.CUTOUT_CALLOUT, source_id="", overlay="subj")
    assert sp._ensure_cutout_bg(b) is True
    assert b.source_id == "subj" and b.media_start is None and b.media_end is None


def test_ensure_cutout_bg_keeps_existing_background() -> None:
    b = beat(1, VisualTemplate.CUTOUT_CALLOUT, source_id="bg", overlay="subj")
    assert sp._ensure_cutout_bg(b) is False and b.source_id == "bg"


def test_ensure_cutout_bg_ignores_non_cutout() -> None:
    b = beat(1, VisualTemplate.FULLSCREEN_CLIP, source_id="", overlay="subj")
    assert sp._ensure_cutout_bg(b) is False and b.source_id == ""


# --------------------------------------------------------------------------- diagram spacing

def test_space_out_repeated_diagram_converts_to_footage() -> None:
    beats = [beat(0, source_id="D1"), beat(1, source_id="D1")]  # same diagram, 1 beat apart

    def search(bid, types, excl):
        return [] if "schematic" in types else [hit("clip1", 0.6)]  # no alt diagram, footage ok

    changed = sp._space_out_diagrams(beats, ctx({"D1": "schematic", "clip1": "image"}),
                                     search, min_score=0.1, fit=lambda h, b: None, gap=4)
    assert changed == 1
    assert beats[1].visual_template == VisualTemplate.FULLSCREEN_CLIP
    assert beats[1].source_id == "clip1" and beats[1].overlay_asset is None
    assert beats[0].source_id == "D1"  # the first occurrence stays


def test_space_out_prefers_alternative_diagram(monkeypatch) -> None:
    monkeypatch.setattr(sp, "split_legible", lambda a: True)
    beats = [beat(0, source_id="D1"), beat(1, source_id="D1")]

    def search(bid, types, excl):
        return [hit("D1"), hit("D2", 0.6)] if "schematic" in types else []

    changed = sp._space_out_diagrams(beats, ctx({"D1": "schematic", "D2": "schematic"}),
                                     search, 0.1, lambda h, b: None, gap=4)
    assert changed == 1 and beats[1].source_id == "D2"  # swapped to a different diagram, not footage


def test_space_out_leaves_far_apart_repeats() -> None:
    beats = [beat(i, source_id=("D1" if i in (0, 6) else "clipX")) for i in range(7)]

    changed = sp._space_out_diagrams(beats, ctx({"D1": "schematic", "clipX": "image"}),
                                     lambda *a: [], 0.1, lambda h, b: None, gap=4)
    assert changed == 0 and beats[6].source_id == "D1"  # 6 beats apart is fine
