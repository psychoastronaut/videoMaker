"""Analog 'post-mortem' thumbnail style: the headline sits in dark ink on a light torn-paper note
over a dark bench, so it stays high-contrast and legible, is deterministic, and skips the terminal
HUD. Guards the brand-look thumbnail the channel uses (thumbnail.style: analog)."""

from __future__ import annotations

from pathlib import Path

from src import theme
from src.thumbs import H, W, block_contrast, layout_analog

BRAND = {"name": "Psycho Astronaut", "colors": {}, "thumbnail": {"style": "analog"}}
COPY = {"headline": ["Ground too flat", "by 2.2 micrometers"],
        "figure": {"value": "2.2 um"}, "contrast": ["WRONG", "RIGHT"]}


def test_analog_thumb_size_layout_and_headline() -> None:
    theme._sync_brand()
    t = layout_analog(None, COPY, BRAND, Path("."), variant=0)
    assert t is not None
    assert t.layout == "analog" and t.image.size == (W, H)
    assert t.blocks and t.blocks[0].lines  # the headline is recorded as a block


def test_analog_headline_is_high_contrast() -> None:
    """Dark ink on light paper: the headline must clear the WCAG legibility bar after finish()."""
    theme._sync_brand()
    t = layout_analog(None, COPY, BRAND, Path("."), variant=0)
    assert t is not None
    assert block_contrast(t.image, t.blocks[0]) >= 4.5


def test_analog_thumb_is_deterministic() -> None:
    theme._sync_brand()
    a = layout_analog(None, COPY, BRAND, Path("."), variant=1)
    b = layout_analog(None, COPY, BRAND, Path("."), variant=1)
    assert a is not None and b is not None
    assert a.image.convert("RGB").tobytes() == b.image.convert("RGB").tobytes()


def test_analog_needs_a_headline() -> None:
    assert layout_analog(None, {"headline": []}, BRAND, Path("."), variant=0) is None


def test_analog_headline_stays_inside_the_frame() -> None:
    """Every variant (photo left/right) keeps the headline block within the 1280x720 safe frame."""
    theme._sync_brand()
    for v in range(4):
        t = layout_analog(None, COPY, BRAND, Path("."), variant=v)
        assert t is not None
        x0, y0, x1, y1 = t.blocks[0].bbox
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, f"variant {v} headline off-frame: {t.blocks[0].bbox}"
