"""Unit tests of the validators' building blocks (small synthetic fixtures)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.validate import DEFAULT_VALIDATE, RULES, run_validation
from src.validate import loop as vloop
from src.validate.core import AREA_PREFIX, Finding, runs, score
from src.validate.pack import grounded, parse_chapters
from src.validate.script import clean_script, heard_tokens, num_words, tokens
from src.validate.visual import (
    caption_band,
    contrast_ratio,
    dhash,
    frame_edge_text,
    hamming,
    letterbox_bars,
    png_contrast,
    ring_cut,
)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def test_rule_ids_are_stable_and_complete() -> None:
    assert len(RULES) >= 70
    for rid, r in RULES.items():
        assert rid[:3] in AREA_PREFIX.values() and rid[3] == "-" and rid[4:].isdigit()
        assert r.sev in ("error", "warn", "info") and r.hint and r.what
    assert {r.area for r in RULES.values()} == set(AREA_PREFIX)


def test_default_thresholds_come_from_config() -> None:
    assert DEFAULT_VALIDATE["title_max"] == 60
    assert DEFAULT_VALIDATE["pace_profile"]["default"]["max"] > DEFAULT_VALIDATE["pace_profile"]["default"]["min"]


def test_number_words_and_tokens() -> None:
    assert num_words("1990") == ["nineteen", "ninety"]
    assert num_words("2.2") == ["two", "point", "two"]
    assert num_words("353") == ["three", "hundred", "fifty", "three"]
    assert tokens("M100 is 1.3mm; kilometres") == ["m", "one", "hundred", "is", "one", "point", "three",
                                                   "mm", "kilometers"]
    assert clean_script("# Title\n[pause] Hello **world**\n> note") == "Hello world"


def test_whisper_split_decimal_is_rejoined() -> None:
    words = [{"word": " ground", "start": 0, "end": 1}, {"word": " 2", "start": 1, "end": 1.2},
             {"word": ".2", "start": 1.2, "end": 1.5}, {"word": " micrometers", "start": 1.5, "end": 2}]
    toks, _ = heard_tokens(words)
    assert toks == ["ground", "two", "point", "two", "micrometers"]


def test_runs() -> None:
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert runs(np.array([], bool)) == []


def test_chapters_parse_and_grounding() -> None:
    ch = parse_chapters("x\n0:00 Intro\n1:05 Mid part\n1:02:03 Long\n")
    assert ch == [(0, "Intro"), (65, "Mid part"), (3723, "Long")]
    script = tokens("Five spacewalks in eleven days. A ground two point two micrometres too flat.")
    assert grounded("A 5-Day Telescope Fix", script) == ["5 day"]
    assert grounded("2.2 Micrometres Too Flat", script) == []
    assert grounded("2.2 µm Off", script) == []
    assert grounded("Five Spacewalks", script) == []


def test_contrast_ratio_wcag() -> None:
    assert abs(contrast_ratio(1.0, 0.0) - 21.0) < 1e-6
    assert contrast_ratio(0.5, 0.5) == 1.0


def _card(fg, bg, x=20, size=(400, 80)) -> Image.Image:
    im = Image.new("RGBA", size, bg + (255,))
    ImageDraw.Draw(im).text((x, 40), "SERVO ARM", font=ImageFont.truetype(FONT, 44), fill=fg + (255,),
                            anchor="lm")
    return im


def test_png_contrast_and_ring(tmp_path) -> None:
    good, bad = tmp_path / "g.png", tmp_path / "b.png"
    _card((255, 255, 255), (10, 10, 30)).save(good)
    _card((135, 135, 135), (120, 120, 120)).save(bad)
    assert png_contrast(good) > 10
    assert png_contrast(bad) < 2
    assert ring_cut(_card((255, 255, 255), (10, 10, 30))) == []
    assert "left" in ring_cut(_card((255, 255, 255), (10, 10, 30), x=-22))


def test_frame_edge_text_letterbox_caption() -> None:
    g = np.full((360, 640), 20, np.uint8)
    assert frame_edge_text(g) == []
    im = Image.fromarray(g)
    ImageDraw.Draw(im).text((630, 180), "CUT OFF TEXT HERE", font=ImageFont.truetype(FONT, 60), fill=255)
    ImageDraw.Draw(im).text((-10, 100), "CUT OFF TEXT HERE", font=ImageFont.truetype(FONT, 60), fill=255)
    assert frame_edge_text(np.asarray(im))
    lb = np.full((360, 640), 120, np.uint8)
    lb[:50], lb[-50:] = 0, 0
    assert "black bars" in letterbox_bars(lb, 0.06)
    assert letterbox_bars(np.full((360, 640), 120, np.uint8), 0.06) is None
    cap = Image.fromarray(np.full((360, 640), 30, np.uint8))
    ImageDraw.Draw(cap).text((40, 310), "subtitle text burned in here", font=ImageFont.truetype(FONT, 26), fill=255)
    assert caption_band(np.asarray(cap))
    assert not caption_band(np.full((360, 640), 30, np.uint8))


def test_perceptual_hash_distinguishes_pictures() -> None:
    a = Image.new("L", (64, 64))
    ImageDraw.Draw(a).rectangle([0, 0, 32, 64], fill=255)
    b = Image.new("L", (64, 64))
    ImageDraw.Draw(b).rectangle([0, 32, 64, 64], fill=255)
    assert hamming(dhash(a), dhash(a.copy())) == 0
    assert hamming(dhash(a), dhash(b)) >= 8


def test_score_and_fixable_policy() -> None:
    err = Finding("EDT-003", "error", "m", "edit", {}, "h", {"action": "set_transition", "beat": 1})
    warn_adv = Finding("CNT-001", "warn", "m", "content", {}, "h", {"action": "replace_asset", "beat": 1})
    warn_rep = Finding("EDT-006", "warn", "m", "edit", {}, "h", {"action": "replace_asset", "beat": 2})
    warn_pol = Finding("EDT-002", "warn", "m", "edit", {}, "h", {"action": "polish"})
    man = Finding("SCR-004", "error", "m", "script", {}, "h", None, manual=True)
    aud = Finding("AUD-007", "error", "m", "audio", {}, "h", {"action": "audio"})
    assert score([err, warn_adv, man]) == 22
    assert vloop.fixable(err, False) and vloop.fixable(warn_rep, False) and vloop.fixable(warn_pol, False)
    assert not vloop.fixable(warn_adv, False)       # subjective swaps stay advisory
    assert not vloop.fixable(man, False)            # manual items never become actions
    assert vloop.fixable(aud, False) and not vloop.fixable(aud, True)
    acts = vloop.collect([warn_pol, err, warn_rep, man], False)
    assert [a["action"] for a in acts] == ["polish", "set_transition", "replace_asset"]


def test_missing_episode_files_are_skips_not_crashes(tmp_path) -> None:
    ep = tmp_path / "empty"
    (ep / "work").mkdir(parents=True)
    rep = run_validation(ep, {"package": {"enabled": True}})
    assert any(f.id == "TEC-014" for f in rep.findings)
    assert rep.skipped
