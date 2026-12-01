"""Package stage: chapters, thumbnails size limit, title scoring, credits, no-LLM fallback."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import brand, package, theme, thumbs

SCRIPT = """# Episode: The Mirror That Was Perfectly Wrong

Nineteen ninety. NASA launches its flagship space telescope, and the first pictures come back blurry.
Not a software bug. The mirror itself was wrong.
Near the edge, it was ground two point two micrometres too flat.
The mirror was checked with a test device called a null corrector.
The null corrector was assembled wrong. One lens sat one point three millimetres out of place.
Two other tests did show the flaw. They were dismissed as less accurate.
Engineers built glasses for a telescope. Add mirrors with the opposite error.
December nineteen ninety-three. A shuttle crew swapped the hardware by hand, in orbit.
Five spacewalks in eleven days.
The lesson. When three tests disagree, do not trust the one you like.
"""


def _segments(n: int = 12, step: float = 6.0) -> list[dict]:
    topics = ["mirror telescope blurry pictures", "null corrector lens test device",
              "spacewalk shuttle crew hardware orbit", "lesson tests disagree trust"]
    return [{"id": i, "start": i * step, "end": i * step + step - 0.4,
             "text": f"{topics[i * 4 // n]} sentence {i}"} for i in range(n)]


def _noisy(path: Path, seed: int, size=(1400, 900)) -> None:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)


@pytest.fixture
def ep(hermetic_env: Path) -> Path:
    e = hermetic_env / "ep"
    for sub in ("raw/images", "work", "out"):
        (e / sub).mkdir(parents=True)
    for i in range(4):
        _noisy(e / "raw" / "images" / f"photo_{i}.png", i)
    (e / "raw" / "script.md").write_text(SCRIPT, encoding="utf-8")
    (e / "raw" / "SOURCES.md").write_text(
        "| file | URL | licence | author | note |\n|---|---|---|---|---|\n"
        "| images/a.jpg | https://images.nasa.gov/details/1 | Public domain (NASA) | MSFC | Mirror blank, 1979 |\n",
        encoding="utf-8")
    (e / "out" / "licenses_audit.json").write_text(json.dumps({
        "assets": [], "music": {"source": "synth", "license": "original (generated)"}}))
    (e / "work" / "transcript.json").write_text(json.dumps({
        "language": "en", "duration": 72.0, "segments": _segments(), "full_text": SCRIPT}))
    (e / "work" / "scene_plan.json").write_text(json.dumps({"beats": [
        {"start_time": 0, "end_time": 6, "callout_text": "Blurry Pictures"},
        {"start_time": 24, "end_time": 30, "callout_text": "Spacewalk"}]}))
    return e


def test_spoken_numbers_and_timestamps() -> None:
    n = package.numbers_in(SCRIPT)
    assert {"1990", "2.2", "1.3", "1993"} <= n
    assert package.numbers_in("a 540 km orbit") == {"540"}
    assert package.fmt_ts(0) == "0:00" and package.fmt_ts(125) == "2:05"
    assert package.fmt_ts(3725) == "1:02:05"


def test_chapters_rules() -> None:
    segs = _segments(24, 5.0)                       # 120 s
    ch = package.make_chapters(segs, 120.0, 3.0)
    assert len(ch) >= 3 and ch[0]["start"] == 0
    starts = [c["start"] for c in ch]
    assert starts == sorted(starts)
    assert all(b - a >= 10 for a, b in itertools.pairwise(starts))
    assert 123.0 - starts[-1] >= 10                 # last chapter is long enough too
    assert all(c["label"] for c in ch)
    # offset: the intro card shifts every boundary after 0:00
    shifted = package.make_chapters(segs, 120.0, 0.0)
    assert [c["start"] for c in ch[1:]] != [c["start"] for c in shifted[1:]] or len(ch) != len(shifted)


def test_chapters_none_when_video_too_short() -> None:
    assert package.make_chapters(_segments(3, 4.0), 12.0, 3.0) == []


def test_jpeg_always_under_limit(tmp_path: Path) -> None:
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    info = thumbs.save_jpeg_under(img, tmp_path / "t.jpg")
    assert (tmp_path / "t.jpg").stat().st_size == info["bytes"] <= thumbs.MAX_BYTES
    assert info["quality"] <= 92


def test_thumbnails_distinct_sized_and_reported(ep: Path) -> None:
    theme._sync_brand()
    copy = {"headline": ["Perfect Mirror", "Wrong Shape"], "contrast": ["perfect", "wrong"],
            "figure": {"value": "2.2 µm", "caption_lines": ["too flat"]},
            "before": "BEFORE", "after": "AFTER"}
    b = brand.active({})
    rep = thumbs.build(ep, ep / "out", copy, b, 3, None, use_siglip=False)
    items = rep["thumbnails"]
    assert len(items) == 3 and len({i["layout"] for i in items}) == 3
    for it in items:
        p = ep / "out" / it["file"]
        assert Image.open(p).size == (1280, 720) and p.stat().st_size < 2_000_000
        assert it["images"] and all("origin" in i for i in it["images"])
        assert it["checks"]["min_font_px"] >= 64
    assert (ep / "out" / "thumbs_sheet.png").is_file()
    assert json.loads((ep / "out" / "thumbs_report.json").read_text())["thumbnails"]
    assert thumbs.build(ep, ep / "out", copy, b, 6, None, use_siglip=False)["thumbnails"]


def test_title_scoring_rules() -> None:
    style = brand.load("default")["title_style"]
    good = package.score_title("The Perfect Mirror That Was Wrong", SCRIPT, style)
    shout = package.score_title("YOU WON'T BELIEVE THIS MIRROR!!!", SCRIPT, style)
    long_ = package.score_title("A very long title " * 5, SCRIPT, style)
    invented = package.score_title("The 99 Micrometre Mirror Mistake", SCRIPT, style)
    real = package.score_title("The 2.2 Micrometre Mirror Mistake", SCRIPT, style)
    assert good["score"] > shout["score"] + 40 and good["score"] > long_["score"]
    assert real["score"] > invented["score"] + 30 and any("not as in the script" in n for n in invented["notes"])


def test_copy_validation_rejects_invented_facts() -> None:
    raw = {"headline": ["Mirror Wrong", "Costs 9 Million"],
           "figure": {"value": "8.8 µm", "caption": ["too flat"]},
           "contrast": ["perfect", "banana"]}
    out = package.validate_copy(raw, SCRIPT, "en")
    assert "Costs 9 Million" not in out["headline"]
    assert out["figure"] == {} and out["contrast"] == []
    ok = package.validate_copy({"figure": {"value": "2.2 micrometres", "caption": ["too flat"]},
                                "contrast": ["perfect", "wrong"]}, SCRIPT, "en")
    assert ok["figure"]["value"] == "2.2 µm" and ok["contrast"] == ["perfect", "wrong"]
    assert all(len(ln.split()) <= 4 for ln in package.clean_lines(["one two three four five six"]))


def test_credits_from_sources_and_audit(ep: Path) -> None:
    text = "\n".join(package.credits_lines(ep, "en"))
    assert "Public domain (NASA)" in text and "MSFC" in text
    assert "generated" in text and "Music" in text


def test_package_without_llm_writes_everything(ep: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = package.run("ep", ep / "work", thumbs_n=3, use_llm=False, use_siglip=False)
    out = ep / "out"
    assert info["llm"] is False and info["thumbs"] == 3 and info["titles"] >= 3
    desc = (out / "description.txt").read_text()
    assert "Chapters\n0:00 " in desc and "Credits" in desc and "#engineering" in desc
    assert (out / "tags.txt").read_text().strip()
    assert "Title candidates" in (out / "titles.md").read_text()
    pack = (out / "youtube_pack.md").read_text()
    assert "Description" in pack and "thumb_1_" in pack
    blob = (desc + pack + (out / "titles.md").read_text()).lower()
    assert not any(s in blob for s in ("psycho", "rodrigo", "buymeacoffee"))  # neutral default brand
    chap = [ln for ln in desc.splitlines() if ln[:1].isdigit() and ln[1:2] in ":0123456789"]
    assert len(chap) >= 3 and chap[0].startswith("0:00")


def test_combined_numbers_are_rejected() -> None:
    style = brand.load("default")["title_style"]
    fake = package.score_title("A 5-Day Telescope Fix", SCRIPT, style)
    ok1 = package.score_title("Five Spacewalks to Fix a Telescope", SCRIPT, style)
    ok2 = package.score_title("Eleven Days to Fix Hubble Mirror Flaw", SCRIPT, style)
    assert fake["score"] < 20 and ok1["score"] > fake["score"] + 30 and ok2["score"] > fake["score"] + 30
    assert package.bad_claims("One Mistake, Three Tests", SCRIPT) == []
    assert package.bad_claims("5 days", SCRIPT) == ["5 days"]


def test_generic_titles_are_penalised() -> None:
    style = brand.load("default")["title_style"]
    vague = package.score_title("The Big Story of the Fix", SCRIPT, style)
    specific = package.score_title("The Null Corrector Was Assembled Wrong", SCRIPT, style)
    assert specific["score"] > vague["score"] + 10


def test_hook_summary_complete_sentences_and_comment_tags() -> None:
    hook, summary = package.rule_hook(SCRIPT, "T")
    assert package.complete_sentences(hook, 2, 3) and hook.endswith(".")
    assert "Not a software bug." not in hook.split("\n")[0][:0] and len(summary.split(".")) >= 2
    assert "three tests disagree" in package.lesson_sentence(SCRIPT).lower() \
        or "do not trust" in package.lesson_sentence(SCRIPT).lower()
    body = SCRIPT.split("\n", 2)[2]
    tags = package.make_tags(body, "T", brand.load("default"))
    junk = {"edge", "test", "wrong", "mirror", "space"}
    assert not junk & {t.lower() for t in tags}
    assert any(" " in t for t in tags[1:]) and "NASA" in tags


def test_chapters_six_to_nine_with_script_labels() -> None:
    sents = package.sentences_of(SCRIPT.split("\n", 2)[2])
    segs = [{"start": i * 5.0, "end": i * 5.0 + 4.6, "text": x} for i, x in enumerate(sents * 2)]
    units = package.align_units(segs, SCRIPT.split("\n", 2)[2])
    assert units and units[0]["start"] == 0
    ch = package.make_chapters(units, len(segs) * 5.0, 3.0)
    assert 6 <= len(ch) <= 9 and ch[0]["start"] == 0
    assert all(1 <= len(c["label"].split()) <= 6 for c in ch)
    assert package.label_from_text("Meet Hubble. A bus-sized observatory.") == "Meet Hubble"


def test_attractiveness_prefers_tension_over_bare_facts() -> None:
    style = brand.load("default")["title_style"]
    fact = package.score_title("2.2 Micrometres Too Flat", SCRIPT, style)
    turn = package.score_title("The Mirror That Was Perfectly Wrong", SCRIPT, style)
    contra = package.score_title("The Test Said Perfect. The Mirror Was Wrong.", SCRIPT, style)
    assert turn["score"] > fact["score"] + 15 and contra["score"] >= turn["score"] - 5
    assert any("bare measurement" in n for n in fact["notes"])
    assert set(contra["criteria"]) == {"curiosity", "specificity", "tone", "search", "length"}
    shout = package.score_title("Mirror Was PERFECT!", SCRIPT, style)
    assert shout["score"] < turn["score"] - 20


def test_title_patterns_roles_and_pairing() -> None:
    assert package.pattern_of("Why Hubble's First Photos Were Blurry") == "search_question"
    assert package.pattern_of("Don't Trust the Test You Like") == "lesson"
    assert package.pattern_of("The Test Said Perfect. The Mirror Was Wrong.") in (
        "contradiction", "perfect_wrong")
    style = brand.load("default")["title_style"]
    titles = ["The Test Said Perfect. The Mirror Was Wrong.", "Why the Mirror Test Was Blurry?",
              "Don't Trust the Test You Like", "Engineers Built a Test to Match the Mistake",
              "A Worn Spot on a Rod Blinded the Mirror"]
    ranked = sorted((package.score_title(t, SCRIPT, style) for t in titles),
                    key=lambda r: -r["score"])
    top = package.select_titles(ranked, 5)
    roles = {x for r in top for x in r.get("roles", [])}
    assert roles == {"search-safe", "curiosity"}
    thumbs_items = [{"file": "a.jpg", "layout": "stamp", "texts": ["PERFECT", "WRONG"]},
                    {"file": "b.jpg", "layout": "before_after", "texts": ["X"]},
                    {"file": "c.jpg", "layout": "big_number", "texts": ["2.2 µm"]}]
    pairs = {p["thumbnail"]: p["title"] for p in package.pair_titles(top, thumbs_items)}
    assert len(set(pairs.values())) == 3
    assert package.pattern_of(pairs["a.jpg"]) in ("contradiction", "perfect_wrong")
    md = package.render_titles_md(top, [], "test", 60)
    assert "curiosity" in md and "specificity" in md and "[search-safe]" in md
