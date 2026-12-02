"""Always-strong thumbnail headline: a bland LLM headline (a greeting or just the channel name)
is replaced by the best ranked title, which already carries a hook. A headline with real substance
is left alone. This stops the empty 'Welcome to <channel>' thumbnails."""

from __future__ import annotations

from src.package import headline_from_title, strong_headline, weak_headline

BRAND = {"name": "Psycho Astronaut"}
RANKED = [{"title": "The Pipeline That Crashes Every Time", "score": 89},
          {"title": "How a Local Pipeline Edits a Video", "score": 82}]


def test_weak_headline_flags_greetings_and_the_channel_name() -> None:
    assert weak_headline([], BRAND)
    assert weak_headline(["Welcome to Psycho Astronaut"], BRAND)   # greeting + channel name
    assert weak_headline(["Psycho Astronaut"], BRAND)             # just the channel name
    assert not weak_headline(["The Mirror That Was", "Perfectly Wrong"], BRAND)  # real hook


def test_headline_from_title_is_punchy_upper_without_article() -> None:
    assert headline_from_title("The Pipeline That Crashes Every Time") == ["PIPELINE THAT CRASHES EVERY TIME"]
    # a long two-part title keeps the clause with the most tension
    out = headline_from_title("Everyone trusted the test — the mirror was wrong")
    assert out == ["THE MIRROR WAS WRONG"]


def test_strong_headline_borrows_the_best_title_only_when_weak() -> None:
    assert strong_headline(["Welcome to Psycho Astronaut"], RANKED, BRAND) == \
        ["PIPELINE THAT CRASHES EVERY TIME"]                       # weak -> best title
    good = ["The Mirror That Was", "Perfectly Wrong"]
    assert strong_headline(good, RANKED, BRAND) == good           # strong -> kept as-is
