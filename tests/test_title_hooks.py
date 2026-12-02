"""YouTube-hook title tone (brand title_style.youtube_hooks): a curiosity-gap opener or named
stakes counts as attention, so a punchy honest hook ranks instead of being scored down for lacking
the dry 'antithesis' tension. The flag is opt-in, so dry brands are unaffected."""

from __future__ import annotations

from src.package import score_title

SCRIPT = ("NASA's Hubble telescope launched with a primary mirror ground 2.2 micrometers too flat; "
          "the flaw blinded it and its first photos came back blurry until a repair mission.")


def test_hook_title_ranks_higher_when_the_brand_opts_in() -> None:
    t = "How One Tiny Flaw Blinded Hubble"
    off = score_title(t, SCRIPT, {}, 0)
    on = score_title(t, SCRIPT, {"youtube_hooks": True}, 0)
    assert on["score"] > off["score"]                      # the hook now pays off
    assert "flat tone (no tension)" not in on["notes"]     # not punished for being punchy


def test_stakes_title_gets_tone_credit() -> None:
    t = "NASA Launched a $1.5B Telescope That Couldn't See"
    off = score_title(t, SCRIPT, {}, 0)
    on = score_title(t, SCRIPT, {"youtube_hooks": True}, 0)
    assert on["criteria"]["tone"] >= off["criteria"]["tone"] and on["score"] >= off["score"]


def test_flag_is_opt_in_so_dry_brands_are_unaffected() -> None:
    """An antithesis title scores well with no flag, and the flag never lowers a title's score."""
    t = "The Test Was Perfect. The Mirror Was Wrong."
    dry = score_title(t, SCRIPT, {}, 0)
    assert dry["criteria"]["curiosity"] == 100 and dry["criteria"]["tone"] == 100  # antithesis wins
    assert score_title(t, SCRIPT, {"youtube_hooks": True}, 0)["score"] >= dry["score"]  # never lower
