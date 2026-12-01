"""Brand profiles: neutral default, merge/extends/overrides, env, legacy config compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import brand, branding_sound, theme
from src import stage6_render as r

PERSONAL = ("psycho", "rodrigo", "buymeacoffee", "astronaut")


@pytest.fixture(autouse=True)
def reset_theme():
    yield
    theme._brand_key = None
    theme._sync_brand()


def _profile(tmp_path: Path, **data) -> Path:
    p = tmp_path / "mine.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_default_profile_is_neutral() -> None:
    b = brand.load("default")
    blob = json.dumps(b).lower()
    assert not any(s in blob for s in PERSONAL)
    assert b["name"] == "Your Channel"
    assert all(v == "" for v in b["links"].values())
    assert b["theme"] == "terminal"


def test_default_is_the_fallback_without_config() -> None:
    assert brand.active({})["name"] == "Your Channel"
    assert brand.active({"brand": {"profile": "default"}})["name"] == "Your Channel"


def test_profile_merge_extends_and_inline_overrides(tmp_path: Path) -> None:
    path = _profile(tmp_path, name="Mine", colors={"primary": "#ff0000"},
                    title_style={"rules": ["only mine"]}, links={"website": "https://x.test"})
    b = brand.active({"brand": str(path)})
    assert b["name"] == "Mine" and b["colors"]["primary"] == "#ff0000"
    assert b["colors"]["bg"] == brand.load("default")["colors"]["bg"]     # inherited
    assert b["title_style"]["rules"] == ["only mine"]                      # lists are replaced
    assert b["title_style"]["max_chars"] == 60                             # dicts merge
    assert b["links"]["github"] == ""
    b2 = brand.active({"brand": {"profile": str(path), "handle": "@inline"}})
    assert b2["handle"] == "@inline" and b2["name"] == "Mine"


def test_env_wins_over_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _profile(tmp_path, name="FromEnv")
    monkeypatch.setenv(brand.ENV_BRAND, str(path))
    assert brand.active({"brand": "default"})["name"] == "FromEnv"


def test_missing_profile_falls_back_to_default() -> None:
    b = brand.active({"brand": "does-not-exist"})
    assert b["name"] == "Your Channel" and b["_missing"] == "does-not-exist"
    with pytest.raises(FileNotFoundError):
        brand.load("does-not-exist")


def test_color_parsing_and_helpers() -> None:
    assert brand.to_rgb("#00ff41") == (0, 255, 65)
    assert brand.to_rgb([300, -4, 7]) == (255, 0, 7)
    assert brand.to_rgb("nonsense", (1, 2, 3)) == (1, 2, 3)
    assert brand.host("https://example.com/") == "example.com"
    assert brand.logo_word({"name": "My Chan-nel!"}) == "MY CHANNEL"
    assert brand.tag_text({"thumbnail": {"tag": ""}, "handle": "@h", "name": "N"}) == "@h"


def test_legacy_theme_name_and_old_config_still_work() -> None:
    assert theme.normalize("psycho_terminal") == theme.TERMINAL == "terminal"
    s = r.RenderSettings.from_config({"theme": "psycho_terminal"})      # no brand key at all
    assert s.theme == theme.TERMINAL and s.branding
    assert r.RenderSettings.from_config({"theme": "classic"}).theme == theme.CLASSIC


def test_brand_drives_theme_and_boot_texts(tmp_path: Path, monkeypatch) -> None:
    path = _profile(tmp_path, name="Mine", logo_text="MINE", colors={"primary": [10, 200, 30]},
                    links={"website": "https://mine.test"},
                    boot={"intro": {"subtitle": "HELLO"}, "outro": {"button": ""}})
    monkeypatch.setenv(brand.ENV_BRAND, str(path))
    theme._sync_brand()
    assert theme.GREEN == (10, 200, 30) and theme.LOGO_WORD == "MINE"
    assert theme.INTRO_SUB == "HELLO" and theme.OUTRO_L3 == "// EOF // mine.test"
    assert theme.OUTRO_BUTTON == ""
    theme.boot_frame("intro", 1.0, 320, 180)
    theme.boot_frame("outro", 3.0, 320, 180)


def test_sounds_can_be_turned_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(brand.ENV_BRAND, str(_profile(tmp_path, sounds={"enabled": False})))
    assert float(np.abs(branding_sound.render(1.0, 1.0, 1.0, sr=8000)).max()) == 0.0
    monkeypatch.delenv(brand.ENV_BRAND)
    assert float(np.abs(branding_sound.render(1.0, 1.0, 1.0, sr=8000)).max()) > 0.0


def test_scaffold_writes_brand_line(tmp_path: Path) -> None:
    from src.scaffold import build_config_text

    cfg = yaml.safe_load(build_config_text("ep"))
    assert cfg["theme"] == "terminal" and cfg["brand"] == "default"


# --------------------------------------------------------------------------- boot-card cache


@pytest.fixture
def card_env(tmp_path: Path, monkeypatch):
    import dataclasses

    from src import brand_cards

    monkeypatch.setenv(brand_cards.ENV_CACHE, str(tmp_path / "cache"))
    s = dataclasses.replace(r.RenderSettings(), width=320, height=180, fps=15, codec="libx264",
                            x264_preset="ultrafast", branding=True, intro_seconds=1.0,
                            outro_seconds=1.0)
    return brand_cards, s


def test_cards_rendered_once_then_cached(card_env) -> None:
    bc, s = card_env
    first = bc.get_card("intro", s)
    second = bc.get_card("intro", s)
    assert not first.cached and second.cached and first.video == second.video
    assert first.audio is not None and first.audio.is_file()
    # the cached file is the same for another "episode": nothing depends on it
    assert bc.get_card("outro", s).video.parent == first.video.parent


def test_card_key_depends_on_brand_theme_and_size(card_env, tmp_path: Path, monkeypatch) -> None:
    import dataclasses

    bc, s = card_env
    base = bc.card_key(s)
    assert bc.card_key(dataclasses.replace(s, width=640)) != base
    assert bc.card_key(dataclasses.replace(s, fps=30)) != base
    monkeypatch.setenv(brand.ENV_BRAND, str(_profile(tmp_path, name="Other")))
    assert bc.card_key(s) != base
    assert bc.brand_signature() != bc.brand_signature(brand.load("default"))


def test_sfx_assembled_from_cached_sounds(card_env, tmp_path: Path) -> None:
    import wave

    bc, s = card_env
    a, b = bc.get_card("intro", s), bc.get_card("outro", s)
    out = bc.build_sfx(a, b, 1.0, 2.0, 1.0, tmp_path / "sfx.wav", s.audio_rate)
    assert out is not None
    with wave.open(str(out)) as w:
        assert w.getnframes() == 4 * s.audio_rate


def test_user_video_is_normalized_and_sets_length(card_env, tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from src.common import probe_duration

    bc, s = card_env
    src = tmp_path / "mine.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=red:s=640x360:d=2:r=24", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=2", "-shortest", "-pix_fmt", "yuv420p",
                    str(src)], check=True)
    monkeypatch.setenv(brand.ENV_BRAND, str(_profile(tmp_path, intro_video=str(src))))
    c = bc.get_card("intro", s)
    assert probe_duration(c.video) == pytest.approx(2.0, abs=0.15) and c.audio is not None
    assert bc.card_seconds(brand.active({}), 1.0, 1.0, 15)[0] == pytest.approx(2.0, abs=0.1)
    assert bc.get_card("intro", s).cached


def test_beat_cache_revision_includes_brand(tmp_path: Path, monkeypatch) -> None:
    a = r._code_revision()
    monkeypatch.setenv(brand.ENV_BRAND, str(_profile(tmp_path, name="Other")))
    assert r._code_revision() != a


def test_clear_cache(card_env) -> None:
    bc, s = card_env
    bc.get_card("intro", s)
    assert bc.clear_cache() == 1 and bc.clear_cache() == 0


# --------------------------------------------------------------------------- branding/<profile>/


@pytest.fixture
def branding(tmp_path: Path, monkeypatch):
    from src import brand_assets

    monkeypatch.delenv("VIDEOMAKER_BRAND_CACHE", raising=False)
    monkeypatch.setenv(brand_assets.ENV_DIR, str(tmp_path / "branding"))
    return brand_assets


def test_assets_generated_with_sizes_and_cached(branding, tmp_path: Path) -> None:
    from PIL import Image

    b = brand.load("default")
    st = branding.build(b, ["avatar", "logo", "banner", "social"], log=lambda m: None)
    assert set(st.values()) == {"built"}
    d = branding.brand_dir(b)
    assert Image.open(d / "avatar.png").size == (800, 800)
    assert Image.open(d / "banner.png").size == (2048, 1152)
    assert Image.open(d / "social-preview.png").size == (1280, 640)
    lg = Image.open(d / "logo.png")
    assert lg.mode == "RGBA" and lg.getchannel("A").getextrema()[0] == 0
    assert Image.open(d / "logo_mark.png").mode == "RGBA"
    assert (d / "README.md").is_file() and "avatar" in branding.read_meta(d)["assets"]
    assert set(branding.build(b, ["avatar"], log=lambda m: None).values()) == {"cached"}
    # the profile changes -> new hash -> rebuilt
    b2 = {**b, "name": "Other Name"}
    assert branding.build(b2, ["avatar"], log=lambda m: None)["avatar"] == "built"


def test_user_files_win_and_default_is_deterministic(branding, tmp_path: Path) -> None:
    from PIL import Image

    own = tmp_path / "mine.png"
    Image.new("RGB", (10, 10), (1, 2, 3)).save(own)
    b = {**brand.load("default"), "avatar": str(own)}
    assert branding.resolve(b, "avatar") == own
    assert branding.build(b, ["avatar"], log=lambda m: None)["avatar"] == "user file"
    a1, a2 = branding.avatar(brand.load("default")), branding.avatar(brand.load("default"))
    assert list(a1.getdata())[:500] == list(a2.getdata())[:500]
    assert "yourchannel" not in json.dumps(brand.load("default")["links"])


def test_cards_in_branding_dir_archive_on_change(branding, card_env, tmp_path: Path,
                                                 monkeypatch) -> None:
    bc, s = card_env
    monkeypatch.delenv("VIDEOMAKER_BRAND_CACHE", raising=False)
    monkeypatch.setenv(brand.ENV_BRAND, str(_profile(tmp_path, name="Original")))
    first = bc.get_card("intro", s)
    assert first.video.parent == branding.brand_dir()
    assert bc.get_card("intro", s).cached
    _profile(tmp_path, name="Changed")      # same profile file, new content
    warns: list[str] = []
    again = bc.get_card("intro", s, warns)
    assert not again.cached and any("archived" in w for w in warns)
    assert list((branding.brand_dir() / "archive").rglob("intro.mp4"))
    assert bc.clear_cache() >= 1


def test_brand_art_deterministic_transparent_and_neutral(branding) -> None:
    import numpy as np

    b = brand.load("default")
    lg1, lg2 = branding.logo(b, 220), branding.logo(b, 220)
    assert np.array_equal(np.asarray(lg1), np.asarray(lg2))          # deterministic (seeded)
    a = np.asarray(lg1)
    assert a[..., 3].min() == 0 and (a[..., 3] > 200).any()          # transparent + solid parts
    bn = branding.banner(b)
    assert bn.size == (2048, 1152)
    sw, sh = branding.SAFE_BANNER
    # the logo lockup is scaled by brand_art to sit inside the safe area: its aspect fits
    assert sw / sh > 3 and lg1.width / lg1.height < sw / sh * 1.6
    assert branding.art_palette(b)["primary"] == tuple(b["colors"]["primary"])
    assert branding.social(b).size == (1280, 640)
    assert branding.input_hash(b) != branding.input_hash({**b, "name": "X"})
