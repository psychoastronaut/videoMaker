"""Mutation tests: inject one defect into a clean synthetic episode and prove the right rule id
fires; the clean episode itself must validate without errors or warnings."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from qhelpers import CFG, FONT, edit_json, make_episode, png, speech_like, write_wav

from src.validate import run_validation

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def good(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_episode(tmp_path_factory.mktemp("good"))


def ids(ep: Path, area: str | None = None) -> set[str]:
    rep = run_validation(ep, CFG, [area] if area else None)
    return {f.id for f in rep.findings if True}


def sev(ep: Path, rid: str, area: str) -> set[str]:
    rep = run_validation(ep, CFG, [area])
    return {f.severity for f in rep.findings if f.id == rid}


def test_good_episode_has_no_errors_or_warnings(good: Path) -> None:
    rep = run_validation(good, CFG)
    bad = [(f.id, f.message) for f in rep.findings if f.severity in ("error", "warn")]
    assert not bad, bad
    assert rep.score == 0


def clone(good: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "ep-mut"
    shutil.copytree(good, dst)
    return dst


def plan(ep: Path, fn) -> None:
    edit_json(ep / "work" / "scene_plan.json", lambda d: fn(d["beats"]))


def assets(ep: Path, fn) -> None:
    edit_json(ep / "work" / "local_assets.json", lambda d: fn({a["id"]: a for a in d["assets"]}))


def transcript(ep: Path, fn) -> None:
    edit_json(ep / "work" / "transcript.json", lambda d: fn(d["segments"]))


def remux(ep: Path, vf: str | None = None, af: str | None = None, extra: list[str] | None = None,
          faststart: bool = True) -> None:
    src = ep / "out" / "final_cut.mp4"
    tmp = ep / "out" / "mut.mp4"
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if vf and vf.startswith("FC:"):
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-i", str(src), "-filter_complex",
               vf[3:] + "[v]", "-map", "[v]", "-map", "0:a"]
    else:
        cmd += ["-vf", vf] if vf else []
    cmd += ["-af", af] if af else []
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p"]
    cmd += (extra or []) + ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"]
    cmd += ["-movflags", "+faststart"] if faststart else []
    subprocess.run(cmd + [str(tmp)], check=True, capture_output=True)
    tmp.replace(src)


# ---------------------------------------------------------------- technical (video/audio files)

BOX = "drawbox=x=0:y=0:w=iw:h=ih:color={c}:t=fill:enable='{e}'"


def m_black(ep): remux(ep, vf=BOX.format(c="black", e="between(t,9.4,10.8)"))
def m_freeze(ep): remux(ep, vf="FC:[0:v][1:v]freezeframes=first=600:last=760:replace=600")
def m_flash(ep): remux(ep, vf=BOX.format(c="white", e="eq(n,200)"))
def m_res(ep): remux(ep, vf="scale=320:180")
def m_pix(ep): remux(ep, extra=["-pix_fmt", "yuv444p"])
def m_nofast(ep): remux(ep, faststart=False)
def m_drift(ep): remux(ep, af="apad=pad_dur=3")
def m_clip(ep): remux(ep, af="volume=28dB")
def m_silence(ep): remux(ep, af="volume=enable='between(t,10,16)':volume=0")
def m_quiet(ep): remux(ep, af="volume=-12dB")
def m_letterbox(ep): remux(ep, vf="drawbox=x=0:y=0:w=640:h=50:color=black:t=fill,"
                                  "drawbox=x=0:y=310:w=640:h=50:color=black:t=fill")


def m_intro_silent(ep):
    edit_json(ep / "work" / "music.json", lambda d: d.update(lead=3.0))
    remux(ep, af="volume=enable='between(t,0,3.2)':volume=0")


def m_loud_music(ep):
    t = np.arange(36 * 48000) / 48000
    write_wav(ep / "work" / "music_ducked.wav", 0.3 * np.sin(2 * np.pi * 220 * t))


def m_music_license(ep):
    edit_json(ep / "work" / "music.json", lambda d: d.update(license="CC BY-NC 4.0", free_license=False))


def m_noise(ep):
    v = speech_like() + np.random.default_rng(3).normal(0, 0.02, 36 * 48000)
    write_wav(ep / "raw" / "voiceover.wav", v)


def m_hum(ep):
    t = np.arange(36 * 48000) / 48000
    write_wav(ep / "raw" / "voiceover.wav", speech_like() + 0.01 * np.sin(2 * np.pi * 60 * t))


VIDEO_CASES = [
    ("TEC-009", "technical", m_black), ("TEC-010", "technical", m_freeze),
    ("TEC-011", "technical", m_flash), ("TEC-001", "technical", m_res),
    ("TEC-003", "technical", m_pix), ("TEC-008", "technical", m_nofast),
    ("TEC-012", "technical", m_drift), ("TEC-006", "technical", m_drift),
    ("AUD-004", "audio", m_clip), ("AUD-003", "audio", m_clip),
    ("AUD-006", "audio", m_silence), ("AUD-001", "audio", m_quiet),
    ("VIS-004", "visual", m_letterbox), ("VIS-008", "visual", m_black),
    ("AUD-013", "audio", m_intro_silent), ("AUD-010", "audio", m_loud_music),
    ("AUD-012", "audio", m_music_license), ("AUD-007", "audio", m_noise),
    ("AUD-008", "audio", m_hum),
]


@pytest.mark.parametrize("rid,area,mut", VIDEO_CASES, ids=[f"{c[0]}-{c[2].__name__}" for c in VIDEO_CASES])
def test_file_defects(good, tmp_path, rid, area, mut) -> None:
    ep = clone(good, tmp_path)
    mut(ep)
    assert rid in ids(ep, area)


# ---------------------------------------------------------------- script vs voice


def seg_words(segs, i):
    return segs[i]["words"]


def m_retake(ep):
    def f(segs):
        w = seg_words(segs, 1)
        last = w[-1]["end"]
        segs[1]["words"] = w + [{**x, "start": round(x["start"] - 4 + (last - 4.3) + 0.5 + 4, 2),
                                 "end": round(x["end"] - 4 + (last - 4.3) + 0.5 + 4, 2)} for x in w]
    transcript(ep, f)


def m_stutter(ep):
    def f(segs):
        w = segs[2]["words"]
        w.insert(2, dict(w[1]))
    transcript(ep, f)


def m_missing(ep):
    def f(segs):
        segs[3]["words"], segs[5]["words"] = [], []
    transcript(ep, f)


def m_pause(ep):
    def f(segs):
        for s in segs[3:]:
            for w in s["words"]:
                w["start"], w["end"] = w["start"] + 0.0, w["end"] + 0.0
        for w in segs[3]["words"]:
            w["start"] = round(w["start"] + 2.5, 2)
            w["end"] = round(w["end"] + 2.5, 2)
    transcript(ep, f)


def m_number(ep):
    def f(segs):
        for w in segs[7]["words"]:
            if w["word"].strip().startswith("two"):
                w["word"] = " three"
    transcript(ep, f)


def m_extra(ep):
    def f(segs):
        segs[0]["words"] += [{"word": " " + x, "start": 3.0 + i * 0.1, "end": 3.09 + i * 0.1}
                             for i, x in enumerate(["and", "this", "is", "totally", "extra", "text"])]
    transcript(ep, f)


SCRIPT_CASES = [("SCR-004", m_retake), ("SCR-005", m_stutter), ("SCR-002", m_missing),
                ("SCR-001", m_missing), ("SCR-006", m_pause), ("SCR-007", m_number), ("SCR-003", m_extra)]


@pytest.mark.parametrize("rid,mut", SCRIPT_CASES, ids=[f"{c[0]}-{c[1].__name__}" for c in SCRIPT_CASES])
def test_script_defects(good, tmp_path, rid, mut) -> None:
    ep = clone(good, tmp_path)
    mut(ep)
    assert rid in ids(ep, "script")


# ---------------------------------------------------------------- edit (plan)


def b_slide(b): b[4]["transition"] = "slideleft"
def b_short(b): b[2]["end_time"], b[3]["start_time"] = 9.0, 9.0
def b_repeat(b): b[2]["source_id"] = b[1]["source_id"]
def b_tail(b): b[6]["source_id"] = b[4]["source_id"]
def b_overlay(b): b[5]["overlay_asset"] = "image_spare_gear"
def b_highlight(b): b[0]["highlights"] = [{"region": "top"}]
def b_fname(b): b[1]["callout_text"] = "servo_arm.png"
def b_long_callout(b): b[1]["callout_text"] = "one two three four five six seven"
def b_templates(b): [x.update(visual_template="fullscreen_clip") for x in b]
def b_gap(b): b[3]["start_time"] = 12.8
def b_unknown(b): b[0]["source_id"] = "image_ghost"
def b_missing_card(b): b[0]["badge_path"] = "/nonexistent/badge.png"
def b_weak(b): b[0]["match_score"] = 0.01


EDIT_CASES = [("EDT-003", b_slide), ("EDT-002", b_short), ("EDT-006", b_repeat), ("EDT-005", b_tail),
              ("EDT-004", b_overlay), ("EDT-007", b_highlight), ("EDT-008", b_fname),
              ("EDT-008", b_long_callout), ("EDT-009", b_templates), ("EDT-010", b_gap),
              ("EDT-012", b_unknown), ("EDT-011", b_missing_card)]


@pytest.mark.parametrize("rid,mut", EDIT_CASES, ids=[f"{c[0]}-{c[1].__name__}" for c in EDIT_CASES])
def test_edit_defects(good, tmp_path, rid, mut) -> None:
    ep = clone(good, tmp_path)
    plan(ep, mut)
    assert rid in ids(ep, "edit")


def test_asset_defects_edit_and_visual_and_content(good, tmp_path) -> None:
    ep = clone(good, tmp_path)
    plan(ep, b_weak)
    assert "CNT-001" in ids(ep, "content")
    ep = clone(good, tmp_path / "b")
    assets(ep, lambda a: a["image_board"].update(burned_text={"text": "SUBTITLE HERE", "band": "bottom"}))
    assert "VIS-003" in ids(ep, "visual")
    ep = clone(good, tmp_path / "c")
    assets(ep, lambda a: a["image_board"].update(width=300, height=170))
    assert sev(ep, "VIS-005", "visual") == {"error"}


def test_clipped_text_and_low_contrast_cards(good, tmp_path) -> None:
    ep = clone(good, tmp_path)
    fnt = ImageFont.truetype(FONT, 44)
    cut = Image.new("RGBA", (400, 80), (10, 10, 30, 255))
    ImageDraw.Draw(cut).text((-24, 40), "SERVO ARM", font=fnt, fill=(255, 255, 255, 255), anchor="lm")
    cut.save(ep / "work" / "lt.png")
    flat = Image.new("RGBA", (400, 80), (120, 120, 120, 255))
    ImageDraw.Draw(flat).text((20, 40), "SERVO ARM", font=fnt, fill=(132, 132, 132, 255), anchor="lm")
    flat.save(ep / "work" / "badge.png")
    plan(ep, lambda b: (b[0].update(lower_third_path=str(ep / "work" / "lt.png")),
                        b[1].update(badge_path=str(ep / "work" / "badge.png"))))
    found = ids(ep, "visual")
    assert "VIS-001" in found and "VIS-002" in found


# ---------------------------------------------------------------- content / licences


def sources(ep: Path, fn) -> None:
    p = ep / "raw" / "SOURCES.md"
    p.write_text(fn(p.read_text()))


def test_license_defects(good, tmp_path) -> None:
    ep = clone(good, tmp_path)
    sources(ep, lambda t: "\n".join(x for x in t.splitlines() if "board.png" not in x))
    assert "CNT-004" in ids(ep, "content")
    ep = clone(good, tmp_path / "b")
    sources(ep, lambda t: t.replace("| CC0 | Test Author |", "| CC BY 4.0 | Jane Doe |", 1))
    assert "CNT-005" in ids(ep, "content")
    ep = clone(good, tmp_path / "c")
    assets(ep, lambda a: a["image_servo"].update(filepath=a["image_board"]["filepath"]))
    assert "CNT-007" in ids(ep, "content")


def test_description_year_contradiction(good, tmp_path) -> None:
    ep = clone(good, tmp_path)
    assets(ep, lambda a: a["image_board"].update(description="image | board | photo taken in 1981"))
    transcript(ep, lambda s: s[0]["words"].insert(2, {"word": " 1990", "start": 4.0, "end": 4.2}))
    assert "CNT-002" in ids(ep, "content")


# ---------------------------------------------------------------- package


def desc(ep: Path, text: str) -> None:
    (ep / "out" / "description.txt").write_text(text)


def pkg_report(ep: Path, fn) -> None:
    edit_json(ep / "out" / "package_report.json", fn)


def test_package_defects(good, tmp_path) -> None:
    def fresh(n):
        return clone(good, tmp_path / n)
    ep = fresh("a")
    pkg_report(ep, lambda d: d["titles_ranked"].append({"title": "7 Servo Tests Nobody Believed"}))
    assert "PKG-004" in ids(ep, "package")
    ep = fresh("b")
    pkg_report(ep, lambda d: d["titles_ranked"].append({"title": "x" * 70}))
    assert "PKG-002" in ids(ep, "package")
    ep = fresh("c")
    pkg_report(ep, lambda d: d["titles_ranked"].append({"title": "SHOCKING Servo Secret!!"}))
    assert "PKG-003" in ids(ep, "package")
    ep = fresh("d")
    desc(ep, "Chapters\n0:00 A\n0:12 B\n0:50 C\n\nCredits\nx https://e.org\n")
    assert "PKG-005" in ids(ep, "package")          # chapter outside the 36 s video
    ep = fresh("e")
    desc(ep, "Chapters\n0:00 A\n0:05 B\n0:12 C\n\nCredits\nx https://e.org\n")
    assert "PKG-005" in ids(ep, "package")          # a chapter shorter than 10 s
    ep = fresh("f")
    desc(ep, "Chapters\n0:03 A\n0:15 B\n0:25 C\n\nCredits\n")
    assert "PKG-005" in ids(ep, "package")          # does not start at 0:00
    ep = fresh("g")
    desc(ep, "Chapters\n0:00 A\n0:12 B\n0:24 C\n")
    assert "PKG-006" in ids(ep, "package")
    ep = fresh("h")
    (ep / "out" / "tags.txt").unlink()
    assert "PKG-001" in ids(ep, "package")
    ep = fresh("i")
    (ep / "out" / "tags.txt").write_text("one")
    assert "PKG-011" in ids(ep, "package")


def test_thumb_defects(good, tmp_path) -> None:
    ep = clone(good, tmp_path / "a")
    Image.open(ep / "out" / "thumb_1.jpg").resize((800, 450)).save(ep / "out" / "thumb_1.jpg")
    assert "PKG-007" in ids(ep, "package")
    ep = clone(good, tmp_path / "b")
    gray = Image.new("RGB", (1280, 720), (120, 120, 120))
    ImageDraw.Draw(gray).text((100, 300), "tiny low contrast", font=ImageFont.truetype(FONT, 30),
                              fill=(130, 130, 130))
    gray.save(ep / "out" / "thumb_2.jpg")
    assert "PKG-008" in ids(ep, "package")
    ep = clone(good, tmp_path / "c")
    shutil.copy(ep / "out" / "thumb_1.jpg", ep / "out" / "thumb_3.jpg")
    assert "PKG-009" in ids(ep, "package")
    ep = clone(good, tmp_path / "d")
    pkg_report(ep, lambda d: d["thumbnails"][0]["checks"].update(in_bounds=False))
    assert "PKG-010" in ids(ep, "package")


def test_findings_carry_fix_actions_and_hints(good, tmp_path) -> None:
    ep = clone(good, tmp_path)
    plan(ep, lambda b: (b_slide(b), b_short(b)))
    rep = run_validation(ep, CFG, ["edit"])
    by = {f.id: f for f in rep.findings}
    assert by["EDT-003"].fix_action == {"action": "set_transition", "beat": 4, "value": "none"}
    assert by["EDT-002"].fix_action == {"action": "polish"}
    assert all(f.hint for f in rep.findings)
    assert "beat" in by["EDT-003"].evidence and "time" in by["EDT-003"].evidence
    retake = by.get("SCR-004")
    assert retake is None
    ep2 = clone(good, tmp_path / "x")
    m_retake(ep2)
    r = next(f for f in run_validation(ep2, CFG, ["script"]).findings if f.id == "SCR-004")
    assert r.manual and r.fix_action is None    # a retake in the voice is for the human


def test_png_helper_noise(tmp_path) -> None:
    p = tmp_path / "x.png"
    png(p, (10, 20, 30), (50, 40))
    assert json.loads(json.dumps(Image.open(p).size)) == [50, 40]
