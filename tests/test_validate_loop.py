"""Build loop: fake renderer/validator/corrector (convergence rules) and a real corrector on a
mutated synthetic episode (defects fixed by the loop itself)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from qhelpers import CFG, edit_json, make_episode, speech_like, write_wav

from src.common import episode_dir
from src.validate import Report, run_validation
from src.validate import loop as vloop
from src.validate.core import Finding
from src.validate.report import write


def F(rid="EDT-003", sev="error", action: dict | None = None, manual=False) -> Finding:
    act = None if manual else (action or {"action": "set_transition", "beat": 1, "value": "none"})
    return Finding(rid, sev, "msg", "edit", {"beat": 1, "time": 3.0}, "hint", act, manual)


def R(n_err: int, extra: list[Finding] | None = None, **kw) -> Report:
    return Report("ep-fake", [F(**kw) for _ in range(n_err)] + (extra or []), [], ["edit"])


class Fakes:
    def __init__(self, reports: list[Report], ep: Path) -> None:
        self.reports, self.ep = list(reports), ep
        self.renders = self.validations = self.fixes = 0

    def render(self, _ep: str) -> None:
        self.renders += 1

    def validate(self, _ep: str) -> Report:
        self.validations += 1
        return self.reports.pop(0)

    def corrector(self, actions: list[dict], dry_run: bool = False) -> list[dict]:
        self.fixes += 1
        (self.ep / "work" / "scene_plan.json").write_text("CHANGED")
        return [{"action": a["action"], "rules": a["rules"]} for a in actions]


@pytest.fixture
def fake_ep() -> Path:
    ep = episode_dir("ep-fake")
    (ep / "work").mkdir(parents=True)
    (ep / "out").mkdir()
    (ep / "work" / "scene_plan.json").write_text("ORIGINAL")
    return ep


def go(ep: Path, reports: list[Report], **kw: Any):
    fk = Fakes(reports, ep)
    res = vloop.build("ep-fake", render=fk.render, validate=fk.validate, corrector=fk.corrector,
                      render_first=kw.pop("render_first", False), **kw)
    return res, fk


def test_converges_in_two_iterations(fake_ep) -> None:
    res, fk = go(fake_ep, [R(2), R(1), R(0)])
    assert res.converged and res.iterations == 2 and fk.fixes == 2
    lines = [json.loads(x) for x in (fake_ep / "work" / "validate_loop.jsonl").read_text().splitlines()]
    assert [e["iteration"] for e in lines] == [1, 2]
    assert lines[0]["score_before"] > lines[0]["score_after"] and lines[0]["rules"] == ["EDT-003"]
    assert (fake_ep / "work" / "validate_loop" / "iter_1" / "work" / "scene_plan.json").read_text() == "ORIGINAL"
    assert "clean" in res.text()


def test_stops_without_progress(fake_ep) -> None:
    res, fk = go(fake_ep, [R(1), R(1)], max_iterations=3)
    assert res.iterations == 1 and not res.converged and "no progress" in res.stopped
    assert fk.fixes == 1


def test_undoes_an_iteration_that_makes_things_worse(fake_ep) -> None:
    res, fk = go(fake_ep, [R(1), R(2), R(1)], max_iterations=3)
    assert (fake_ep / "work" / "scene_plan.json").read_text() == "ORIGINAL"   # restored from backup
    assert "worse" in res.stopped and fk.renders == 2        # after the fix and after the rollback
    last = json.loads((fake_ep / "work" / "validate_loop.jsonl").read_text().splitlines()[-1])
    assert last["outcome"].startswith("worse")
    assert len(res.report.errors) == 1 and not res.applied


def test_respects_max_iterations(fake_ep) -> None:
    res, fk = go(fake_ep, [R(5), R(4), R(3), R(2)], max_iterations=2)
    assert res.iterations == 2 and fk.fixes == 2 and not res.converged
    assert "max iterations" in res.stopped


def test_manual_items_never_become_actions(fake_ep) -> None:
    man = [F("SCR-004", manual=True), F("SCR-002", sev="warn", manual=True)]
    res, fk = go(fake_ep, [Report("ep-fake", man, [], ["script"])])
    assert fk.fixes == 0 and res.iterations == 0
    assert {f.id for f in res.manual} == {"SCR-004", "SCR-002"}
    assert "MANUAL SCR-004" in res.text() and "no automatic fix" in res.stopped
    assert vloop.collect(man) == []


def test_only_safe_skips_voice_chain_fixes(fake_ep) -> None:
    _res, fk = go(fake_ep, [R(1, action={"action": "audio", "preset": "natural"})], only_safe=True)
    assert fk.fixes == 0


def test_dry_run_and_no_loop(fake_ep) -> None:
    res, fk = go(fake_ep, [R(1)], dry_run=True)
    assert fk.fixes == 0 and fk.renders == 0 and res.planned[0]["action"] == "set_transition"
    res, fk = go(fake_ep, [R(1)], loop=False)
    assert fk.fixes == 0 and "disabled" in res.stopped


def test_first_render_is_optional(fake_ep) -> None:
    _, fk = go(fake_ep, [R(0)], render_first=True)
    assert fk.renders == 1


# ------------------------------------------------------------------ real corrector, simulated render


@pytest.fixture(scope="module")
def good(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_episode(tmp_path_factory.mktemp("loopgood"))


def setup_loop_ep(good: Path) -> Path:
    ep = episode_dir("ep-loop")
    shutil.copytree(good, ep)
    (ep / "config.yaml").write_text(yaml.safe_dump({"music": {"level_lufs": -12.0}}))
    return ep


def sim_render(ep: Path):
    """Pretend render: rewrites the ducked-music stem from music.level_lufs (ratio = level + 10 dB)."""
    voice = speech_like()
    sp = voice[np.abs(voice) > 0.02]
    p_voice = float(np.mean(sp ** 2))

    def render(_ep: str) -> None:
        lvl = float((yaml.safe_load((ep / "config.yaml").read_text()).get("music") or {}).get("level_lufs", -29))
        amp = np.sqrt(2 * p_voice * 10 ** ((lvl + 10) / 10))
        t = np.arange(36 * 48000) / 48000
        write_wav(ep / "work" / "music_ducked.wav", amp * np.sin(2 * np.pi * 220 * t))
    return render


def val(ep: Path):
    def v(_ep: str) -> Report:
        rep = run_validation(ep, CFG, ["edit", "audio", "script"])
        write(rep, ep / "out")
        return rep
    return v


def inject(ep: Path) -> None:
    def f(d):
        b = d["beats"]
        b[4]["transition"] = "slideleft"                       # sideways transition
        b[2]["end_time"], b[3]["start_time"] = 9.0, 9.0        # 1 s beat
        b[6]["source_id"] = b[4]["source_id"]                  # repeat in the ending
    edit_json(ep / "work" / "scene_plan.json", f)


def test_loop_fixes_injected_defects_by_itself(good) -> None:
    ep = setup_loop_ep(good)
    inject(ep)
    render = sim_render(ep)
    render("x")
    before = val(ep)("x")
    assert {"EDT-003", "EDT-002", "AUD-010"} <= {f.id for f in before.findings}
    res = vloop.build("ep-loop", render=render, validate=val(ep), render_first=False, max_iterations=3)
    assert res.converged, res.text()
    assert not res.report.errors
    assert {"EDT-003", "AUD-010"} <= set(res.fixed)
    beats = json.loads((ep / "work" / "scene_plan.json").read_text())["beats"]
    assert all(b["transition"] in (None, "none", "crossfade", "dissolve", "fade") for b in beats)
    assert yaml.safe_load((ep / "config.yaml").read_text())["music"]["level_lufs"] < -20
    log = (ep / "work" / "fix_log.jsonl").read_text()
    assert '"origin": "validator"' in log
    assert (ep / "work" / "validate_loop.jsonl").is_file()
    assert (ep / "work" / "validate_loop" / "iter_1" / "work" / "scene_plan.json").is_file()
    assert (ep / "raw" / "voiceover.wav").read_bytes() == (good / "raw" / "voiceover.wav").read_bytes()


def test_loop_leaves_voice_retakes_to_the_human(good) -> None:
    ep = setup_loop_ep(good)
    inject(ep)

    def retake(d):
        w = d["segments"][1]["words"]
        last = w[-1]["end"]
        d["segments"][1]["words"] = w + [{**x, "start": round(x["start"] + (last - 4.3) + 0.5, 2),
                                          "end": round(x["end"] + (last - 4.3) + 0.5, 2)} for x in w]
    edit_json(ep / "work" / "transcript.json", retake)
    render = sim_render(ep)
    render("x")
    res = vloop.build("ep-loop", render=render, validate=val(ep), render_first=False)
    assert not res.converged
    assert any(f.id == "SCR-004" for f in res.manual)
    assert all("SCR-004" not in a.get("rules", []) for a in res.applied)
    assert "EDT-003" in res.fixed          # the fixable ones were still fixed
