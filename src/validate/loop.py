"""Closed build loop: render -> validate -> auto-fix (safe, reversible) -> re-render -> validate.

Every iteration backs up the plan/config/report in work/validate_loop/iter_N/, logs to
work/validate_loop.jsonl, and is rolled back if the validation score gets worse. The recorded
voice is never modified and no asset is ever deleted.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.validate import Report, run_validation
from src.validate.core import Finding

PRIORITY = ["audio", "retime", "music", "polish", "set_transition", "set_highlights", "set_field",
            "replace_asset", "regen_cards", "regen_package"]
UNSAFE = {"audio", "describe"}           # re-encode the voice chain / need an LLM
AUTO_WARN = {"polish", "set_transition", "set_highlights", "regen_package", "regen_cards", "music"}
AUTO_WARN_RULES = {"EDT-005", "EDT-006"}  # asset repetition: swapping is cheap and local
BACKUP_FILES = ["work/scene_plan.json", "work/.stage_state.json", "config.yaml",
                "out/validation_report.json"]
BACKUP_AUDIO = ["work/voiceover_clean.wav", "work/transcript.json", "work/audio_report.json"]


@dataclass
class BuildResult:
    iterations: int = 0
    converged: bool = False
    stopped: str = ""
    report: Report | None = None
    fixed: list[str] = field(default_factory=list)
    manual: list[Finding] = field(default_factory=list)
    applied: list[dict[str, Any]] = field(default_factory=list)
    planned: list[dict[str, Any]] = field(default_factory=list)

    def text(self) -> str:
        r = self.report
        lines = [(f"Build: {self.iterations} iteration(s), "
                 f"{'clean (0 errors)' if self.converged else 'stopped: ' + self.stopped}")]
        if r:
            lines.append(f"  now {len(r.errors)} error(s), {len(r.warns)} warning(s)")
        if self.fixed:
            lines.append("  fixed automatically: " + ", ".join(sorted(set(self.fixed))))
        if self.applied:
            lines.append("  actions: " + ", ".join(sorted({a["action"] for a in self.applied})))
        for f in self.manual[:12]:
            ev = f.evidence
            at = f" @{ev['time']:.1f}s" if "time" in ev else ""
            lines.append(f"  MANUAL {f.id}{at}: {f.message} -> {f.hint}")
        if len(self.manual) > 12:
            lines.append(f"  ... and {len(self.manual) - 12} more in out/validation_report.md")
        return "\n".join(lines)


def fixable(f: Finding, only_safe: bool) -> bool:
    """Which findings the corrector may act on (manual items never become actions)."""
    if f.manual or not f.fix_action or f.severity == "info":
        return False
    a = f.fix_action["action"]
    if only_safe and a in UNSAFE:
        return False
    if f.severity == "error":
        return True
    return a in AUTO_WARN or f.id in AUTO_WARN_RULES


def collect(findings: list[Finding], only_safe: bool = False) -> list[dict[str, Any]]:
    """Unique fix actions ordered by priority, each tagged with the rules that asked for it."""
    seen: dict[str, dict[str, Any]] = {}
    for f in findings:
        if not fixable(f, only_safe):
            continue
        act = dict(f.fix_action)  # type: ignore[arg-type]
        key = json.dumps({k: v for k, v in act.items() if k != "avoid"}, sort_keys=True, default=str)
        if key in seen:
            seen[key]["rules"].append(f.id)
            if act.get("avoid"):
                seen[key]["avoid"] = sorted(set(seen[key].get("avoid", [])) | set(act["avoid"]))
        else:
            act["rules"] = [f.id]
            seen[key] = act
    return sorted(seen.values(), key=lambda a: PRIORITY.index(a["action"])
                  if a["action"] in PRIORITY else len(PRIORITY))


# --------------------------------------------------------------------------- backups


def backup(ep: Path, it_dir: Path, audio: bool) -> None:
    it_dir.mkdir(parents=True, exist_ok=True)
    for rel in BACKUP_FILES + (BACKUP_AUDIO if audio else []):
        src = ep / rel
        if src.is_file():
            dst = it_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def restore(ep: Path, it_dir: Path) -> None:
    for src in it_dir.rglob("*"):
        if src.is_file():
            dst = ep / src.relative_to(it_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


# --------------------------------------------------------------------------- corrector


def pick_replacement(beats: list[dict[str, Any]], i: int, avoid: set[str],
                     assets: dict[str, dict[str, Any]], words: list[dict[str, Any]],
                     cfg: dict[str, Any]) -> str | None:
    from src import polish

    c = polish.settings(cfg)
    b = beats[i]
    bad = b.get("source_id") or ""
    horizon = float((cfg.get("validate") or {}).get("repeat_window", 12.0))
    near = {polish.family(a) for o in beats if abs(o["start_time"] - b["start_time"]) <= horizon
            and o is not b for a in polish.asset_ids(o)}
    near |= {polish.family(a) for a in avoid}
    used = {polish.family(a) for o in beats for a in polish.asset_ids(o)}
    heard = polish.terms(polish.speech(words, b, pad=0.4), frozenset(c["generic_terms"]))
    best, key = None, (-1, -1, -1.0)
    kind = (assets.get(bad) or {}).get("asset_type")
    for aid, a in assets.items():
        if aid in avoid or a.get("asset_type") not in ("clip", "image") or polish.family(aid) in near:
            continue
        if kind in ("clip", "image") and a.get("asset_type") != kind and kind == "clip":
            continue
        if a.get("asset_type") == "clip" and float(a.get("duration") or 9) < polish._dur(b) + 0.2:
            continue
        if a.get("burned_text") and not a.get("crop_box"):
            continue
        if min(int(a.get("width") or 9999), int(a.get("height") or 9999)) < 540:
            continue
        ov = len(polish.terms(polish._desc(a) + " " + aid.replace("_", " "), frozenset(c["generic_terms"])) & heard)
        k = (ov, 1 if polish.family(aid) not in used else 0, float(a.get("width") or 0))
        if k > key:
            best, key = aid, k
    return best


class Corrector:
    """Applies fix actions to the plan/config using the existing modules."""

    def __init__(self, episode_id: str) -> None:
        self.ep_id = episode_id

    def __call__(self, actions: list[dict[str, Any]], dry_run: bool = False) -> list[dict[str, Any]]:
        from src import polish
        from src.common import episode_dir

        ep = episode_dir(self.ep_id)
        work = ep / "work"
        applied: list[dict[str, Any]] = []
        plan_changed = False
        work_, plan, assets, words, cfg = polish._load(self.ep_id)
        beats = plan["beats"]
        by = {b["id"]: i for i, b in enumerate(beats)}
        for a in actions:
            kind, note = a["action"], dict(a)
            try:
                ok = False
                if kind == "polish":
                    new, rep = polish.polish_beats(
                        beats, assets, words, cfg,
                        glitch=bool((cfg.get("render") or {}).get("glitch_transitions")))
                    ok = bool(rep.changes)
                    if ok and not dry_run:
                        beats, plan["beats"] = new, new
                        by = {b["id"]: i for i, b in enumerate(beats)}
                    note["changes"] = len(rep.changes)
                elif kind == "set_transition" and a.get("beat") in by:
                    b = beats[by[a["beat"]]]
                    ok = b.get("transition") != a.get("value", "none")
                    if ok and not dry_run:
                        b["transition"], b["transition_duration"] = a.get("value", "none"), None
                elif kind == "set_highlights" and a.get("beat") in by:
                    b = beats[by[a["beat"]]]
                    ok = bool(b.get("highlights"))
                    if ok and not dry_run:
                        b["highlights"] = None
                elif kind == "set_field" and a.get("beat") in by:
                    b = beats[by[a["beat"]]]
                    ok = b.get(a["field"]) != a.get("value")
                    if ok and not dry_run:
                        b[a["field"]] = a.get("value")
                elif kind == "replace_asset" and a.get("beat") in by:
                    i = by[a["beat"]]
                    b = beats[i]
                    if (b.get("visual_template") in ("fullscreen_clip", "punch_in_emphasis")
                            and (b.get("primary_source") or "local") == "local"):
                        new_id = pick_replacement(beats, i, set(a.get("avoid") or []), assets, words, cfg)
                        if new_id:
                            note["to"], note["from"] = new_id, b.get("source_id")
                            ok = True
                            if not dry_run:
                                b.update(source_id=new_id, media_start=0.0 if assets[new_id]["asset_type"] == "clip"
                                         else None, media_end=None, highlights=None, crop_region=None,
                                         media_path=None, match_score=None)
                elif kind == "music":
                    ok = self._music(ep, float(a["level_lufs"]), dry_run)
                elif kind == "retime":
                    if not dry_run:
                        from src import retime
                        retime.run(self.ep_id)
                    ok = True
                    plan_changed = True
                    work_, plan, assets, words, cfg = polish._load(self.ep_id) if not dry_run else (work_, plan, assets, words, cfg)
                    beats = plan["beats"]
                elif kind == "audio":
                    if not dry_run:
                        from src import audio_clean, retime
                        audio_clean.run(self.ep_id, work, force=True, preset=a.get("preset"))
                        retime.run(self.ep_id)
                        work_, plan, assets, words, cfg = polish._load(self.ep_id)
                        beats = plan["beats"]
                    ok = True
                    plan_changed = True
                elif kind == "regen_cards":
                    if not dry_run:
                        from src import cli
                        cli._execute(cli.STAGE_BY_KEY["cutouts"], self.ep_id, work)
                    ok = True
                elif kind == "regen_package":
                    if not dry_run:
                        from src import cli
                        cli._auto_package(self.ep_id)
                    ok = True
                if ok:
                    applied.append(note)
                    if kind in ("polish", "set_transition", "set_highlights", "set_field", "replace_asset"):
                        plan_changed = True
            except Exception as e:  # noqa: BLE001 - a failing fix must not abort the loop
                note["error"] = f"{type(e).__name__}: {e}"
        if plan_changed and not dry_run and any(
                x["action"] in ("polish", "set_transition", "set_highlights", "set_field", "replace_asset")
                for x in applied):
            self._write_plan(work, plan)
        if applied and not dry_run:
            self._log(work, applied)
        return applied

    def _music(self, ep: Path, level: float, dry_run: bool) -> bool:
        p = ep / "config.yaml"
        data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.is_file() else {}
        data = data or {}
        cur = (data.get("music") or {}).get("level_lufs")
        if cur is not None and abs(float(cur) - level) < 0.5:
            return False
        if not dry_run:
            data.setdefault("music", {})["level_lufs"] = level
            p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return True

    @staticmethod
    def _write_plan(work: Path, plan: dict[str, Any]) -> None:
        from src.agent_fix import mark_hand_edited
        from src.common import write_json
        from src.schemas import ScenePlan

        out = ScenePlan.model_validate(plan).model_dump(mode="json")
        shutil.copy2(work / "scene_plan.json", work / "scene_plan.prev.json")
        write_json(work / "scene_plan.json", out)
        mark_hand_edited(work)

    @staticmethod
    def _log(work: Path, applied: list[dict[str, Any]]) -> None:
        with (work / "fix_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "origin": "validator",
                                 "instruction": "validator build loop", "actions": applied},
                                ensure_ascii=False, default=str) + "\n")


# --------------------------------------------------------------------------- orchestrator


def _default_render(ep_id: str) -> None:
    from src import cli

    ep = cli.get_episode_dir(ep_id)
    for key in ("fetch", "cutouts"):
        reason = cli.stale_reason(key, ep, ep / "work")
        if reason:
            cli._execute(cli.STAGE_BY_KEY[key], ep_id, ep / "work")
    cli._single("render", ep_id)
    cli._auto_package(ep_id)


def _default_validate(ep_id: str) -> Report:
    from src.common import episode_dir, load_config
    from src.validate import report as vreport

    ep = episode_dir(ep_id)
    rep = run_validation(ep, load_config())
    vreport.write(rep, ep / "out")
    return rep


def build(ep_id: str, *, loop: bool = True, max_iterations: int | None = None,
          dry_run: bool = False, only_safe: bool = False, render_first: bool = True,
          render: Callable[[str], None] | None = None,
          validate: Callable[[str], Report] | None = None,
          corrector: Callable[..., list[dict[str, Any]]] | None = None,
          log: Callable[[str], None] = lambda s: None) -> BuildResult:
    from src.common import episode_dir, load_config

    ep = episode_dir(ep_id)
    cfg = (load_config().get("validate") or {})
    max_it = int(max_iterations if max_iterations is not None else cfg.get("max_iterations", 3))
    do_render, do_validate = render or _default_render, validate or _default_validate
    fix = corrector or Corrector(ep_id)
    res = BuildResult()
    if render_first and not dry_run:
        log("render")
        do_render(ep_id)
    rep = do_validate(ep_id)
    res.report = rep
    jl = ep / "work" / "validate_loop.jsonl"
    jl.parent.mkdir(parents=True, exist_ok=True)
    first_ids = {f.id for f in rep.findings if f.severity != "info"}
    for it in range(1, max_it + 1):
        if not loop and not dry_run:
            res.stopped = "loop disabled"
            break
        acts = collect(rep.findings, only_safe)
        if dry_run:
            res.planned = acts
            res.stopped = "dry run"
            break
        if not acts:
            if rep.errors:
                res.stopped = "no automatic fix available"
            break
        it_dir = ep / "work" / "validate_loop" / f"iter_{it}"
        backup(ep, it_dir, audio=any(a["action"] == "audio" for a in acts))
        applied = fix(acts)
        entry: dict[str, Any] = {"iteration": it, "max": max_it, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "rules": sorted({r for a in acts for r in a["rules"]}),
                                 "actions": applied, "score_before": rep.score,
                                 "errors_before": len(rep.errors)}
        if not applied:
            entry.update(outcome="nothing applied", score_after=rep.score)
            _append(jl, entry)
            res.stopped = "corrector could not apply any action"
            break
        log(f"iteration {it}: {len(applied)} action(s), re-rendering")
        do_render(ep_id)
        new = do_validate(ep_id)
        entry.update(score_after=new.score, errors_after=len(new.errors))
        res.iterations = it
        if new.score > rep.score:
            restore(ep, it_dir)
            do_render(ep_id)
            rep = do_validate(ep_id)
            entry["outcome"] = "worse: iteration undone"
            _append(jl, entry)
            res.stopped = "an iteration made things worse and was undone"
            break
        res.applied += applied
        entry["outcome"] = "improved" if new.score < rep.score else "no progress"
        _append(jl, entry)
        progress = new.score < rep.score
        rep = new
        if not progress:
            res.stopped = "no progress"
            break
    res.report = rep
    res.converged = not rep.errors
    if res.converged:
        res.stopped = ""
    now_ids = {f.id for f in rep.findings if f.severity != "info"}
    res.fixed = sorted(first_ids - now_ids) if res.applied else []
    res.manual = [f for f in rep.findings if f.severity != "info" and (f.manual or not f.fix_action)]
    if not res.stopped and not res.converged:
        res.stopped = f"max iterations ({max_it}) reached"
    return res


def _append(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
