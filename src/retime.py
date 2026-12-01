"""Retime: move an existing scene plan onto a new take of the same narration.

When the voice chain is re-run (or the voice is re-recorded) the script stays the same but the
timings shift. ``retime`` re-transcribes ``work/voiceover_clean.wav``, aligns the old words to the
new ones by normalised text (sequence alignment) and maps every beat boundary through a monotone,
piecewise-linear time map anchored at the matched words. Cuts that fell inside a word snap to the
nearest word edge; cuts in a pause keep their relative place in it. Beats stay contiguous and the
last one ends exactly at the new audio duration.
"""

from __future__ import annotations

import bisect
import copy
import difflib
import re
import shutil
from typing import Any

from src.polish import _stretch, _sync, transcript_words


def norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(word).lower())


def align_words(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Matched (old index, new index) pairs by normalised text, in order."""
    a, b = [norm(w["word"]) for w in old], [norm(w["word"]) for w in new]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    pairs: list[tuple[int, int]] = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            if a[blk.a + k]:
                pairs.append((blk.a + k, blk.b + k))
    return _drop_outliers(old, new, pairs)


def _drop_outliers(old: list[dict[str, Any]], new: list[dict[str, Any]],
                   pairs: list[tuple[int, int]], tol: float = 0.7, k: int = 6) -> list[tuple[int, int]]:
    """Whisper sometimes drops a phrase and pins a lone word elsewhere: a match whose shift
    differs from the median shift of its neighbours by more than ``tol`` s is discarded."""
    if len(pairs) < 3:
        return pairs
    sh = [float(new[j]["start"]) - float(old[i]["start"]) for i, j in pairs]
    keep = []
    for n, pr in enumerate(pairs):
        around = sorted(sh[max(0, n - k):n] + sh[n + 1:n + 1 + k])
        if abs(sh[n] - around[len(around) // 2]) <= tol:
            keep.append(pr)
    return keep


def merge_dropped_words(old: list[dict[str, Any]], tr: dict[str, Any], pairs: list[tuple[int, int]],
                        xs: list[float], ys: list[float]) -> int:
    """Whisper can drop words the script has: add the unmatched old words (times mapped) to the
    new transcript so word-based rules (overlay citations, snapping) still see them."""
    matched = {i for i, _ in pairs}
    new_words = transcript_words(tr)
    segs = tr.get("segments") or []
    added = 0
    for i, w in enumerate(old):
        if i in matched or not norm(w["word"]):
            continue
        s, e = map_time(xs, ys, float(w["start"])), map_time(xs, ys, float(w["end"]))
        if any(min(e, float(n["end"])) - max(s, float(n["start"])) > 0.5 * max(e - s, 1e-3)
               for n in new_words) or not segs:
            continue
        seg = next((g for g in segs if float(g["start"]) - 0.5 <= s <= float(g["end"]) + 0.5), None) \
            or min(segs, key=lambda g: abs(float(g["start"]) - s))
        seg["words"] = sorted([*seg["words"], {"word": w["word"], "start": round(s, 3),
                                               "end": round(e, 3), "restored": True}],
                              key=lambda x: float(x["start"]))
        added += 1
    return added


def build_map(old: list[dict[str, Any]], new: list[dict[str, Any]], pairs: list[tuple[int, int]],
              old_total: float, new_total: float) -> tuple[list[float], list[float]]:
    """Monotone anchors (old time, new time): word starts and ends of matched words."""
    pts = [(0.0, 0.0)]
    for i, j in pairs:
        pts.append((float(old[i]["start"]), float(new[j]["start"])))
        pts.append((float(old[i]["end"]), float(new[j]["end"])))
    pts.append((old_total, new_total))
    xs: list[float] = []
    ys: list[float] = []
    for x, y in sorted(pts):
        if xs and (x <= xs[-1] + 1e-6 or y < ys[-1]):
            if x > xs[-1] + 1e-6:
                y = ys[-1]
            else:
                continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def map_time(xs: list[float], ys: list[float], t: float) -> float:
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    k = bisect.bisect_right(xs, t)
    x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
    return y0 + (y1 - y0) * (t - x0) / (x1 - x0)


def snap_to_edge(new: list[dict[str, Any]], t: float) -> float:
    """A cut inside a word moves to the nearest edge of that word."""
    starts = [float(w["start"]) for w in new]
    k = bisect.bisect_right(starts, t) - 1
    if k < 0:
        return t
    s, e = starts[k], float(new[k]["end"])
    if s + 0.02 < t < e - 0.02:
        return s if t - s <= e - t else e
    return t


def remap_beats(beats: list[dict[str, Any]], old: list[dict[str, Any]], new: list[dict[str, Any]],
                new_total: float, min_beat: float = 0.5) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (retimed beats, report). Contiguous; last beat ends at ``new_total``."""
    out = copy.deepcopy(beats)
    old_total = float(beats[-1]["end_time"])
    pairs = align_words(old, new)
    xs, ys = build_map(old, new, pairs, old_total, new_total)
    bounds = [0.0]
    for b in out[:-1]:
        t = snap_to_edge(new, map_time(xs, ys, float(b["end_time"])))
        t = min(max(t, bounds[-1] + min_beat), new_total - min_beat * (len(out) - len(bounds)))
        bounds.append(t)
    bounds.append(new_total)
    rows = []
    for i, b in enumerate(out):
        s0, e0 = float(b["start_time"]), float(b["end_time"])
        b["start_time"], b["end_time"] = bounds[i], bounds[i + 1]
        _sync(b)
        d = (e0 - s0)
        if b.get("media_end") is not None and b["duration"] > d:
            _stretch(b, b["duration"] - d)
        rows.append({"beat": b["id"], "start_old": round(s0, 3), "start_new": b["start_time"],
                     "end_old": round(e0, 3), "end_new": b["end_time"],
                     "shift_start": round(b["start_time"] - s0, 3),
                     "shift_end": round(b["end_time"] - e0, 3)})
    shifts = [abs(r["shift_end"]) for r in rows[:-1]] or [0.0]
    rep = {"old_total": round(old_total, 3), "new_total": round(new_total, 3),
           "old_words": len(old), "new_words": len(new), "matched_words": len(pairs),
           "match_ratio": round(len(pairs) / max(1, len(old)), 3),
           "max_shift": round(max(shifts), 3), "mean_shift": round(sum(shifts) / len(shifts), 3),
           "beats": rows}
    return out, rep


def run(episode_id: str, dry_run: bool = False) -> dict[str, Any]:
    """``retime <ep>``: re-transcribe the current voice, remap the plan, write the report."""
    from rich.console import Console

    from src import stage1_transcribe
    from src.agent_fix import mark_hand_edited
    from src.common import episode_dir, probe_duration, read_json, voice_path, write_json
    from src.schemas import ScenePlan

    con = Console()
    ep = episode_dir(episode_id)
    work = ep / "work"
    if not (work / "scene_plan.json").is_file():
        raise FileNotFoundError(f"No scene plan in {work}: run `plan {episode_id}` first.")
    plan = read_json(work / "scene_plan.json")
    old_tr = read_json(work / "transcript.json") if (work / "transcript.json").is_file() else {}
    old_words = transcript_words(old_tr)
    if not old_words:
        raise FileNotFoundError("No previous transcript with words: nothing to align against.")
    total = float(probe_duration(voice_path(ep)))
    shutil.copy2(work / "transcript.json", work / "transcript.before_retime.json")
    new_tr = stage1_transcribe.run(episode_id, work, force=True)
    new_words = transcript_words(new_tr)
    beats, rep = remap_beats(plan["beats"], old_words, new_words, total)
    pairs = align_words(old_words, new_words)
    xs, ys = build_map(old_words, new_words, pairs, float(plan["beats"][-1]["end_time"]), total)
    rep["restored_words"] = merge_dropped_words(old_words, new_tr, pairs, xs, ys)
    write_json(work / "transcript.json", new_tr)
    con.print(f"  audio {rep['old_total']:.2f}s -> {total:.2f}s; words matched "
              f"{rep['matched_words']}/{rep['old_words']} ({rep['match_ratio']:.0%}); "
              f"{rep['restored_words']} dropped words restored; boundary shift max {rep['max_shift']:.2f}s, mean {rep['mean_shift']:.2f}s")
    write_json(work / "retime_report.json", rep)
    if dry_run:
        shutil.copy2(work / "transcript.before_retime.json", work / "transcript.json")
        con.print("  [dim]dry run: plan and transcript unchanged (report written)[/]")
        return rep
    out = ScenePlan.model_validate({**plan, "beats": beats}).model_dump(mode="json")
    shutil.copy2(work / "scene_plan.json", work / "scene_plan.prev.json")
    write_json(work / "scene_plan.json", out)
    mark_hand_edited(work)
    con.print("  Plan retimed (backup: work/scene_plan.prev.json). Run `polish`, then `render`.")
    return rep
