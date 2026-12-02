"""Area 4: editing quality of the plan (and its coverage of the audio)."""

from __future__ import annotations

import itertools
import re
from collections import Counter

import numpy as np

from src import polish
from src.common import probe_duration
from src.validate.core import Ctx, rule

rule("EDT-001", "warn", "Diagrams stay on screen long enough to read", "polish.read_per_word / read_min",
     "`polish <ep>` stretches the beat or holds the diagram across neighbours", "polish")
rule("EDT-002", "warn", "Minimum beat length", "polish.min_beat (2.2 s; 3 s for text/diagrams)",
     "`polish <ep>` merges or extends short beats", "polish")
rule("EDT-003", "error", "No sideways transitions (slide/wipe/smooth)", "cut/fade/dissolve only",
     "`polish <ep>` or `fix <ep> \"no 0:12 usar corte\"`", "set_transition")
rule("EDT-004", "warn", "Cutout/overlay is cited in the narration (has a purpose)", "terms in speech",
     "`polish <ep>` drops uncited overlays", "polish")
rule("EDT-005", "warn", "No asset repeated in the ending (last tail_window s)", "polish.tail_window",
     "`polish <ep>` replaces or merges the repeat", "replace_asset")
rule("EDT-006", "warn", "Same asset/family not repeated within a window", "repeat_window seconds",
     "`fix <ep> \"troque o clipe em 1:20\"` or `polish <ep>`", "replace_asset")
rule("EDT-007", "warn", "Highlights only with a real location (not over title/caption)", "highlight_trusted",
     "`fix <ep> --review --apply` drops unlocated highlights", "polish")
rule("EDT-008", "warn", "Callouts: 2-5 words, taken from the speech, never a file name", "callout_words",
     "edit callout_text in scene_plan.json or `fix <ep> \"troque o callout do beat N\"`")
rule("EDT-009", "warn", "Template mix is varied (share, run length, distinct templates)",
     "template_max_share / template_run_max / template_min_distinct",
     "`plan <ep>` again or `fix <ep>` on repeated beats")
rule("EDT-010", "error", "Plan covers the audio continuously and sums to its length", "coverage_tol",
     "`retime <ep>` after a new take; `plan <ep>` if the plan is stale", "retime")
rule("EDT-011", "warn", "Declared cutout/badge/lower-third files exist", "-",
     "`cutouts <ep>` then `render <ep>`")
rule("EDT-012", "error", "Every beat points to a known asset", "-",
     "`index <ep>` or `fix <ep>` to pick another asset", "replace_asset")
rule("EDT-013", "warn", "Cross-beat visual variety (no near-duplicate looks, enough distinct looks)",
     "variety_dup_dist / variety_near_window / variety_min_distinct",
     "`plan <ep>` again, `fix <ep> \"troque a imagem do beat N\"`, or `prefetch <ep>` for a wider "
     "candidate pool", "replace_asset")


def _look_hashes(c: Ctx) -> list[tuple[dict, str, int, tuple[float, ...]]]:
    """(beat, asset id, perceptual hash, mean RGB) of every beat's main non-diagram picture."""
    import tempfile
    from pathlib import Path

    from src.validate.visual import dhash
    from src.vision_score import load_frame

    out: list[tuple[dict, str, int, tuple[float, ...]]] = []
    with tempfile.TemporaryDirectory(prefix="variety_") as td:
        for b in c.beats:
            stock = (b.get("primary_source") or "local") == "stock"
            aid = (b.get("stock_asset_id") if stock else b.get("source_id")) or ""
            a = c.assets.get(aid) or {}
            if a.get("asset_type") == "schematic" or b.get("hold_diagram"):
                continue
            fp = b.get("media_path") if stock else a.get("filepath")
            if not fp or not Path(fp).is_file():
                continue
            got = load_frame(Path(fp), Path(td))
            if got is not None:
                rgb = tuple(float(x) for x in np.asarray(got[0].resize((8, 8))).mean(axis=(0, 1)))
                out.append((b, aid or Path(fp).name, dhash(got[0]), rgb))
    return out


def _variety(c: Ctx) -> None:
    from src.candidate_pool import same_look, variety_clusters

    v = c.v
    looks = _look_hashes(c)
    if len(looks) < 2:
        return
    dist, win = int(v["variety_dup_dist"]), float(v["variety_near_window"])
    cdist = float(v["variety_color_dist"])
    flagged: set[int] = set()
    for j, (bj, aj, hj, cj) in enumerate(looks):
        for bi, ai, hi, ci in looks[:j]:
            if bj["start_time"] - bi["end_time"] > win or ai == aj:
                continue  # the same file is EDT-006's job
            if same_look(hi, hj, dist, ci, cj, cdist) and bj["id"] not in flagged:
                flagged.add(bj["id"])
                c.emit("EDT-013", f"{aj} looks like {ai} from beat {bi['id']} (near-duplicate "
                                  "picture)", beat=bj["id"], t=c.final_t(bj["start_time"]),
                       kind="near_duplicate", other=bi["id"],
                       fix={"action": "replace_asset", "beat": bj["id"], "avoid": [aj]})
    n = len(looks)
    distinct = len(set(variety_clusters([h for _, _, h, _ in looks], dist,
                                           [c3 for _, _, _, c3 in looks], cdist)))
    if n >= 8 and distinct / n < float(v["variety_min_distinct"]):
        c.emit("EDT-013", f"only {distinct} distinct look(s) in {n} beats "
                          f"({distinct / n:.0%} < {float(v['variety_min_distinct']):.0%})",
               kind="low_variety", distinct=distinct, beats=n, manual=True)


def check(c: Ctx) -> None:
    v = c.v
    beats = c.beats
    if not beats:
        c.skip("EDT: no scene_plan.json")
        return
    by = {b["id"]: b for b in beats}
    glitch = bool((c.cfg.get("render") or {}).get("glitch_transitions"))
    kinds = {"read_time": "EDT-001", "short_beat": "EDT-002", "motion_transition": "EDT-003",
             "static_overlay": "EDT-004", "tail_repeat": "EDT-005"}
    for bid, kind, msg in polish.audit(beats, c.assets, c.words, c.cfg, glitch=glitch):
        b = by[bid]
        extra = {}
        if kind == "tail_repeat":
            extra["fix"] = {"action": "replace_asset", "beat": bid, "avoid": polish.asset_ids(b)}
        c.emit(kinds[kind], msg, beat=bid, t=c.final_t(b["start_time"]), **extra)
    _variety(c)
    # repetition anywhere within the window
    win = float(v["repeat_window"])
    tail_start = c.plan_total - float(polish.settings(c.cfg)["tail_window"])
    for i, b in enumerate(beats):
        if b["start_time"] >= tail_start or polish.in_run(beats, i):
            continue
        mine = {polish.family(a): a for a in polish.asset_ids(b)}
        for p in beats[:i]:
            if b["start_time"] - p["end_time"] > win:
                continue
            hit = set(mine) & {polish.family(a) for a in polish.asset_ids(p)}
            hit = {h for h in hit if (c.assets.get(mine[h]) or {}).get("asset_type") != "schematic"}
            if hit:
                c.emit("EDT-006", f"{min(hit)} is shown again {b['start_time'] - p['end_time']:.0f}s "
                                  f"after beat {p['id']}", beat=b["id"], t=c.final_t(b["start_time"]),
                       fix={"action": "replace_asset", "beat": b["id"], "avoid": sorted(mine.values())})
                break
    from src.agent_fix import highlight_problem
    for b in beats:
        hp = highlight_problem(b)
        if hp:
            c.emit("EDT-007", hp, beat=b["id"], t=c.final_t(b["start_time"]),
                   fix={"action": "set_highlights", "beat": b["id"], "value": None})
    lo, hi = v["callout_words"]
    fname = re.compile(r"\.(png|jpe?g|webp|gif|svg|mp4|mov|wav)\b|[_/\\]", re.IGNORECASE)
    for b in beats:
        co = (b.get("callout_text") or "").strip()
        if not co:
            continue
        toks = re.findall(r"[\w']+", co.lower())
        sp = {w[:5] for w in re.findall(r"[\w']+", c.speech(b, pad=1.5).lower())}
        why = None
        if fname.search(co) or co.lower() in {str(b.get("source_id", "")).lower()}:
            why = "looks like a file name"
        elif not lo <= len(toks) <= hi:
            why = f"{len(toks)} word(s), expected {lo}-{hi}"
        elif sp and not all(t[:5] in sp or t.isdigit() for t in toks):
            why = "words not taken from the speech"
        if why:
            c.emit("EDT-008", f"callout \"{co}\": {why}", beat=b["id"], t=c.final_t(b["start_time"]))
    n = len(beats)
    tpl = Counter(b.get("visual_template") for b in beats)
    top, cnt = tpl.most_common(1)[0]
    run = best = 1
    for a, b in itertools.pairwise(beats):
        run = run + 1 if a.get("visual_template") == b.get("visual_template") else 1
        best = max(best, run)
    if n >= 8 and cnt / n > float(v["template_max_share"]):
        c.emit("EDT-009", f"template {top} is {cnt / n:.0%} of the beats")
    if best > int(v["template_run_max"]):
        c.emit("EDT-009", f"{best} beats in a row use the same template")
    if c.plan_total > 60 and len(tpl) < int(v["template_min_distinct"]):
        c.emit("EDT-009", f"only {len(tpl)} distinct template(s) in {c.plan_total:.0f}s")
    # coverage
    tol = float(v["coverage_tol"])
    if abs(beats[0]["start_time"]) > tol:
        c.emit("EDT-010", f"plan starts at {beats[0]['start_time']:.2f}s, not 0", beat=beats[0]["id"])
    for a, b in itertools.pairwise(beats):
        if abs(b["start_time"] - a["end_time"]) > tol:
            c.emit("EDT-010", f"gap/overlap of {b['start_time'] - a['end_time']:+.2f}s between beats "
                              f"{a['id']} and {b['id']}", beat=b["id"], t=c.final_t(b["start_time"]))
    vd = probe_duration(c.voice) if c.voice.is_file() else None
    if vd and abs(vd - c.plan_total) > max(tol, 0.1):
        c.emit("EDT-010", f"plan ends at {c.plan_total:.2f}s but the voice is {vd:.2f}s", t=vd,
               fix={"action": "retime"})
    for b in beats:
        miss = [k for k in ("cutout_path", "badge_path", "lower_third_path")
                if b.get(k) and not __import__("pathlib").Path(b[k]).is_file()]
        if miss:
            c.emit("EDT-011", f"{', '.join(miss)} declared but missing", beat=b["id"],
                   t=c.final_t(b["start_time"]))
        sid = b.get("source_id")
        if sid and (b.get("primary_source") or "local") == "local" and sid not in c.assets:
            c.emit("EDT-012", f"source {sid!r} is not an indexed asset", beat=b["id"],
                   t=c.final_t(b["start_time"]),
                   fix={"action": "replace_asset", "beat": b["id"], "avoid": [sid]})
