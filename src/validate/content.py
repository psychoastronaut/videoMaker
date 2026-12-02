"""Area 6: content/semantics: picture vs speech, licences and credits."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from src import polish
from src.validate.core import Ctx, rule
from src.validate.script import tokens

rule("CNT-001", "warn", "SigLIP picture/speech score per beat (weakest listed)", "siglip_warn",
     "`fix <ep> --review --apply` or `fix <ep> \"troque a imagem do beat N\"`", "replace_asset")
rule("CNT-002", "warn", "Asset description year contradicts the speech", "years in description vs speech",
     "swap the asset (`fix <ep>`) or fix the sidecar description (`describe <ep>`)", "replace_asset")
rule("CNT-003", "warn", "Stock picture on topic", "siglip_warn + query terms in speech",
     "better `search_queries` on the beat or use a local asset", "replace_asset")
rule("CNT-004", "error", "Every used asset has a source and a licence", "SOURCES.md / sidecar / stock licence",
     "add the asset to raw/SOURCES.md (file | URL | licence | author) or remove it from the plan")
rule("CNT-005", "error", "Credits in the description for licences that require them", "CC-BY, SA, ...",
     "`package <ep>` rebuilds the description with the credits", "regen_package")
rule("CNT-006", "warn", "Clip audio only where wanted and present", "clip_audio",
     "set clip_audio off on the beat or pick a clip with sound")
rule("CNT-007", "info", "No byte-identical assets under different names", "sha1",
     "delete the duplicate file (exclude it with `fix`)")
rule("CNT-008", "warn", "Chosen asset scores below the local-VLM quality minimum",
     "vision.min_asset_score",
     "`fix <ep> \"troque a imagem do beat N\"` or pick a better asset; run `vision <ep>` to refresh scores",
     "replace_asset")

_YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
_TEENS = {"fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 2, "thirty": 3, "forty": 4, "fifty": 5, "sixty": 6, "seventy": 7, "eighty": 8,
         "ninety": 9}
_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9}


def spoken_years(text: str) -> set[str]:
    out = set(_YEAR.findall(text))
    tk = tokens(text)
    for i, t in enumerate(tk):
        if t in _TEENS and i + 1 < len(tk):
            n = tk[i + 1]
            if n in _TENS:
                y = _TEENS[t] * 100 + _TENS[n] * 10
                if i + 2 < len(tk) and tk[i + 2] in _ONES:
                    y += _ONES[tk[i + 2]]
                out.add(str(y))
            elif n == "oh" and i + 2 < len(tk) and tk[i + 2] in _ONES:
                out.add(str(_TEENS[t] * 100 + _ONES[tk[i + 2]]))
        if t == "two" and i + 1 < len(tk) and tk[i + 1] == "thousand":
            y = 2000
            if i + 2 < len(tk) and tk[i + 2] in _TENS:
                y += _TENS[tk[i + 2]] * 10 + (_ONES.get(tk[i + 3], 0) if i + 3 < len(tk) else 0)
            elif i + 2 < len(tk) and tk[i + 2] in _ONES:
                y += _ONES[tk[i + 2]]
            out.add(str(y))
    return out


def source_table(ep: Path) -> dict[str, dict[str, str]]:
    """raw/SOURCES.md rows keyed by file basename: {url, license, author}."""
    p = ep / "raw" / "SOURCES.md"
    rows: dict[str, dict[str, str]] = {}
    if not p.is_file():
        return rows
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and not set(cells[0]) <= set("-: ") and cells[0].lower() != "file":
            rows[Path(cells[0]).name.lower()] = {
                "url": cells[1], "license": cells[2], "author": cells[3] if len(cells) > 3 else ""}
    return rows


def _used(c: Ctx) -> list[tuple[dict, str]]:
    out = []
    for b in c.beats:
        for k in ("source_id", "overlay_asset", "pip_asset"):
            if b.get(k):
                out.append((b, b[k]))
    return out


def check(c: Ctx) -> None:
    v = c.v
    beats = c.beats
    if not beats:
        c.skip("CNT: no scene_plan.json")
        return
    scored = [(b["match_score"], b) for b in beats
              if b.get("match_score") and (b.get("primary_source") or "local") == "local"]
    scored.sort(key=lambda x: x[0])
    thr = float(v["siglip_warn"])
    weak = [s for s in scored if s[0] < thr]
    for s, b in weak:
        c.emit("CNT-001", f"SigLIP {s:.3f} < {thr}: \"{c.speech(b)[:60]}\" vs {b.get('source_id')}",
               beat=b["id"], t=c.final_t(b["start_time"]), score=round(s, 3),
               fix={"action": "replace_asset", "beat": b["id"], "avoid": [b.get("source_id")]})
    if not weak and scored and len({round(x[0], 3) for x in scored}) > 2:
        w = ", ".join(f"beat {b['id']} {s:.3f}" for s, b in scored[: int(v["siglip_weakest"])])
        c.emit("CNT-001", f"weakest matches (all above {thr}): {w}", sev="info")
    generic = frozenset(polish.DEFAULTS["generic_terms"])
    for b in beats:
        a = c.assets.get(b.get("source_id") or "") or {}
        sp = c.speech(b, pad=1.0)
        ay = set(_YEAR.findall(a.get("description", "")))
        sy = spoken_years(sp)
        gap = min((abs(int(a1) - int(b1)) for a1 in ay for b1 in sy), default=0)
        if ay and sy and not ay & sy:
            c.emit("CNT-002", f"{b.get('source_id')} is described as {'/'.join(sorted(ay))} but the "
                              f"speech says {'/'.join(sorted(sy))}", beat=b["id"],
                   t=c.final_t(b["start_time"]), sev="warn" if gap >= 2 else "info",
                   fix={"action": "replace_asset", "beat": b["id"], "avoid": [b.get("source_id")]})
        if (b.get("primary_source") or "local") == "stock" and b.get("search_queries"):
            q = polish.terms(" ".join(b["search_queries"]), generic)
            if q and not q & polish.terms(sp, generic) and (b.get("match_score") or 1) < thr:
                c.emit("CNT-003", f"stock query {b['search_queries']} has nothing to do with the speech",
                       beat=b["id"], t=c.final_t(b["start_time"]))
    _vision(c)
    _licenses(c)
    for b in beats:
        if b.get("clip_audio"):
            a = c.assets.get(b.get("source_id") or "") or {}
            fp = a.get("filepath")
            if fp and Path(fp).is_file():
                r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                    "stream=index", "-of", "csv=p=0", fp], capture_output=True,
                                   text=True, check=False)
                if not r.stdout.strip():
                    c.emit("CNT-006", f"clip_audio is on but {a['id']} has no audio", beat=b["id"],
                           t=c.final_t(b["start_time"]), fix={"action": "set_field", "beat": b["id"],
                                                            "field": "clip_audio", "value": None})
    seen: dict[str, str] = {}
    for _, aid in _used(c):
        fp = (c.assets.get(aid) or {}).get("filepath")
        if fp and Path(fp).is_file() and Path(fp).stat().st_size < 50e6:
            h = hashlib.sha1(Path(fp).read_bytes()).hexdigest()
            if h in seen and seen[h] != aid:
                c.emit("CNT-007", f"{aid} is identical to {seen[h]}")
            seen.setdefault(h, aid)


def _vision(c: Ctx) -> None:
    """CNT-008: beats whose chosen asset has a local-VLM score under ``vision.min_asset_score``
    (the score stamped on the beat by the vision stage, else the cached score of the asset)."""
    from src.vision_score import load_asset_details, settings

    thr = float(settings(c.cfg)["min_asset_score"])
    details = c.cached("vision", lambda: load_asset_details(c.work))
    for b in c.beats:
        aid = (b.get("stock_asset_id") if (b.get("primary_source") or "local") == "stock"
               else b.get("source_id")) or ""
        score, flags = b.get("asset_score"), list(b.get("asset_flags") or [])
        if score is None and aid in details:
            score, flags = details[aid].get("score"), list(details[aid].get("flags") or [])
        if score is None or float(score) >= thr:
            continue
        why = f" ({', '.join(flags)})" if flags else ""
        c.emit("CNT-008", f"{aid or 'beat media'} scores {float(score):.0f}/100 on the vision "
                          f"rubric, below the minimum {thr:.0f}{why}", beat=b["id"],
               t=c.final_t(b["start_time"]), score=float(score), flags=flags, asset=aid,
               fix={"action": "replace_asset", "beat": b["id"], "avoid": [aid] if aid else []})


def _licenses(c: Ctx) -> None:
    src = source_table(c.ep)
    desc = ""
    dp = c.out / "description.txt"
    if dp.is_file():
        desc = dp.read_text(encoding="utf-8", errors="ignore").lower()
    need_credit: dict[str, str] = {}
    done: set[str] = set()
    for b, aid in _used(c):
        if aid in done:
            continue
        done.add(aid)
        a = c.assets.get(aid) or {}
        fp = a.get("filepath") or ""
        name = Path(fp).name.lower() if fp else ""
        row = src.get(name)
        lic = (row or {}).get("license", "")
        url = (row or {}).get("url", "")
        if not row:
            side = Path(fp + ".txt") if fp else None
            text = side.read_text(encoding="utf-8", errors="ignore") if side and side.is_file() else ""
            m = re.search(r"licen[sc]e\s*[:=]\s*(.+)", text, re.IGNORECASE)
            lic, url = (m.group(1).strip() if m else ""), ("sidecar" if m else "")
        if not lic or not url:
            c.emit("CNT-004", f"asset {aid} has no source/licence (not in raw/SOURCES.md or sidecar)",
                   beat=b["id"], t=c.final_t(b["start_time"]), asset=aid)
        elif re.search(r"cc[- ]by|attribution|share[- ]?alike|\bsa\b", lic, re.IGNORECASE) \
                and not re.search(r"cc0|public domain", lic, re.IGNORECASE):
            need_credit[aid] = (row or {}).get("author", "")
    for b in c.beats:
        if b.get("stock_asset_id") and not b.get("license_type"):
            c.emit("CNT-004", f"stock asset {b['stock_asset_id']} has no licence recorded", beat=b["id"],
                   t=c.final_t(b["start_time"]))
        elif b.get("stock_asset_id") and re.search(r"cc[- ]by", str(b.get("license_type")), re.IGNORECASE):
            need_credit[b["stock_asset_id"]] = ""
    if need_credit:
        if not desc:
            c.emit("CNT-005", "licences that require credit are used but out/description.txt is missing")
        else:
            for aid, author in need_credit.items():
                if (author and author.lower() not in desc) and aid.lower() not in desc:
                    c.emit("CNT-005", f"{aid}: credit to {author or 'the author'!r} is not in the description",
                           asset=aid)
