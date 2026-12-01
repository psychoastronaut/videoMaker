"""Area 3: script vs the spoken transcript (word alignment)."""

from __future__ import annotations

import difflib
import itertools
import re
from typing import Any

from src.validate.core import Ctx, fmt_t, rule

rule("SCR-001", "warn", "Word error rate between script and transcript", "wer_warn / wer_error (error)",
     "listen to the flagged spans; re-record the lines that differ, then `retime <ep>`")
rule("SCR-002", "warn", "Script lines missing in the voice", "run of >= 4 words",
     "record the missing line (or delete it from the script), then `retime <ep>`")
rule("SCR-003", "warn", "Extra spoken text that is not in the script", "run of >= 4 words",
     "cut the extra take from the recording, or add it to the script, then `retime <ep>`")
rule("SCR-004", "error", "Repeated phrase / restart (retake left in the recording)", "retake_ngram words in retake_window s",
     "cut the first take out of the recording and run `audio <ep>` + `retime <ep>`")
rule("SCR-005", "warn", "Stutter / doubled word", "same word twice in a row",
     "cut the repeat in the recording, `audio <ep>`, `retime <ep>`")
rule("SCR-006", "warn", "Pause too long", "pause_mid inside a sentence, pause_end after one",
     "shorten with `audio <ep>` (audio.max_pause) or cut it in the recording", "audio")
rule("SCR-007", "warn", "A number or technical name was spoken differently", "script token vs heard",
     "check the pronunciation at that time; re-record that word, then `retime <ep>`")

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
NUMW = frozenset(_ONES + [t for t in _TENS if t != "_"] + ["hundred", "thousand", "million", "point"])


def _n2w(n: int) -> list[str]:
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (_n2w(n % 100) if n % 100 else [])
    if n < 1_000_000:
        return _n2w(n // 1000) + ["thousand"] + (_n2w(n % 1000) if n % 1000 else [])
    return [str(n)]


def num_words(tok: str) -> list[str]:
    """'1990' -> nineteen ninety; '2.2' -> two point two; '353' -> three hundred fifty three."""
    tok = tok.replace(",", "")
    if "." in tok:
        a, _, b = tok.partition(".")
        return num_words(a) + ["point"] + [w for d in b for w in _n2w(int(d))]
    n = int(tok)
    if 1100 <= n <= 2099 and n % 100 and not 2000 <= n <= 2009:
        return _n2w(n // 100) + (["oh"] + _n2w(n % 100) if n % 100 < 10 else _n2w(n % 100))
    return _n2w(n)


_BR = (("metres", "meters"), ("metre", "meter"), ("litre", "liter"), ("colour", "color"),
       ("centre", "center"))


def _us(w: str) -> str:
    for a, b in _BR:
        w = w.replace(a, b)
    return w


def tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    out: list[str] = []
    text = re.sub(r"([a-z])(\d)", r"\1 \2", re.sub(r"(\d)([a-z])", r"\1 \2", text))
    for raw in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,][0-9]+)?", text.replace("-", " ")):
        if raw[0].isdigit():
            try:
                out += num_words(raw)
            except ValueError:
                out.append(raw)
        else:
            out.append(_us(raw.replace("'s", "").replace("'", "")))
    return out


def clean_script(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ">", "|", "---", "//")):
            continue
        s = re.sub(r"\[[^\]]*\]|\([^)]*\)|[*_`]", "", s)
        keep.append(s.strip())
    return " ".join(k for k in keep if k)


def heard_tokens(words: list[dict[str, Any]]) -> tuple[list[str], list[float]]:
    toks, times = [], []
    prev = ""
    for w in words:
        txt = w["word"].strip()
        if txt[:1] in ".," and txt[1:2].isdigit() and prev[-1:].isdigit():
            # whisper splits "2.2" into " 2" + ".2": rejoin before number expansion
            toks[-1:] = tokens(prev + txt)
            times[-1:] = [times[-1]] + [times[-1]] * (len(tokens(prev + txt)) - 1)
            prev = prev + txt
            continue
        prev = txt
        for t in tokens(w["word"]):
            toks.append(t)
            times.append(float(w["start"]))
    return toks, times


def check(c: Ctx) -> None:
    v = c.v
    if c.transcript.get("synthetic"):
        c.skip("SCR: transcript is synthetic (no real speech)")
        return
    words = c.words
    script = clean_script(c.script_text)
    if not words or not script:
        c.skip("SCR: needs raw/script.* and a transcript with words")
        return
    ref = tokens(script)
    hyp, ht = heard_tokens(words)
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
    errs = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
    wer = errs / max(len(ref), 1)
    if wer > float(v["wer_warn"]):
        c.emit("SCR-001", f"WER {wer:.0%} between the script and what was said",
               sev="error" if wer > float(v["wer_error"]) else "warn", wer=round(wer, 3))
    num_or_tech = lambda w: w in NUMW or w.isdigit() or len(w) >= 9
    for tag, i1, i2, j1, j2 in ops:
        t = ht[min(j1, len(ht) - 1)]
        if tag == "delete" and i2 - i1 >= 4:
            c.emit("SCR-002", f"script line not heard near {fmt_t(t)}: \"{' '.join(ref[i1:i2])[:80]}\"", t=t)
        elif tag == "insert" and j2 - j1 >= 4:
            c.emit("SCR-003", f"{fmt_t(ht[j1])}: heard \"{' '.join(hyp[j1:j2])[:80]}\" (not in script)",
                   t=ht[j1])
        elif tag in ("replace", "delete") and any(num_or_tech(w) for w in ref[i1:i2]) \
                and i2 - i1 <= 4 and difflib.SequenceMatcher(
                    None, "".join(ref[i1:i2]), "".join(hyp[j1:j2])).ratio() < 0.8:
            c.emit("SCR-007", f"{fmt_t(t)}: script \"{' '.join(ref[i1:i2])}\" heard as "
                              f"\"{' '.join(hyp[j1:j2]) or '(nothing)'}\"", t=t)
    # retakes: an n-gram said again within the window, more often than the script has it
    n, win = int(v["retake_ngram"]), float(v["retake_window"])
    cnt_ref: dict[tuple[str, ...], int] = {}
    for i in range(len(ref) - n + 1):
        g = tuple(ref[i:i + n])
        cnt_ref[g] = cnt_ref.get(g, 0) + 1
    seen: dict[tuple[str, ...], list[int]] = {}
    flagged: list[float] = []
    for i in range(len(hyp) - n + 1):
        g = tuple(hyp[i:i + n])
        prev = [j for j in seen.get(g, []) if ht[i] - ht[j] <= win]
        if prev and len(seen.get(g, [])) >= cnt_ref.get(g, 0) and all(abs(ht[i] - f) > win / 2 for f in flagged):
            flagged.append(ht[i])
            c.emit("SCR-004", f"phrase \"{' '.join(g)}...\" said at {fmt_t(ht[prev[-1]])} and again at "
                              f"{fmt_t(ht[i])} (retake?)", t=ht[prev[-1]], again=round(ht[i], 2))
        seen.setdefault(g, []).append(i)
    pair_ref = {(a, b) for a, b in itertools.pairwise(ref) if a == b}
    for i in range(len(hyp) - 1):
        if hyp[i] == hyp[i + 1] and (hyp[i], hyp[i]) not in pair_ref and len(hyp[i]) > 1:
            c.emit("SCR-005", f"\"{hyp[i]} {hyp[i]}\" at {fmt_t(ht[i])}", t=ht[i])
    # pauses
    for a, b in itertools.pairwise(words):
        gap = float(b["start"]) - float(a["end"])
        end = a["word"].strip().endswith((".", "?", "!", ":"))
        if gap > float(v["pause_end"] if end else v["pause_mid"]):
            c.emit("SCR-006", f"pause of {gap:.1f}s {'after a sentence' if end else 'inside a sentence'}"
                              f" at {fmt_t(float(a['end']))}", t=float(a["end"]), gap=round(gap, 2),
                   beat=c.beat_at(float(a["end"]) + c.lead))
