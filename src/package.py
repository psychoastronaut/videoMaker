"""Stage 7 "package": thumbnails, title candidates and the YouTube description for an episode.

Outputs in ``out/``: ``thumb_N_<layout>.jpg`` + ``thumbs_sheet.png`` + ``thumbs_report.json``,
``titles.md``, ``description.txt``, ``tags.txt`` and everything together in ``youtube_pack.md``.
The local LLM (Ollama) writes the creative parts under the brand's manifesto and title style; a
rule-based fallback produces the same files without it (``--no-llm`` or LLM down).  Facts are checked
against the script: invented numbers or words are rejected.  Language = the script's language.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rich.console import Console

from src import brand as brandmod
from src import thumbs
from src.common import load_config, read_json, write_json

console = Console()

LANG_NAMES = {"en": "English", "pt": "Portuguese (Brazil)", "es": "Spanish", "fr": "French",
              "de": "German", "it": "Italian"}
STR = {
    "en": {"chapters": "Chapters", "credits": "Credits", "intro": "Intro", "before": "BEFORE",
           "after": "AFTER", "music": "Music", "media": "Media", "links": "Links",
           "website": "Website", "github": "Source code", "support": "Support the channel",
           "comment": "Pinned comment idea", "ask": "Where have you seen this happen?", "lesson": "The lesson"},
    "pt": {"chapters": "Capítulos", "credits": "Créditos", "intro": "Introdução",
           "before": "ANTES", "after": "DEPOIS", "music": "Música", "media": "Mídia",
           "links": "Links", "website": "Site", "github": "Código-fonte",
           "support": "Apoie o canal", "comment": "Ideia de comentário fixado",
           "ask": "Onde você já viu isso acontecer?", "lesson": "A lição"},
    "es": {"chapters": "Capítulos", "credits": "Créditos", "intro": "Introducción",
           "before": "ANTES", "after": "DESPUÉS", "music": "Música", "media": "Medios",
           "links": "Enlaces", "website": "Sitio web", "github": "Código fuente",
           "support": "Apoya el canal", "comment": "Idea de comentario fijado",
           "ask": "¿Dónde has visto que ocurra esto?", "lesson": "La lección"},
}
STOP = frozenset(
    ["the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "from", "by", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "as", "not", "no", "so", "if", "then", "than", "too", "very", "can", "could", "would", "should", "will", "just", "into", "over", "about", "after", "before", "up", "out", "we", "you", "they", "he", "she", "his", "her", "their", "our", "your", "i", "my", "me", "do", "did", "does", "done", "has", "have", "had", "what", "which", "who", "how", "why", "when", "where", "there", "here", "all", "any", "some", "one", "more", "most", "also", "o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "que", "e", "ou", "mas", "se", "foi", "são", "ser", "é", "um", "uns", "umas", "ao", "à", "seu", "sua"])
GENERIC = frozenset(["story", "journey", "secret", "secrets", "truth", "mistake", "mistakes", "fix", "problem", "guide", "tale", "lesson", "mystery", "amazing", "incredible", "ultimate", "everything", "something", "thing", "things", "nobody", "never", "always", "about", "really", "story"])
CLICKBAIT = ("you won't believe", "you wont believe", "shocking", "insane", "mind-blowing",
             "mind blowing", "gone wrong", "must watch", "secret they", "nobody tells you",
             "will blow your mind", "incrível", "chocante", "você não vai acreditar")


# --------------------------------------------------------------------------- script facts


def language(ep: Path, cfg: dict[str, Any]) -> str:
    try:
        lang = str(read_json(ep / "work" / "transcript.json").get("language") or "")
    except (OSError, ValueError):
        lang = ""
    lang = lang or str((cfg.get("transcription", {}) or {}).get("language") or "en")
    return lang.lower()[:2]


def script_text(ep: Path) -> tuple[str, str]:
    """(text, title) of the episode: ``raw/script*.md|txt`` (best), else the transcript."""
    title = ""
    for p in sorted((ep / "raw").glob("script*")):
        if p.suffix.lower() in (".md", ".txt") and "leitura" not in p.name:
            lines = []
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("#"):
                    t = re.sub(r"^#+\s*(episode|episodio|episódio)\s*:\s*", "", ln, flags=re.IGNORECASE)
                    title = title or t.lstrip("# ").strip()
                elif ln.strip() and not ln.lstrip().startswith(("<!--", "---", "|")):
                    lines.append(ln.strip())
            if lines:
                return "\n".join(lines), title
    try:
        t = read_json(ep / "work" / "transcript.json")
        return str(t.get("full_text") or ""), title
    except (OSError, ValueError):
        return "", title


def stem(w: str) -> str:
    return re.sub(r"[^a-z0-9à-ÿ]", "", w.lower())[:4]


def content_stems(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[A-Za-zÀ-ÿ0-9]+", text)
            if len(w) > 2 and w.lower() not in STOP}


_ONES = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
_TENS = {w: 10 * i for i, w in enumerate(
    ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]) if w != "_"}
_SCALE = {"hundred": 100, "thousand": 1000}
_UNITS = {"micrometre": "µm", "micrometer": "µm", "micrometres": "µm", "micrometers": "µm",
          "nanometre": "nm", "nanometer": "nm", "nanometres": "nm", "nanometers": "nm",
          "millimetre": "mm", "millimeter": "mm", "millimetres": "mm", "millimeters": "mm",
          "kilometre": "km", "kilometer": "km", "kilometres": "km", "kilometers": "km",
          "metre": "m", "meter": "m", "metres": "m", "meters": "m", "percent": "%",
          "seconds": "s", "volts": "V", "watts": "W", "hertz": "Hz", "years": "years",
          "days": "days", "hours": "hours", "minutes": "min", "dollars": "$", "kilograms": "kg",
          "µm": "µm", "nm": "nm", "mm": "mm", "km": "km", "%": "%"}


def numbers_in(text: str) -> set[str]:
    """Normalised numbers of ``text``: digits (``2.2``, ``1990``) and spelled-out ones
    (``two point two`` -> ``2.2``, ``nineteen ninety-three`` -> ``1993``)."""
    out = {m.replace(",", "") for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    toks = re.findall(r"[a-z]+|\d+", text.lower().replace("-", " "))
    i = 0
    while i < len(toks):
        v, j = _parse_spoken(toks, i)
        if v is not None:
            out.add(v)
            i = j
        else:
            i += 1
    return out


def _parse_spoken(toks: list[str], i: int) -> tuple[str | None, int]:
    def num(k: int) -> tuple[int | None, int]:
        total, cur, seen, j = 0, 0, False, k
        while j < len(toks):
            t = toks[j]
            if t in _ONES:
                cur += _ONES[t]
            elif t in _TENS:
                cur += _TENS[t]
            elif t in _SCALE:
                cur = max(cur, 1) * _SCALE[t]
                if t == "thousand":
                    total, cur = total + cur, 0
            elif t == "and" and seen and j + 1 < len(toks) and toks[j + 1] in {**_ONES, **_TENS}:
                j += 1
                continue
            else:
                break
            seen = True
            j += 1
        return (total + cur if seen else None), j

    if toks[i] in ("seventeen", "eighteen", "nineteen", "twenty") and i + 1 < len(toks) \
            and toks[i + 1] in {**_TENS, **{k: v for k, v in _ONES.items() if v >= 10}}:
        b, j2 = num(i + 1)   # year spoken in two halves: "nineteen ninety three"
        if b is not None and 10 <= b <= 99:
            return str(_ONES.get(toks[i], 20) * 100 + b), j2
    a, j = num(i)
    if a is None or toks[i] == "and":
        return None, i
    if j < len(toks) and toks[j] == "point":
        k, digits = j + 1, ""
        while k < len(toks) and toks[k] in _ONES and _ONES[toks[k]] < 10:
            digits += str(_ONES[toks[k]])
            k += 1
        if digits:
            return f"{a}.{digits}", k
    return str(a), j


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zµ%]+|\d+(?:\.\d+)?", text.lower().replace("-", " "))


def _nstem(w: str) -> str:
    return _UNITS.get(w, w.rstrip("s")[:6])


def number_windows(text: str) -> list[tuple[str, set[str]]]:
    """[(number, {stems of the 3 tokens after it})] for digit and spelled-out numbers."""
    toks = _tokens(text)
    out: list[tuple[str, set[str]]] = []
    i = 0
    while i < len(toks):
        if toks[i][0].isdigit():
            v, j = toks[i], i + 1
        else:
            v, j = _parse_spoken(toks, i)
        if v is None:
            i += 1
            continue
        out.append((v, {_nstem(w) for w in toks[j:j + 3] if w not in STOP or w in _UNITS}))
        i = max(j, i + 1)
    return out


def bad_claims(title: str, script: str) -> list[str]:
    """Numbers of ``title`` that do not occur in the script next to the same unit/noun."""
    have = number_windows(script)
    bad = []
    toks = _tokens(title)
    i = 0
    while i < len(toks):
        if toks[i][0].isdigit():
            v, j = toks[i], i + 1
        else:
            v, j = _parse_spoken(toks, i)
        if v is None:
            i += 1
            continue
        i = max(j, i + 1)
        if v == "1" and not toks[i - 1][0].isdigit():
            continue          # "one" as a pronoun ("One Mistake")
        nouns = [_nstem(w) for w in toks[j:j + 2] if w not in STOP or w in _UNITS]
        if not any(v == hv and (not nouns or any(n in win for n in nouns)) for hv, win in have):
            bad.append(f"{v} {toks[j]}" if j < len(toks) else v)
    return bad


def grounded(text: str, script: str, floor: float = 0.7) -> bool:
    """True when at least ``floor`` of the content words of ``text`` occur in the script."""
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", text) if len(w) > 3 and w.lower() not in STOP]
    if not words:
        return True
    have = content_stems(script)
    return sum(stem(w) in have for w in words) / len(words) >= floor


def clean_lines(lines: Any, max_words: int = 4, max_lines: int = 3) -> list[str]:
    """Short thumbnail lines: at most ``max_words`` per line and ``max_lines`` lines."""
    out: list[str] = []
    if isinstance(lines, str):
        lines = [lines]
    for ln in lines or []:
        words = re.sub(r"[\"“”*_#]", "", str(ln)).split()
        for k in range(0, len(words), max_words):
            chunk = " ".join(words[k:k + max_words]).strip(" -—:;,")
            if chunk:
                out.append(chunk)
    return out[:max_lines]


# --------------------------------------------------------------------------- thumbnail copy


_CONTRAST_PAIRS = [("perfect", "wrong"), ("sharp", "blurry"), ("worked", "failed"),
                   ("success", "failure"), ("expected", "actual"), ("planned", "actual"),
                   ("small", "huge"), ("cheap", "expensive"), ("fast", "slow")]


def number_fact(script: str) -> dict[str, Any] | None:
    """First number followed by a unit in the script -> {value, caption_lines}."""
    toks = re.findall(r"[A-Za-zµ%]+|\d+(?:\.\d+)?", script.replace("-", " "))
    low = [t.lower() for t in toks]
    for i in range(len(toks)):
        v, j = _parse_spoken(low, i) if not toks[i][0].isdigit() else (toks[i], i + 1)
        if v is None or j >= len(low) or low[j] not in _UNITS:
            continue
        cap = [w for w in toks[j + 1:j + 4] if w.lower() not in ("and", "the", "a")]
        while cap and cap[-1].lower() in STOP:
            cap.pop()
        return {"value": f"{v} {_UNITS[low[j]]}".replace(" %", "%"),
                "caption_lines": clean_lines([" ".join(cap)]) if cap else []}
    return None


def rule_copy(script: str, title: str, lang: str) -> dict[str, Any]:
    """Thumbnail text without an LLM: headline from the title, a unit figure, contrast words."""
    s = STR.get(lang, STR["en"])
    head = clean_lines(title or script.split(".")[0], 4, 3) if (title or script) else []
    low = script.lower()
    contrast: list[str] = []
    for a, b in _CONTRAST_PAIRS:
        if a in low and b in low:
            contrast = [a, b]
            break
    return {"headline": head, "figure": number_fact(script) or {}, "contrast": contrast,
            "before": s["before"], "after": s["after"], "concepts": []}


def validate_copy(raw: dict[str, Any], script: str, lang: str) -> dict[str, Any]:
    """Keep only grounded parts of an LLM thumbnail copy proposal (no invented facts)."""
    s = STR.get(lang, STR["en"])
    out: dict[str, Any] = {"before": s["before"], "after": s["after"]}
    nums = numbers_in(script)
    head = [ln for ln in clean_lines(raw.get("headline"), 4, 3)
            if all(n in nums for n in re.findall(r"\d+(?:\.\d+)?", ln))]
    out["headline"] = head if head and grounded(" ".join(head), script, 0.6) else []
    fig = raw.get("figure") or {}
    val = str(fig.get("value") or "").strip()
    for word, sym in _UNITS.items():
        val = re.sub(rf"(?<=\d) {word}\b", f" {sym}", val, flags=re.IGNORECASE) if len(word) > 3 else val
    if val and all(n in nums for n in re.findall(r"\d+(?:\.\d+)?", val)) \
            and re.search(r"\d", val) and len(val) <= 14:
        cap = clean_lines(fig.get("caption"), 4, 2)
        ok = bool(cap) and grounded(" ".join(cap), script, 0.6) \
            and cap[-1].split()[-1].lower() not in STOP and len(" ".join(cap).split()) >= 2
        out["figure"] = {"value": val, "caption_lines": cap if ok else []}
    else:
        out["figure"] = {}
    words = [str(w).strip() for w in (raw.get("contrast") or []) if str(w).strip()][:2]
    have = content_stems(script)
    out["contrast"] = words if len(words) == 2 and all(
        stem(w) in have and len(w.split()) == 1 for w in words) else []
    out["concepts"] = select_concepts(
        [(t[:80], p) for t, p in parse_vs_items(raw.get("concepts"), "concept")], 3)
    return out


def merge_copy(llm_copy: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    out = dict(rules)
    for k in ("headline", "figure", "contrast", "concepts"):
        if llm_copy.get(k):
            out[k] = llm_copy[k]
    return out


# --------------------------------------------------------------------------- titles


PATTERNS = {
    "contradiction": "two short clauses: what was said or measured, then the turn "
                     "('The Test Said Perfect. The Mirror Was Wrong.')",
    "perfect_wrong": "it looked right, but one detail was wrong ('X Was Perfect. Just the Wrong Shape.')",
    "small_cause": "a small cause with a huge effect, only if the script states the causality",
    "postmortem": "dry post-mortem statement of what the engineers did ('Engineers Built a Test "
                  "to Match the Mistake')",
    "search_question": "a plain search-style question or topic ('Why X's First Photos Were Blurry')",
    "lesson": "the lesson as an imperative ('Don't Trust the Test You Like')",
}
_TENSION = frozenset(["wrong", "mistake", "flaw", "flawed", "blind", "blinded", "failed", "fail", "broke", "broken", "blurry", "perfect", "confident", "nobody", "never", "missed", "ignored", "dismissed", "assembled", "worn", "error", "errors", "lied", "overlooked"])
_TURN = re.compile(r"(\bbut\b|\byet\b|\bjust the\b|\bonly\b|\binstead\b|\bwasn't\b|\bwas wrong\b|"
                   r"\bdidn't\b|\bdid not\b|\bnobody\b)", re.IGNORECASE)
WEIGHTS = {"curiosity": 0.30, "specificity": 0.20, "tone": 0.20, "search": 0.15, "length": 0.15}

# YouTube-hook tone (brand title_style.youtube_hooks: true): a curiosity-gap opener or named stakes
# counts as attention, so a punchy honest hook is not scored down for lacking dry 'antithesis'.
_HOOK_OPEN = re.compile(r"^\s*(how|why|what|when|the|this|inside|meet|i |we |they )", re.IGNORECASE)
_STAKES = frozenset(["billion", "billion-dollar", "dollar", "dollars", "million", "blind", "blinded",
                     "launched", "couldn't", "couldnt", "can't", "cant", "nobody", "everyone",
                     "real", "fake", "hidden", "worst", "impossible", "broke", "disaster", "tiny",
                     "single", "first", "zero", "only"])


def pattern_of(title: str) -> str:
    """Best-guess title pattern (see ``PATTERNS``)."""
    t = title.strip()
    low = t.lower()
    if re.match(r"^(why|how|what|when|who)\b", low) or t.endswith("?"):
        return "search_question"
    if re.match(r"^(don't|do not|never|always|trust|stop|check|test|question)\b", low) \
            or "lesson" in low:
        return "lesson"
    if re.search(r"\bperfect\w*\b.*\b(wrong|but|just|except)\b|\bjust the wrong\b", low):
        return "perfect_wrong"
    if re.search(r"[.:;—]\s+\S", t) and _TURN.search(t) or re.search(r"[.]\s+[A-Z]", t):
        return "contradiction"
    if re.search(r"\b(engineers?|team|crew)\b.*\b(built|made|assembled|ground|shipped)\b|post-mortem", low):
        return "postmortem"
    if re.search(r"\b(worn|small|tiny|single|one)\b.*\b(blinded|broke|caused|ruined|killed)\b", low) \
            or re.search(r"\bblinded|\bruined\b", low):
        return "small_cause"
    return "contradiction" if _TURN.search(t) else "postmortem"


def script_terms(script: str) -> tuple[list[str], set[str]]:
    """(most frequent specific stems of the script, all content stems)."""
    freq: dict[str, int] = {}
    for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", script):
        if w.lower() not in STOP and w.lower() not in GENERIC:
            freq[stem(w)] = freq.get(stem(w), 0) + 1
    top = [k for k, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:8]]
    return top, content_stems(script)


def score_title(title: str, script: str, style: dict[str, Any], penalty: int = 0
                ) -> dict[str, Any]:
    """Attractiveness rubric (0-100) of a title: curiosity/contradiction 30 %, verifiable
    specificity 20 %, dry tension 20 %, search clarity 15 %, length 15 %; minus penalties for
    shouted caps, '!', clickbait, claims the script does not make and bare measurements.
    ``penalty`` is subtracted for weaker sources (plain script sentences)."""
    mx = int(style.get("max_chars") or 60)
    n = len(title)
    low = title.lower()
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", title)]
    content = [w for w in words if len(w) > 3 and w.lower() not in STOP]
    top, have = script_terms(script)
    notes: list[str] = []
    pen = float(penalty)
    clauses = [c for c in re.split(r"(?<=[.:;?])\s+|\s+[—-]\s+", title) if c.strip()]
    tension_words = sum(w.lower() in _TENSION for w in words)
    has_turn = bool(_TURN.search(title)) or len(clauses) >= 2
    antithesis = any(a in low and b in low for a, b in _CONTRAST_PAIRS) or (
        "perfect" in low and "wrong" in low)
    yt = bool(style.get("youtube_hooks"))  # brand opts into attention-grabbing hooks
    hook_open = bool(_HOOK_OPEN.match(title))
    stakes = sum(w.lower() in _STAKES for w in words)
    # 1 curiosity / contradiction
    cur = 35 + (35 if antithesis else 0) + (20 if has_turn else 0) + 10 * min(tension_words, 2)
    if yt:
        cur += (25 if hook_open else 0) + 10 * min(stakes, 2)
    cur = min(100, cur)
    # 2 verifiable specificity: one fact, not several
    spec_words = [w for w in content if stem(w) in have and w.lower() not in GENERIC]
    nums = number_windows(title)
    bad = bad_claims(title, script)
    spec = 40 if len(spec_words) < 2 else 100 if len(spec_words) <= 5 else 70
    if len(nums) >= 2:
        spec -= 30
        notes.append("several numbers (fact dump)")
    if nums and not bad:
        spec = min(100, spec + 5)
    if nums and cur < 60:
        spec -= 20
        notes.append("number without tension")
    if len(spec_words) < 2 and not nums:
        notes.append("vague: fewer than 2 specific words from the script")
    # 3 dry tone / irony (or hook energy, for a YouTube-tone brand)
    tone = min(100, 25 + 25 * tension_words + (25 if antithesis else 0) + (15 if has_turn else 0))
    if yt:
        tone = min(100, max(tone, 45 + (20 if hook_open else 0) + 15 * min(stakes, 2)))
    if not tension_words and not has_turn and not (yt and (hook_open or stakes)):
        notes.append("flat tone (no tension)")
    # 4 search clarity: names the subject
    subj = sum(stem(w) in top for w in content) + sum(
        w[:1].isupper() and stem(w) in have for w in content[1:])
    search = 100 if subj >= 1 else 30
    # 5 length 35-55
    length = 100 if 35 <= n <= 55 else 70 if 25 <= n < 35 or 55 < n <= mx else 40 if n < 25 else 0
    if n > mx:
        notes.append(f"{n} chars > {mx}")
    # bare measurement titles
    if nums and len(words) <= 4 and not tension_words and not has_turn and not (yt and hook_open):
        pen += 30
        notes.append("bare measurement (no sentence)")
    if not style.get("allow_exclamation", False) and "!" in title:
        pen += 25
        notes.append("exclamation mark")
    acr = set(re.findall(r"\b[A-Z]{2,5}\b", script))
    if [w for w in re.findall(r"\b[A-ZÀ-Ý]{4,}\b", title) if w not in acr] \
            and not style.get("allow_caps", False):
        pen += 25
        notes.append("shouted caps")
    if re.search(r"\bpoint\b", low) and any(w in _ONES for w in _tokens(title)):
        pen += 15
        notes.append("spelled-out decimals (use digits)")
    if any(c in low for c in CLICKBAIT):
        pen += 30
        notes.append("clickbait phrase")
    if bad:
        pen += 60
        notes.append("number/unit not as in the script: " + ", ".join(bad))
    if content and sum(stem(w) in have for w in content) / len(content) < 0.5:
        pen += 15
        notes.append("less than half of the words are in the script")
    caps = [w for w in re.findall(r"(?<!^)(?<![.:?!] )\b[A-ZÀ-Ý][a-zà-ÿ]{3,}", title)
            if stem(w) not in have and w.lower() not in STOP]
    title_case = len(content) > 2 and sum(w[:1].isupper() for w in content) / len(content) >= 0.6
    if caps and not title_case:
        pen += 10 * len(caps)
        notes.append("unknown name: " + ", ".join(caps))
    crit = {"curiosity": cur, "specificity": max(spec, 0), "tone": tone, "search": search,
            "length": length}
    total = sum(WEIGHTS[k] * v for k, v in crit.items()) - pen
    return {"title": title, "chars": n, "score": max(0, min(100, round(total))), "notes": notes,
            "criteria": crit, "penalty": round(pen), "pattern": pattern_of(title)}


def select_titles(ranked: list[dict[str, Any]], k: int = 8) -> list[dict[str, Any]]:
    """Top ``k`` by score with variety (max 2 per pattern) that always includes one 'search-safe'
    title (names the subject, plain) and one 'curiosity' title (highest tension/contradiction)."""
    ok = [r for r in ranked if r["score"] >= 45] or ranked[:3]
    safe = max((r for r in ok if r["criteria"]["search"] == 100 and r["chars"] <= 60),
               key=lambda r: (r["criteria"]["search"] + r["criteria"]["length"]
                              + r["criteria"]["specificity"] + (30 if r["pattern"] in
                              ("search_question", "postmortem") else 0), r["score"]),
               default=None)
    curious = max(ok, key=lambda r: (r["criteria"]["curiosity"], r["score"]), default=None)
    out: list[dict[str, Any]] = []
    count: dict[str, int] = {}
    for r in ok:
        if len(out) >= k:
            break
        if count.get(r["pattern"], 0) >= 3:
            continue
        count[r["pattern"]] = count.get(r["pattern"], 0) + 1
        out.append(r)
    for r in (safe, curious):
        if r is not None and r not in out:
            keep = [x for x in out if x is not safe and x is not curious]
            if len(out) >= k and keep:
                out.remove(min(keep, key=lambda x: x["score"]))
            out.append(r)
    for r in out:
        r["roles"] = [name for name, x in (("search-safe", safe), ("curiosity", curious))
                      if x is not None and x["title"] == r["title"]]
    out.sort(key=lambda r: -r["score"])
    return out


def shorten(text: str, mx: int = 60) -> str:
    text = re.sub(r"\s+", " ", text).strip(" .")
    if len(text) <= mx:
        return text
    cut = text[:mx].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-")


def rule_titles(script: str, title: str, b: dict[str, Any], mx: int) -> list[str]:
    """Title candidates without an LLM: heading, key sentences and the number fact."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", script.replace("\n", " ")) if s.strip()]
    out: list[str] = []
    if title:
        out.append(shorten(title, mx))
    for key in ("lesson", "lição", "licao"):
        for s in sents:
            if s.lower().startswith(key):
                nxt = sents[sents.index(s) + 1] if sents.index(s) + 1 < len(sents) else s
                out.append(shorten(nxt, mx))
    scored = sorted((s for s in sents if 25 <= len(s) <= mx),
                    key=lambda s: -(len(numbers_in(s)) + any(a in s.lower() and b in s.lower()
                                                            for a, b in _CONTRAST_PAIRS)))
    out += [s.rstrip(".") for s in scored[:6]]
    if "post-mortem" in str(b.get("title_style")).lower() and title:
        out.append(shorten(f"Post-mortem: {title}", mx))
    seen: set[str] = set()
    uniq = []
    for t in out:
        if t and t.lower() not in seen:
            seen.add(t.lower())
            uniq.append(t)
    return uniq[:8]


_PAIR_PREF = {"stamp": ("contradiction", "perfect_wrong"),
              "before_after": ("search_question", "postmortem"),
              "big_number": ("small_cause", "postmortem"),
              "hero": ("lesson", "postmortem")}


def pair_titles(ranked: list[dict[str, Any]], thumbs_items: list[dict[str, Any]]
                ) -> list[dict[str, Any]]:
    """Title per thumbnail by layout: stamp <-> contradiction, before/after <-> search question,
    big number <-> small cause, hero <-> lesson/post-mortem; never repeating the thumbnail text."""
    used: set[str] = set()
    chosen: dict[str, tuple[dict[str, Any], bool]] = {}

    def best_for(t: dict[str, Any], only_pref: bool) -> dict[str, Any] | None:
        tw = {w.lower() for ln in t.get("texts", []) for w in re.findall(r"\w+", ln)}
        pref = _PAIR_PREF.get(t.get("layout", ""), ())
        best = None
        for r in ranked:
            if r["title"] in used or (only_pref and (r.get("pattern") not in pref
                                                     or r["score"] < 45)):
                continue
            words = {w.lower() for w in re.findall(r"\w+", r["title"])}
            adj = r["score"] - 40 * max(len(tw & words) / max(len(tw), 1) - 0.4, 0)
            if best is None or adj > best[0]:
                best = (adj, r)
        return best[1] if best else None

    for only_pref in (True, False):      # first the pattern each layout suits, then the rest
        for t in thumbs_items:
            if t["file"] in chosen:
                continue
            r = best_for(t, only_pref)
            if r:
                used.add(r["title"])
                chosen[t["file"]] = (r, only_pref)
    pairs = []
    for t in thumbs_items:
        if t["file"] in chosen:
            r, hit = chosen[t["file"]]
            why = (f"{t.get('layout')} thumbnail suits a {r.get('pattern')} title" if hit
                   else "best remaining score, no repeated words")
            pairs.append({"thumbnail": t["file"], "title": r["title"], "why": why})
    return pairs


# --------------------------------------------------------------------------- chapters


def align_units(segs: list[dict[str, Any]], script: str) -> list[dict[str, Any]]:
    """Clean script sentences placed on the audio timeline (the Whisper text is often garbled).
    Each sentence takes the transcript segment it matches best (monotonic DP on word overlap plus
    a position prior); sentences sharing a segment split its duration by length."""
    sents = sentences_of(script)
    if not segs or len(sents) < 3:
        return list(segs)
    n, m = len(sents), len(segs)
    ss = [content_stems(x) for x in sents]
    gs = [content_stems(g["text"]) for g in segs]

    def sc(i: int, j: int) -> float:
        a, b = ss[i], gs[j]
        jac = len(a & b) / len(a | b) if a and b else 0.0
        return jac - 0.35 * abs(i / n - j / m)

    best = [[-1e9] * m for _ in range(n)]
    prev = [[0] * m for _ in range(n)]
    for j in range(m):
        best[0][j] = sc(0, j)
    for i in range(1, n):
        run, arg = -1e9, 0
        for j in range(m):
            if best[i - 1][j] > run:
                run, arg = best[i - 1][j], j
            best[i][j] = run + sc(i, j)
            prev[i][j] = arg
    j = max(range(m), key=lambda x: best[n - 1][x])
    pick = [0] * n
    for i in range(n - 1, -1, -1):
        pick[i] = j
        j = prev[i][j]
    units: list[dict[str, Any]] = []
    for jj in sorted(set(pick)):
        idx = [i for i in range(n) if pick[i] == jj]
        seg = segs[jj]
        total_len = sum(len(sents[i]) for i in idx)
        t = float(seg["start"])
        span = float(seg["end"]) - t
        for i in idx:
            d = span * len(sents[i]) / total_len
            units.append({"start": t, "end": t + d, "text": sents[i]})
            t += d
    if units:
        units[0]["start"] = 0.0
    return units


_CUE = re.compile(r"^(here is|here's|how did|why|meet|the lesson|the fix|so |but |then |"
                  r"finally|in the end|first|next|aqui|como |por que|mas |então|a lição)", re.IGNORECASE)


def _topic_shift(segs: list[dict[str, Any]], i: int, w: int = 2) -> float:
    a = content_stems(" ".join(s["text"] for s in segs[max(0, i - w):i]))
    b = content_stems(" ".join(s["text"] for s in segs[i:i + w]))
    if not a or not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def fmt_ts(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def make_chapters(segs: list[dict[str, Any]], duration: float, offset: float,
                  beats: list[dict[str, Any]] | None = None, intro_label: str = "Intro",
                  min_len: float = 10.0, labels: list[str] | None = None) -> list[dict[str, Any]]:
    """Chapters ``[{start, label}]`` in FINAL-video time (``offset`` = intro card length).

    ``segs`` are timed text units (transcript segments or ``align_units`` sentences).  Boundaries
    are where the vocabulary changes (windowed overlap), after a pause or at a discourse cue; 6-9
    chapters for a typical video (about one per 20 s), at least ``min_len`` s apart; the first is
    at 0:00.  Returns [] when the video is too short for 3 chapters of ``min_len`` s."""
    total = duration + offset
    if total < 3 * min_len or len(segs) < 3:
        return []
    cand = []
    for i in range(1, len(segs)):
        start = float(segs[i]["start"])
        pause = start - float(segs[i - 1]["end"])
        sc = _topic_shift(segs, i) + (0.15 if pause >= 0.5 else 0) \
            + (0.25 if _CUE.match(segs[i]["text"].strip()) else 0)
        cand.append((sc, start + offset, i))
    target = max(3, min(9, round(total / 19)))
    gap = max(min_len, total / (2 * target))
    chosen: list[tuple[float, int]] = []
    for sc, t, i in sorted(cand, key=lambda c: -c[0]):
        if t < min_len or total - t < min_len:
            continue
        if all(abs(t - c[0]) >= gap for c in chosen):
            chosen.append((t, i))
        if len(chosen) >= target - 1:
            break
    chosen.sort()
    starts = [(0.0, 0)] + chosen
    if len(starts) < 3:
        # not enough topic shifts: split evenly on unit starts
        starts = [(0.0, 0)]
        for j in range(1, 3):
            tgt = total * j / 3
            i = min(range(1, len(segs)), key=lambda x: abs(float(segs[x]["start"]) + offset - tgt))
            starts.append((float(segs[i]["start"]) + offset, i))
    out = []
    for n, (t, i) in enumerate(starts):
        end_i = starts[n + 1][1] if n + 1 < len(starts) else len(segs)
        label = labels[n] if labels and n < len(labels) and labels[n] else \
            chapter_label(segs[i:end_i], beats, t - offset, (starts[n + 1][0] - offset)
                          if n + 1 < len(starts) else duration)
        out.append({"start": round(t, 2), "label": label or f"Part {n + 1}", "seg": i,
                    "end_seg": end_i})
    return out


def label_from_text(text: str) -> str:
    """Short readable label from a chapter's opening sentences (no LLM)."""
    sents = [x for x in sentences_of(text)]
    first = next((x for x in sents if len(x.split()) >= 2), sents[0] if sents else "")
    low = first.lower().strip(" .!?")
    m = re.match(r"(meet|introducing)\s+([A-Za-z0-9']+)", first, re.IGNORECASE)
    if m:
        return f"{m.group(1).capitalize()} {m.group(2)}"
    if len(low.split()) <= 5:
        return first.strip(" .!?").capitalize()
    fact = number_fact(" ".join(sents[:2]))
    if fact:
        return " ".join([fact["value"], *fact["caption_lines"][:1]]).strip()
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ0-9']+", first) if w.lower() not in STOP
             and len(w) > 2]
    return " ".join(words[:4]).capitalize()


def chapter_label(segs: list[dict[str, Any]], beats: list[dict[str, Any]] | None,
                  t0: float, t1: float) -> str:
    """Rule label from the chapter's own text."""
    return label_from_text(" ".join(s["text"] for s in segs[:3]))


# --------------------------------------------------------------------------- credits


def parse_sources(path: Path) -> list[dict[str, str]]:
    """Rows of ``raw/SOURCES.md`` (| file | URL | licence | author | note |)."""
    rows: list[dict[str, str]] = []
    if not path.is_file():
        return rows
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith("|") or re.match(r"^\|\s*[-:| ]+\|?\s*$", ln):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) < 4 or cells[0].lower() in ("file", "arquivo"):
            continue
        rows.append({"file": cells[0], "url": cells[1], "license": cells[2], "author": cells[3],
                     "note": cells[4] if len(cells) > 4 else ""})
    return rows


def credits_lines(ep: Path, lang: str, limit: int = 2400) -> list[str]:
    """Credits from out/licenses_audit.json (stock + music) and raw/SOURCES.md, grouped by licence."""
    s = STR.get(lang, STR["en"])
    items: dict[str, list[tuple[str, str, str]]] = {}
    seen: set[tuple[str, str]] = set()

    def add(title: str, author: str, lic: str, url: str) -> None:
        if (title, url) not in seen:
            seen.add((title, url))
            author = re.split(r"\s+or\s+", author or "")[0].strip() or "unknown author"
            items.setdefault(lic or "license not stated", []).append((title, author, url))

    audit: dict[str, Any] = {}
    for p in (ep / "out" / "licenses_audit.json", ep / "work" / "licenses_audit.json"):
        try:
            audit = read_json(p)
            break
        except (OSError, ValueError):
            continue
    for a in audit.get("assets") or []:
        add(a.get("filename") or Path(str(a.get("local_path", ""))).stem or a.get("id", "asset"),
            a.get("author") or a.get("source_platform", ""), a.get("license_type", ""),
            a.get("source_url", ""))
    for r in parse_sources(ep / "raw" / "SOURCES.md"):
        title = r["note"].split(",")[0].strip() or Path(r["file"]).stem.replace("_", " ")
        add(title, r["author"], r["license"], r["url"])
    full: list[str] = []
    short: list[str] = []
    for lic, rows in items.items():
        full.append(f"{s['media']} - {lic}:")
        full += [f"- {t} ({a}) {u}".rstrip() for t, a, u in rows]
        by_author: dict[str, int] = {}
        for _, a, _u in rows:
            by_author[a] = by_author.get(a, 0) + 1
        short.append(f"{s['media']} - {lic}: " + ", ".join(
            f"{a} ({n})" if n > 1 else a for a, n in by_author.items()))
    lines = full if len("\n".join(full)) <= limit else \
        short + ["Full list with links: raw/SOURCES.md"]
    m = audit.get("music") or {}
    if m:
        lic = str(m.get("license") or "")
        if str(m.get("source")) == "synth" or "generated" in lic:
            lines.append(f"{s['music']}: generated by the pipeline's own synthesizer "
                         f"({lic or 'original, generated'}).")
        else:
            url = m.get("url") or m.get("source_url") or ""
            lines.append(f"{s['music']}: {m.get('title', '')} - {m.get('author', '')} ({lic}) "
                         f"{url}".rstrip())
    return lines


# --------------------------------------------------------------------------- description


def build_description(hook: str, summary: str, chapters: list[dict[str, Any]],
                      credits: list[str], b: dict[str, Any], lang: str) -> str:
    s = STR.get(lang, STR["en"])
    parts = [hook.strip(), summary.strip()]
    if chapters:
        parts.append(s["chapters"] + "\n" + "\n".join(
            f"{fmt_ts(c['start'])} {c['label']}" for c in chapters))
    if credits:
        parts.append(s["credits"] + "\n" + "\n".join(credits))
    links = b.get("links", {}) or {}
    ln = [f"{s['website']}: {links['website']}" if links.get("website") else "",
          f"{s['github']}: {links['github']}" if links.get("github") else "",
          f"{s['support']}: {links['support']}" if links.get("support") else ""]
    foot = [x for x in ln if x]
    d = b.get("description", {}) or {}
    if d.get("credits_footer"):
        foot.append(str(d["credits_footer"]).strip())
    if d.get("footer"):
        foot.append(str(d["footer"]).strip())
    if foot:
        parts.append(f"{b.get('name', '')}\n" + "\n".join(foot))
    tags = " ".join((d.get("hashtags") or [])[:15])
    if tags:
        parts.append(tags)
    text = "\n\n".join(p for p in parts if p)
    return text[:4990]


def make_tags(script: str, title: str, b: dict[str, Any], extra: list[str] | None = None
              ) -> list[str]:
    """Real search terms first (LLM-checked ``extra`` or rule-based), then brand hashtags/name."""
    tags: list[str] = list(extra or []) or search_terms(script, title)
    tags += [h.lstrip("#") for h in (b.get("description", {}) or {}).get("hashtags", [])]
    if b.get("name"):
        tags.append(str(b["name"]))
    out, total = [], 0
    for t in tags:
        t = t.strip()
        if t and t.lower() not in {x.lower() for x in out} and total + len(t) + 2 <= 480:
            out.append(t)
            total += len(t) + 2
    return out


def sentences_of(script: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", script.replace("\n", " ")) if x.strip()]


def complete_sentences(text: str, lo: int = 2, hi: int = 3) -> bool:
    """True when ``text`` is ``lo``..``hi`` whole sentences of at least 4 words each."""
    sents = sentences_of(text)
    return lo <= len(sents) <= hi and all(len(x.split()) >= 4 for x in sents) \
        and sents[-1][-1] in ".!?"


def rule_hook(script: str, title: str) -> tuple[str, str]:
    """Hook = the first 2-3 real sentences (>= 5 words); summary = 2-3 information-dense ones."""
    sents = sentences_of(script)
    real = [x for x in sents if len(x.split()) >= 5]
    hook_s = real[:2] if len(" ".join(real[:3])) > 280 else real[:3]
    rest = [x for x in real if x not in hook_s]
    hook = " ".join(hook_s) or title
    return hook, " ".join(rest[:3])      # contiguous, so it reads as the story's setup


def lesson_sentence(script: str) -> str:
    sents = sentences_of(script)
    for k, x in enumerate(sents):
        if re.match(r"^(the )?(lesson|moral|takeaway|lição|licao)\b", x.lower()) and k + 1 < len(sents):
            return " ".join(sents[k + 1:k + 3]) if len(sents[k + 1].split()) < 8 else sents[k + 1]
    return " ".join(sents[-2:])


def search_terms(script: str, title: str) -> list[str]:
    """Search-style tags without an LLM: proper nouns (never common words) and recurring pairs."""
    lower_words = set(re.findall(r"\b[a-zà-ÿ]{3,}\b", script))
    caps: dict[str, int] = {}
    pairs: dict[str, int] = {}
    for sent in sentences_of(script):
        words = [w.strip("'-") for w in re.findall(r"[A-Za-zÀ-ÿ0-9'-]+", sent)]
        for k, w in enumerate(words):
            if (k or w.isupper()) and w[:1].isupper() and len(w) >= 3 and w.lower() not in STOP \
                    and w.lower() not in lower_words:
                caps[w] = caps.get(w, 0) + 1
                if k + 1 < len(words) and words[k + 1][:1].isupper() and len(words[k + 1]) >= 3:
                    pairs[f"{w} {words[k + 1]}"] = pairs.get(f"{w} {words[k + 1]}", 0) + 1
        for a, b2 in zip(words, words[1:], strict=False):  # noqa: RUF007
            la, lb = a.lower(), b2.lower()
            if a[:1].islower() and b2[:1].islower() and la not in STOP and lb not in STOP \
                    and len(la) >= 4 and len(lb) >= 4 and la not in GENERIC and lb not in GENERIC \
                    and not any(x in _ONES or x in _TENS for x in (la, lb)):
                pairs[f"{la} {lb}"] = pairs.get(f"{la} {lb}", 0) + 1
    tech = [p for p, n in pairs.items() if n >= 3 or p[:1].isupper()]
    terms = [w for w, _ in sorted(caps.items(), key=lambda kv: -kv[1])[:6]]
    terms += sorted(tech, key=lambda p: -pairs[p])[:6]
    if title:
        terms.insert(0, title)
    return terms


# --------------------------------------------------------------------------- LLM

def _style_text(b: dict[str, Any]) -> str:
    ts = b.get("title_style", {}) or {}
    rules = "\n".join(f"- {r}" for r in ts.get("rules", []) or [])
    ex = "\n".join(f"- {e}" for e in ts.get("examples", []) or [])
    return (f"Channel: {b.get('name')} ({b.get('tagline', '')})\nManifesto: "
            f"{str(b.get('manifesto', '')).strip()}\nTitle rules (max {ts.get('max_chars', 60)} "
            f"characters):\n{rules}\nTitle tone examples (do NOT copy):\n{ex}")


def digitize(text: str) -> str:
    """Spoken numbers to digits (``two point two`` -> ``2.2``) so the LLM copies exact figures."""
    toks = re.findall(r"\s+|[A-Za-zÀ-ÿ'-]+|\d+(?:\.\d+)?|[^\sA-Za-zÀ-ÿ0-9]", text)
    words = [(k, t.lower().replace("-", " ")) for k, t in enumerate(toks)
             if t.strip() and t[0].isalpha()]
    out = list(toks)
    i = 0
    while i < len(words):
        k, w = words[i]
        sub = [x[1] for x in words[i:i + 8]]
        v, used = _parse_spoken(sub, 0)
        if v is not None and used and not (used == 1 and w in ("one", "zero")):
            out[k] = v
            for kk, _ in words[i + 1:i + used]:
                out[kk] = ""
            i += used
        else:
            i += 1
    return re.sub(r" ([.,;:!?])", r"\1", re.sub(r" {2,}", " ", "".join(out)))


def facts_of(script: str, n: int = 8) -> list[str]:
    return [x for x in sentences_of(script) if numbers_in(x)][:n]


def vs_penalty(prob: float | None, weight: float) -> int:
    """Verbalized-Sampling ranking bonus, expressed as a (negative) title penalty: an atypical
    candidate (low verbalized probability) gets a bonus so it is not buried under mode-collapsed
    "safe" titles; a typical one (high probability) gets ~0, and no data (None) gets 0. The quality
    penalties inside score_title still apply on top, so the bonus never rescues a clickbait or
    false-fact title."""
    if prob is None:
        return 0
    p = max(0.0, min(1.0, float(prob)))
    return -round(float(weight) * (1.0 - p) * 60)


def parse_vs_items(raw: Any, text_key: str) -> list[tuple[str, float | None]]:
    """Parse a Verbalized-Sampling list ([{<text_key>, probability}] or plain strings) into
    (text, probability) pairs; probability is None for plain strings or out-of-range values."""
    out: list[tuple[str, float | None]] = []
    for x in raw if isinstance(raw, list) else []:
        if isinstance(x, dict):
            t = str(x.get(text_key, "")).strip().strip('"')
            p = x.get("probability")
            p = float(p) if isinstance(p, (int, float)) and 0.0 <= float(p) <= 1.0 else None
        elif isinstance(x, str):
            t, p = x.strip().strip('"'), None
        else:
            continue
        if t:
            out.append((t, p))
    return out


def select_concepts(items: list[tuple[str, float | None]], n: int = 3) -> list[str]:
    """Pick `n` thumbnail concepts spanning the verbalized distribution: the most typical one plus
    the most atypical (creative) ones, so the thumbnails are not all the same obvious idea.
    Falls back to source order when probabilities are missing."""
    if not items:
        return []
    with_p = [(t, p) for t, p in items if p is not None]
    if len(with_p) < 2:
        return [t for t, _ in items][:n]
    by_p = sorted(with_p, key=lambda tp: tp[1])
    picks = [by_p[-1][0]]                 # the safe, most-typical concept first
    for t, _ in by_p:                     # then the most atypical (lowest p), for variety
        if t not in picks:
            picks.append(t)
        if len(picks) >= n:
            break
    return picks[:n]


def llm_copy(llm: Any, script: str, b: dict[str, Any], lang: str, n_titles: int = 8,
             vs: dict[str, Any] | None = None) -> dict[str, Any]:
    """One LLM call each for thumbnail text, titles and description pieces (best effort).

    With Verbalized Sampling (``vs``) the title and thumbnail-concept prompts ask for a set of
    candidates each with a verbalized probability, so the pool is diverse rather than mode-collapsed;
    the probabilities feed title ranking (``vs_penalty``) and concept choice (``select_concepts``)."""
    vs = vs or {}
    vs_on = vs.get("enabled", "auto") is not False
    kc = int(vs.get("concepts", 8)) if vs_on else 3
    nt = max(int(vs.get("titles", 15)), n_titles) if vs_on else n_titles
    name = LANG_NAMES.get(lang, lang)
    sys_ = (f"You are a careful YouTube packaging editor. Write in {name}. Use ONLY facts that "
            "the script states; never invent numbers, names or claims. Reply with JSON only.\n"
            + _style_text(b))
    script = digitize(script)
    ctx = "SCRIPT:\n" + script[:7000]
    out: dict[str, Any] = {}
    concepts_spec = (f'[{kc} objects {{"concept": a short visual description of a striking image '
                     'for the thumbnail, "probability": your 0-1 estimate of how obvious/typical '
                     'that image is}}; sample the FULL range — deliberately include unexpected, '
                     'specific, cinematic angles with LOW probability, not only the obvious shot]'
                     ) if vs_on else \
        "[up to 3 short visual descriptions of the most striking image for the thumbnail]"
    t = llm.json(sys_, ctx + """

Task: text for video thumbnails. JSON: {"headline": [up to 3 short lines, max 4 words each],
"figure": {"value": "number plus unit exactly as in the script", "caption": ["2-4 words that say what the number measures, e.g. too flat"]} or {},
"contrast": ["word", "opposite word"] (two single words the script uses, e.g. perfect/wrong) or [],
"concepts": """ + concepts_spec + "}",
                 max_tokens=500, timeout=90)
    out["thumb"] = t if isinstance(t, dict) else {}
    pats = (b.get("title_style", {}) or {}).get("patterns")
    pats = pats if isinstance(pats, dict) and pats else PATTERNS
    plist = "\n".join(f"- {k}: {v}" for k, v in pats.items())
    vs_line = ("Verbalized Sampling: sample the FULL distribution of good titles — give each a "
               '"probability" in [0,1] for how obvious/typical it is, and deliberately include '
               "sharp, unexpected, LOW-probability angles, not just the safe phrasings.\n"
               ) if vs_on else ""
    json_spec = '{"pattern": "id", "title": "...", "probability": 0.0}' if vs_on \
        else '{"pattern": "id", "title": "..."}'
    # Constrain the output to a schema so the model actually returns the probability (and the full
    # list): without it a /v1 json_object reply drops the field and truncates to a few titles.
    title_item = {"type": "object", "required": ["title", "probability"] if vs_on else ["title"],
                  "properties": {"pattern": {"type": "string"}, "title": {"type": "string"},
                                 **({"probability": {"type": "number"}} if vs_on else {})}}
    title_schema = {"type": "object", "required": ["titles"],
                    "properties": {"titles": {"type": "array", "items": title_item}}}
    ti = llm.json(sys_, ctx + f"""

Task: {nt} title candidates in the manifesto's dry, deadpan tone, at most 60 characters,
35-55 is best. Write AT LEAST ONE title for EACH of these patterns (set "pattern" to its id):
{plist}
Also make sure one title is plain and search-friendly (names the subject, e.g. the object or
event) and one creates curiosity (a statement and its turn).
{vs_line}Hard rules: every fact must be stated in the script; use at most ONE fact (a number or a name)
per title; NEVER combine or recompute numbers; a number may only appear together with the unit or
noun the script uses for it (verifiable facts below); never claim a cause or cost the script does
not state; no ALL CAPS words, no exclamation marks, no clickbait.
Verifiable facts:
{chr(10).join('- ' + x for x in facts_of(script))}
JSON: {{"titles": [{json_spec}]}}""",
                  max_tokens=max(700, nt * 60), timeout=120, schema=title_schema)
    raw = (ti or {}).get("titles", []) if isinstance(ti, dict) else []
    parsed = parse_vs_items(raw, "title")
    out["titles"] = [t for t, _ in parsed]
    out["title_probs"] = {t.lower(): p for t, p in parsed if p is not None}
    d = llm.json(sys_, ctx + """

Task: YouTube description pieces. JSON: {"hook": "2-3 COMPLETE sentences that make a viewer curious,
true to the script, no cut-off fragments", "summary": "2-3 complete sentences summarising the video
faithfully", "pinned_comment": "a first comment that restates the video's lesson in one sentence and
asks viewers one specific question about it", "tags": ["8-12 search phrases people would type to find
this video, 1-4 words each, taken from the script, no generic single words"]}""",
                 max_tokens=800, timeout=120)
    out["desc"] = d if isinstance(d, dict) else {}
    return out


def llm_chapter_labels(llm: Any, chapters: list[dict[str, Any]], segs: list[dict[str, Any]],
                       b: dict[str, Any], lang: str) -> list[str]:
    """Short labels for chapters whose boundaries are already fixed (one per chapter, in order)."""
    parts = []
    for n, c in enumerate(chapters):
        parts.append(f"[{n + 1}] " + " ".join(s["text"] for s in segs[c["seg"]:c["end_seg"]])[:400])
    r = llm.json(f"You label YouTube chapters. Write in {LANG_NAMES.get(lang, lang)}. Each label "
                 "has 2-5 words, names the topic of that section using words from it (like 'Meet the "
                 "robot', 'Why the test failed', 'The lesson'), no numbering, no clickbait, no "
                 "numbers unless the section states them. JSON only.",
                 "Sections:\n" + "\n".join(parts) + f'\n\nJSON: {{"labels": [exactly '
                 f'{len(chapters)} labels in order]}}', max_tokens=300, timeout=90)
    labs = r.get("labels") if isinstance(r, dict) else None
    return [str(x).strip().strip('"') for x in labs] if isinstance(labs, list) \
        and len(labs) == len(chapters) else []


# --------------------------------------------------------------------------- orchestration


def video_offset(cfg: dict[str, Any]) -> float:
    """Seconds the intro card adds before the voice-over in the final video."""
    try:
        from src import stage6_render as r

        s = r.RenderSettings.from_config(cfg)
        return float(s.intro_seconds) if s.branding else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


_WEAK_HEAD = frozenset(["welcome", "intro", "introduction", "channel", "subscribe", "hello", "hi",
                        "part", "episode", "video", "watch", "today", "update"])


def headline_from_title(title: str) -> list[str]:
    """A punchy thumbnail headline from a (good) title: drop a leading article and end punctuation,
    UPPER-case it; thumbs re-wraps it into lines. Keeps the strongest clause when the title is long."""
    t = re.sub(r"[.?!]+$", "", title.strip())
    t = re.sub(r"^(the|a|an)\s+", "", t, flags=re.IGNORECASE)
    if len(t) > 42:  # keep the punchiest clause of a long, two-part title
        parts = [p.strip() for p in re.split(r"[.:;]\s+|\s+[—-]\s+", t) if p.strip()]
        t = max(parts, key=lambda p: sum(w.lower() in _TENSION for w in p.split()) * 10 + len(p)) \
            if parts else t
    return [t.upper()]


def weak_headline(lines: list[str] | None, b: dict[str, Any]) -> bool:
    """A thumbnail headline is weak if it is empty, is basically the channel name, or is bland
    greeting/filler with no real hook word — those make a thumbnail nobody clicks."""
    text = " ".join(lines or []).strip().lower()
    if not text:
        return True
    words = [w for w in re.findall(r"[a-zà-ÿ]+", text) if len(w) > 2]
    if any(w in _WEAK_HEAD for w in words):
        return True
    name_tokens = {w for w in re.findall(r"[a-z]+", str(b.get("name") or "").lower()) if len(w) > 3}
    content = [w for w in words if w not in STOP and w not in _WEAK_HEAD]
    if name_tokens and name_tokens.issubset(set(words)) and len(content) <= len(name_tokens):
        return True  # just the channel name
    return len(content) < 2  # too little substance to read


def strong_headline(lines: list[str] | None, ranked: list[dict[str, Any]], b: dict[str, Any]
                    ) -> list[str]:
    """Guarantee a thumbnail-worthy headline: keep the LLM/rule one when it has a hook, otherwise
    borrow the best ranked title (which already is one)."""
    if not weak_headline(lines, b):
        return lines or []
    for r in ranked:
        if r.get("score", 0) >= 55:
            return headline_from_title(r["title"])
    return headline_from_title(ranked[0]["title"]) if ranked else (lines or [])


def run(episode_id: str, work_dir: Path, thumbs_n: int | None = None, use_llm: bool | None = None,
        use_siglip: bool = True) -> dict[str, Any]:
    """Stage 7: write the packaging files into ``out/``."""
    ep = work_dir.parent
    out = ep / "out"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    pcfg = cfg.get("package", {}) or {}
    b = brandmod.active(cfg)
    lang = language(ep, cfg)
    s = STR.get(lang, STR["en"])
    script, title = script_text(ep)
    n = int(thumbs_n if thumbs_n is not None else pcfg.get("thumbs", 3))
    want_llm = pcfg.get("llm", True) if use_llm is None else use_llm
    llm = None
    if want_llm:
        from src.semantic_planner import LLM

        llm = LLM(cfg, role="package")
        if not llm.ok:
            console.print("  [yellow]package: LLM unavailable, using rules[/]")
            llm = None
    vscfg = pcfg.get("verbalized_sampling") or {}
    gen = llm_copy(llm, script, b, lang, int(pcfg.get("titles", 8)), vs=vscfg) if llm else {}
    rules = rule_copy(script, title, lang)
    tcopy = merge_copy(validate_copy(gen.get("thumb", {}), script, lang), rules)
    # Rank titles BEFORE the thumbnails, so a weak thumbnail headline can borrow the best title.
    style = b.get("title_style", {}) or {}
    mx = int(style.get("max_chars") or 60)
    raw_titles = list(gen.get("titles") or [])
    source = "llm" if raw_titles else "rules"
    vs_probs = gen.get("title_probs") or {}
    vsw = float(vscfg.get("weight", 0.15))
    fallback = rule_titles(script, title, b, mx)
    seen: set[str] = set()
    ranked = []
    for t, pen in [(x, vs_penalty(vs_probs.get(x.lower()), vsw)) for x in raw_titles] \
            + [(x, 0 if x == fallback[0] else 12) for x in fallback]:
        if t.lower() not in seen and t:
            seen.add(t.lower())
            r = score_title(t, script, style, pen)
            r["vs_prob"] = vs_probs.get(t.lower())  # verbalized typicality (None for rule titles)
            ranked.append(r)
    ranked.sort(key=lambda r: (-r["score"], r["chars"]))
    ranked = select_titles(ranked, max(int(pcfg.get("titles", 8)), 6))
    head_in = tcopy.get("headline")
    tcopy["headline"] = strong_headline(head_in, ranked, b)
    headline_rescued = tcopy["headline"] != (head_in or [])
    if headline_rescued:
        console.print("  [dim]thumbnail headline was weak; borrowed the top title[/]")
    report = thumbs.build(ep, out, tcopy, b, n, cfg, use_siglip=use_siglip and bool(
        pcfg.get("siglip", True)))
    pairs = pair_titles(ranked, report["thumbnails"])
    # chapters
    try:
        tr = read_json(ep / "work" / "transcript.json")
        segs, dur = tr.get("segments") or [], float(tr.get("duration") or 0)
    except (OSError, ValueError):
        segs, dur = [], 0.0
    try:
        beats = read_json(ep / "work" / "scene_plan.json").get("beats", [])
    except (OSError, ValueError):
        beats = []
    offset = video_offset(cfg)
    units = align_units(segs, script) if script and segs else segs
    chapters = make_chapters(units, dur, offset, beats, s["intro"],
                             float(pcfg.get("chapter_min_seconds", 10)), None)
    if llm and chapters:
        labels = llm_chapter_labels(llm, chapters, units, b, lang)
        for c, lab in zip(chapters, labels, strict=False):
            if lab and 2 <= len(lab) <= 50 and grounded(lab, script, 0.5):
                c["label"] = lab
    if llm:
        llm.unload()  # free the GPU now (last LLM use); the exit hook is only a backstop
    hook, summary = rule_hook(script, title)
    d = gen.get("desc", {}) or {}
    if isinstance(d.get("hook"), str) and complete_sentences(d["hook"]) \
            and grounded(d["hook"], script, 0.55) and not bad_claims(d["hook"], script):
        hook = d["hook"].strip()
    if isinstance(d.get("summary"), str) and complete_sentences(d["summary"], 2, 3) \
            and grounded(d["summary"], script, 0.45) and not bad_claims(d["summary"], script):
        summary = d["summary"].strip()
    credits = credits_lines(ep, lang)
    desc = build_description(hook, summary, chapters, credits, b, lang)
    lesson = lesson_sentence(script)
    pc = d.get("pinned_comment")
    comment = pc.strip() if isinstance(pc, str) and complete_sentences(pc, 1, 3) \
        and grounded(pc, script, 0.5) and not bad_claims(pc, script) \
        and len(content_stems(lesson) & content_stems(pc)) >= max(2, len(content_stems(lesson)) // 3) \
        else f"{s['lesson']}: {lesson} {s['ask']}"
    terms = [t.strip() for t in (d.get("tags") or []) if isinstance(t, str)
             and 1 <= len(t.split()) <= 4 and len(t) <= 40 and grounded(t, script, 0.8)
             and (len(t.split()) > 1 or t[:1].isupper())]
    tags = make_tags(script, title, b, terms if len(terms) >= 5 else None)
    (out / "description.txt").write_text(desc + "\n", encoding="utf-8")
    (out / "tags.txt").write_text(", ".join(tags) + "\n", encoding="utf-8")
    titles_md = render_titles_md(ranked, pairs, source, mx)
    (out / "titles.md").write_text(titles_md, encoding="utf-8")
    pack = render_pack(b, title, report, titles_md, desc, tags, comment, s)
    (out / "youtube_pack.md").write_text(pack, encoding="utf-8")
    weak_thumbs = sum(1 for t in report["thumbnails"] if t.get("checks", {}).get("issues"))
    summary_info = {"thumbs": len(report["thumbnails"]), "titles": len(ranked),
                    "chapters": len(chapters), "llm": bool(llm), "language": lang,
                    "brand": b.get("name"), "headline_rescued": headline_rescued,
                    "weak_thumbs": weak_thumbs}
    write_json(out / "package_report.json", {**summary_info, "titles_ranked": ranked,
                                              "pairs": pairs, "chapters": chapters})
    console.print(f"  package: {summary_info['thumbs']} thumbnails, {len(ranked)} titles, "
                  f"{len(chapters)} chapters ({'LLM' if llm else 'rules'}, brand {b.get('name')}) "
                  f"-> {out}")
    return summary_info


def render_titles_md(ranked: list[dict[str, Any]], pairs: list[dict[str, Any]], source: str,
                     mx: int) -> str:
    lines = [f"# Title candidates ({source}; attractiveness 0-100, limit {mx} characters)", "",
             ("Weights: curiosity/contradiction 30, verifiable specificity 20, dry tension 20, "
              "search clarity 15, length 35-55 chars 15; minus penalties."), ""]
    for i, r in enumerate(ranked, 1):
        c = r.get("criteria", {})
        roles = " ".join(f"[{x}]" for x in r.get("roles", []))
        lines.append(f"{i}. **{r['title']}** ({r['chars']}) score **{r['score']}** "
                     f"pattern: {r.get('pattern', '-')} {roles}".rstrip())
        lines.append(f"   - curiosity {c.get('curiosity', 0)}, specificity {c.get('specificity', 0)}, "
                     f"tone {c.get('tone', 0)}, search {c.get('search', 0)}, length "
                     f"{c.get('length', 0)}, penalty -{r.get('penalty', 0)}"
                     + (f" ({'; '.join(r['notes'])})" if r["notes"] else ""))
    lines += ["", "## Suggested title / thumbnail pairing", ""]
    lines += [f"- `{p['thumbnail']}` + \"{p['title']}\" ({p['why']})" for p in pairs] \
        or ["- (no thumbnails)"]
    return "\n".join(lines) + "\n"


def render_pack(b: dict[str, Any], title: str, report: dict[str, Any], titles_md: str, desc: str,
                tags: list[str], comment: str, s: dict[str, str]) -> str:
    th = "\n".join(
        f"- `{t['file']}`: {t['layout']}, {t['bytes'] // 1024} KB, texts: "
        f"{' / '.join(t['texts']) or '-'}; images: "
        f"{', '.join(i['path'] for i in t['images'])}" for t in report["thumbnails"])
    return (f"# YouTube pack: {title or b.get('name', '')}\n\nBrand profile: {b.get('name')}\n\n"
            f"{titles_md}\n## Thumbnails (1280x720 JPG < 2 MB; YouTube 'Test & compare' takes up "
            f"to 3)\n\n{th}\n\nContact sheet: `thumbs_sheet.png`; origin of every image: "
            f"`thumbs_report.json`.\n\n## Description (paste)\n\n```\n{desc}\n```\n\n## Tags\n\n"
            f"{', '.join(tags)}\n\n## {s['comment']}\n\n{comment}\n")
