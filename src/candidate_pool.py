"""Bigger, better-ranked, more varied candidate menu for stock/local asset selection.

Pure helpers (no network, deterministic) used by the pre-fetch stage and the pickers:

* ``expand_queries``: a few synonym/entity variants of a stock query from the local planner LLM
  (nothing when the LLM is unavailable: the original query alone is the deterministic path);
* ``quality_bonus``: ranking bonus from the vision score (``vision.selection_weight``);
* ``rerank``: relevance (SigLIP) + vision quality - similarity to what is already placed;
* ``select_diverse``: greedy max-marginal-relevance choice of k items (no near-duplicates);
* ``variety_clusters``: perceptual-hash clustering used by the validator.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def stock_cfg(config: dict[str, Any]) -> dict[str, Any]:
    """``stock_media.candidate_pool`` with defaults (quality weight falls back to vision)."""
    cp = dict((config.get("stock_media") or {}).get("candidate_pool") or {})
    out: dict[str, Any] = {"enabled": True, "query_expansion": True, "expansions": 3,
                           "per_query_cap": 3, "pool_size": 48, "diversity_weight": 0.15,
                           "quality_weight": None}
    out.update(cp)
    if out.get("quality_weight") is None:
        out["quality_weight"] = float((config.get("vision") or {}).get("selection_weight", 0.10))
    return out


def clean_query(q: Any) -> str | None:
    """A short concrete search phrase (2-5 words, letters/digits only) or None."""
    text = re.sub(r"[^A-Za-z0-9' \-]", " ", str(q or "")).strip()
    words = text.split()
    return " ".join(words) if 1 <= len(words) <= 5 else None


def expand_queries(query: str, narration: str, n: int, llm: Any | None) -> list[str]:
    """Up to ``n`` synonym/entity variants of ``query`` (never the query itself). ``llm`` is a
    ``semantic_planner.LLM``; without a working one the result is empty."""
    if n <= 0 or llm is None or not getattr(llm, "ok", False):
        return []
    data = llm.json(
        "You write short stock-photo search queries. Reply with JSON only.",
        f'Base search: "{query}". Narration: "{narration[:200]}". Write {n} DIFFERENT 2-4 word '
        "concrete alternative searches for photos of the same subject (synonyms, the specific "
        "named entity, a typical close-up or wide shot). No abstract words. "
        'Return {"queries": ["..."]}.', 250)
    raw = data.get("queries") if isinstance(data, dict) else data
    out: list[str] = []
    seen = {query.lower()}
    for q in raw if isinstance(raw, list) else []:
        c = clean_query(q)
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out[:n]


def quality_bonus(score: float | None, weight: float) -> float:
    """``weight * (score - 50) / 100``; 0 when the asset has no vision score."""
    return 0.0 if score is None else weight * (float(score) - 50.0) / 100.0


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def max_similarity(vec: np.ndarray, chosen: Sequence[np.ndarray]) -> float:
    """Highest cosine of ``vec`` to any chosen vector (0 when none)."""
    if not len(chosen):
        return 0.0
    u = _unit(vec)
    return max(float(u @ _unit(c)) for c in chosen)


def rerank(cands: list[dict[str, Any]], chosen_vecs: Sequence[np.ndarray],
           quality_weight: float, diversity_weight: float, near_dup: float = 0.8
           ) -> list[tuple[float, dict[str, Any]]]:
    """Order candidates best first. Each candidate: ``{"sim": relevance, "quality": 0-100|None,
    "vec": embedding|None, ...}``. value = sim + quality bonus - diversity_weight * max(0,
    cosine to the closest already-placed look - near_dup) / (1 - near_dup)."""
    out = []
    for c in cands:
        val = float(c["sim"]) + quality_bonus(c.get("quality"), quality_weight)
        if c.get("vec") is not None and diversity_weight > 0:
            over = max(0.0, max_similarity(c["vec"], chosen_vecs) - near_dup) / (1 - near_dup)
            val -= diversity_weight * over
        out.append((val, c))
    return sorted(out, key=lambda t: -t[0])


def select_diverse(items: list[dict[str, Any]], k: int, lam: float = 0.5,
                   key: Callable[[dict[str, Any]], float] | None = None) -> list[dict[str, Any]]:
    """Greedy max-marginal-relevance pick of ``k`` items. Each item has ``vec`` (embedding or
    None) and a relevance given by ``key`` (default ``item["value"]``); the next pick maximises
    ``value - lam * max cosine to the picks``."""
    key = key or (lambda it: float(it["value"]))
    left = list(items)
    picked: list[dict[str, Any]] = []
    while left and len(picked) < k:
        vecs = [p["vec"] for p in picked if p.get("vec") is not None]
        best = max(left, key=lambda it: key(it) - (
            lam * max_similarity(it["vec"], vecs) if it.get("vec") is not None else 0.0))
        picked.append(best)
        left.remove(best)
    return picked


def same_look(h1: int, h2: int, dist: int, c1: Sequence[float] | None = None,
              c2: Sequence[float] | None = None, color_dist: float = 24.0) -> bool:
    """Two pictures look alike: perceptual-hash Hamming distance <= ``dist`` and (when mean
    colours are given) a summed per-channel colour difference <= ``color_dist``."""
    if (h1 ^ h2).bit_count() > dist:
        return False
    if c1 is None or c2 is None:
        return True
    return sum(abs(a - b) for a, b in zip(c1, c2, strict=True)) <= color_dist


def variety_clusters(hashes: Sequence[int], dist: int,
                     colors: Sequence[Sequence[float]] | None = None,
                     color_dist: float = 24.0) -> list[int]:
    """Cluster id per picture (chain-linked by ``same_look``)."""
    parent = list(range(len(hashes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if same_look(hashes[i], hashes[j], dist, colors[i] if colors else None,
                         colors[j] if colors else None, color_dist):
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(hashes))]
