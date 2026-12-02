"""Verbalized Sampling for title/thumbnail suggestions (arXiv 2510.01171): the LLM returns
candidates with a verbalized probability, and those probabilities bias title ranking and thumbnail
concept choice toward diverse, atypical-but-clean ideas instead of mode-collapsed safe ones."""

from __future__ import annotations

from src.package import llm_copy, parse_vs_items, score_title, select_concepts, vs_penalty


class _FakeLLM:
    """Records each json() call and answers the thumb / titles / description prompts in turn."""

    ok = True

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def json(self, system: str, user: str, max_tokens: int = 1200, timeout=None, schema=None):
        self.calls.append({"user": user, "schema": schema})
        if "title candidates" in user:
            return {"titles": [{"pattern": "p", "title": "An odd sharp angle", "probability": 0.05},
                               {"pattern": "p", "title": "The obvious recap", "probability": 0.9}]}
        if "video thumbnails" in user:
            return {"headline": ["X"], "figure": {}, "contrast": [], "concepts": []}
        return {}


def test_vs_penalty_rewards_atypical_and_ignores_missing() -> None:
    assert vs_penalty(0.05, 0.15) < 0                 # atypical (low prob) -> bonus
    assert vs_penalty(0.95, 0.15) == 0                # typical -> no bonus
    assert vs_penalty(0.05, 0.15) < vs_penalty(0.5, 0.15)  # the less typical, the bigger the bonus
    assert vs_penalty(None, 0.15) == 0                # no VS data -> neutral
    assert vs_penalty(2.0, 0.15) == 0                 # out-of-range clamps to 1 -> no bonus


def test_parse_vs_items_handles_dicts_strings_and_bad_values() -> None:
    items = parse_vs_items(
        [{"title": "A", "probability": 0.2}, {"title": "B", "probability": 1.5},
         "C", {"title": ""}, 42], "title")
    assert items == [("A", 0.2), ("B", None), ("C", None)]  # bad prob -> None; empty/non-item dropped
    assert parse_vs_items(None, "title") == []


def test_select_concepts_spans_the_distribution() -> None:
    picks = select_concepts([("obvious", 0.9), ("weird", 0.05), ("mid", 0.4)], 2)
    assert picks[0] == "obvious" and "weird" in picks  # typical first, then the atypical one
    assert select_concepts([("x", None), ("y", None)], 3) == ["x", "y"]  # no probs -> source order
    assert select_concepts([], 3) == []


def test_llm_copy_titles_use_a_probability_schema() -> None:
    """VS must constrain the titles call to a schema that requires 'probability', so the model
    returns it (a free json_object reply drops the field); the probs then reach title_probs."""
    llm = _FakeLLM()
    gen = llm_copy(llm, "A mirror ground 2.2 um too flat.", {}, "en", n_titles=8,
                   vs={"enabled": True, "titles": 5})
    title_call = next(c for c in llm.calls if "title candidates" in c["user"])
    item = title_call["schema"]["properties"]["titles"]["items"]
    assert "probability" in item["required"]            # the model is forced to verbalize it
    assert gen["title_probs"] == {"an odd sharp angle": 0.05, "the obvious recap": 0.9}


def test_vs_bonus_flows_into_title_score() -> None:
    script = "The mirror was ground too flat by 2.2 micrometers. The test looked perfect yet wrong."
    style: dict = {}
    t = "Ground too flat by 2.2 micrometers"
    base = score_title(t, script, style, 0)
    lifted = score_title(t, script, style, vs_penalty(0.05, 0.15))
    assert lifted["penalty"] < base["penalty"]   # the bonus is carried through as a lower penalty
    assert lifted["score"] >= base["score"]      # so an atypical clean title ranks at least as high
