"""Vision scoring (Ollama VLM mocked), candidate pool, diversity and the two QC checks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from src import candidate_pool as cpool
from src import vision_score as vs
from src.assignment import global_assign
from src.common import write_json
from src.validate import RULES
from src.validate import content as vcontent
from src.validate import edit as vedit
from src.validate.core import Ctx

CFG = vs.settings({})


def sharp_image(path: Path, size: tuple[int, int] = (1920, 1080), seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    arr = (rng.random((size[1] // 8, size[0] // 8)) * 255).astype(np.uint8)
    Image.fromarray(arr).resize(size, Image.NEAREST).convert("RGB").save(path)
    return path


def blurry_image(path: Path, size: tuple[int, int] = (640, 360)) -> Path:
    im = Image.new("RGB", size, (120, 120, 120))
    ImageDraw.Draw(im).rectangle([100, 80, 400, 250], fill=(200, 60, 60))
    im.filter(ImageFilter.GaussianBlur(25)).save(path)
    return path


GOOD = {"caption": "A soldering iron on a bench", "subjects": ["soldering iron", "bench"],
        "setting": "workshop",
        "subscores": {"sharpness": 90, "exposure": 80, "composition": 85, "subject_clarity": 90,
                      "relevance": 95, "production_value": 85}, "flags": []}


# ------------------------------------------------------------------ rubric / parsing


def test_rubric_weights_flags_and_missing_relevance() -> None:
    allv = {k: 80.0 for k in vs.SUBSCORES}
    assert vs.combine(allv, [], CFG) == 80
    assert vs.combine(allv, ["watermark"], CFG) == 55            # -25 penalty
    assert vs.combine(allv, ["watermark", "watermark"], CFG) == 55  # a flag counts once
    assert vs.combine({k: 100.0 for k in vs.SUBSCORES}, ["nsfw", "watermark"], CFG) == 15
    assert vs.combine({k: 0.0 for k in vs.SUBSCORES}, ["nsfw"], CFG) == 0   # clamped
    no_rel = {**allv, "relevance": None, "sharpness": 100.0}
    w = CFG["weights"]
    expect = (100 * w["sharpness"] + 80 * (1 - w["sharpness"] - w["relevance"])) \
        / (1 - w["relevance"])
    assert vs.combine(no_rel, [], CFG) == round(expect)           # weight redistributed
    assert abs(sum(CFG["weights"].values()) - 1.0) < 1e-9


def test_parse_vlm_is_defensive() -> None:
    ok = vs.parse_vlm(json.dumps(GOOD))
    assert ok and ok["subscores"]["sharpness"] == 90 and ok["subjects"][0] == "soldering iron"
    assert vs.parse_vlm("not json at all") is None
    assert vs.parse_vlm(None) is None and vs.parse_vlm([1, 2]) is None
    assert vs.parse_vlm({}) is None
    odd = vs.parse_vlm({"caption": "x", "subscores": {"sharpness": 250, "exposure": "n/a",
                                                      "composition": -5},
                        "flags": ["Watermark", "bogus", "watermark"], "subjects": "oops"})
    assert odd["subscores"]["sharpness"] == 100 and odd["subscores"]["exposure"] is None
    assert odd["subscores"]["composition"] == 0
    assert odd["flags"] == ["watermark"] and odd["subjects"] == []


# ------------------------------------------------------------------ heuristic fallback


def test_heuristic_fallback_is_deterministic_and_ranks_sharp_above_blur(tmp_path: Path) -> None:
    good, bad = sharp_image(tmp_path / "g.png"), blurry_image(tmp_path / "b.png")
    a = vs.describe_and_score(good, "", {}, use_vlm=False)
    b = vs.describe_and_score(bad, "", {}, use_vlm=False)
    again = vs.describe_and_score(good, "", {}, use_vlm=False)
    assert a == again and a["model"] == "heuristic"
    assert a["score"] > b["score"]
    assert "blurry" in b["flags"] and "lowres" in b["flags"] and "blurry" not in a["flags"]
    assert a["subscores"]["relevance"] is None and a["caption"]


def test_unreadable_file_scores_zero(tmp_path: Path) -> None:
    junk = tmp_path / "x.png"
    junk.write_bytes(b"not an image")
    res = vs.describe_and_score(junk, "", {}, use_vlm=False)
    assert res["score"] == 0 and res["flags"] == ["unreadable"]
    assert vs.describe_and_score(tmp_path / "missing.png", "", {}, use_vlm=False)["score"] == 0


def test_vlm_unavailable_offline_and_disabled() -> None:
    assert vs.vlm_available(vs.settings({})) is False           # hermetic env is offline
    assert vs.vlm_available({**CFG, "enabled": False}) is False
    assert vs.enabled({"vision": {"enabled": False}}) is False
    assert vs.enabled({}) is True


def test_video_gets_a_midframe(tmp_path: Path) -> None:
    mp4 = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=10:duration=2", "-pix_fmt", "yuv420p", str(mp4)],
                   check=True, capture_output=True)
    res = vs.describe_and_score(mp4, "", {}, use_vlm=False)
    assert res["score"] > 0 and res["flags"] != ["unreadable"]


# ------------------------------------------------------------------ mocked VLM + cache


def test_vlm_path_blends_objective_measures_and_caches(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake(base: str, model: str, img: Any, prompt: str, timeout: float) -> dict[str, Any]:
        calls.append(prompt)
        return GOOD
    monkeypatch.setattr(vs, "_ask_vlm", fake)
    img = sharp_image(tmp_path / "a.png")
    cache = vs.VisionCache(tmp_path / vs.SCORES_FILE)
    r1 = vs.describe_and_score(img, "we solder the board", {}, cache=cache, use_vlm=True)
    assert r1["model"] == "qwen2.5vl:3b" and r1["caption"].startswith("A soldering")
    assert "we solder the board" in calls[0]
    assert r1["subscores"]["relevance"] == 95 and r1["score"] > 70
    r2 = vs.describe_and_score(img, "we solder the board", {}, cache=cache, use_vlm=True)
    assert r2 == r1 and len(calls) == 1                       # cache hit, no second call
    vs.describe_and_score(img, "a different line", {}, cache=cache, use_vlm=True)
    assert len(calls) == 2                                    # relevance is per narration line
    cache.save()
    reloaded = vs.VisionCache(tmp_path / vs.SCORES_FILE)
    assert reloaded.entries == cache.entries
    r3 = vs.describe_and_score(img, "we solder the board", {}, cache=reloaded, use_vlm=True)
    assert r3 == r1 and len(calls) == 2                       # survives a round-trip to disk


def test_no_narration_drops_relevance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vs, "_ask_vlm", lambda *a, **k: GOOD)
    res = vs.describe_and_score(sharp_image(tmp_path / "a.png"), "", {}, use_vlm=True)
    assert res["subscores"]["relevance"] is None


def test_vlm_failures_degrade_to_heuristic_and_switch_off(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    n = {"calls": 0}

    def down(*a: Any, **k: Any) -> None:
        n["calls"] += 1
    monkeypatch.setattr(vs, "_ask_vlm", down)
    scorer = vs.VisionScorer({}, use_vlm=True)
    for i in range(5):
        res = scorer.score(sharp_image(tmp_path / f"{i}.png", (800, 450), seed=i))
        assert res and res["model"] == "heuristic"             # never raises, still scores
    assert n["calls"] == 3 and scorer.use_vlm is False          # gave up after 3 failures


# ------------------------------------------------------------------ stage


def episode_work(tmp_path: Path) -> Path:
    work = tmp_path / "ep" / "work"
    work.mkdir(parents=True)
    good = sharp_image(tmp_path / "good.png")
    bad = blurry_image(tmp_path / "bad.png")
    write_json(work / "local_assets.json", {"assets": [
        {"id": "good", "filepath": str(good), "asset_type": "image", "filename": "good.png"},
        {"id": "bad", "filepath": str(bad), "asset_type": "image", "filename": "bad.png"},
        {"id": "dia", "filepath": str(good), "asset_type": "schematic", "filename": "d.png"}]})
    write_json(work / "scene_plan.json", {"beats": [
        {"id": 0, "start_time": 0, "end_time": 3, "primary_source": "local", "source_id": "good"},
        {"id": 1, "start_time": 3, "end_time": 6, "primary_source": "local", "source_id": "bad"}]})
    return work


def test_stage_scores_candidates_and_stamps_beats(tmp_path: Path) -> None:
    work = episode_work(tmp_path)
    out = vs.run("ep", work)
    assert out["assets"] == 2 and out["stamped"] == 2            # schematics are not scored
    scores = vs.load_asset_scores(work)
    assert scores["good"] > scores["bad"] and "dia" not in scores
    plan = json.loads((work / "scene_plan.json").read_text())
    assert plan["beats"][0]["asset_score"] == scores["good"]
    assert "blurry" in plan["beats"][1]["asset_flags"]
    sig = vs.vision_signature(work)
    assert sig == vs.vision_signature(work)


def test_stage_can_be_turned_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = episode_work(tmp_path)
    monkeypatch.setattr(vs, "load_config", lambda: {"vision": {"enabled": False}})
    assert vs.run("ep", work) == {} and not (work / vs.SCORES_FILE).exists()


def test_vision_stage_is_registered_before_plan() -> None:
    from src import cli

    keys = [s.key for s in cli.STAGES]
    assert keys.index("prefetch") < keys.index("vision") < keys.index("plan")


# ------------------------------------------------------------------ candidate pool


class FakeLLM:
    ok = True

    def __init__(self, data: Any) -> None:
        self.data = data

    def json(self, *a: Any, **k: Any) -> Any:
        return self.data


def test_query_expansion_cleans_and_dedupes() -> None:
    llm = FakeLLM({"queries": ["Tokyo skyline", "tokyo tower night", "city!!lights", "",
                               "a b c d e f g", "Shibuya crossing", "extra one"]})
    got = cpool.expand_queries("Tokyo skyline", "narration", 3, llm)
    assert got == ["tokyo tower night", "city lights", "Shibuya crossing"]
    assert cpool.expand_queries("q", "n", 3, None) == []         # no LLM -> deterministic path
    llm.ok = False
    assert cpool.expand_queries("q", "n", 3, llm) == []
    assert cpool.expand_queries("q", "n", 0, FakeLLM({"queries": ["x y"]})) == []
    assert cpool.expand_queries("q", "n", 2, FakeLLM("garbage")) == []


def test_stock_cfg_defaults_follow_vision_weight() -> None:
    cfg = cpool.stock_cfg({"vision": {"selection_weight": 0.3}})
    assert cfg["quality_weight"] == 0.3 and cfg["pool_size"] == 48
    assert cpool.stock_cfg({"stock_media": {"candidate_pool": {"quality_weight": 0.2}}}
                           )["quality_weight"] == 0.2


def test_quality_bonus_is_centred_on_50() -> None:
    assert cpool.quality_bonus(None, 0.1) == 0
    assert cpool.quality_bonus(50, 0.1) == 0
    assert cpool.quality_bonus(100, 0.1) == pytest.approx(0.05)
    assert cpool.quality_bonus(0, 0.1) == pytest.approx(-0.05)


def test_rerank_combines_relevance_quality_and_diversity() -> None:
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    cands = [{"id": "dupe", "sim": 0.30, "quality": 50, "vec": a},
             {"id": "fresh", "sim": 0.27, "quality": 50, "vec": b},
             {"id": "ugly", "sim": 0.29, "quality": 10, "vec": b}]
    plain = [c["id"] for _, c in cpool.rerank(cands, [], 0.1, 0.15)]
    assert plain[0] == "dupe"                                    # nothing placed yet
    placed = [c["id"] for _, c in cpool.rerank(cands, [a], 0.1, 0.15)]
    assert placed[0] == "fresh"                                  # near-duplicate of a placed look
    assert placed[-1] == "dupe" or placed.index("ugly") > placed.index("fresh")
    hq = [{"id": "x", "sim": 0.20, "quality": 95, "vec": None},
          {"id": "y", "sim": 0.22, "quality": 20, "vec": None}]
    assert cpool.rerank(hq, [], 0.1, 0.15)[0][1]["id"] == "x"   # quality outweighs a small gap


def test_select_diverse_avoids_near_duplicates() -> None:
    v1, v1b, v2 = np.array([1.0, 0.0]), np.array([0.99, 0.05]), np.array([0.0, 1.0])
    items = [{"id": 1, "value": 1.0, "vec": v1}, {"id": 2, "value": 0.95, "vec": v1b},
             {"id": 3, "value": 0.7, "vec": v2}]
    assert [i["id"] for i in cpool.select_diverse(items, 2, lam=0.5)] == [1, 3]
    assert [i["id"] for i in cpool.select_diverse(items, 2, lam=0.0)] == [1, 2]
    assert len(cpool.select_diverse(items, 10)) == 3


def test_variety_clusters() -> None:
    ids = cpool.variety_clusters([0, 1, 0xF0], 1)
    assert ids[0] == ids[1] != ids[2]


def test_global_assign_quality_and_slot_weight_keep_default_path() -> None:
    score = np.array([[0.30, 0.29], [0.30, 0.29]])
    args = ([2, 2], [False, False], [0.0, 100.0], [3.0, 103.0])
    base = global_assign(score, *args)
    assert base == global_assign(score, *args, quality=None, slot_weight=1.0)
    assert global_assign(score[:1], [1, 1], [False, False], [0.0], [3.0],
                         quality=[0.0, 0.05]) == [1]            # quality tips a near-tie
    assert global_assign(score[:1], [1, 1], [False, False], [0.0], [3.0],
                         quality=[0.0, -0.05]) == [0]
    both = global_assign(score, [2, 2], [False, False], [0.0, 100.0], [3.0, 103.0],
                         slot_weight=5.0)
    assert sorted(both) == [0, 1]                                # heavy reuse cost -> variety


# ------------------------------------------------------------------ fetcher / pool


class StubFetcher:
    """find_many/widen_pool only need find() + used_ids."""

    def __init__(self, catalog: dict[str, list[str]]) -> None:
        from src.stage4_fetch_stock import StockFetcher

        self.catalog, self.used_ids, self.calls = catalog, set(), []
        self.find_many = StockFetcher.find_many.__get__(self)

    def find(self, query: str, beat_id: int, **kw: Any) -> Any:
        from src.schemas import StockAsset

        self.calls.append((query, kw))
        for aid in self.catalog.get(query, []):
            if aid not in self.used_ids:
                return StockAsset(id=aid, source_platform="nasa", source_url="u",
                                  local_path=f"/x/{aid}.jpg", license_type="NASA", query=query)
        return None


def test_find_many_returns_distinct_candidates_and_restores_used_ids() -> None:
    f = StubFetcher({"moon": ["m1", "m2", "m3", "m4"]})
    f.used_ids = {"m1"}
    got = f.find_many("moon", -1, 2)
    assert [a.id for a in got] == ["m2", "m3"] and f.used_ids == {"m1"}
    assert [a.id for a in f.find_many("moon", -1, 10)] == ["m2", "m3", "m4"]
    assert f.find_many("none", -1, 3) == [] and f.find_many("moon", -1, 0) == []


def test_widen_pool_builds_a_bigger_menu_within_caps() -> None:
    from src.stage_prefetch import widen_pool

    f = StubFetcher({"tokyo skyline": ["a1", "a2", "a3", "a4"], "tokyo tower": ["b1", "b2"],
                     "cnc lathe": ["c1"]})
    pool: dict[str, Any] = {"assets": [{"id": "a1", "query": "tokyo skyline"}]}
    queries = [{"query": "tokyo skyline", "entity": True, "text": "Tokyo"},
               {"query": "cnc lathe", "entity": False, "text": "lathe"}]
    cp = {"query_expansion": True, "expansions": 2, "per_query_cap": 2, "pool_size": 6}
    n = widen_pool(pool, f, queries, cp, {}, llm=FakeLLM({"queries": ["tokyo tower", "x"]}))
    ids = [a["id"] for a in pool["assets"]]
    assert n == len(ids) - 1 and len(ids) <= 6 and len(set(ids)) == len(ids)
    assert {"a2", "a3", "b1", "b2"} <= set(ids)
    exp = next(a for a in pool["assets"] if a["id"] == "b1")
    assert exp["candidate"] and exp["entity"] and exp["exact"] is False   # never captioned
    assert exp["base_query"] == "tokyo skyline" and "skyline" in exp["tags"]
    small = widen_pool({"assets": []}, StubFetcher({"cnc lathe": ["c1", "c2"]}), queries[1:],
                       {**cp, "query_expansion": False, "pool_size": 1}, {})
    assert small == 1                                            # pool_size is a hard cap


def test_load_pool_attaches_vision_scores_and_pick_pool_prefers_quality(tmp_path: Path) -> None:
    from src.stage3_plan_scenes import PlanContext
    from src.stockpool import POOL_FILE, load_pool

    work = tmp_path / "work"
    work.mkdir()
    items = []
    for aid in ("lo", "hi"):
        p = sharp_image(tmp_path / f"{aid}.jpg", (320, 180))
        items.append({"id": aid, "local_path": str(p), "query": "circuit board",
                      "tags": ["circuit", "board"], "entity": False, "exact": True,
                      "media_type": "image"})
    write_json(work / POOL_FILE, {"assets": items})
    write_json(work / vs.SCORES_FILE, {"assets": {"lo": {"score": 20}, "hi": {"score": 90}}})
    pool = load_pool(work)
    assert {p["id"]: p["vision_score"] for p in pool} == {"lo": 20, "hi": 90}
    ctx = PlanContext.__new__(PlanContext)
    ctx.pool, ctx.config = pool, {}
    assert ctx.pick_pool("a circuit board", set())["id"] == "hi"
    assert ctx.pick_pool("a circuit board", {"hi"})["id"] == "lo"


# ------------------------------------------------------------------ QC checks


def qc_episode(tmp_path: Path, assets: list[tuple[str, Path]], plan_extra: list[dict]) -> Ctx:
    ep = tmp_path / "qcep"
    work = ep / "work"
    work.mkdir(parents=True)
    write_json(work / "local_assets.json", {"assets": [
        {"id": a, "filepath": str(p), "asset_type": "image", "filename": p.name}
        for a, p in assets]})
    beats = []
    for i, (a, _) in enumerate(assets):
        beats.append({"id": i, "start_time": i * 3.0, "end_time": i * 3.0 + 3.0,
                      "primary_source": "local", "source_id": a,
                      "visual_template": "fullscreen_clip", **(plan_extra[i] if plan_extra else {})})
    write_json(work / "scene_plan.json", {"beats": beats})
    return Ctx(ep, {})


def test_new_rules_are_registered() -> None:
    assert RULES["CNT-008"].sev == "warn" and RULES["EDT-013"].sev == "warn"


def test_cnt008_flags_low_scoring_asset_from_beat_stamp(tmp_path: Path) -> None:
    imgs = [("a", sharp_image(tmp_path / "a.png", (320, 180), 1)),
            ("b", sharp_image(tmp_path / "b.png", (320, 180), 2))]
    c = qc_episode(tmp_path, imgs, [{"asset_score": 80}, {"asset_score": 30,
                                                           "asset_flags": ["watermark"]}])
    vcontent._vision(c)
    got = [f for f in c.findings if f.id == "CNT-008"]
    assert len(got) == 1 and got[0].evidence["beat"] == 1 and got[0].severity == "warn"
    assert got[0].evidence["score"] == 30 and "watermark" in got[0].message
    assert got[0].fix_action["action"] == "replace_asset"


def test_cnt008_uses_cached_scores_and_threshold_config(tmp_path: Path) -> None:
    imgs = [("a", sharp_image(tmp_path / "a.png", (320, 180), 1))]
    c = qc_episode(tmp_path, imgs, [])
    write_json(c.work / vs.SCORES_FILE, {"assets": {"a": {"score": 50, "flags": []}}})
    vcontent._vision(c)
    assert not c.findings                                        # 50 >= default 45
    c2 = Ctx(c.ep, {"vision": {"min_asset_score": 60}})
    vcontent._vision(c2)
    assert [f.id for f in c2.findings] == ["CNT-008"]
    c3 = qc_episode(tmp_path / "other", imgs, [])               # no scores at all: silent
    vcontent._vision(c3)
    assert not c3.findings


def test_edt013_flags_near_duplicate_looks(tmp_path: Path) -> None:
    base = sharp_image(tmp_path / "a.png", (320, 180), 3)
    twin = tmp_path / "b.png"
    Image.open(base).filter(ImageFilter.GaussianBlur(0.4)).save(twin)  # same look, other file
    other = sharp_image(tmp_path / "c.png", (320, 180), 9)
    gradient = Image.fromarray(np.tile(np.linspace(0, 255, 320, dtype=np.uint8), (180, 1)))
    gradient.convert("RGB").save(tmp_path / "d.png")
    c = qc_episode(tmp_path, [("a", base), ("b", twin), ("c", other), ("d", tmp_path / "d.png")],
                   [])
    vedit._variety(c)
    got = [f for f in c.findings if f.id == "EDT-013"]
    dup = [f for f in got if f.evidence.get("kind") == "near_duplicate"]
    assert len(dup) == 1 and dup[0].evidence["beat"] == 1 and dup[0].evidence["other"] == 0
    assert dup[0].fix_action["action"] == "replace_asset"


def test_edt013_flags_low_overall_variety_but_not_a_varied_edit(tmp_path: Path) -> None:
    base = sharp_image(tmp_path / "a.png", (320, 180), 3)
    mono = [(f"m{i}", base) for i in range(9)]
    # the same file under 9 ids (so EDT-006's same-asset rule is not the one firing)
    c = qc_episode(tmp_path / "mono", mono, [])
    vedit._variety(c)
    low = [f for f in c.findings if f.evidence.get("kind") == "low_variety"]
    assert len(low) == 1 and low[0].evidence["distinct"] == 1 and low[0].manual

    varied = [(f"v{i}", sharp_image(tmp_path / f"v{i}.png", (320, 180), 100 + i)) for i in range(9)]
    c2 = qc_episode(tmp_path / "varied", varied, [])
    vedit._variety(c2)
    assert not [f for f in c2.findings if f.evidence.get("kind") == "low_variety"]


def test_edt013_ignores_diagrams(tmp_path: Path) -> None:
    img = sharp_image(tmp_path / "a.png", (320, 180), 3)
    c = qc_episode(tmp_path, [("a", img), ("b", img)], [])
    data = json.loads((c.work / "local_assets.json").read_text())
    for a in data["assets"]:
        a["asset_type"] = "schematic"
    write_json(c.work / "local_assets.json", data)
    c2 = Ctx(c.ep, {})
    vedit._variety(c2)
    assert not c2.findings
