"""Единый слой ранжирования T-0040: взвешенный RRF источников и мягких предпочтений."""
from types import SimpleNamespace

import pytest

from ivi_agent.planner.fusion import rrf_fuse
from ivi_agent.planner.ranking import fuse_sources, plan_weights
from ivi_agent.rank import RankConfig
from ivi_agent.session_search import SessionSearch
from ivi_agent.types import Hit, Item


def test_rrf_fuse_is_deterministic_and_breaks_ties_by_uid():
    lists = {"a": ["m:2", "m:1"], "b": ["m:1", "m:2"]}       # равные баллы у обоих
    first = rrf_fuse(lists, {"a": 1.0, "b": 1.0})
    assert [f.uid for f in first] == ["m:1", "m:2"]
    assert first[0].score == pytest.approx(first[1].score)
    again = rrf_fuse(dict(reversed(list(lists.items()))), {"b": 1.0, "a": 1.0})
    assert [(f.uid, round(f.score, 12)) for f in again] == [(f.uid, round(f.score, 12)) for f in first]


def test_rrf_contributions_sum_to_score_and_zero_weight_disables_source():
    fused = fuse_sources({"catalog_text": ["m:1", "m:2", "m:3"], "plot_dense": ["m:3"], "off": ["m:9"]},
                         {"catalog_text": 1.0, "plot_dense": 2.0, "off": 0.0}, k=60)
    by_uid = {f.uid: f for f in fused.order}
    assert "m:9" not in by_uid and "off" not in fused.lists
    assert by_uid["m:3"].parts == {"catalog_text": pytest.approx(1 / 63), "plot_dense": pytest.approx(2 / 61)}
    assert by_uid["m:3"].ranks == {"catalog_text": 3, "plot_dense": 1}
    for f in fused.order:
        assert f.score == pytest.approx(sum(f.parts.values()))
    assert fused.uids()[0] == "m:3"
    trace = fused.trace()
    assert trace["method"] == "weighted_rrf" and trace["top"][0]["parts"]["plot_dense"] > 0


def test_soft_preference_reorders_softly_and_adds_no_candidates():
    retrieval = [f"m:{i:02d}" for i in range(1, 31)]
    prefs = {"tone": {"m:30": 0.0, "m:29": 1.0, "m:99": 0.0}}          # m:99 не найден поиском
    weights = {"catalog_text": 1.0, "tone": 0.1}
    order = fuse_sources({"catalog_text": retrieval}, weights, preferences=prefs).uids()
    assert "m:99" not in order and len(order) == 30
    # слабое предпочтение поднимает m:30 над соседями по хвосту, но не над лучшими по запросу
    assert order.index("m:30") < order.index("m:28")
    assert order[:10] == retrieval[:10]
    # кандидаты без предпочтения сохраняют порядок поиска (никакой пересортировки по ключу)
    rest = [uid for uid in order if uid not in prefs["tone"]]
    assert rest == [uid for uid in retrieval if uid not in prefs["tone"]]
    # при одинаковом ключе предпочтения порядок задаёт сам поиск (базовое слияние)
    tied = fuse_sources({"catalog_text": retrieval}, weights,
                        preferences={"tone": {"m:20": 0.0, "m:10": 0.0, "m:05": 1.0}})
    assert tied.lists["tone"] == ["m:10", "m:20", "m:05"]
    # равный ключ — равный вклад: предпочтение не различает равных кандидатов
    parts = {f.uid: f for f in tied.order}
    assert parts["m:10"].parts["tone"] == parts["m:20"].parts["tone"] == pytest.approx(0.1 / 61)
    assert parts["m:05"].ranks["tone"] == 3


def test_rrf_fuse_accepts_explicit_tied_ranks():
    fused = {f.uid: f for f in rrf_fuse({"pref": ["m:1", "m:2", "m:3"]}, ranks={"pref": [1, 1, 3]})}
    assert fused["m:1"].score == fused["m:2"].score == pytest.approx(1 / 61)
    assert fused["m:3"].ranks["pref"] == 3


def test_hard_filter_excludes_candidate_before_fusion():
    sources = {"scene_exact": ["m:bad", "m:1", "m:2"], "catalog_text": ["m:bad", "m:2"]}
    fused = fuse_sources(sources, {"scene_exact": 1.0, "catalog_text": 1.0}, eligible={"m:1", "m:2"},
                         preferences={"rating_prior": {"m:bad": 0.0, "m:1": 1.0}})
    assert "m:bad" not in fused.uids()
    # позиции считаются после исключения: m:1 — первый в субтитрах
    by_uid = {f.uid: f for f in fused.order}
    assert by_uid["m:1"].ranks["scene_exact"] == 1 and by_uid["m:2"].ranks["catalog_text"] == 1
    assert all("m:bad" not in uids for uids in fused.lists.values())


def test_candidates_without_contribution_stay_in_pool_order():
    fused = fuse_sources({"catalog_text": ["m:2"]}, {"catalog_text": 1.0}, candidates=["m:3", "m:2", "m:1"])
    assert fused.uids() == ["m:2", "m:3", "m:1"]
    assert [f.score for f in fused.order][1:] == [0.0, 0.0]


def test_plan_type_boosts_live_in_config():
    cfg = RankConfig()
    assert cfg.fusion == "rrf"
    weights = plan_weights(cfg, ["semantic", "scene_exact", "recall"])
    assert weights["scene_exact"] == pytest.approx(cfg.rrf_weights["scene_exact"]
                                                   * cfg.plan_weight_boosts["scene_exact"]["scene_exact"])
    assert weights["story_facts"] == pytest.approx(cfg.rrf_weights["story_facts"]
                                                   * cfg.plan_weight_boosts["recall"]["story_facts"])
    assert plan_weights(cfg, ["unknown-plan"]) == cfg.rrf_weights
    custom = RankConfig(plan_weight_boosts={"person": {"credits": 3.0}})
    assert plan_weights(custom, ["person"])["credits"] == pytest.approx(3.0 * custom.rrf_weights["credits"])


def _hit(uid):
    return Hit(Item(uid, int(uid[2:]), "movie", uid, "", 2000, 2000, (), (), ("Фильмы",), 12, None, 7.0, None,
                    f"https://www.ivi.ru/watch/{uid[2:]}"), 0.0, 0)


def test_session_fusion_records_each_source_in_score_parts_and_trace():
    hits = [_hit("m:1"), _hit("m:2"), _hit("m:3")]
    trace = {}
    fused = SessionSearch._fuse(SimpleNamespace(cfg=RankConfig()), hits,
                                {"catalog_text": ["m:1", "m:2"], "plot_lexical": ["m:3", "m:2"]},
                                {"tone": {"m:2": -1.0}, "rating_prior": {"m:1": -0.9, "m:2": -0.1, "m:3": -0.5}},
                                ["hybrid", "tone"], trace)
    assert {hit.item.uid for hit in fused} == {"m:1", "m:2", "m:3"}
    top = fused[0]
    assert top.item.uid == "m:2"          # найден двумя источниками и совпал по тону
    assert {"fusion.catalog_text", "fusion.plot_lexical", "fusion.tone", "fusion.rating_prior"} <= set(top.score_parts)
    assert top.score == pytest.approx(sum(v for k, v in top.score_parts.items() if k.startswith("fusion.")), abs=1e-5)
    assert trace["fusion"]["plan_types"] == ["hybrid", "tone"]
    assert trace["fusion"]["top"][0]["uid"] == "m:2"
    assert [hit.score for hit in fused] == sorted((hit.score for hit in fused), reverse=True)
