"""Тесты ivi_agent/rank.py: выбор стратегии, пороги, честные пустые ответы, trace, дедуп."""
import dataclasses
import re

import numpy as np
import pytest

from ivi_agent.data import load_catalog
from ivi_agent.index import SearchIndex
from ivi_agent.rank import RankConfig, _dedup, quality, rank
from ivi_agent.types import Constraints, Item, QueryPlan


@pytest.fixture(scope="module")
def index():
    return SearchIndex(load_catalog())


def plan(raw, c=None, sem="", strategy="filter", **kw):
    return QueryPlan(raw=raw, constraints=c or Constraints(), semantic_text=sem, strategy=strategy, **kw)


class _NoSemantic:
    """Прокси индекса, падающий при вызове дорогого смыслового поиска."""

    def __init__(self, ix):
        self._ix = ix

    def __getattr__(self, name):
        if name == "semantic":
            raise AssertionError("semantic() must not be called for filter strategy")
        return getattr(self._ix, name)


# ---------------------------------------------------------------- filter
def test_filter_strategy_never_calls_semantic(index):
    c = Constraints(countries_any={"Франция"}, genres_all={"Комедии"})
    r = rank(plan("французские комедии", c), _NoSemantic(index), k=10)
    assert r.trace["semantic_used"] is False
    assert r.trace["strategy"] == "filter"
    assert r.trace["n_after_filters"] == index.filter(c).size == r.trace["n_scored"]
    assert {"filter", "total"} <= set(r.trace["timings_ms"])
    assert len(r.hits) == 10 and not r.empty
    for h in r.hits:
        assert h.item.country == "Франция" and "Комедии" in h.item.genres
        assert any(x.source == "catalog:genres" for x in h.reasons)


def test_filter_order_by_quality_and_sort(index):
    c = Constraints(tags_all={"Дорамы"}, countries_any={"Южная Корея"})
    r = rank(plan("дорамы", c), index, k=20)
    q = [h.score for h in r.hits]
    assert q == sorted(q, reverse=True)
    r2 = rank(plan("новые дорамы", dataclasses.replace(c, sort="year_desc")), index, k=20)
    years = [h.item.year_from for h in r2.hits]
    assert years == sorted(years, reverse=True)
    r3 = rank(plan("лучшие дорамы", dataclasses.replace(c, sort="rating")), index, k=20)
    ratings = [h.item.rating for h in r3.hits]
    assert ratings == sorted(ratings, reverse=True)
    assert ratings[0] == max(index.items[i].rating for i in index.filter(c))


def test_filter_empty_is_honest(index):
    c = Constraints(kinds={"movie"}, countries_any={"СССР"}, year_min=2020, year_max=2020)
    r = rank(plan("советские фильмы 2020 года", c), _NoSemantic(index), k=10)
    assert r.empty and r.hits == []
    assert any("Без условия" in x for x in r.reasons)


def test_filter_with_negation_uses_cheap_exclusion(index):
    c = Constraints(genres_all={"Комедии"})
    r = rank(plan("комедии не про войну", c, not_terms=["войн"]), _NoSemantic(index), k=30)
    assert r.trace["semantic_used"] is False and r.trace["negation_filter"]
    war = index.concept_masks["war"]
    for h in r.hits:
        assert not war[index.uid_pos[h.item.uid]]
        assert not re.search(r"\bвойн", h.item.synopsis.lower())


def test_semantic_strategy_without_text_falls_back_to_filter(index):
    r = rank(plan("комедии", Constraints(genres_all={"Комедии"}), sem="", strategy="hybrid"), _NoSemantic(index))
    assert r.trace["strategy"] == "filter" and not r.empty


def test_quality_range(index):
    q = quality(index, RankConfig())
    assert q.shape == (index.N,) and q.min() >= 0 and q.max() <= 1
    i_best = int(np.argmax(np.nan_to_num(index.rating)))
    assert q[i_best] > np.median(q)


# ---------------------------------------------------------------- semantic / hybrid
def test_semantic_fighters_movies(index):
    r = rank(plan("фильмы про бои на истребителях", Constraints(kinds={"movie"}), "про бои на истребителях",
                  "semantic"), index, k=10)
    assert r.trace["semantic_used"] and r.trace["n_scored"] == index.N
    assert r.trace["n_after_filters"] == index.filter(Constraints(kinds={"movie"})).size
    assert not r.empty and not r.low_confidence
    assert all(h.item.kind == "movie" for h in r.hits)
    for h in r.hits[:3]:
        assert re.search(r"истребител|летчик|лётчик", h.item.synopsis.lower()), h.item.title
        assert h.matched_terms and "coverage" in h.score_parts
        assert any(x.kind == "text" and x.source == "catalog:synopsis" for x in h.reasons)
    assert len(r.hits) < 30          # не заполняем выдачу всем подряд


def test_hybrid_scores_only_filtered(index):
    c = Constraints(genres_all={"Комедии"})
    r = rank(plan("комедии про айтишников", c, "про айтишников", "hybrid"), index, k=5)
    assert r.trace["semantic_used"]
    assert r.trace["n_scored"] == r.trace["n_after_filters"] == index.filter(c).size
    assert all("Комедии" in h.item.genres for h in r.hits)
    assert re.search(r"айтишник|программист|хакер|стартап", r.hits[0].item.synopsis.lower())


def test_hybrid_filter_empty_skips_semantic(index):
    c = Constraints(tags_all={"Дорамы"}, countries_any={"Франция"})
    r = rank(plan("французские дорамы про любовь", c, "про любовь", "hybrid"), _NoSemantic(index))
    assert r.empty and r.trace["semantic_used"] is False


def test_nonexistent_topic_is_empty_or_low_confidence(index):
    r = rank(plan("про динозавров-космонавтов-кулинаров", sem="про динозавров-космонавтов-кулинаров",
                  strategy="semantic"), index, k=10)
    assert r.empty or r.low_confidence
    assert len(r.hits) <= 3
    assert any("Нет позиций, где найдены все понятия" in x or "ни одна" in x for x in r.reasons)


@pytest.mark.parametrize("q", ["фильмы с Томом Хэнксом", "Властелин колец", "фильмы Кристофера Нолана"])
def test_traps_empty(index, q):
    r = rank(plan(q, sem=q, strategy="semantic"), index, k=10)
    assert r.empty and r.hits == []
    assert r.reasons


def test_hybrid_no_match_reason(index):
    c = Constraints(tags_all={"Аниме"}, countries_any={"Япония"})
    r = rank(plan("японское аниме про подводные лодки", c, "про подводные лодки", "hybrid"), index)
    assert r.empty
    assert any("ни одна не прошла смысловой порог" in x for x in r.reasons)


def test_negation_only_semantic_text(index):
    c = Constraints(genres_all={"Фантастика"})
    r = rank(plan("фантастика без космоса", c, "без космоса", "hybrid"), index, k=20)
    assert not r.empty and r.trace["negation_only"]
    space = index.concept_masks["space"]
    assert not any(space[index.uid_pos[h.item.uid]] for h in r.hits)


def test_hybrid_mood_only_reranks_without_cutting(index):
    c = Constraints(genres_all={"Ужасы"}, countries_any={"Южная Корея"})
    r = rank(plan("страшные корейские", c, "страшные", "hybrid"), index, k=50)
    assert r.trace["soft_rerank"] and len(r.hits) == min(50, index.filter(c).size)


def test_thresholds_are_configurable(index):
    p = plan("про шпионов", sem="про шпионов", strategy="semantic")
    assert not rank(p, index).empty
    assert rank(p, index, cfg=RankConfig(min_score=5.0)).empty


def test_rrf_fusion_and_mmr_run(index):
    p = plan("про космос", sem="про космос", strategy="semantic")
    a = rank(p, index, k=8)
    b = rank(p, index, k=8, cfg=RankConfig(fusion="rrf"))
    m = rank(p, index, k=8, cfg=RankConfig(mmr=True))
    assert {h.item.uid for h in a.hits} and len(b.hits) == len(a.hits) == len(m.hits)
    # тот же набор прошедших порог; меняется только порядок
    assert a.n_total == b.n_total == m.n_total


def test_typo_warning(index):
    r = rank(plan("кино про космас", Constraints(kinds={"movie"}), "про космас", "semantic"), index, k=5)
    assert any("космас" in w for w in r.warnings)
    assert not r.empty


def test_trace_fields(index):
    r = rank(plan("сериалы про врачей", Constraints(kinds={"series"}), "про врачей", "hybrid"), index, k=5)
    t = r.trace
    for key in ("timings_ms", "n_after_filters", "semantic_used", "n_scored", "strategy", "thresholds",
                "query_groups", "semantic_timings_ms"):
        assert key in t
    assert {"filter", "semantic", "rank", "total"} <= set(t["timings_ms"])
    assert t["timings_ms"]["total"] < 500


def test_deterministic(index):
    p = plan("про пиратов", sem="про пиратов", strategy="semantic")
    assert [h.item.uid for h in rank(p, index).hits] == [h.item.uid for h in rank(p, index).hits]


# ---------------------------------------------------------------- дедуп
def _item(i, title, syn, kind="movie"):
    return Item(uid=f"{kind[0]}:{i}", id=i, kind=kind, title=title, synopsis=syn, year_from=2010, year_to=2010,
                genres=("Драмы",), tags=(), categories=(), age=16, country="Россия", rating=8.0, poster="p",
                url=f"https://www.ivi.ru/watch/{i}")


def test_dedup_same_title_same_text_only():
    its = [
        _item(1, "Небесный суд", "Двое небесных адвокатов решают, куда душа отправится после смерти"),
        _item(2, "Небесный суд", "Двое небесных адвокатов решают, куда души людей отправятся после смерти", "series"),
        _item(3, "Тайфун", "Агент ФСБ перехватывает хакершу, укравшую секретные данные"),
        _item(4, "Тайфун", "Во время свирепого тайфуна спасатель ищет похищенную дочь", "series"),
        _item(5, "Тайфун 2", "Во время свирепого тайфуна спасатель снова ищет дочь"),
    ]
    ix = SearchIndex(its)
    order, removed = _dedup(ix, np.arange(5), RankConfig())
    assert removed == 1
    assert order.tolist() == [0, 2, 3, 4]       # одноимённые разные произведения и франшиза остаются
