"""Тесты ivi_agent/rank.py: выбор стратегии, пороги, честные пустые ответы, trace, дедуп."""
import dataclasses
import re

import numpy as np
import pytest

from ivi_agent.data import load_catalog
from ivi_agent.index import SearchIndex
from ivi_agent.query import parse_query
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


# ---------------------------------------------------------------- исправления по red-team v1
def test_negation_only_from_not_terms_no_leak(index):
    """«не хочу ничего про войну, хочу мелодраму»: область отрицания — дело парсера; raw не разбирается."""
    c = Constraints(genres_all={"Мелодрамы"})
    r = rank(plan("не хочу ничего про войну, хочу мелодраму", c, not_terms=["войн"]), _NoSemantic(index), k=10)
    assert not r.empty and len(r.hits) == 10
    assert r.trace["negation_filter"] == ["войн"]
    # без not_terms сырой текст с «не/без» ничего не исключает
    r2 = rank(plan("мелодрамы без войны", c), _NoSemantic(index), k=10)
    assert "negation_filter" not in r2.trace and r2.trace["n_scored"] == index.filter(c).size


def test_not_terms_category_marker(index):
    c = Constraints(genres_all={"Комедии"})
    r = rank(plan("комедии, но не мультфильмы", c, not_terms=["cat:Мультфильмы"]), _NoSemantic(index), k=50)
    assert r.hits and all("Мультфильмы" not in h.item.categories for h in r.hits)
    n_cartoons = int((index.filter_mask(c) & index.category_masks["Мультфильмы"]).sum())
    assert r.trace["n_after_filters"] == index.filter(c).size and n_cartoons > 0
    assert r.trace["n_scored"] == index.filter(c).size - n_cartoons
    assert any("категория «Мультфильмы»" in x for x in r.reasons)


@pytest.mark.parametrize("q", ["😀🎬", "!!!???", "", "...", "  "])
def test_garbage_input_is_empty_with_clarification(index, q):
    r = rank(plan(q, sem="", strategy="semantic"), _NoSemantic(index), k=10)
    assert r.empty and r.hits == []
    assert any("Уточните" in x for x in r.reasons)


def test_blank_semantic_but_sort_is_not_garbage(index):
    r = rank(plan("самый высокий рейтинг", Constraints(sort="rating")), _NoSemantic(index), k=5)
    assert not r.empty and len(r.hits) == 5


def test_rating_max_filter_and_reasons(index):
    c = Constraints(genres_all={"Драмы"}, rating_max=7.0)
    r = rank(plan("драмы с рейтингом ниже 7", c), _NoSemantic(index), k=20)
    assert r.hits and all(h.item.rating is not None and h.item.rating <= 7.0 for h in r.hits)
    assert any(x.text.endswith("≤ 7") for x in r.hits[0].reasons)
    assert "рейтинг≤7" in r.reasons[-1]
    r = rank(plan("драмы с рейтингом ниже 6.5", Constraints(genres_all={"Драмы"}, rating_max=6.5)),
             _NoSemantic(index), k=5)
    assert all(h.item.rating <= 6.5 for h in r.hits)
    diag = index.filter_diagnostics(Constraints(genres_all={"Комедии"}, rating_max=0.5))
    assert diag["rating_max"] == index.filter(Constraints(genres_all={"Комедии"})).size


@pytest.mark.parametrize("query,compare,value", [
    ("рейтинг выше 9.4", np.greater, 9.4),
    ("рейтинг не ниже 9.4", np.greater_equal, 9.4),
    ("рейтинг от 9.4", np.greater_equal, 9.4),
    ("рейтинг ниже 6,4", np.less, 6.4),
    ("рейтинг не выше 6.4", np.less_equal, 6.4),
    ("рейтинг до 6.4", np.less_equal, 6.4),
    ("рейтинг ниже 0", np.less, 0),
    ("рейтинг выше 10", np.greater, 10),
])
def test_rating_comparison_uses_the_requested_boundary(index, query, compare, value):
    criteria = parse_query(query).constraints
    expected = compare(index.rating, value)
    if 0 < value < 10:
        assert np.any(index.rating == value)
    np.testing.assert_array_equal(index.filter_mask(criteria), expected)


@pytest.mark.parametrize("query,exclusive", [
    ("рейтинг выше 8 и рейтинг от 8", True),
    ("рейтинг от 8 и рейтинг выше 8", True),
    ("рейтинг выше 7 и рейтинг от 8", False),
])
def test_rating_combines_boundary_and_operator_together(query, exclusive):
    criteria = parse_query(query).constraints
    assert (criteria.rating_min, criteria.rating_min_exclusive) == (8, exclusive)


def test_age_max_zero_is_real_value(index):
    c = Constraints(age_max=0)
    r = rank(plan("для малышей 0+", c), _NoSemantic(index), k=10)
    assert r.hits and all(h.item.age == 0 for h in r.hits)
    assert "возраст≤0" in r.reasons[-1]


@pytest.mark.parametrize("q,c,sem", [
    ("документалки про космос", Constraints(genres_all={"Документальные"}), "космос"),
    ("биография великого учёного", Constraints(genres_all={"Биография"}), "великого ученого"),
    ("триллер с неожиданной концовкой", Constraints(genres_all={"Триллеры"}), "неожиданной концовкой"),
    ("романтическая комедия с хэппи-эндом", Constraints(genres_all={"Комедии", "Мелодрамы"}), "хэппи эндом"),
])
def test_relaxation_cascade_with_genre(index, q, c, sem):
    """Жанр запрошен и дал кандидатов, сюжетных слов в описаниях нет -> ближайшие с оговоркой."""
    r = rank(plan(q, c, sem, "hybrid"), index, k=10)
    assert not r.empty and r.low_confidence
    mode = r.trace["relaxed"]["mode"]
    assert mode in ("relaxed", "ignored_unknown")
    if mode == "relaxed":                      # ближайшие — коротким списком
        assert 1 <= len(r.hits) <= RankConfig().relax_max
    assert any("не найдено в описаниях" in w or "проигнорировано" in w for w in r.warnings)
    gs = c.genres_all
    assert all(gs <= set(h.item.genres) for h in r.hits)


def test_relaxation_not_for_traps(index):
    # без жанра (метка/формат) — тема и есть намерение: честно пусто
    r = rank(plan("аниме про подводные лодки", Constraints(tags_all={"Аниме"}), "подводные лодки", "hybrid"), index)
    assert r.empty
    r = rank(plan("сериалы про шахматы", Constraints(kinds={"series"}), "шахматы", "semantic"), index)
    assert r.empty
    # имя (UNSUPPORTED парсера) — честно пусто даже при жанре
    p = plan("комедии с Томом Хэнксом", Constraints(genres_all={"Комедии"}), "томом хэнксом", "hybrid",
             reasons=["UNSUPPORTED: «Томом Хэнксом» -- имена/студии отсутствуют в каталоге"])
    assert rank(p, index).empty
    # отключаемо
    cfg = RankConfig(relax=False)
    assert rank(plan("документалки про космос", Constraints(genres_all={"Документальные"}), "космос", "hybrid"),
                index, cfg=cfg).empty


def test_title_match_keeps_uncovered_words(index):
    q = "Иван Васильевич меняет профессию"
    r = rank(plan(q, sem=q.lower(), strategy="semantic"), index, k=5)
    top = r.hits[0]
    assert top.item.title.startswith("Иван Васильевич")
    cav = [x.text for x in top.reasons if x.kind == "caveat"]
    assert cav and "профессию" in cav[0]


def test_empty_reason_uses_best_coverage(index):
    c = Constraints(genres_all={"Комедии"}, countries_any={"Франция"})
    cfg = RankConfig(relax=False)
    r = rank(plan("французские комедии про пиратов и вампиров", c, "про пиратов и вампиров", "hybrid"),
             index, cfg=cfg)
    if r.empty:
        msg = [x for x in r.reasons if "лучшее покрытие" in x]
        assert msg


def test_soft_genres_bonus_and_reason(index):
    p = plan("что-нибудь смешное", sem="", strategy="filter")
    p.soft_genres = {"Комедии"}
    r = rank(p, _NoSemantic(index), k=10)
    assert not r.empty
    assert sum("Комедии" in h.item.genres for h in r.hits) >= 8
    h = next(h for h in r.hits if "Комедии" in h.item.genres)
    assert any(x.kind == "theme" and x.source == "catalog:genres" and "Комедии" in x.text for x in h.reasons)


def test_rating_sort_prefers_described_non_show(index):
    r = rank(plan("самый высокий рейтинг", Constraints(sort="rating")), _NoSemantic(index), k=10)
    from ivi_agent.rank import SHOW_LABELS
    for h in r.hits:
        assert h.item.synopsis and h.item.genres
        assert not (set(h.item.genres) & SHOW_LABELS)
    rs = [h.item.rating for h in r.hits]
    assert rs == sorted(rs, reverse=True)
    assert any("числа голосов" in w for w in r.warnings)


def test_year_desc_sorts_by_release_year(index):
    r = rank(plan("новые сериалы", Constraints(kinds={"series"}, sort="year_desc")), _NoSemantic(index), k=20)
    ys = [h.item.year_from for h in r.hits]
    assert ys == sorted(ys, reverse=True)


# ---------------------------------------------------------------- агент
@pytest.fixture(scope="module")
def agent():
    from ivi_agent.agent import Agent
    return Agent()


def test_agent_k_and_top_n(agent):
    assert len(agent.search("комедии", k=0).hits) == 1
    assert len(agent.search("комедии", k=-5).hits) == 1
    r = agent.search("топ 3 лучших комедий", k=10)
    if r.plan.top_n is not None:
        assert len(r.hits) == min(10, r.plan.top_n)


def test_agent_paths_are_absolute():
    from ivi_agent import agent as agent_mod, data, enrich
    import os
    for p in (agent_mod.DEFAULT_DB_PATH, data.DEFAULT_DB, enrich.ENRICHED_PATH):
        assert os.path.isabs(p) and os.path.exists(p)


def test_agent_gap_warnings(agent):
    r = agent.search("короткий фильм до 90 минут")
    assert any("длительности" in w and "не проверялось" in w for w in r.warnings)
    r = agent.search("фильмы с Томом Хэнксом")
    assert r.empty and any("актёрах" in w for w in r.warnings)


def test_agent_negation_warning(agent):
    r = agent.search("комедии не про войну")
    if r.plan.not_terms and r.hits:
        assert any("проверено по тексту описания" in w for w in r.warnings)


def test_agent_garbage(agent):
    for q in ("😀🎬", "!!!???", ""):
        r = agent.search(q)
        assert r.empty and "Уточните" in r.message


def test_agent_enrich_reason_is_semantic_link(agent):
    """Причина «обогащение»: понятие запроса найдено у позиции не словом запроса, а по смыслу —
    с цитатой из описания."""
    from ivi_agent.text import stems
    found = 0
    for q in ("фильмы про шпионов", "про блокаду Ленинграда", "фильмы про космос", "сериалы про врачей"):
        r = agent.search(q, k=10)
        for h in r.hits:
            for x in h.reasons:
                if x.source == "enrich:concepts":
                    found += 1
                    quote = x.text.split(": «", 1)[1].rstrip("»").strip("…")
                    assert quote.split("…")[0] in h.item.synopsis
                    assert x.url and x.url.startswith("http")
    assert found >= 1


def test_agent_extras_reason_explains_rule(agent):
    r = agent.search("что-то уютное на вечер")
    xs = [x for h in r.hits for x in h.reasons if x.source == "enrich:extras"]
    assert xs and all("в обогащении" not in x.text for x in xs)
    assert any("mood.cozy" in x.text for x in xs)


# ---------------------------------------------------------------- согласованность eval
def test_eval_checks_negated_genre_with_colon():
    from eval.checks import verify_reason
    from eval.catalog import load_catalog as eval_cat
    cat = eval_cat()
    rec = next(r for r in cat.values() if "Комедии" in r.labels and "Ужасы" not in r.labels)
    v = verify_reason({"kind": "filter", "text": "нет жанра: Ужасы", "source": "catalog:genres"}, rec)
    assert v["grounded"] is not False


def test_eval_checks_theme_checks_fragment_only():
    from eval.checks import verify_reason
    from eval.catalog import load_catalog as eval_cat
    cat = eval_cat()
    rec = next(r for r in cat.values() if "космос" in r.text)
    v = verify_reason({"kind": "theme", "text": "тема «Космос и космонавты»: «космос»",
                       "source": "catalog:synopsis", "url": "https://www.ivi.ru/watch/1"}, rec)
    assert v["grounded"] is True
    v = verify_reason({"kind": "theme", "text": "тема «Космос и космонавты»: «нет такого фрагмента»",
                       "source": "catalog:synopsis", "url": "https://www.ivi.ru/watch/1"}, rec)
    assert v["grounded"] is False
