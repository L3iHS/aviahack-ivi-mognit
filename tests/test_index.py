"""Тесты ivi_agent/index.py: фильтры (сверка с независимым пересчётом по сырому каталогу),
смысловой поиск на реальных данных, опечатки, отрицания, обогащение, LSA."""
import json
import random
import re
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ivi_agent.data import DEFAULT_DB, load_catalog
from ivi_agent.index import SearchIndex, _CSR, _entities, _osa, randomized_svd
from ivi_agent.types import Constraints, Item, QueryPlan


@pytest.fixture(scope="module")
def items():
    return load_catalog()


@pytest.fixture(scope="module")
def index(items):
    t = time.perf_counter()
    ix = SearchIndex(items)
    ix._test_build_s = time.perf_counter() - t
    return ix


def _plan(text, c=None, strategy="semantic", **kw):
    return QueryPlan(raw=text, constraints=c or Constraints(), semantic_text=text, strategy=strategy, **kw)


def _top(index, text, n=5, cand=None, **kw):
    res = index.semantic(_plan(text, **kw), cand)
    return res, [index.items[i] for i in res.idx[:n]]


# ---------------------------------------------------------------- сырой каталог (независимо от data.py)
@pytest.fixture(scope="module")
def raw():
    """uid -> сырые поля из sqlite без нормализации data.py."""
    con = sqlite3.connect(DEFAULT_DB)
    out = {}
    for (id_, year, age, country, rating, genres, cats) in con.execute(
            "SELECT id, year, age_restriction, origin_country, ivi_rating, genres, categories FROM movie"):
        out[f"m:{id_}"] = dict(years=[year] if year is not None else [], age=age, country=country,
                              rating=rating, genres=json.loads(genres or "[]"), cats=json.loads(cats or "[]"))
    for (id_, years, age, country, rating, genres, cats) in con.execute(
            "SELECT id, years, age_restriction, origin_country, ivi_rating, genres, categories FROM compilation"):
        out[f"c:{id_}"] = dict(years=[int(y) for y in json.loads(years or "[]")], age=age, country=country,
                              rating=rating, genres=json.loads(genres or "[]"), cats=json.loads(cats or "[]"))
    con.close()
    return out


def test_build_time_and_shape(index, items):
    assert index.N == len(items) == 5000
    assert index._test_build_s < 15.0, index.build_ms
    assert index.lsa_docs.shape == (5000, index.cfg.lsa_dim)
    assert 0.0 < index.lsa_energy < 1.0


def test_filter_raw_country_year_age_rating(index, items, raw):
    """Страна/годы/возраст/рейтинг — сверка с сырыми полями sqlite."""
    c = Constraints(countries_any={"Франция", "Италия"}, year_min=2000, year_max=2015, age_max=16, rating_min=7.5)
    got = {items[i].uid for i in index.filter(c)}
    exp = set()
    for uid, r in raw.items():
        ys = r["years"]
        if r["country"] not in ("Франция", "Италия") or not ys:
            continue
        if not (min(ys) <= 2015 and max(ys) >= 2000):
            continue
        if r["age"] is None or r["age"] > 16 or float(r["rating"]) < 7.5:
            continue
        exp.add(uid)
    assert got == exp and len(got) > 5


def test_filter_raw_genre_aliases(index, items, raw):
    """«Комедии» = все сырые написания (Комедия/Комедийные/Юмористические) — сверка с сырыми genres."""
    spellings = {"Комедии", "Комедия", "Комедийные", "Юмористические"}
    got = {items[i].uid for i in index.filter(Constraints(genres_all={"Комедии"}, kinds={"series"}))}
    exp = {u for u, r in raw.items() if u.startswith("c:") and spellings & set(r["genres"])}
    assert got == exp and len(got) > 400


def test_excluded_years_reject_overlapping_series_and_unknown_years(index, items, raw):
    exclusions = {(2023, 2024), (2005, 2005)}
    got = {items[i].uid for i in index.filter(Constraints(year_ranges_not=exclusions))}
    expected = {uid for uid, row in raw.items() if (years := row["years"])
                and all(max(years) < lo or min(years) > hi for lo, hi in exclusions)}
    assert got == expected


def test_filter_raw_categories_and_unknown_country(index, items, raw):
    got = {items[i].uid for i in index.filter(Constraints(categories_any={"Мультфильмы"}))}
    assert got == {u for u, r in raw.items() if "Мультфильмы" in r["cats"]}
    # Unknown страна не попадает ни под одну страну, но не исключается countries_not
    unknown = {u for u, r in raw.items() if r["country"] == "Unknown"}
    any_c = {items[i].uid for i in index.filter(Constraints(countries_any={"Россия", "США"}))}
    assert not (unknown & any_c)
    not_c = {items[i].uid for i in index.filter(Constraints(countries_not={"Россия"}))}
    assert unknown <= not_c


def _independent(it: Item, c: Constraints) -> bool:
    if c.kinds and it.kind not in c.kinds:
        return False
    if c.genres_all and not c.genres_all <= set(it.genres):
        return False
    if c.genres_any and not c.genres_any & set(it.genres):
        return False
    if c.genres_not and c.genres_not & set(it.genres):
        return False
    if c.tags_all and not c.tags_all <= set(it.tags):
        return False
    if c.tags_not and c.tags_not & set(it.tags):
        return False
    if c.countries_any and it.country not in c.countries_any:
        return False
    if c.countries_not and it.country in c.countries_not:
        return False
    if c.categories_any and not c.categories_any & set(it.categories):
        return False
    if c.year_min is not None or c.year_max is not None:
        if it.year_from is None:
            return False
        if c.year_max is not None and it.year_from > c.year_max:
            return False
        if c.year_min is not None and it.year_to < c.year_min:
            return False
    if c.age_max is not None and (it.age is None or it.age > c.age_max):
        return False
    if c.rating_min is not None and (it.rating is None or it.rating < c.rating_min):
        return False
    return True


def test_filter_random_combinations(index, items):
    rnd = random.Random(7)
    genres = ["Комедии", "Драмы", "Боевики", "Мелодрамы", "Ужасы", "Фантастика", "Военные", "Семейные"]
    tags = ["Дорамы", "Аниме", "Российские", "Для детей", "Зарубежные"]
    countries = ["Россия", "США", "Южная Корея", "Франция", "Япония", "Китай", "Турция"]
    for _ in range(150):
        c = Constraints()
        if rnd.random() < 0.4:
            c.kinds = {rnd.choice(["movie", "series"])}
        if rnd.random() < 0.4:
            c.genres_all = set(rnd.sample(genres, rnd.choice([1, 2])))
        if rnd.random() < 0.2:
            c.genres_any = set(rnd.sample(genres, 2))
        if rnd.random() < 0.2:
            c.genres_not = {rnd.choice(genres)}
        if rnd.random() < 0.2:
            c.tags_all = {rnd.choice(tags)}
        if rnd.random() < 0.15:
            c.tags_not = {rnd.choice(tags)}
        if rnd.random() < 0.3:
            c.countries_any = set(rnd.sample(countries, rnd.choice([1, 2])))
        if rnd.random() < 0.1:
            c.countries_not = {rnd.choice(countries)}
        if rnd.random() < 0.3:
            c.year_min = rnd.choice([None, 1980, 2000, 2010, 2020])
            c.year_max = rnd.choice([None, 1999, 2015, 2022, 2026])
        if rnd.random() < 0.2:
            c.age_max = rnd.choice([0, 6, 12, 16])
        if rnd.random() < 0.2:
            c.rating_min = rnd.choice([7.0, 8.0, 8.5, 9.0])
        got = index.filter(c).tolist()
        exp = [i for i, it in enumerate(items) if _independent(it, c)]
        assert got == exp, c


def test_series_year_overlap(index, items):
    """Сериал 2015–2022 подходит под «2020 год» (шёл в 2020), но не под «2023+»."""
    i = next(i for i, it in enumerate(items) if it.kind == "series" and it.year_from and it.year_to
             and it.year_to - it.year_from >= 4)
    it = items[i]
    mid = (it.year_from + it.year_to) // 2
    assert i in index.filter(Constraints(year_min=mid, year_max=mid))
    assert i not in index.filter(Constraints(year_min=it.year_to + 1))
    assert i not in index.filter(Constraints(year_max=it.year_from - 1))
    # неизвестный год исключается любым условием на год
    nones = [i for i, x in enumerate(items) if x.year_from is None]
    assert nones and not set(nones) & set(index.filter(Constraints(year_min=1900)).tolist())


def test_filter_diagnostics(index):
    c = Constraints(kinds={"movie"}, countries_any={"СССР"}, year_min=2020, year_max=2020)
    assert index.filter(c).size == 0
    d = index.filter_diagnostics(c)
    assert d["years"] > 0 and d["countries_any"] > 0 and d["kinds"] == 0


def test_filter_country_synonym(index):
    assert np.array_equal(index.filter(Constraints(countries_any={"Корея"})),
                          index.filter(Constraints(countries_any={"Южная Корея"})))


# ---------------------------------------------------------------- смысловой поиск: реальные данные
TOPICS = [
    ("бои на истребителях", r"истребител|летчик|лётчик|авиац|воздушн"),
    ("айтишники", r"айтишник|программист|хакер|it\b|стартап|алгоритм|кибер"),
    ("космос", r"космо|космич|астронавт|планет|вселенн|марс|мкс|звездол"),
    ("побег из тюрьмы", r"тюрьм|заключ|колони|зэк"),
]


@pytest.mark.parametrize("query,rx", TOPICS)
def test_semantic_topics_top5(index, query, rx):
    res, top = _top(index, query)
    assert len(top) == 5
    pat = re.compile(rx, re.I)
    for it in top:
        assert pat.search((it.title + " " + it.synopsis).lower()), (query, it.title)
    assert all(res.coverage[:5] >= 0.999)


def test_prison_escape_requires_both(index):
    res, top = _top(index, "побег из тюрьмы")
    for it in top:
        t = (it.title + " " + it.synopsis).lower()
        assert re.search(r"побег|сбеж|бежа|беглец", t), it.title


def test_semantic_result_contract(index):
    res = index.semantic(_plan("космос"), None)
    n = len(res)
    assert res.idx.shape == res.score.shape == res.coverage.shape == (n,)
    assert all(v.shape == (n,) for v in res.parts.values())
    assert set(res.parts) >= {"bm25", "lsa", "concept", "bigram", "title", "exact"}
    assert np.all(np.diff(res.score) <= 1e-12)                # отсортировано по убыванию
    sp = res.score_parts(0)
    assert {"coverage", "semantic", "bm25", "lsa"} <= set(sp)
    m = res.matched(0)
    assert any(x.startswith(("synopsis:", "title:")) for x in m)
    assert any(x.startswith("concept:space") for x in m)
    assert res.n_scored == index.N


def test_semantic_restricted_to_candidates(index):
    cand = index.filter(Constraints(kinds={"movie"}))
    res = index.semantic(_plan("космос"), cand)
    assert set(res.idx.tolist()) <= set(cand.tolist())
    assert res.n_scored == cand.size


def test_semantic_deterministic(index):
    a = index.semantic(_plan("про шпионов"), None)
    b = index.semantic(_plan("про шпионов"), None)
    assert np.array_equal(a.idx, b.idx) and np.array_equal(a.score, b.score)


def test_typo_correction(index):
    res, top = _top(index, "кино про космас")
    assert res.query.corrections.get("космас") == "космос"
    assert all(re.search(r"косм|астронавт|планет|вселен", (t.title + t.synopsis).lower()) for t in top)


def test_slang_suffix_backoff(index):
    res, top = _top(index, "че посмотреть про зомбаков")
    assert all("зомби" in (t.title + " " + t.synopsis).lower() for t in top)


def test_negation_in_text_excludes(index):
    res = index.semantic(_plan("фантастика без космоса"), None)
    assert res.n_excluded > 0
    assert [g.concept for g in res.query.neg_groups] == ["space"]
    space = index.concept_masks["space"]
    assert not space[res.idx].any()


def test_not_terms_from_plan(index):
    res = index.semantic(_plan("про шпионов", not_terms=["войн"]), None)
    assert res.n_excluded > 0
    for i in res.idx[:50]:
        assert not re.search(r"\bвойн", (index.items[i].title + " " + index.items[i].synopsis).lower())


def test_unknown_entity_has_no_coverage(index):
    res = index.semantic(_plan("фильмы с Томом Хэнксом"), None)
    assert any(g.n_docs == 0 for g in res.query.groups if g.hard)
    assert not (res.coverage >= 0.999).any()


def test_absurd_combination_not_fully_covered(index):
    res = index.semantic(_plan("про динозавров-космонавтов-кулинаров"), None)
    assert len([g for g in res.query.groups if g.hard]) == 3
    assert not (res.coverage >= 0.999).any()


def test_nested_concept_is_soft(index):
    q = index.analyze(_plan("путешествия во времени"))
    hard = {g.concept for g in q.groups if g.hard}
    assert "time_travel" in hard and "travel" not in hard


def test_entities_detection():
    assert _entities("все части Гарри Поттера") == {"гарри", "поттера"}
    assert _entities("Шерлок Холмс") == {"шерлок", "холмс"}
    assert _entities("Космос и СССР") == set()


def test_osa():
    assert _osa("космас", "космос", 2) == 1
    assert _osa("абв", "бав", 2) == 1          # транспозиция
    assert _osa("кот", "собака", 2) > 2        # больше limit


def test_enrichment_concepts_and_extras(items):
    """Обогащение (dict uid -> объект с .concepts/.extras или dict) учитывается в понятиях и тексте."""
    sub = items[:300]
    target = sub[17]
    enr = {
        target.uid: SimpleNamespace(concepts={"dinosaurs": "доказательство"}, extras={"mood": ["тираннозавр"]}),
        sub[18].uid: {"concepts": {}, "extras": {"franchise_key": "тираннозавр"}},
    }
    ix = SearchIndex(sub, enrichment=enr)
    assert ix.concept_masks["dinosaurs"][17]
    res = ix.semantic(_plan("про тираннозавра"), None)
    top = {int(i) for i in res.idx[:2]}
    assert {17, 18} <= top
    ev = res.evidence(res.position(17))
    assert "extra" in ev["fields"]
    res2 = ix.semantic(_plan("про динозавров"), None)
    ev2 = res2.evidence(res2.position(17))
    assert ev2["concepts"]["dinosaurs"] == "доказательство"
    assert ev2["concept_sources"]["dinosaurs"] == "enrich:concepts"


def test_service_extras_not_indexed(items):
    """Служебные поля обогащения (format_basis, *_rules, synopsis_len, related…) не попадают в BM25."""
    sub = items[:300]
    enr = {sub[5].uid: {"concepts": {}, "extras": {"format_basis": "compilation, лет выхода: 7",
                                                   "mood_rules": ["mood.cozy"], "synopsis_len": "186",
                                                   "related": ["franchise|m:1|Тираннозавр"],
                                                   "mood": ["уютное"]}}}
    ix = SearchIndex(sub, enrichment=enr)
    assert ix.extras[5] == "уютное"
    res = ix.semantic(_plan("лет выхода тираннозавр"), None)
    for j in range(len(res)):
        assert "extra" not in res.evidence(j)["fields"]


def test_randomized_svd_matches_dense():
    rng = np.random.default_rng(0)
    dense = rng.random((60, 40)) * (rng.random((60, 40)) < 0.2)
    r, c = np.nonzero(dense)
    x = _CSR(r, c, dense[r, c], dense.shape)
    assert np.allclose(x.dot(np.eye(40)), dense) and np.allclose(x.tdot(np.eye(60)), dense.T)
    u, s, vt = randomized_svd(x, 5, 10, 6, 1)
    s_true = np.linalg.svd(dense, compute_uv=False)[:5]
    assert np.allclose(s, s_true, rtol=1e-4)


def test_tiny_index_without_lsa():
    its = [Item(uid=f"m:{i}", id=i, kind="movie", title=t, synopsis=s, year_from=2000, year_to=2000,
                genres=(), tags=(), categories=(), age=0, country=None, rating=7.0, poster=None, url="")
           for i, (t, s) in enumerate([("Космос", "Полёт в космос"), ("Тюрьма", "Побег из тюрьмы")])]
    ix = SearchIndex(its)
    res = ix.semantic(_plan("космос"), None)
    assert int(res.idx[0]) == 0


# ---------------------------------------------------------------- исправления по red-team v1
def test_exclusion_mask_only_from_not_terms(index):
    p = QueryPlan(raw="не хочу ничего про войну, хочу мелодраму", constraints=Constraints(),
                  semantic_text="", not_terms=["войн"])
    m, labels = index.exclusion_mask(p)
    assert labels == ["войн"]
    love = index.concept_masks["love"]
    assert (love & m).sum() < 0.2 * love.sum()          # «хочу мелодраму» не попала в отрицание
    p2 = QueryPlan(raw="мелодрамы без войны", constraints=Constraints(), semantic_text="без войны")
    m2, labels2 = index.exclusion_mask(p2)
    assert labels2 == [] and not m2.any()


def test_exclusion_mask_label_markers(index):
    p = QueryPlan(raw="x", constraints=Constraints(), semantic_text="",
                  not_terms=["cat:Мультфильмы", "genre:Ужасы", "tag:Аниме"])
    m, labels = index.exclusion_mask(p)
    exp = index.category_masks["Мультфильмы"] | index.genre_masks["Ужасы"] | index.tag_masks["Аниме"]
    assert (m == exp).all()
    assert labels == ["категория «Мультфильмы»", "жанр «Ужасы»", "метка «Аниме»"]
    # в смысловом поиске маркер тоже исключает по полю
    res = index.semantic(_plan("про динозавров", not_terms=["cat:Мультфильмы"]), None)
    assert not any(index.category_masks["Мультфильмы"][i] for i in res.idx)


def test_rating_max_mask(index):
    m = index.filter_mask(Constraints(rating_max=7.0))
    r = index.rating
    assert m.sum() > 0 and (r[m] <= 7.0).all() and not m[np.isnan(r)].any()


def test_no_fuzzy_into_proper_names_or_for_entities(index):
    q = index.analyze(_plan("неожиданной концовкой"))
    assert "концовкой" not in q.corrections
    q = index.analyze(_plan("фильм с Леонардо Ди Каприо"))
    assert "каприо" not in q.corrections
    p = QueryPlan(raw="пиксар", constraints=Constraints(), semantic_text="пиксар",
                  reasons=["UNSUPPORTED: «пиксар» -- имена/студии отсутствуют в каталоге"])
    q = index.analyze(p)
    assert not q.corrections and q.groups[0].entity
    # обычная опечатка по-прежнему исправляется
    assert index.analyze(_plan("про зомбей")).corrections or index.analyze(_plan("про вампирав")).corrections


def test_full_title_match_does_not_hide_missing(index):
    q = "иван васильевич меняет профессию"
    res = index.semantic(_plan(q), None)
    j = 0
    assert index.items[int(res.idx[j])].title.lower().startswith("иван васильевич")
    assert res.coverage[j] == 1.0
    assert "профессию" in res.missing_groups(j)
