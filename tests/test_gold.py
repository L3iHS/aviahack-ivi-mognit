"""Тесты золота/серебра и целостности набора запросов (eval/queries.jsonl, eval/gold.py)."""
import json
import re
import sqlite3
from collections import Counter

import pytest

from eval.catalog import DEFAULT_DB, load_catalog
from eval.gold import (CONSTRAINT_FIELDS, check_constraints, computed_gold, constraint_violations,
                       gold_ids, gold_source, graded_gold, load_qrels, load_queries)

QS = load_queries()
BY_ID = {q["id"]: q for q in QS}
BY_TEXT = {q["query"]: q for q in QS}
CAT = load_catalog()


def test_catalog_loaded_with_disjoint_uids():
    assert sum(1 for u in CAT if u.startswith("m:")) == 1916
    assert sum(1 for u in CAT if u.startswith("c:")) == 3084


# ---------------------------------------------------------------- структура набора
def test_queries_schema_and_ids():
    ids = [q["id"] for q in QS]
    assert len(ids) == len(set(ids))
    assert 110 <= len(QS) <= 150
    for q in QS:
        for f in ("id", "split", "type", "query", "expected_strategy", "expected_constraints",
                  "answerable", "expect_min_results", "notes"):
            assert f in q, (q["id"], f)
        assert q["split"] in ("dev", "test")
        assert q["expected_strategy"] in ("filter", "semantic", "hybrid")
        assert set(q["expected_constraints"]) <= set(CONSTRAINT_FIELDS), q["id"]
        if q["expected_strategy"] == "semantic":
            # смысловой запрос обязан иметь смысловую разметку или явное золото
            assert q.get("silver") or q.get("gold_uids") is not None, q["id"]


def test_split_proportions_per_type():
    total = Counter(q["type"] for q in QS)
    test = Counter(q["type"] for q in QS if q["split"] == "test")
    assert 0.3 <= sum(test.values()) / len(QS) <= 0.45
    for t, n in total.items():
        assert test[t] >= 1 and test[t] < n, t


def test_taxonomy_complete():
    types = {q["type"] for q in QS}
    assert types == {"filter", "numeric", "negation", "semantic", "hybrid", "mood", "trap", "typo"}


def test_raw_label_names_exist_in_catalog():
    raw = set()
    for r in CAT.values():
        raw |= set(r.genres_raw) | set(r.categories_raw)
    countries = {r.country for r in CAT.values() if r.country}
    for q in QS:
        c = q["expected_constraints"]
        for f in ("genres_all", "genres_any", "genres_not", "tags_all", "tags_not", "categories_any"):
            for x in c.get(f, []):
                assert x in raw, (q["id"], x)
        for f in ("countries_any", "countries_not"):
            for x in c.get(f, []):
                assert x in countries or q["type"] in ("mood", "trap"), (q["id"], x)


def test_silver_regexes_compile():
    for q in QS:
        for key in ("text_any", "text_all", "text_not", "strong"):
            for p in (q.get("silver") or {}).get(key, []):
                re.compile(p)


# ---------------------------------------------------------------- золото
def test_french_comedies_gold_nonempty_and_consistent():
    q = BY_TEXT["французские комедии"]
    g = gold_ids(q)
    assert len(g) >= 20
    for u in g:
        r = CAT[u]
        assert r.country == "Франция"
        assert {"Комедии", "Комедия", "Комедийные", "Юмористические"} & set(r.genres_raw)
    # опечаточный двойник даёт ровно то же золото
    assert gold_ids(BY_TEXT["камедии францускии"]) == g


def test_gold_matches_independent_sql():
    """Золото структурного запроса совпадает с прямым SQL по сырым полям (независимая проверка)."""
    con = sqlite3.connect(DEFAULT_DB)
    rows = con.execute("select id from movie where origin_country='СССР' and genres like '%Военн%'").fetchall()
    sql = {f"m:{i}" for (i,) in rows}
    # компиляции с категорией «Фильмы» тоже засчитываются как фильмы
    rows = con.execute("select id, categories from compilation where origin_country='СССР' and genres like '%Военн%'").fetchall()
    sql |= {f"c:{i}" for i, cats in rows if "Фильмы" in json.loads(cats) and "Сериалы" not in json.loads(cats)}
    assert gold_ids(BY_TEXT["советские фильмы про войну"]) == sql
    n = con.execute("select count(*) from compilation where origin_country='Турция'").fetchone()[0]
    assert len(gold_ids(BY_TEXT["турецкие сериалы"])) == n


def test_numeric_predicates():
    for u in gold_ids(BY_TEXT["фильмы до 2000 года"]):
        assert CAT[u].year_from <= 1999
    for u in gold_ids(BY_TEXT["комедии с рейтингом выше 8.5"]):
        assert CAT[u].rating >= 8.6
    for u in gold_ids(BY_TEXT["мультфильмы для детей"]):
        assert CAT[u].age <= 6
    for u in gold_ids(BY_TEXT["сериалы 90-х"]):  # пересечение интервала выхода с 1990–1999
        assert CAT[u].year_from <= 1999 and CAT[u].year_to >= 1990


def test_negation_predicates():
    for u in gold_ids(BY_TEXT["фильмы без ужасов"]):
        assert "Ужасы" not in CAT[u].genres_raw
    for u in gold_ids(BY_TEXT["сериалы, только не российские"]):
        assert CAT[u].country != "Россия" and "Российские" not in CAT[u].genres_raw
    g = gold_ids(BY_TEXT["фантастика без космоса"])
    assert g and all("косм" not in CAT[u].text for u in g)


def test_unanswerable_have_empty_gold_answerable_nonempty():
    for q in QS:
        g = gold_ids(q)
        if not q["answerable"]:
            assert g == set(), (q["id"], q["query"], len(g))
        else:
            assert len(g) >= (q.get("expect_min_results") or 1), (q["id"], q["query"], len(g))


def test_traps_on_missing_facts_absent_from_text():
    """Ловушки про актёров/режиссёров/франшизы: имён действительно нет в title+synopsis."""
    names = {"фильмы с Томом Хэнксом": r"хэнкс|хенкс", "новые фильмы Квентина Тарантино": r"тарантино",
             "фильмы Кристофера Нолана": r"нолан", "Властелин колец": r"властелин колец|хоббит"}
    for qtext, rx in names.items():
        assert BY_TEXT[qtext]["answerable"] is False
        assert not any(re.search(rx, r.text) for r in CAT.values()), qtext


def test_semantic_silver_examples():
    g = graded_gold(BY_TEXT["фильмы про бои на истребителях"])
    titles = {CAT[u].title for u in g}
    assert "Небо" in titles and "Рыцари неба" in titles
    assert all(CAT[u].kind == "movie" or "Фильмы" in CAT[u].categories_raw for u in g)
    assert max(g.values()) == 2
    g2 = gold_ids(BY_TEXT["комедия про айтишников"])
    assert {CAT[u].title for u in g2} >= {"Кадры", "Попутчики"}


def test_gold_source_labels():
    assert gold_source(BY_TEXT["французские комедии"]) == "exact"
    assert gold_source(BY_TEXT["про зомби"]).startswith("silver")
    assert gold_source(BY_TEXT["фильмы с Томом Хэнксом"]) == "explicit"


def test_manual_qrels_override_silver():
    manual = [r for r in load_qrels() if not str(r.get("annotator", "")).startswith("regex-")]
    assert manual, "ожидаются ручные (аудит) оценки"
    for r in manual:
        q = BY_ID[r["query_id"]]
        if r["grade"] == 0:
            assert r["uid"] in computed_gold(q) and r["uid"] not in gold_ids(q)


def test_qrels_rows_have_provenance():
    for r in load_qrels():
        assert {"query_id", "uid", "grade", "annotator", "source"} <= set(r)
        assert r["uid"] in CAT and r["query_id"] in BY_ID
        assert r["grade"] in (0, 1, 2)


def test_constraint_violations_flags():
    q = BY_TEXT["французские комедии"]
    us = next(u for u, r in CAT.items() if r.country == "США" and "Комедии" in r.genres_raw)
    v = constraint_violations(us, q)
    assert v["countries_any"] is True and v["genres_all"] is False
    assert constraint_violations("m:999999999", q) == {"in_catalog": True}


def test_unknown_values_are_unverifiable():
    r = next(r for r in CAT.values() if not r.years)
    assert check_constraints(r, {"year_min": 2000})["year_min"] is None


def test_typo_twins_share_gold():
    for a, b in (("F01", "Y01"), ("F08", "Y10"), ("F09", "Y04"), ("S02", "Y05")):
        assert gold_ids(BY_ID[a]) == gold_ids(BY_ID[b]), (a, b)


def test_run_eval_smoke_oracle_and_random():
    from eval.run_eval import run
    o = run("baseline:oracle-filter", "dev", 10, None, "oracle", quiet=True)["summary"]["overall"]
    r = run("baseline:random", "dev", 10, None, "random", quiet=True)["summary"]["overall"]
    assert o["p@3"] == pytest.approx(1.0) and o["cvr@10"] == 0.0 and o["abstention_score"] == 1.0
    assert r["p@3"] < 0.2 and r["cvr@10"] > 0.5
    assert o["baseline_score"]["score"] > 90 > 40 > r["baseline_score"]["score"]
