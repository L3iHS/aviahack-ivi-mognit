"""Юнит-тесты метрик eval/metrics.py и проверок eval/checks.py."""
import math

import pytest

from eval import metrics as M
from eval.checks import atoms_match, constraints_to_atoms, verify_reason
from eval.catalog import Rec
from ivi_agent.types import Constraints, Reason


# ---------------------------------------------------------------- ранжирование
def test_ndcg_perfect_and_reversed():
    grades = {"a": 2, "b": 1, "c": 0}
    assert M.ndcg_at_k(["a", "b"], grades, 10) == pytest.approx(1.0)
    rev = M.ndcg_at_k(["b", "a"], grades, 10)
    assert 0 < rev < 1
    # вручную: DCG = (2^1-1)/log2(2) + (2^2-1)/log2(3); IDCG = 3/1 + 1/log2(3)
    exp = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert rev == pytest.approx(exp)


def test_ndcg_undefined_without_relevant():
    assert M.ndcg_at_k(["a"], {}, 10) is None
    assert M.ndcg_at_k(["a"], {"a": 0}, 10) is None


def test_ndcg_empty_ranking_is_zero():
    assert M.ndcg_at_k([], {"a": 1}, 10) == 0.0


def test_precision_shown_vs_classic():
    rel = {"a", "b"}
    assert M.precision_at_k(["a", "x", "b"], rel, 3) == pytest.approx(2 / 3)
    # короткий честный ответ из одной верной позиции не штрафуется
    assert M.precision_at_k(["a"], rel, 3) == 1.0
    assert M.precision_at_k(["a"], rel, 3, shown_denominator=False) == pytest.approx(1 / 3)
    assert M.precision_at_k([], rel, 3) == 0.0


def test_top3_clean():
    rel = {"a", "b", "c"}
    assert M.top_k_clean(["a", "b", "c", "x"], rel, 3) == 1.0
    assert M.top_k_clean(["a", "x", "b"], rel, 3) == 0.0
    assert M.top_k_clean([], rel, 3) == 0.0


def test_recall_capped():
    rel = {f"u{i}" for i in range(100)}
    ranked = [f"u{i}" for i in range(10)]
    assert M.recall_at_k(ranked, rel, 10) == 1.0  # идеальный top-10 при огромном золоте
    assert M.recall_at_k(["u1", "x"], {"u1", "u2"}, 10) == 0.5
    assert M.recall_at_k(["x"], set(), 10) is None


def test_mrr_and_map():
    assert M.reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert M.reciprocal_rank(["x"], {"a"}) == 0.0
    # AP@k: релевантные на позициях 1 и 3, |rel|=2 -> (1/1 + 2/3)/2
    assert M.average_precision_at_k(["a", "x", "b"], {"a", "b"}, 10) == pytest.approx((1 + 2 / 3) / 2)


# ---------------------------------------------------------------- условия
def test_cvr_counts_items_not_fields():
    viol = [{"genres_all": False, "countries_any": False},
            {"genres_all": True, "countries_any": True},   # одна позиция — одно нарушение
            {"year_min": None}]                              # не проверяемо — не нарушение
    assert M.constraint_violation_rate(viol, 10) == pytest.approx(1 / 3)
    assert M.unverifiable_rate(viol, 10) == pytest.approx(1 / 3)
    assert M.constraint_violation_rate([], 10) is None
    assert M.constraint_violation_rate(viol, 1) == 0.0


def test_violations_by_field():
    per_q = [[{"a": True, "b": False}], [{"a": False, "b": None}]]
    assert M.violations_by_field(per_q) == {"a": 0.5, "b": 0.0}


# ---------------------------------------------------------------- отказы
def test_abstention_metrics():
    answerable = [True, True, False, False]
    abstained = [False, True, True, False]
    hedged = [False, False, False, True]
    a = M.abstention_metrics(answerable, abstained, hedged)
    assert a["tp"] == 1 and a["fp"] == 1 and a["fn"] == 1
    assert a["honest_empty_rate"] == 0.5
    assert a["false_refusal_rate"] == 0.5
    assert a["abstain_f1"] == pytest.approx(0.5)
    assert a["abstention_score"] == pytest.approx((1 + 0.5) / 2)


def test_abstention_no_unanswerable():
    a = M.abstention_metrics([True, True], [False, False])
    assert a["abstain_f1"] is None and a["abstention_score"] is None
    assert a["false_refusal_rate"] == 0.0


# ---------------------------------------------------------------- стратегия
def test_routing_confusion():
    rc = M.routing_confusion(["filter", "semantic", "hybrid", "filter"],
                             ["filter", "hybrid", "hybrid", None])
    assert rc["accuracy"] == 0.5
    m = rc["matrix"]
    assert m[0][0] == 1 and m[0][3] == 1 and m[1][2] == 1 and m[2][2] == 1


def test_semantic_call_stats():
    s = M.semantic_call_stats(["filter", "filter", "semantic", "hybrid"], [True, False, True, False])
    assert s["ideal_rate"] == 0.5 and s["actual_rate"] == 0.5
    assert s["unnecessary_rate"] == 0.5 and s["missed_rate"] == 0.5
    assert s["cost_ratio"] == 1.0


# ---------------------------------------------------------------- разбор условий
def test_set_prf_and_micro():
    assert M.set_prf(set(), set()) == (1.0, 1.0, 1.0)
    p, r, f = M.set_prf({1, 2}, {2, 3})
    assert (p, r) == (0.5, 0.5) and f == pytest.approx(0.5)
    mp = M.micro_prf([({1}, {1, 2}), (set(), {3})])
    assert mp["precision"] == 1.0 and mp["recall"] == pytest.approx(1 / 3)


def test_constraint_atoms_normalization():
    agent = Constraints(kinds={"movie"}, genres_all={"Комедия"}, countries_any={"Франция"}, rating_min=8.5)
    gold = {"kinds": ["movie"], "genres_all": ["Комедии"], "countries_any": ["Франция"], "rating_min": 8.6}
    pa, ga = atoms_match(constraints_to_atoms(agent), constraints_to_atoms(gold))
    assert pa == ga  # синоним жанра и допуск рейтинга ±0.1
    # тег «Российские» эквивалентен стране Россия
    assert constraints_to_atoms({"tags_all": ["Российские"]}) == {("country+", "Россия")}
    # одноэлементный genres_any == genres_all
    assert constraints_to_atoms({"genres_any": ["Драмы"]}) == constraints_to_atoms({"genres_all": ["Драма"]})


# ---------------------------------------------------------------- разнообразие и прочее
def test_diversity():
    assert M.intra_list_similarity([{"a"}, {"a"}]) == 1.0
    assert M.intra_list_similarity([{"a"}, {"b"}]) == 0.0
    assert M.intra_list_similarity([{"a"}]) is None
    assert M.unique_ratio(["Франция", "Франция", "США", "Италия"]) == 0.75
    assert M.duplicate_rate(["ёлки", "ёлки", "холоп"]) == pytest.approx(1 / 3)


def test_coverage_sort_latency():
    assert M.coverage([0, 3, 1, 0]) == 0.5
    assert M.sort_compliance([9.0, 8.5, 8.7]) == 0.5
    assert M.sort_compliance([1990, 2000], descending=False) == 1.0
    lat = M.latency_percentiles([10, 20, 30, 40, 1000])
    assert lat["p50"] == 30
    assert M.latency_score(1000) == 1.0 and M.latency_score(20000) == 0.0
    assert 0 < M.latency_score(5000) < 1


def test_baseline_score_bounds():
    perfect = {"ndcg@10": 1, "p@3": 1, "top3_clean": 1, "cvr@10": 0, "abstention_score": 1,
               "warn_recall": 1, "routing_acc": 1, "parse_f1": 1, "semantic_unnecessary_rate": 0,
               "semantic_missed_rate": 0, "enriched_hit_share": 1, "grounding_rate": 1,
               "condition_coverage": 1, "explained_hit_share": 1, "error_rate": 0,
               "coverage_answerable": 1, "latency_p95_ms": 100}
    s = M.baseline_score(perfect)
    assert s["score"] == pytest.approx(100.0)
    assert s["jury_equiv_30"] == pytest.approx(30.0)
    worst = {"cvr@10": 1, "error_rate": 1, "semantic_unnecessary_rate": 1, "semantic_missed_rate": 1}
    assert M.baseline_score(worst)["score"] == pytest.approx(0.0)
    assert abs(sum(M.SCORE_WEIGHTS.values()) - 1.0) < 1e-9


# ---------------------------------------------------------------- grounding
def _rec(**kw):
    base = dict(uid="m:1", id=1, table="movie", title="Тест", synopsis="Лётчик-истребитель спасает Париж.",
                years=(2005,), genres_raw=("Комедии", "Зарубежные"), categories_raw=("Фильмы",), age=16,
                country="Франция", rating=7.4)
    base.update(kw)
    return Rec(**base)


def test_verify_reason_true_and_false_claims():
    r = _rec()
    ok = verify_reason(Reason("filter", "Французская комедия 2005 года", "catalog:genres"), r)
    assert ok["grounded"] is True
    bad_country = verify_reason(Reason("filter", "Американская комедия", "catalog:genres"), r)
    assert bad_country["grounded"] is False
    bad_genre = verify_reason(Reason("filter", "Жанр: ужасы", "catalog:genres"), r)
    assert bad_genre["grounded"] is False
    bad_year = verify_reason(Reason("filter", "Вышел в 2010", "catalog:year"), r)
    assert bad_year["grounded"] is False
    after = verify_reason(Reason("filter", "Снят после 2000 года", "catalog:year"), r)
    assert after["grounded"] is True


def test_verify_reason_rating_source_and_negation():
    r = _rec()
    assert verify_reason(Reason("rating", "Рейтинг Иви 7.4", "catalog:rating"), r)["grounded"] is True
    assert verify_reason(Reason("rating", "Рейтинг выше 8.0", "catalog:rating"), r)["grounded"] is False
    assert verify_reason(Reason("filter", "Комедия", ""), r)["grounded"] is False  # нет источника
    assert verify_reason(Reason("filter", "Не американский фильм", "catalog:origin_country"), r)["grounded"] is not False


def test_verify_reason_synopsis_quote_and_enrich():
    r = _rec()
    good = verify_reason(Reason("text", "В описании: «истребитель спасает Париж»", "catalog:synopsis"), r)
    assert good["grounded"] is True
    bad = verify_reason(Reason("text", "В описании: «подводная лодка»", "catalog:synopsis"), r)
    assert bad["grounded"] is False
    en_ok = verify_reason(Reason("theme", "Тема: авиация", "enrich:wikidata", url="https://www.wikidata.org/x"), r)
    en_bad = verify_reason(Reason("theme", "Тема: авиация", "enrich:wikidata"), r)
    assert en_ok["grounded"] is True and en_bad["grounded"] is False
