"""Метрики оценки агента подбора фильмов/сериалов. Чистый python + numpy.

Все функции работают с простыми типами (списки uid, dict оценок, bool-флаги),
не знают про каталог и агента — их легко тестировать (tests/test_metrics.py).
Формулы и интерпретация — docs/EVAL.md.

Соглашения:
* ranked — список uid в порядке выдачи (может быть короче k или пустым);
* grades — dict uid -> оценка релевантности (0/1/2); отсутствующий uid = 0;
* функция возвращает None, если метрика для запроса НЕ ОПРЕДЕЛЕНА (например,
  nDCG при пустом золоте) — такие запросы исключаются из среднего (nanmean).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Ранжирование
# ---------------------------------------------------------------------------


def _gain(g: float) -> float:
    return (2.0 ** g) - 1.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return float(sum(_gain(g) / math.log2(i + 2) for i, g in enumerate(list(gains)[:k])))


def _check_unique(ranked: Sequence[str]) -> None:
    if len(set(ranked)) != len(ranked):
        raise ValueError("Ranking contains duplicate UID")


def ndcg_at_k(ranked: Sequence[str], grades: dict[str, int], k: int = 10) -> Optional[float]:
    """nDCG@k с экспоненциальным усилением 2^g-1. None, если релевантных нет."""
    _check_unique(ranked)
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)
    if not ideal:
        return None
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k([grades.get(u, 0) for u in ranked], k) / idcg


def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int = 3,
                   shown_denominator: bool = True) -> float:
    """P@k. shown_denominator=True: делим на min(k, |показано|) — «сколько ошибок
    среди показанного» (честный короткий ответ не штрафуется; недобор ловит Recall).
    shown_denominator=False: классический P@k с делением на k. Пустая выдача -> 0."""
    _check_unique(ranked)
    rel = set(relevant)
    top = list(ranked)[:k]
    if not top:
        return 0.0
    den = len(top) if shown_denominator else k
    return sum(1 for u in top if u in rel) / den


def top_k_clean(ranked: Sequence[str], relevant: Iterable[str], k: int = 3) -> float:
    """1, если выдача непуста и среди первых k показанных НЕТ ни одной ошибки (критерий жюри)."""
    _check_unique(ranked)
    rel = set(relevant)
    top = list(ranked)[:k]
    return float(bool(top) and all(u in rel for u in top))


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int = 10) -> Optional[float]:
    """R-capped Recall@k = |rel ∩ top-k| / min(k, |rel|). None, если rel пусто.

    Капирование нужно, т.к. у фильтровых запросов золото бывает в сотни позиций —
    обычный recall@10 был бы ≈0 у идеального агента."""
    _check_unique(ranked)
    rel = set(relevant)
    if not rel:
        return None
    hit = sum(1 for u in list(ranked)[:k] if u in rel)
    return hit / min(k, len(rel))


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> Optional[float]:
    _check_unique(ranked)
    rel = set(relevant)
    if not rel:
        return None
    for i, u in enumerate(ranked):
        if u in rel:
            return 1.0 / (i + 1)
    return 0.0


def average_precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int = 10
                           ) -> Optional[float]:
    """AP@k с нормировкой на min(k, |rel|). None, если rel пусто."""
    _check_unique(ranked)
    rel = set(relevant)
    if not rel:
        return None
    hits, s = 0, 0.0
    for i, u in enumerate(list(ranked)[:k]):
        if u in rel:
            hits += 1
            s += hits / (i + 1)
    return s / min(k, len(rel))


# ---------------------------------------------------------------------------
# Соблюдение условий
# ---------------------------------------------------------------------------


def constraint_violation_rate(violations: Sequence[dict], k: int = 10) -> Optional[float]:
    """CVR@k = доля показанных позиций top-k, нарушающих ХОТЯ БЫ ОДНО жёсткое условие.

    violations[i] — dict поле -> True (нарушено) / False / None (не проверяемо).
    None, если ничего не показано (метрика не определена)."""
    top = list(violations)[:k]
    if not top:
        return None
    return sum(1 for v in top if any(x is True for x in v.values())) / len(top)


def unverifiable_rate(violations: Sequence[dict], k: int = 10) -> Optional[float]:
    """Доля показанных позиций, где условие нельзя проверить по данным (None) и нет явного нарушения."""
    top = list(violations)[:k]
    if not top:
        return None
    return sum(1 for v in top if not any(x is True for x in v.values())
               and any(x is None for x in v.values())) / len(top)


def violations_by_field(per_query: Sequence[Sequence[dict]], k: int = 10) -> dict[str, float]:
    """Доля нарушений по каждому полю среди позиций, где поле проверялось."""
    num: dict[str, int] = {}
    den: dict[str, int] = {}
    for vs in per_query:
        for v in list(vs)[:k]:
            for f, x in v.items():
                if x is None:
                    continue
                den[f] = den.get(f, 0) + 1
                num[f] = num.get(f, 0) + int(bool(x))
    return {f: num[f] / den[f] for f in sorted(den)}


# ---------------------------------------------------------------------------
# Честные отказы (abstention)
# ---------------------------------------------------------------------------


def abstention_metrics(answerable: Sequence[bool], abstained: Sequence[bool],
                       hedged: Optional[Sequence[bool]] = None) -> dict[str, Optional[float]]:
    """Положительный класс — «отказ/пусто».

    * honest_empty_rate — доля неответимых запросов с честным пустым ответом (= recall отказа);
    * false_refusal_rate — доля ответимых запросов, где агент отказался;
    * precision/recall/F1 отказа;
    * abstention_score — на неответимых: 1 за пустой ответ, 0.5 за «мало + предупреждение»
      (hedged), 0 за уверенную выдачу.
    """
    a = np.asarray(answerable, dtype=bool)
    z = np.asarray(abstained, dtype=bool)
    h = np.asarray(hedged if hedged is not None else [False] * len(a), dtype=bool)
    tp = int(np.sum(~a & z))
    fp = int(np.sum(a & z))
    fn = int(np.sum(~a & ~z))
    n_un, n_ans = int(np.sum(~a)), int(np.sum(a))
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / n_un if n_un else None
    if prec is None or rec is None:
        f1 = None if n_un == 0 else 0.0
    else:
        f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    score = None
    if n_un:
        score = float(np.mean(np.where(z[~a], 1.0, np.where(h[~a], 0.5, 0.0))))
    return {
        "n_unanswerable": n_un, "n_answerable": n_ans, "tp": tp, "fp": fp, "fn": fn,
        "honest_empty_rate": rec,
        "false_refusal_rate": (fp / n_ans) if n_ans else None,
        "abstain_precision": prec, "abstain_recall": rec, "abstain_f1": f1,
        "abstention_score": score,
    }


# ---------------------------------------------------------------------------
# Стратегия поиска
# ---------------------------------------------------------------------------
STRATEGIES = ("filter", "semantic", "hybrid")


def routing_confusion(expected: Sequence[str], predicted: Sequence[Optional[str]]
                      ) -> dict:
    """Матрица ошибок filter/semantic/hybrid (+ "other" для неизвестного), accuracy, macro-F1."""
    labels = list(STRATEGIES) + ["other"]
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for e, p in zip(expected, predicted):
        m[idx.get(e, 3), idx.get(p or "other", 3)] += 1
    n = int(m.sum())
    acc = float(np.trace(m) / n) if n else None
    f1s = []
    for i, l in enumerate(STRATEGIES):
        tp = m[i, i]
        fp = m[:, i].sum() - tp
        fn = m[i, :].sum() - tp
        if m[i, :].sum() == 0:
            continue
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return {
        "labels": labels,
        "matrix": m.tolist(),  # строки — ожидаемое, столбцы — предсказанное
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
    }


def semantic_call_stats(expected: Sequence[str], semantic_used: Sequence[bool]) -> dict:
    """Стоимость: как часто запускается дорогой смысловой поиск против идеала.

    ideal — доля запросов с expected ∈ {semantic, hybrid};
    unnecessary_rate — доля filter-запросов, где смысловой поиск всё же вызван;
    missed_rate — доля semantic/hybrid-запросов, где он НЕ вызван;
    cost_ratio — actual/ideal (1.0 = ровно по необходимости)."""
    e = np.asarray([x in ("semantic", "hybrid") for x in expected], dtype=bool)
    u = np.asarray(semantic_used, dtype=bool)
    n = len(e)
    if n == 0:
        return {"actual_rate": None, "ideal_rate": None, "unnecessary_rate": None,
                "missed_rate": None, "cost_ratio": None}
    actual, ideal = float(u.mean()), float(e.mean())
    return {
        "actual_rate": actual,
        "ideal_rate": ideal,
        "unnecessary_rate": float(u[~e].mean()) if (~e).any() else None,
        "missed_rate": float((~u[e]).mean()) if e.any() else None,
        "cost_ratio": (actual / ideal) if ideal else None,
    }


# ---------------------------------------------------------------------------
# Разбор условий (Constraint parse F1)
# ---------------------------------------------------------------------------


def set_prf(pred: set, gold: set) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """P/R/F1 двух множеств атомов. Оба пусты -> (1,1,1) (правильно ничего не извлечено)."""
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f


def micro_prf(pairs: Sequence[tuple[set, set]]) -> dict[str, Optional[float]]:
    tp = sum(len(p & g) for p, g in pairs)
    np_ = sum(len(p) for p, _ in pairs)
    ng = sum(len(g) for _, g in pairs)
    p = tp / np_ if np_ else (1.0 if ng == 0 else 0.0)
    r = tp / ng if ng else (1.0 if np_ == 0 else 0.0)
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "n_pred": np_, "n_gold": ng}


def per_field_prf(pairs: Sequence[tuple[set, set]]) -> dict[str, dict]:
    """Атомы вида (поле, значение) — P/R/F1 по каждому полю."""
    fields = sorted({a[0] for p, g in pairs for a in (p | g)})
    out = {}
    for f in fields:
        sub = [({a for a in p if a[0] == f}, {a for a in g if a[0] == f}) for p, g in pairs]
        out[f] = micro_prf(sub)
    return out


# ---------------------------------------------------------------------------
# Покрытие, разнообразие
# ---------------------------------------------------------------------------


def coverage(n_results: Sequence[int]) -> Optional[float]:
    """Доля запросов с ≥1 результатом."""
    if not len(n_results):
        return None
    return float(np.mean([n > 0 for n in n_results]))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def intra_list_similarity(label_sets: Sequence[set], k: int = 10) -> Optional[float]:
    """ILS@k — средняя попарная Жаккар-похожесть наборов меток в top-k (ниже = разнообразнее).
    None, если позиций < 2."""
    top = list(label_sets)[:k]
    if len(top) < 2:
        return None
    sims = [jaccard(top[i], top[j]) for i in range(len(top)) for j in range(i + 1, len(top))]
    return float(np.mean(sims))


def unique_ratio(values: Sequence, k: int = 10) -> Optional[float]:
    """Доля уникальных значений (страна, год, ...) в top-k. None для пустой выдачи."""
    top = [v for v in list(values)[:k]]
    if not top:
        return None
    return len(set(top)) / len(top)


def duplicate_rate(keys: Sequence[str], k: int = 10) -> Optional[float]:
    """Доля позиций top-k, повторяющих уже показанный ключ (франшиза/норм. название)."""
    top = list(keys)[:k]
    if not top:
        return None
    seen, dup = set(), 0
    for x in top:
        if x in seen:
            dup += 1
        seen.add(x)
    return dup / len(top)


# ---------------------------------------------------------------------------
# Ранговый порядок (для запросов с sort)
# ---------------------------------------------------------------------------


def sort_compliance(values: Sequence[Optional[float]], descending: bool = True) -> Optional[float]:
    """Доля соседних пар в выдаче, упорядоченных по ключу (рейтинг/год). None если < 2 значений."""
    v = [x for x in values if x is not None]
    if len(v) < 2:
        return None
    ok = sum(1 for a, b in zip(v, v[1:]) if (a >= b if descending else a <= b))
    return ok / (len(v) - 1)


# ---------------------------------------------------------------------------
# Латентность и агрегирование
# ---------------------------------------------------------------------------


def latency_percentiles(ms: Sequence[float]) -> dict[str, Optional[float]]:
    if not len(ms):
        return {"p50": None, "p95": None, "max": None, "mean": None}
    a = np.asarray(ms, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max()), "mean": float(a.mean())}


def latency_score(p95_ms: Optional[float], good_ms: float = 1500.0, bad_ms: float = 10000.0) -> float:
    """1 при p95 ≤ good_ms, 0 при ≥ bad_ms, линейно между ними."""
    if p95_ms is None:
        return 0.0
    if p95_ms <= good_ms:
        return 1.0
    if p95_ms >= bad_ms:
        return 0.0
    return float(1.0 - (p95_ms - good_ms) / (bad_ms - good_ms))


def nanmean(xs: Iterable[Optional[float]]) -> Optional[float]:
    v = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def _z(x: Optional[float]) -> float:
    return 0.0 if x is None else float(x)


# ---------------------------------------------------------------------------
# Композитный Baseline Score
# ---------------------------------------------------------------------------
# Веса компонент соотнесены с 6 критериями жюри (каждый 0–5 баллов).
# C4 (обогащение) и C6 (демо) офлайн измеряются только косвенно, поэтому их вес
# снижен; их полноценная проверка — ablation (--compare с выключенным обогащением)
# и живое демо. Подробности — docs/EVAL.md.
SCORE_WEIGHTS = {
    "C1_relevance": 0.25,
    "C2_constraints_honesty": 0.25,
    "C3_strategy": 0.15,
    "C4_enrichment": 0.05,
    "C5_explanations": 0.15,
    "C6_prototype": 0.15,
}


def baseline_score(m: dict) -> dict:
    """Композит 0..100 из агрегированных метрик m (ключи — как в run_eval.summary).

    C1 = 0.5·nDCG@10 + 0.3·P@3 + 0.2·Top3Clean           (ответимые запросы)
    C2 = 0.5·(1−CVR@10) + 0.3·AbstentionScore + 0.2·DataGapWarnRecall
    C3 = 0.4·RoutingAcc + 0.3·ParseF1 + 0.3·(1 − ½(UnnecessarySemanticRate + MissedSemanticRate))
    C4 = min(1, EnrichedHitShare / 0.3)                   (прокси; см. ablation)
    C5 = 0.4·GroundingRate + 0.4·ConditionCoverage + 0.2·ExplainedHitShare
    C6 = 0.4·(1−ErrorRate) + 0.3·Coverage(answerable) + 0.3·LatencyScore(p95)
    """
    cvr = m.get("cvr@10")
    comps = {
        "C1_relevance": 0.5 * _z(m.get("ndcg@10")) + 0.3 * _z(m.get("p@3")) + 0.2 * _z(m.get("top3_clean")),
        "C2_constraints_honesty": 0.5 * (1.0 - (1.0 if cvr is None else cvr))
        + 0.3 * _z(m.get("abstention_score")) + 0.2 * _z(m.get("warn_recall")),
        "C3_strategy": 0.4 * _z(m.get("routing_acc")) + 0.3 * _z(m.get("parse_f1"))
        + 0.3 * (1.0 - 0.5 * (_z(m.get("semantic_unnecessary_rate")) + _z(m.get("semantic_missed_rate")))),
        "C4_enrichment": min(1.0, _z(m.get("enriched_hit_share")) / 0.3),
        "C5_explanations": 0.4 * _z(m.get("grounding_rate")) + 0.4 * _z(m.get("condition_coverage"))
        + 0.2 * _z(m.get("explained_hit_share")),
        "C6_prototype": 0.4 * (1.0 - _z(m.get("error_rate"))) + 0.3 * _z(m.get("coverage_answerable"))
        + 0.3 * latency_score(m.get("latency_p95_ms")),
    }
    total = 100.0 * sum(SCORE_WEIGHTS[c] * v for c, v in comps.items())
    # «Оценка жюри»-эквивалент: каждая компонента ×5, сумма из 30 (ориентир, не прогноз).
    return {"score": total, "components": comps,
            "jury_equiv_30": sum(5.0 * v for v in comps.values())}
