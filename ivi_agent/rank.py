"""Оркестрация стратегий поиска, слияние сигналов, пороги отсечения, дивёрсификация.

* ``filter``   — только ``SearchIndex.filter`` + сортировка (по ``constraints.sort`` или по
  «качеству»); смысловой поиск НЕ вызывается.
* ``semantic`` — ``SearchIndex.semantic`` по всему каталогу; жёсткие условия (если есть)
  применяются маской после скоринга.
* ``hybrid``   — сначала фильтр, затем смысловой поиск только по прошедшим фильтр.

Все гиперпараметры — в ``RankConfig`` (вкл. параметры индекса и смыслового скоринга).
Обоснования — docs/SEARCH.md.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import lexicon
from .index import IndexConfig, SearchIndex, SemanticConfig, SemanticResult, title_key
from .text import stems as _stems
from .types import Constraints, Hit, Item, QueryPlan, Reason


@dataclass
class RankConfig:
    index: IndexConfig = field(default_factory=IndexConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    # --- пороги (абсолютные: компоненты semantic-балла нормированы на [0, 1])
    min_coverage: float = 0.999       # строгий проход: найдены все обязательные понятия запроса
    partial_coverage: float = 0.6     # частичный проход (только если обязательных понятий >= partial_min_groups)
    partial_min_groups: int = 3
    min_score: float = 0.40           # абсолютный минимум semantic-балла
    rel_score: float = 0.55           # и не ниже доли от лучшего прошедшего (срез «хвоста»)
    low_conf_score: float = 0.50      # лучший прошедший ниже -> low_confidence
    # --- слияние
    fusion: str = "linear"            # "linear" | "rrf"
    w_quality: float = 0.06           # вклад качества в итог при linear
    rrf_k: int = 60
    rrf_weights: dict[str, float] = field(default_factory=lambda: {
        "bm25": 1.0, "concept": 1.0, "lsa": 0.5, "title": 0.5, "quality": 0.3})
    # --- качество позиции (для filter-стратегии и как слабый prior)
    q_rating: float = 0.8             # перцентиль рейтинга Иви
    q_recency: float = 0.2            # перцентиль года выхода
    q_no_text_penalty: float = 0.15   # нет описания: показывать нечего, объяснить нечем
    q_no_poster_penalty: float = 0.05
    # --- дивёрсификация
    dedup_titles: bool = True         # схлопывать одинаковые названия с почти одинаковым описанием
    dedup_text_jaccard: float = 0.5
    mmr: bool = False                 # MMR по LSA-векторам (по умолчанию выключено: прозрачнее)
    mmr_lambda: float = 0.8
    mmr_pool: int = 60


@dataclass
class RankedResult:
    hits: list[Hit]
    empty: bool
    low_confidence: bool
    reasons: list[str] = field(default_factory=list)      # почему такой результат (для message)
    warnings: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    n_total: int = 0                                      # сколько позиций прошло все пороги (до top-k)
    semantic: Optional[SemanticResult] = field(default=None, repr=False)


# ---------------------------------------------------------------- качество

def quality(index: SearchIndex, cfg: RankConfig) -> np.ndarray:
    """Априорное качество позиции в [0, 1]. Рейтинг Иви без числа голосов: байесовское сглаживание
    вырождается (одинаковый prior для всех = монотонное преобразование), поэтому используем
    ранговую нормировку рейтинга + немного свежести + штраф за пустые карточки."""
    q = (cfg.q_rating * index.rating_pct + cfg.q_recency * index.recency_pct
         - cfg.q_no_text_penalty * (~index.has_text) - cfg.q_no_poster_penalty * (~index.has_poster))
    return np.clip(q, 0.0, 1.0)


def _sort_order(index: SearchIndex, idx: np.ndarray, sort: Optional[str], primary: np.ndarray) -> np.ndarray:
    """Порядок позиций idx: явная сортировка из запроса, затем primary (убыв.), затем индекс."""
    if idx.size == 0:
        return idx
    if sort == "rating":
        r = np.nan_to_num(index.rating[idx], nan=-1.0)
        o = np.lexsort((idx, -primary, -r))
    elif sort == "year_desc":
        y = np.nan_to_num(index.year_from[idx], nan=-1e9)
        o = np.lexsort((idx, -primary, -y))
    elif sort == "year_asc":
        y = np.nan_to_num(index.year_from[idx], nan=1e9)
        o = np.lexsort((idx, -primary, y))
    else:
        o = np.lexsort((idx, -primary))
    return idx[o]


# ---------------------------------------------------------------- объяснения

_CONSTRAINT_TEXT = {
    "kinds": "вид", "genres_all": "жанр", "genres_any": "жанр", "genres_not": "без жанра",
    "tags_all": "метка", "tags_not": "без метки", "countries_any": "страна", "countries_not": "не страна",
    "categories_any": "категория", "years": "годы", "age_max": "возраст", "rating_min": "рейтинг",
}
_KIND_RU = {"movie": "фильм", "series": "сериал"}


def _filter_reasons(item: Item, c: Constraints) -> list[Reason]:
    out: list[Reason] = []
    if c.kinds:
        out.append(Reason("filter", f"вид: {_KIND_RU.get(item.kind, item.kind)}", "catalog:kind", item.url))
    gs = [g for g in item.genres if g in (c.genres_all | c.genres_any)]
    if gs:
        out.append(Reason("filter", "жанр: " + ", ".join(gs), "catalog:genres", item.url))
    if c.genres_not:
        out.append(Reason("filter", "нет жанра: " + ", ".join(sorted(c.genres_not)), "catalog:genres", item.url))
    ts = [t for t in item.tags if t in c.tags_all]
    if ts:
        out.append(Reason("filter", "метка: " + ", ".join(ts), "catalog:genres", item.url))
    if c.countries_any and item.country:
        out.append(Reason("filter", f"страна: {item.country}", "catalog:origin_country", item.url))
    cs = [x for x in item.categories if x in c.categories_any]
    if cs:
        out.append(Reason("filter", "категория: " + ", ".join(cs), "catalog:categories", item.url))
    if c.year_min is not None or c.year_max is not None:
        y = (f"{item.year_from}" if item.year_from == item.year_to else f"{item.year_from}–{item.year_to}")
        out.append(Reason("filter", f"год: {y}", "catalog:year", item.url))
    if c.age_max is not None and item.age is not None:
        out.append(Reason("filter", f"возраст: {item.age}+", "catalog:age_restriction", item.url))
    if c.rating_min is not None and item.rating is not None:
        out.append(Reason("filter", f"рейтинг Иви {item.rating:g} ≥ {c.rating_min:g}", "catalog:ivi_rating",
                          item.url))
    return out


def _text_reasons(item: Item, ev: dict, missing: list[str]) -> list[Reason]:
    out: list[Reason] = []
    f = ev.get("fields", {})
    if f.get("title"):
        out.append(Reason("text", "в названии: " + ", ".join(f"«{w}»" for w in f["title"][:4]),
                          "catalog:title", item.url))
    if f.get("synopsis"):
        out.append(Reason("text", "в описании: " + ", ".join(f"«{w}»" for w in f["synopsis"][:5]),
                          "catalog:synopsis", item.url))
    if f.get("extra"):
        out.append(Reason("text", "в обогащении: " + ", ".join(f"«{w}»" for w in f["extra"][:4]),
                          "enrich:extras", item.url))
    src = ev.get("concept_sources", {})
    for cid, frag in ev.get("concepts", {}).items():
        name = lexicon.concept_name(cid) if cid in lexicon.CONCEPTS else cid
        source = src.get(cid, "catalog:genres")
        out.append(Reason("theme", f"тема «{name}»: {frag}", source, item.url))
    if missing:
        out.append(Reason("caveat", "не найдено в описании: " + ", ".join(f"«{m}»" for m in missing),
                          "catalog:synopsis", item.url))
    return out


def _rating_reason(item: Item) -> list[Reason]:
    if item.rating is None:
        return []
    return [Reason("rating", f"рейтинг Иви {item.rating:g}", "catalog:ivi_rating", item.url)]


# ---------------------------------------------------------------- дивёрсификация

def _dedup(index: SearchIndex, order: np.ndarray, cfg: RankConfig) -> tuple[np.ndarray, int]:
    """Убирает почти-дубли: одинаковое нормализованное название И похожее описание (Жаккар стемов).
    Франшизы (разные названия) и одноимённые разные произведения не трогаем."""
    if not cfg.dedup_titles or order.size < 2:
        return order, 0
    kept: list[int] = []
    seen: dict[str, list[int]] = {}
    removed = 0
    for i in order.tolist():
        it = index.items[i]
        key = title_key(it.title)
        dup = False
        for j in seen.get(key, ()):
            a, b = set(_stems(it.synopsis)), set(_stems(index.items[j].synopsis))
            if not a and not b:
                dup = True
            elif a and b and len(a & b) / len(a | b) >= cfg.dedup_text_jaccard:
                dup = True
            if dup:
                break
        if dup:
            removed += 1
            continue
        seen.setdefault(key, []).append(i)
        kept.append(i)
    return np.array(kept, dtype=np.int64), removed


def _mmr(index: SearchIndex, order: np.ndarray, rel: dict[int, float], cfg: RankConfig, k: int) -> np.ndarray:
    pool = order[: max(cfg.mmr_pool, k)].tolist()
    rest = order[len(pool):]
    chosen: list[int] = []
    while pool and len(chosen) < k:
        best, best_v = None, -1e9
        for d in pool:
            sim = 0.0
            if chosen:
                sim = float(np.max(index.neighbors_lsa(d, np.array(chosen))))
            v = cfg.mmr_lambda * rel[d] - (1 - cfg.mmr_lambda) * sim
            if v > best_v:
                best, best_v = d, v
        chosen.append(best)
        pool.remove(best)
    return np.concatenate([np.array(chosen, dtype=np.int64), np.array(pool, dtype=np.int64), rest])


# ---------------------------------------------------------------- основной вход

def _describe_constraints(c: Constraints) -> str:
    parts = []
    for name in ("kinds", "genres_all", "genres_any", "genres_not", "tags_all", "tags_not",
                 "countries_any", "countries_not", "categories_any"):
        v = getattr(c, name)
        if v:
            parts.append(f"{_CONSTRAINT_TEXT[name]}={','.join(sorted(v))}")
    if c.year_min is not None or c.year_max is not None:
        parts.append(f"годы={c.year_min or ''}..{c.year_max or ''}")
    if c.age_max is not None:
        parts.append(f"возраст≤{c.age_max}")
    if c.rating_min is not None:
        parts.append(f"рейтинг≥{c.rating_min:g}")
    return "; ".join(parts) or "без условий"


def _empty_filter_reasons(index: SearchIndex, c: Constraints) -> list[str]:
    diag = index.filter_diagnostics(c)
    out = [f"В каталоге нет позиций, удовлетворяющих всем условиям ({_describe_constraints(c)})."]
    relax = sorted(((n, k) for k, n in diag.items() if n > 0), reverse=True)
    for n, k in relax[:3]:
        out.append(f"Без условия «{_CONSTRAINT_TEXT.get(k, k)}» нашлось бы {n}.")
    return out


def rank(plan: QueryPlan, index: SearchIndex, k: int = 10, cfg: Optional[RankConfig] = None) -> RankedResult:
    cfg = cfg or RankConfig()
    t0 = time.perf_counter()
    tm: dict[str, float] = {}
    c = plan.constraints
    strategy = plan.strategy if plan.strategy in ("filter", "semantic", "hybrid") else "filter"
    warnings: list[str] = []
    reasons: list[str] = []
    if strategy != "filter" and not (plan.semantic_text or "").strip():
        reasons.append(f"Стратегия {strategy} без смыслового текста: выполнен только фильтр.")
        strategy = "filter"
    trace: dict = {"strategy": strategy, "semantic_used": False, "k": k}

    # ---------- фильтр
    t = time.perf_counter()
    fmask = index.filter_mask(c) if not c.is_empty() else np.ones(index.N, bool)
    cand = np.nonzero(fmask)[0]
    tm["filter"] = (time.perf_counter() - t) * 1e3
    trace["n_after_filters"] = int(cand.size)
    qual = quality(index, cfg)

    if strategy == "filter" or cand.size == 0:
        if cand.size == 0:
            reasons += _empty_filter_reasons(index, c)
            trace["n_scored"] = 0
            tm["total"] = (time.perf_counter() - t0) * 1e3
            trace["timings_ms"] = {k_: round(v, 3) for k_, v in tm.items()}
            return RankedResult(hits=[], empty=True, low_confidence=False, reasons=reasons,
                                warnings=warnings, trace=trace, n_total=0)
        t = time.perf_counter()
        n_neg_excl = 0
        if plan.not_terms or any(w in (plan.semantic_text or "").lower().split() for w in ("без", "не", "кроме")):
            # отрицания («комедии не про войну») — дешёвое исключение по инвертированному индексу,
            # смысловой поиск при этом НЕ вызывается
            excl, labels = index.exclusion_mask(plan, cfg.semantic)
            keep = cand[~excl[cand]]
            n_neg_excl = int(cand.size - keep.size)
            trace["negation_filter"] = labels
            if labels:
                reasons.append(f"Исключено по отрицанию ({', '.join(labels)}): {n_neg_excl}.")
            cand = keep
            if cand.size == 0:
                reasons.append("После исключения по отрицанию не осталось позиций.")
                tm["total"] = (time.perf_counter() - t0) * 1e3
                trace.update(n_scored=0, timings_ms={k_: round(v, 3) for k_, v in tm.items()})
                return RankedResult(hits=[], empty=True, low_confidence=False, reasons=reasons,
                                    warnings=warnings, trace=trace, n_total=0)
        order = _sort_order(index, cand, c.sort, qual[cand])
        order, n_dup = _dedup(index, order, cfg)
        hits = []
        for r, i in enumerate(order[:k].tolist(), 1):
            it = index.items[i]
            hits.append(Hit(item=it, score=round(float(qual[i]), 4), rank=r,
                            reasons=_filter_reasons(it, c) + _rating_reason(it),
                            score_parts={"quality": round(float(qual[i]), 4),
                                         "rating_pct": round(float(index.rating_pct[i]), 4),
                                         "recency_pct": round(float(index.recency_pct[i]), 4)}))
        tm["rank"] = (time.perf_counter() - t) * 1e3
        tm["total"] = (time.perf_counter() - t0) * 1e3
        if c.is_empty():
            warnings.append("Запрос без условий: показаны позиции с лучшим рейтингом.")
        reasons.append(f"Фильтр ({_describe_constraints(c)}): {cand.size} позиций; "
                       + ("сортировка: " + c.sort if c.sort else "порядок: рейтинг Иви и свежесть") + ".")
        trace.update(n_scored=int(cand.size), n_dedup=n_dup,
                     timings_ms={k_: round(v, 3) for k_, v in tm.items()})
        return RankedResult(hits=hits, empty=False, low_confidence=False, reasons=reasons,
                            warnings=warnings, trace=trace, n_total=int(order.size))

    # ---------- смысловой поиск
    t = time.perf_counter()
    sem_cand = None if strategy == "semantic" else cand
    res = index.semantic(plan, sem_cand, cfg.semantic)
    tm["semantic"] = (time.perf_counter() - t) * 1e3
    trace["semantic_used"] = True
    trace["semantic_timings_ms"] = res.timings_ms
    t = time.perf_counter()
    if strategy == "semantic" and not c.is_empty():
        sel = fmask[res.idx]
    else:
        sel = np.ones(len(res), bool)
    hard_groups = [g for g in res.query.groups if g.hard]
    negation_only = not res.query.groups and bool(res.query.neg_groups)
    # hybrid без обязательных групп (в тексте только настроение/модификаторы): фильтр уже задаёт
    # множество, смысловая часть лишь упорядочивает его и не отсекает
    soft_rerank = strategy == "hybrid" and not hard_groups and bool(res.query.groups)
    trace["negation_only"] = negation_only
    trace["soft_rerank"] = soft_rerank
    if soft_rerank:
        warnings.append("Смысловая часть запроса без обязательных понятий: использована только для "
                        "упорядочивания отфильтрованных позиций.")
    n_hard = len(hard_groups)
    unknown = [g.label for g in hard_groups if g.n_docs == 0]     # нет НИ В ОДНОЙ позиции каталога
    strict = sel & (res.coverage >= cfg.min_coverage) & (res.score >= cfg.min_score)
    if negation_only or soft_rerank:
        # запрос — только отрицание («без космоса»): смысловой поиск работает как фильтр-исключение,
        # порядок — по качеству
        strict = sel.copy()
    partial = np.zeros_like(strict)
    if n_hard >= cfg.partial_min_groups and not unknown:
        partial = sel & ~strict & (res.coverage >= cfg.partial_coverage) & (res.score >= cfg.min_score)
    best = float(res.score[strict].max()) if strict.any() else (
        float(res.score[partial].max()) if partial.any() else 0.0)
    rel_cut = 0.0 if (negation_only or soft_rerank) else cfg.rel_score * best
    strict &= res.score >= rel_cut
    partial &= res.score >= rel_cut
    trace.update(n_scored=res.n_scored, n_excluded_by_negation=res.n_excluded,
                 n_strict=int(strict.sum()), n_partial=int(partial.sum()),
                 query_groups=[{"label": g.label, "kind": g.kind, "hard": g.hard, "concept": g.concept,
                                "note": g.note} for g in res.query.groups],
                 negated=[g.label for g in res.query.neg_groups],
                 corrections=res.query.corrections,
                 thresholds={"min_coverage": cfg.min_coverage, "min_score": cfg.min_score,
                             "rel_cut": round(rel_cut, 4)})
    if unknown:
        trace["unknown_in_catalog"] = unknown
        reasons.append("В каталоге нет ни одной позиции, где упоминается: " + ", ".join(f"«{u}»" for u in unknown)
                       + ".")
    if res.query.corrections:
        warnings.append("Исправлены опечатки: " + ", ".join(f"{a} → {b}" for a, b in res.query.corrections.items()))
    if res.query.neg_groups:
        reasons.append(f"Исключено по отрицанию ({', '.join(g.label for g in res.query.neg_groups)}): "
                       f"{res.n_excluded}.")
    passed = np.nonzero(strict | partial)[0]                # позиции в res
    n_filter = int(cand.size) if (strategy == "hybrid" or not c.is_empty()) else index.N
    if passed.size == 0:
        best_any = np.nonzero(sel)[0]
        msg = (f"Фильтры дали {n_filter} позиций, но ни одна не прошла смысловой порог"
               if not c.is_empty() else "Ни одна позиция каталога не прошла смысловой порог")
        if best_any.size:
            j = int(best_any[0])
            miss = res.missing_groups(j)
            msg += (f" (лучшее покрытие запроса {float(res.coverage[best_any].max()):.0%}"
                    + (f"; не найдено: {', '.join(miss)}" if miss else "") + ").")
        else:
            msg += "."
        reasons.append(msg)
        tm["rank"] = (time.perf_counter() - t) * 1e3
        tm["total"] = (time.perf_counter() - t0) * 1e3
        trace["timings_ms"] = {k_: round(v, 3) for k_, v in tm.items()}
        return RankedResult(hits=[], empty=True, low_confidence=True, reasons=reasons, warnings=warnings,
                            trace=trace, n_total=0, semantic=res)

    docs = res.idx[passed]
    sem = res.score[passed]
    if cfg.fusion == "rrf":
        fused = np.zeros(passed.size)
        comps = {name: res.parts[name][passed] for name in ("bm25", "concept", "lsa", "title")}
        comps["quality"] = qual[docs]
        for name, v in comps.items():
            w = cfg.rrf_weights.get(name, 0.0)
            if w:
                rnk = np.empty(v.size)
                rnk[np.lexsort((docs, -v))] = np.arange(1, v.size + 1)
                fused += w / (cfg.rrf_k + rnk)
        fused += strict[passed] * 1.0             # строгие совпадения всегда выше частичных
    else:
        fused = sem + cfg.w_quality * qual[docs] + strict[passed] * 1.0
    pos_of = {int(d): int(p) for d, p in zip(docs, passed)}
    final_of = {int(d): float(f) for d, f in zip(docs, fused)}
    order = _sort_order(index, docs, c.sort, fused)
    if c.sort:
        # явная сортировка не должна поднимать частичные совпадения над строгими
        order = np.concatenate([order[strict[[pos_of[int(d)] for d in order]]],
                                order[~strict[[pos_of[int(d)] for d in order]]]])
    order, n_dup = _dedup(index, order, cfg)
    if cfg.mmr and not c.sort:
        order = _mmr(index, order, final_of, cfg, k)
    low_conf = (not strict.any()) or (best < cfg.low_conf_score and not (negation_only or soft_rerank))
    if not strict.any():
        reasons.append(f"Нет позиций, где найдены все понятия запроса; показаны частичные совпадения "
                       f"(покрытие ≥ {cfg.partial_coverage:.0%}).")
    elif best < cfg.low_conf_score and not (negation_only or soft_rerank):
        reasons.append(f"Совпадения слабые (лучший балл {best:.2f} < {cfg.low_conf_score:.2f}).")
    hits: list[Hit] = []
    for r, d in enumerate(order[:k].tolist(), 1):
        j = pos_of[d]
        it = index.items[d]
        miss = res.missing_groups(j)
        sp = res.score_parts(j)
        sp["quality"] = round(float(qual[d]), 4)
        sp["final"] = round(final_of[d] - (1.0 if strict[j] else 0.0), 4)
        hits.append(Hit(item=it, score=sp["final"], rank=r,
                        reasons=_filter_reasons(it, c) + _text_reasons(it, res.evidence(j), miss)
                        + _rating_reason(it),
                        score_parts=sp, matched_terms=res.matched(j)))
    n_total = int(order.size)
    if n_total < k:
        reasons.append(f"Подходящих позиций найдено {n_total} (меньше запрошенных {k}); "
                       f"остальные не прошли порог релевантности.")
    reasons.insert(0, (f"Фильтр ({_describe_constraints(c)}): {n_filter}; " if not c.is_empty() else "")
                   + f"смысловой поиск по {res.n_scored}: прошли порог {n_total}.")
    tm["rank"] = (time.perf_counter() - t) * 1e3
    tm["total"] = (time.perf_counter() - t0) * 1e3
    trace.update(n_dedup=n_dup, best_score=round(best, 4),
                 timings_ms={k_: round(v, 3) for k_, v in tm.items()})
    return RankedResult(hits=hits, empty=False, low_confidence=bool(low_conf), reasons=reasons,
                        warnings=warnings, trace=trace, n_total=n_total, semantic=res)
