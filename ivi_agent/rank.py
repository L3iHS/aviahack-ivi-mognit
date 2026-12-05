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

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import lexicon
from .arc_search import ARC_OPPOSITE_WEIGHT, ARC_WEIGHT
from .index import IndexConfig, SearchIndex, SemanticConfig, SemanticResult, title_key
from .planner.ranking import fuse_sources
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
    # --- слияние (T-0040): взвешенный RRF, score = Σ w_s / (rrf_k + rank_s); docs/SEARCH.md, «Слияние»
    fusion: str = "rrf"               # "rrf" | "linear" (прежнее линейное смешивание, для сравнения)
    w_quality: float = 0.06           # вклад качества в итог при linear
    rrf_k: int = 60
    # Веса источников. Все веса слияния — только здесь. Веса, которые задействует eval/queries.jsonl
    # (semantic, bm25, catalog_text, catalog_filter, tone, rating_prior и др.), подобраны по сетке на dev
    # (eval/rrf_grid.py, eval/results/t0040-rrf-grid-dev.json); веса сцен, BGE, кредитов и длительности —
    # перенос прежних констант SessionSearch (числители 1/(10+rank)), сеткой не проверялись.
    rrf_weights: dict[str, float] = field(default_factory=lambda: {
        # компоненты каталожного смыслового балла (rank.py)
        # semantic — итоговый балл SearchIndex.semantic (сам источник уже смешивает BM25F, понятия и LSA);
        # bm25/concept/lsa/title — его компоненты отдельными списками (по умолчанию выключены, см. EXPERIMENTS)
        "semantic": 2.0, "bm25": 0.25, "concept": 0.0, "lsa": 0.0, "title": 0.0, "quality": 0.3, "soft_genre": 0.5,
        # источники кандидатов SessionSearch (могут добавлять кандидатов)
        "catalog_text": 2.0,      # выдача rank.py по описаниям каталога (BM25 + понятия + LSA)
        "catalog_filter": 2.0,    # выдача rank.py без текста: фильтр, порядок — качество
        "title_lookup": 2.0,      # совпадение названия
        "plot_lexical": 1.3,      # синопсисы: лексическое совпадение
        "plot_dense": 0.8,        # синопсисы: эмбеддинги
        "scene_exact": 1.2,       # субтитры FTS5: совпадение фразы
        "scene_lexical": 1.2,     # субтитры FTS5: совпадение слов
        "scene_dense": 0.8,       # субтитры E5
        "bge_m3": 1.4,            # BGE-M3 по описаниям, сценам и эпизодам
        "stills_bge": 1.4,
        "arc": ARC_WEIGHT,
        "arc_against": ARC_OPPOSITE_WEIGHT,
        "story_facts": 1.2,       # подтверждённые внешние факты о сюжете
        # мягкие предпочтения: упорядочивают уже найденных кандидатов, новых не добавляют
        "credits": 1.0,           # число совпавших ролей в кредитах Иви
        "tone": 10.0,             # близость профиля тона
        "runtime_pref": 1.0,      # близость к желаемой длительности
        "catalog_pref": 1.0,      # каталожное «желательно …»
        "primary_genre": 0.5,     # основной жанр тайтла совпадает с запрошенным
        "ivi_rating": 1.0,        # каталожная оценка Иви (жанровый поиск с длительностью, тип genre_runtime)
        "topic_support": 1.0,     # тема центральная для тайтла (жанр, название, ≥2 слова темы)
        "ivi_top_250": 0.3,       # отметка «Топ-250» на карточке Иви
        "external_rating": 1.0,   # оценки Rotten Tomatoes (критики, затем зрители)
        "rating_prior": 0.1,      # сглаженный рейтинг Иви и свежесть (T-0036): слабый prior качества
        # Второй RRF использует исходный порядок и порядки по двум видам документов.
        "first_stage": 1.0, "rerank_plot": 1.0, "rerank_scene": 1.0,
    })
    # Множители весов по типу плана: план повышает вес инструмента, на который опирается запрос.
    # Тип плана — признак разбора (явная сцена, актёр, тон, …), а не ветка кода ранжирования.
    plan_weight_boosts: dict[str, dict[str, float]] = field(default_factory=lambda: {
        "scene_exact": {"scene_exact": 2.7},                                   # явная сцена или цитата
        "recall": {"scene_lexical": 2.1, "story_facts": 2.1},     # «помню, как называлось»
        "person": {"credits": 2.0},
        "tone": {},
        "light_comedy": {"catalog_text": 0.1, "catalog_filter": 0.1, "rating_prior": 0.3, "ivi_top_250": 3.0},
        "runtime": {},
        # запрос только о длительности: порядок — близость к ней, равные — в каталожном порядке
        "runtime_only": {"runtime_pref": 10.0, "catalog_filter": 0.0, "rating_prior": 0.0},
        # жанр + предел длительности: основной жанр совпадает, затем оценка Иви
        "genre_runtime": {"primary_genre": 4.0, "catalog_filter": 0.1, "rating_prior": 0.0},
        "external_rating": {},
        "filter": {},
        "semantic": {},
        "hybrid": {},
    })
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
    # --- каскад ослабления (строгий проход пуст, но жанровый фильтр дал кандидатов)
    relax: bool = True
    allow_partial: bool = True
    relax_max: int = 5                # сколько «ближайших» показывать при ослаблении
    # --- мягкие жанры настроения (plan.soft_genres): небольшой бонус, не фильтр
    w_soft_genre: float = 0.08
    # --- сортировка «по рейтингу»: сначала карточки с описанием и жанром, шоу/реалити ниже
    rating_sort_quality_tier: bool = True
    rating_prior: str = field(default_factory=lambda: os.environ.get("IVI_RATING_PRIOR", "catalog"))

    def __post_init__(self):
        if self.rating_prior not in {"catalog", "bayes"}:
            raise ValueError(f"Unknown rating prior: {self.rating_prior}")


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
    """Наблюдения из карточек влияют только на слабый сигнал качества."""
    rating = index.rating_pct
    if cfg.rating_prior == "bayes":
        rating = 0.8 * rating + 0.2 * index.bayesian_rating_pct
    q = (cfg.q_rating * rating + cfg.q_recency * index.recency_pct
         - cfg.q_no_text_penalty * (~index.has_text) - cfg.q_no_poster_penalty * (~index.has_poster))
    return np.clip(q, 0.0, 1.0)


def _sort_order(index: SearchIndex, idx: np.ndarray, sort: Optional[str], primary: np.ndarray,
                tier: Optional[np.ndarray] = None) -> np.ndarray:
    """Порядок позиций idx: [ярус tier (True выше)], явная сортировка из запроса, затем primary (убыв.),
    затем индекс. year_desc/year_asc — по году выхода (year_from), как и в eval (docs/SEARCH.md)."""
    if idx.size == 0:
        return idx
    top = (~tier,) if tier is not None else ()
    if sort == "rating":
        r = np.nan_to_num(index.rating[idx], nan=-1.0)
        o = np.lexsort((idx, -primary, -r) + top)
    elif sort == "year_desc":
        y = np.nan_to_num(index.year_from[idx], nan=-1e9)
        o = np.lexsort((idx, -primary, -y) + top)
    elif sort == "year_asc":
        y = np.nan_to_num(index.year_from[idx], nan=1e9)
        o = np.lexsort((idx, -primary, y) + top)
    else:
        o = np.lexsort((idx, -primary) + top)
    return idx[o]


# ---------------------------------------------------------------- объяснения

_CONSTRAINT_TEXT = {
    "kinds": "вид", "genres_all": "жанр", "genres_any": "жанр", "genres_not": "без жанра",
    "tags_all": "метка", "tags_not": "без метки", "countries_any": "страна", "countries_not": "не страна",
    "categories_any": "категория", "years": "годы", "age_max": "возраст", "rating_min": "рейтинг",
    "rating_max": "рейтинг не выше", "year_ranges_not": "исключённые годы",
}
# метки «шоу/реалити»: при сортировке по рейтингу уходят ниже, если их не запросили явно
SHOW_LABELS = frozenset({"Реальное ТВ", "Ток-шоу", "Развлекательные", "Шоу", "Лайфстайл"})
RATING_SORT_NOTICE = ("У каталожной оценки нет парного числа голосов. Сначала идут позиции с описанием и жанром, "
                      "а шоу и реалити — ниже, если их не запрашивали.")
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
    if c.year_min is not None or c.year_max is not None or c.year_ranges_not:
        y = (f"{item.year_from}" if item.year_from == item.year_to else f"{item.year_from}–{item.year_to}")
        out.append(Reason("filter", f"год: {y}", "catalog:year", item.url))
    if c.age_max is not None and item.age is not None:
        out.append(Reason("filter", f"возраст: {item.age}+", "catalog:age_restriction", item.url))
    if c.rating_min is not None and item.rating is not None:
        out.append(Reason("filter", f"рейтинг Иви {item.rating:g} ≥ {c.rating_min:g}", "catalog:ivi_rating",
                          item.url))
    rmax = getattr(c, "rating_max", None)
    if rmax is not None and item.rating is not None:
        # целую границу показываем числом; дробную — словами (иначе «6.5» читается как значение рейтинга)
        bound = f"≤ {rmax:g}" if float(rmax).is_integer() else "— не выше запрошенного максимума"
        out.append(Reason("filter", f"рейтинг Иви {item.rating:g} {bound}", "catalog:ivi_rating", item.url))
    return out


def _soft_genres(plan: QueryPlan) -> list[str]:
    """plan.soft_genres (атрибут парсера, может отсутствовать): жанры, выведенные из настроения."""
    sg = getattr(plan, "soft_genres", None) or ()
    if isinstance(sg, dict):
        sg = list(sg.values()) + list(sg.keys())
    out: list[str] = []
    for g in sg:
        if isinstance(g, (list, tuple, set)):
            out.extend(str(x) for x in g)
        elif g:
            out.append(str(g))
    return list(dict.fromkeys(out))


def _soft_genre_mask(index: SearchIndex, genres: list[str]) -> np.ndarray:
    m = np.zeros(index.N, bool)
    for g in genres:
        m |= index._mask_of("genre", g)
    return m


def _soft_genre_reasons(item: Item, genres: list[str], c: Constraints) -> list[Reason]:
    hit = [g for g in item.genres if g in genres and g not in (c.genres_all | c.genres_any)]
    if not hit:
        return []
    return [Reason("theme", "настроение → жанр: " + ", ".join(hit), "catalog:genres", item.url)]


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
        # цитату-доказательство берём в кавычки (её можно сверить с описанием); «жанр: …» — без кавычек
        shown = frag if source == "catalog:genres" or str(frag).startswith("жанр:") else f"«{frag}»"
        out.append(Reason("theme", f"тема «{name}»: {shown}", source, item.url))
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


# ---------------------------------------------------------------- слияние

def _rrf_scores(index: SearchIndex, docs: np.ndarray, comps: dict[str, np.ndarray],
                soft: Optional[np.ndarray], cfg: RankConfig) -> tuple[np.ndarray, dict[int, dict[str, float]]]:
    """Взвешенный RRF по компонентам балла (единый слой planner.ranking.fuse_sources).

    Каждый компонент — отдельный ранжированный список позиций docs: по убыванию значения, равные — по
    номеру позиции. Компонент с нулевым значением позицию «не вернул» (кроме качества — оно есть у всех).
    Мягкие жанры настроения — список-предпочтение по тем же кандидатам. Возвращает балл RRF (в порядке
    docs) и вклад каждого источника по номеру позиции каталога."""
    uid_of = [index.items[int(d)].uid for d in docs]
    sources: dict[str, list[str]] = {}
    for name, v in comps.items():
        order = np.lexsort((docs, -v))
        if name != "quality":
            order = order[v[order] > 0]
        sources[name] = [uid_of[i] for i in order.tolist()]
    prefs = {}
    if soft is not None and soft.any():
        prefs["soft_genre"] = {uid_of[i]: 0.0 for i in np.nonzero(soft)[0].tolist()}
    fusion = fuse_sources(sources, cfg.rrf_weights, k=cfg.rrf_k, candidates=uid_of, preferences=prefs,
                          default_weight=0.0)
    by_uid = {f.uid: f for f in fusion.order}
    scores = np.array([by_uid[u].score for u in uid_of], dtype=float)
    parts = {int(d): dict(by_uid[u].parts) for d, u in zip(docs.tolist(), uid_of)}
    return scores, parts


def _prior_scores(index: SearchIndex, idx: np.ndarray, qual: np.ndarray, soft_mask: np.ndarray,
                  soft_genres: list[str], cfg: RankConfig) -> tuple[np.ndarray, dict[int, dict[str, float]]]:
    """Порядок без текстового запроса: качество (рейтинг Иви и свежесть) и мягкие жанры настроения."""
    if cfg.fusion != "rrf":
        return qual[idx] + cfg.w_soft_genre * soft_mask[idx], {}
    return _rrf_scores(index, idx, {"quality": qual[idx]}, soft_mask[idx] if soft_genres else None, cfg)


# ---------------------------------------------------------------- основной вход

def _describe_constraints(c: Constraints) -> str:
    parts = []
    for name in ("kinds", "genres_all", "genres_any", "genres_not", "tags_all", "tags_not",
                 "countries_any", "countries_not", "categories_any"):
        v = getattr(c, name)
        if v:
            parts.append(f"{_CONSTRAINT_TEXT[name]}={','.join(sorted(v))}")
    if c.year_min is not None or c.year_max is not None:
        parts.append(f"годы={'' if c.year_min is None else c.year_min}..{'' if c.year_max is None else c.year_max}")
    for lo, hi in sorted(c.year_ranges_not):
        parts.append(f"исключить {lo}" if lo == hi else f"исключить {lo}–{hi}")
    if c.age_max is not None:
        parts.append(f"возраст≤{c.age_max}")
    if c.rating_min is not None:
        parts.append(f"рейтинг≥{c.rating_min:g}")
    if getattr(c, "rating_max", None) is not None:
        parts.append(f"рейтинг≤{c.rating_max:g}")
    return "; ".join(parts) or "без условий"


def _is_blank_query(plan: QueryPlan) -> bool:
    """Мусорный/пустой ввод («😀🎬», «!!!???», «»): ни условий, ни слов для поиска, ни исключений,
    ни сортировки/количества — показывать «лучшее в каталоге» было бы выдумкой намерения."""
    c = plan.constraints
    return (c.is_empty() and not (plan.semantic_text or "").strip() and not plan.not_terms
            and not c.sort and getattr(plan, "top_n", None) is None
            and not _soft_genres(plan))


def _rating_sort_tier(index: SearchIndex, idx: np.ndarray, c: Constraints,
                      cfg: RankConfig, force: bool = False) -> Optional[np.ndarray]:
    """При sort=rating поднимает карточки с описанием и жанром, не шоу/реалити (если их не просили):
    рейтинг Иви без числа голосов, и 9.5 у шоу с горсткой оценок — не «самое высокое качество»."""
    if (c.sort != "rating" and not force) or not cfg.rating_sort_quality_tier or idx.size == 0:
        return None
    asked = set(c.genres_all) | set(c.genres_any) | set(c.categories_any) | set(c.tags_all)
    show_ok = bool(asked & SHOW_LABELS)
    good = index.has_text[idx] & np.array([bool(index.items[i].genres) for i in idx.tolist()])
    if not show_ok:
        good &= ~np.array([bool(set(index.items[i].genres) & SHOW_LABELS
                                or set(index.items[i].categories) & SHOW_LABELS) for i in idx.tolist()])
    if good.all() or not good.any():
        return None
    return good


def _empty_filter_reasons(index: SearchIndex, c: Constraints) -> list[str]:
    diag = index.filter_diagnostics(c)
    out = [f"В каталоге нет позиций, удовлетворяющих всем условиям ({_describe_constraints(c)})."]
    relax = sorted(((n, k) for k, n in diag.items() if n > 0), reverse=True)
    for n, k in relax[:3]:
        out.append(f"Без условия «{_CONSTRAINT_TEXT.get(k, k)}» нашлось бы {n}.")
    return out


def _finish(tm: dict, t0: float, trace: dict) -> None:
    tm["total"] = (time.perf_counter() - t0) * 1e3
    trace["timings_ms"] = {k_: round(v, 3) for k_, v in tm.items()}


def rank(plan: QueryPlan, index: SearchIndex, k: int = 10, cfg: Optional[RankConfig] = None,
         *, allowed_uids: set[str] | frozenset[str] | None = None) -> RankedResult:
    cfg = cfg or RankConfig()
    k = max(1, int(k))
    t0 = time.perf_counter()
    tm: dict[str, float] = {}
    c = plan.constraints
    strategy = plan.strategy if plan.strategy in ("filter", "semantic", "hybrid") else "filter"
    warnings: list[str] = []
    reasons: list[str] = []
    trace: dict = {"strategy": strategy, "semantic_used": False, "k": k, "rating_prior": cfg.rating_prior}
    # ---------- мусорный/пустой ввод: честно просим уточнить, а не выдаём «топ каталога»
    if _is_blank_query(plan) and allowed_uids is None:
        trace.update(strategy="none", n_after_filters=0, n_scored=0, blank_query=True)
        reasons.append("В запросе не нашлось ни условий, ни слов для поиска. Уточните, пожалуйста, что хотите "
                       "посмотреть: жанр, тему или сюжет, год, страну, фильм или сериал.")
        _finish(tm, t0, trace)
        return RankedResult(hits=[], empty=True, low_confidence=True, reasons=reasons, warnings=warnings,
                            trace=trace, n_total=0)
    if strategy != "filter" and not (plan.semantic_text or "").strip():
        reasons.append(f"Стратегия {strategy} без смыслового текста: выполнен только фильтр.")
        strategy = "filter"
        trace["strategy"] = strategy
    soft_genres = _soft_genres(plan)
    soft_mask = _soft_genre_mask(index, soft_genres) if soft_genres else np.zeros(index.N, bool)
    if soft_genres:
        trace["soft_genres"] = soft_genres

    # ---------- фильтр
    t = time.perf_counter()
    fmask = index.filter_mask(c) if not c.is_empty() else np.ones(index.N, bool)
    if allowed_uids is not None:
        fmask &= np.fromiter((item.uid in allowed_uids for item in index.items), dtype=bool, count=index.N)
    cand = np.nonzero(fmask)[0]
    tm["filter"] = (time.perf_counter() - t) * 1e3
    trace["n_after_filters"] = int(cand.size)
    qual = quality(index, cfg)

    if strategy == "filter" or cand.size == 0:
        if cand.size == 0:
            reasons += _empty_filter_reasons(index, c)
            trace["n_scored"] = 0
            _finish(tm, t0, trace)
            return RankedResult(hits=[], empty=True, low_confidence=False, reasons=reasons,
                                warnings=warnings, trace=trace, n_total=0)
        t = time.perf_counter()
        n_neg_excl = 0
        if plan.not_terms:
            # отрицания («комедии не про войну») — дешёвое исключение по инвертированному индексу
            # ТОЛЬКО по plan.not_terms (область отрицания определяет парсер); смысловой поиск не вызывается
            excl, labels = index.exclusion_mask(plan, cfg.semantic)
            keep = cand[~excl[cand]]
            n_neg_excl = int(cand.size - keep.size)
            trace["negation_filter"] = labels
            if labels:
                reasons.append(f"Исключено по отрицанию ({', '.join(labels)}): {n_neg_excl}.")
            cand = keep
            if cand.size == 0:
                reasons.append("После исключения по отрицанию не осталось позиций.")
                trace["n_scored"] = 0
                _finish(tm, t0, trace)
                return RankedResult(hits=[], empty=True, low_confidence=False, reasons=reasons,
                                    warnings=warnings, trace=trace, n_total=0)
        primary, rrf_parts = _prior_scores(index, cand, qual, soft_mask, soft_genres, cfg)
        score_of = {int(i): float(s) for i, s in zip(cand.tolist(), primary)}
        tier = _rating_sort_tier(index, cand, c, cfg)
        if tier is not None:
            warnings.append(RATING_SORT_NOTICE)
        order = _sort_order(index, cand, c.sort, primary, tier)
        order, n_dup = _dedup(index, order, cfg)
        hits = []
        for r, i in enumerate(order[:k].tolist(), 1):
            it = index.items[i]
            sp = {"quality": round(float(qual[i]), 4), "rating_pct": round(float(index.rating_pct[i]), 4),
                  "recency_pct": round(float(index.recency_pct[i]), 4)}
            if soft_genres:
                sp["soft_genre"] = float(soft_mask[i])
            for name, v in rrf_parts.get(i, {}).items():
                sp[f"rrf.{name}"] = round(v, 6)
            hits.append(Hit(item=it, score=round(score_of[i], 6), rank=r,
                            reasons=_filter_reasons(it, c) + _soft_genre_reasons(it, soft_genres, c)
                            + _rating_reason(it),
                            score_parts=sp))
        tm["rank"] = (time.perf_counter() - t) * 1e3
        if c.is_empty() and not soft_genres and cand.size == index.N:
            warnings.append("Запрос без условий: показаны позиции с лучшим рейтингом.")
        reasons.append(f"Фильтр ({_describe_constraints(c)}): {cand.size} позиций; "
                       + ("сортировка: " + c.sort if c.sort else "порядок: рейтинг Иви и свежесть") + ".")
        trace.update(n_scored=int(cand.size), n_dedup=n_dup)
        _finish(tm, t0, trace)
        return RankedResult(hits=hits, empty=False, low_confidence=False, reasons=reasons,
                            warnings=warnings, trace=trace, n_total=int(order.size))

    # ---------- смысловой поиск
    t = time.perf_counter()
    sem_cand = None if strategy == "semantic" and allowed_uids is None else cand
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
    if not res.query.groups and not res.query.neg_groups and c.is_empty():
        # слова есть, но искать нечего («посоветуй что-нибудь на вечер»): общая подборка + просьба уточнить
        allx = cand
        order = _sort_order(index, allx, None, _prior_scores(index, allx, qual, soft_mask, soft_genres, cfg)[0],
                            _rating_sort_tier(index, allx, c, cfg, force=True))
        order, n_dup = _dedup(index, order[: 4 * k], cfg)
        hits = [Hit(item=index.items[i], score=round(float(qual[i]), 4), rank=r,
                    reasons=_soft_genre_reasons(index.items[i], soft_genres, c) + _rating_reason(index.items[i]),
                    score_parts={"quality": round(float(qual[i]), 4)})
                for r, i in enumerate(order[:k].tolist(), 1)]
        warnings.append("Запрос слишком общий: показаны позиции с лучшим рейтингом Иви. Уточните жанр, тему, "
                        "настроение или год — подборка станет точнее.")
        reasons.append("В запросе нет условий и слов для смыслового поиска: общая подборка по качеству.")
        trace.update(general_query=True, n_dedup=n_dup)
        tm["rank"] = (time.perf_counter() - t) * 1e3
        _finish(tm, t0, trace)
        return RankedResult(hits=hits, empty=False, low_confidence=True, reasons=reasons, warnings=warnings,
                            trace=trace, n_total=len(hits), semantic=res)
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
    unknown = [g.display for g in hard_groups if g.n_docs == 0]     # нет НИ В ОДНОЙ позиции каталога
    strict = sel & (res.coverage >= cfg.min_coverage) & (res.score >= cfg.min_score)
    if negation_only or soft_rerank:
        # запрос — только отрицание («без космоса»): смысловой поиск работает как фильтр-исключение,
        # порядок — по качеству
        strict = sel.copy()
    partial = np.zeros_like(strict)
    if cfg.allow_partial and n_hard >= cfg.partial_min_groups and not unknown:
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
    if res.query.corrections:
        warnings.append("Исправлены опечатки: " + ", ".join(f"{a} → {b}" for a, b in res.query.corrections.items()))
    if res.query.neg_groups:
        reasons.append(f"Исключено по отрицанию ({', '.join(g.label for g in res.query.neg_groups)}): "
                       f"{res.n_excluded}.")
    passed = np.nonzero(strict | partial)[0]                # позиции в res
    n_filter = int(cand.size) if (strategy == "hybrid" or not c.is_empty()) else index.N
    relaxed = False
    if passed.size == 0:
        passed, relax_info = _relax(plan, res, sel, hard_groups, negation_only, cfg, k,
                                    soft_mask[res.idx] if soft_genres else None)
        if passed.size:
            relaxed = True
            trace["relaxed"] = relax_info
            if relax_info["ignored"]:
                ig = relax_info["ignored"]
                warnings.append(("Слова " if len(ig) > 1 else "Слово ") + ", ".join(f"«{w}»" for w in ig)
                                + (" не встречаются" if len(ig) > 1 else " не встречается")
                                + " ни в одном описании каталога — условие проигнорировано.")
            if relax_info["missing"]:
                gl = ", ".join(sorted(c.genres_all | c.genres_any)) or (
                    "жанры по настроению: " + ", ".join(soft_genres))
                warnings.append(f"Ни одна позиция не подошла по всем условиям; показаны ближайшие ({gl}) "
                                "— не найдено в описаниях: "
                                + ", ".join(f"«{m}»" for m in relax_info["missing"]) + ".")
                reasons.append("Строгий проход пуст: условия по сюжету ослаблены (уверенность низкая).")
            else:
                reasons.append("После исключения отсутствующих в каталоге слов найдены совпадения "
                               "по остальным условиям.")
        else:
            if unknown:
                trace["unknown_in_catalog"] = unknown
                reasons.append("В каталоге нет ни одной позиции, где упоминается: "
                               + ", ".join(f"«{u}»" for u in unknown) + ".")
            best_any = np.nonzero(sel)[0]
            msg = (f"Фильтры дали {n_filter} позиций, но ни одна не прошла смысловой порог"
                   if not c.is_empty() else "Ни одна позиция каталога не прошла смысловой порог")
            if best_any.size:
                # недостающие условия — у позиции с лучшим ПОКРЫТИЕМ (а не баллом)
                cv = res.coverage[best_any]
                j = int(best_any[int(np.argmax(cv))])
                miss = res.missing_groups(j)
                msg += (f" (лучшее покрытие запроса {float(cv.max()):.0%}"
                        + (f"; не найдено: {', '.join(miss)}" if miss else "") + ").")
            else:
                msg += "."
            reasons.append(msg)
            tm["rank"] = (time.perf_counter() - t) * 1e3
            _finish(tm, t0, trace)
            return RankedResult(hits=[], empty=True, low_confidence=True, reasons=reasons, warnings=warnings,
                                trace=trace, n_total=0, semantic=res)
    elif unknown:
        trace["unknown_in_catalog"] = unknown
        reasons.append("В каталоге нет ни одной позиции, где упоминается: " + ", ".join(f"«{u}»" for u in unknown)
                       + ".")

    docs = res.idx[passed]
    sem = res.score[passed]
    if relaxed:
        best = float(sem.max()) if sem.size else 0.0
    rrf_parts: dict[int, dict[str, float]] = {}
    if cfg.fusion == "rrf":
        comps = {"semantic": sem}
        comps.update({name: res.parts[name][passed] for name in ("bm25", "concept", "lsa", "title")})
        comps["quality"] = qual[docs]
        fused, rrf_parts = _rrf_scores(index, docs, comps, soft_mask[docs] if soft_genres else None, cfg)
        fused = fused + strict[passed] * 1.0      # строгие совпадения всегда выше частичных (ярус)
    else:
        fused = sem + cfg.w_quality * qual[docs] + strict[passed] * 1.0 + cfg.w_soft_genre * soft_mask[docs]
    # ослабленный проход: сначала лучшее покрытие (по известным словам), затем балл (на показанный
    # балл не влияет)
    key = fused + 2.0 * _relax_cov(res, passed, hard_groups) if relaxed else fused
    pos_of = {int(d): int(p) for d, p in zip(docs, passed)}
    final_of = {int(d): float(f) for d, f in zip(docs, fused)}
    tier = _rating_sort_tier(index, docs, c, cfg)
    if tier is not None:
        warnings.append(RATING_SORT_NOTICE)
    order = _sort_order(index, docs, c.sort, key, tier)
    if c.sort:
        # явная сортировка не должна поднимать частичные совпадения над строгими
        order = np.concatenate([order[strict[[pos_of[int(d)] for d in order]]],
                                order[~strict[[pos_of[int(d)] for d in order]]]])
    order, n_dup = _dedup(index, order, cfg)
    if cfg.mmr and not c.sort:
        order = _mmr(index, order, final_of, cfg, k)
    if relaxed and trace["relaxed"]["mode"] == "relaxed":
        order = order[: cfg.relax_max]        # ближайшие по ослабленному покрытию — коротким списком
    low_conf = relaxed or (not strict.any()) or (best < cfg.low_conf_score and not (negation_only or soft_rerank))
    if relaxed and not trace["relaxed"]["missing"]:
        low_conf = best < cfg.low_conf_score
    if not relaxed and not strict.any():
        reasons.append(f"Нет позиций, где найдены все понятия запроса; показаны частичные совпадения "
                       f"(покрытие ≥ {cfg.partial_coverage:.0%}).")
    elif not relaxed and best < cfg.low_conf_score and not (negation_only or soft_rerank):
        reasons.append(f"Совпадения слабые (лучший балл {best:.2f} < {cfg.low_conf_score:.2f}).")
    hits: list[Hit] = []
    for r, d in enumerate(order[:k].tolist(), 1):
        j = pos_of[d]
        it = index.items[d]
        miss = res.missing_groups(j)
        sp = res.score_parts(j)
        sp["quality"] = round(float(qual[d]), 4)
        if soft_genres:
            sp["soft_genre"] = float(soft_mask[d])
        for name, v in rrf_parts.get(d, {}).items():
            sp[f"rrf.{name}"] = round(v, 6)
        sp["final"] = round(final_of[d] - (1.0 if strict[j] else 0.0), 6 if cfg.fusion == "rrf" else 4)
        hits.append(Hit(item=it, score=sp["final"], rank=r,
                        reasons=_filter_reasons(it, c) + _text_reasons(it, res.evidence(j), miss)
                        + _soft_genre_reasons(it, soft_genres, c) + _rating_reason(it),
                        score_parts=sp, matched_terms=res.matched(j)))
    n_total = int(order.size)
    if n_total < k and not relaxed:
        reasons.append(f"Подходящих позиций найдено {n_total} (меньше запрошенных {k}); "
                       f"остальные не прошли порог релевантности.")
    reasons.insert(0, (f"Фильтр ({_describe_constraints(c)}): {n_filter}; " if not c.is_empty() else "")
                   + f"смысловой поиск по {res.n_scored}: прошли порог {n_total}"
                   + (" (после ослабления)" if relaxed else "") + ".")
    tm["rank"] = (time.perf_counter() - t) * 1e3
    trace.update(n_dedup=n_dup, best_score=round(best, 4))
    _finish(tm, t0, trace)
    return RankedResult(hits=hits, empty=False, low_confidence=bool(low_conf), reasons=reasons,
                        warnings=warnings, trace=trace, n_total=n_total, semantic=res)


# ---------------------------------------------------------------- каскад ослабления

def _known_hard(res: SemanticResult, hard_groups) -> list[int]:
    return [j for j, g in enumerate(res.query.groups) if g.hard and g.n_docs != 0]


def _relax_cov(res: SemanticResult, passed: np.ndarray, hard_groups) -> np.ndarray:
    """Покрытие по обязательным группам, которые вообще встречаются в каталоге."""
    kj = _known_hard(res, hard_groups)
    if not kj or res._sat is None:
        return np.zeros(passed.size)
    return res._sat[passed][:, kj].mean(axis=1)


def _relax(plan: QueryPlan, res: SemanticResult, sel: np.ndarray, hard_groups, negation_only: bool,
           cfg: RankConfig, k: int, soft_sel: Optional[np.ndarray] = None) -> tuple[np.ndarray, dict]:
    """Каскад при пустом строгом проходе (docs/SEARCH.md, «Каскад ослабления»):

    (a) строгий проход уже пуст (вызывающий код);
    (b) ослабление — ТОЛЬКО если запрошен жанр каталога (жанр — главное намерение, сюжетные слова —
        уточнение), фильтры дали кандидатов, в запросе нет имён (UNSUPPORTED парсера) и имён
        собственных среди обязательных групп. Слова, которых нет ни в одном описании каталога,
        игнорируются с оговоркой; если по остальным словам есть полные совпадения — они и показываются,
        иначе — лучшие по ослабленному покрытию (не более relax_max) с low_confidence;
    (c) иначе — честный пустой ответ (ловушки: «аниме про подводные лодки», «сериалы про шахматы»,
        актёры/режиссёры).
    """
    c = plan.constraints
    info: dict = {"ignored": [], "missing": [], "mode": None}
    empty = np.zeros(0, dtype=np.int64)
    if not cfg.relax or negation_only or not hard_groups:
        return empty, info
    if not (c.genres_all or c.genres_any):
        if soft_sel is None or not soft_sel.any():
            return empty, info
        # жанр выведен из настроения («заставит плакать» -> Драмы/Мелодрамы): он и задаёт намерение
        sel = sel & soft_sel
        info["soft_genres"] = True
    if any(str(r).startswith("UNSUPPORTED") for r in plan.reasons):
        return empty, info
    if any(g.entity for g in hard_groups) or res._sat is None:
        return empty, info
    pool = np.nonzero(sel)[0]
    if pool.size == 0:
        return empty, info
    info["ignored"] = [g.display for g in hard_groups if g.n_docs == 0]
    kj = _known_hard(res, hard_groups)
    cov = res._sat[pool][:, kj].mean(axis=1) if kj else np.ones(pool.size)
    full = pool[cov >= cfg.min_coverage]
    if kj and full.size:
        info["mode"] = "ignored_unknown"
        return full, info
    if not kj:
        info["mode"] = "ignored_unknown"
        return pool, info
    # лучшие по ослабленному покрытию, затем по баллу (res уже отсортирован по баллу)
    order = np.lexsort((np.arange(pool.size), -res.score[pool], -cov))
    chosen = pool[order][: max(cfg.relax_max, 1) * 4]       # запас под дедуп; срез — после сортировки
    miss: list[str] = []
    top = pool[order][: cfg.relax_max]
    for j in top.tolist():
        for m in res.missing_groups(int(j)):
            if m not in miss and m not in info["ignored"]:
                miss.append(m)
    info["missing"] = miss or [g.display for j, g in enumerate(res.query.groups) if j in kj]
    info["mode"] = "relaxed"
    return chosen, info
