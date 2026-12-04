"""Эталонные ориентиры для калибровки шкалы метрик (не агенты!).

* random           — k случайных позиций каталога (нижняя граница «шума»);
* popularity       — топ-k по рейтингу Иви, запрос игнорируется;
* keyword          — наивное совпадение стемов запроса с title+synopsis (без фильтров);
* constraints-only — ИДЕАЛЬНЫЙ разбор условий (берёт expected_constraints), сортировка по
                     рейтингу, без смыслового поиска: показывает, сколько даёт «только фильтры»;
* oracle-filter    — подаёт золото (gold_ids), верхняя граница; честно пуст на ловушках.

constraints-only и oracle «подсматривают» разметку по тексту запроса — это не
агенты, а линейки. Использование: --agent eval.baselines:random (и т.п.).
"""
from __future__ import annotations

import random as _random
import re
from typing import Optional

from eval.catalog import Rec, load_catalog
from eval.gold import graded_gold, load_queries, satisfies
from ivi_agent.types import Constraints, Hit, Item, QueryPlan, Reason, Response


def rec_to_item(r: Rec) -> Item:
    return Item(
        uid=r.uid, id=r.id, kind=r.kind, title=r.title, synopsis=r.synopsis,
        year_from=r.year_from, year_to=r.year_to, genres=tuple(r.genres_raw), tags=(),
        categories=tuple(r.categories_raw), age=r.age, country=r.country, rating=r.rating,
        poster=None, url=f"https://www.ivi.ru/watch/{r.id}",
    )


def _constraints_from_spec(c: dict) -> Constraints:
    return Constraints(
        kinds=set(c.get("kinds") or ()), genres_all=set(c.get("genres_all") or ()),
        genres_any=set(c.get("genres_any") or ()), genres_not=set(c.get("genres_not") or ()),
        tags_all=set(c.get("tags_all") or ()), tags_not=set(c.get("tags_not") or ()),
        countries_any=set(c.get("countries_any") or ()), countries_not=set(c.get("countries_not") or ()),
        categories_any=set(c.get("categories_any") or ()), year_min=c.get("year_min"),
        year_max=c.get("year_max"), age_max=c.get("age_max"), rating_min=c.get("rating_min"),
    )


def _response(query: str, recs: list[Rec], strategy: str, constraints: Optional[Constraints] = None,
              reasons_fn=None, semantic_used: bool = False, message: str = "",
              warnings: Optional[list[str]] = None) -> Response:
    hits = []
    for i, r in enumerate(recs):
        reasons = reasons_fn(r) if reasons_fn else []
        hits.append(Hit(item=rec_to_item(r), score=float(len(recs) - i), rank=i + 1, reasons=reasons))
    plan = QueryPlan(raw=query, constraints=constraints or Constraints(), semantic_text="",
                     strategy=strategy)
    return Response(query=query, plan=plan, hits=hits, empty=not hits,
                    message=message or ("" if hits else "Подходящих позиций не найдено."),
                    warnings=warnings or [], trace={"semantic_used": semantic_used})


class _Base:
    def __init__(self):
        self.cat = load_catalog()
        self.by_query = {q["query"]: q for q in load_queries()}


class RandomBaseline(_Base):
    def __init__(self, seed: int = 0):
        super().__init__()
        self.rng = _random.Random(seed)
        self.uids = sorted(self.cat)

    def search(self, query: str, k: int = 10) -> Response:
        recs = [self.cat[u] for u in self.rng.sample(self.uids, k)]
        return _response(query, recs, "filter")


class PopularityBaseline(_Base):
    def search(self, query: str, k: int = 10) -> Response:
        recs = sorted(self.cat.values(), key=lambda r: (-(r.rating or 0), r.uid))[:k]
        return _response(query, recs, "filter",
                         reasons_fn=lambda r: [Reason("rating", f"Рейтинг Иви {r.rating}", "catalog:rating")])


_STOP = set("фильм фильмы фильмов кино сериал сериалы сериалов про что посмотреть хочу какой нибудь "
            "очень самые самый лучшие года годов есть".split())


def _stems(text: str) -> list[str]:
    toks = re.findall(r"[а-яёa-z0-9]+", text.lower().replace("ё", "е"))
    return [t[:5] for t in toks if len(t) >= 3 and t not in _STOP]


class KeywordBaseline(_Base):
    def search(self, query: str, k: int = 10) -> Response:
        qs = set(_stems(query))
        scored = []
        for r in self.cat.values():
            body = r.text + " " + " ".join(r.genres_raw).lower() + " " + (r.country or "").lower()
            s = sum(1 for t in qs if t in body)
            if s:
                scored.append((s, r.rating or 0, r))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2].uid))
        recs = [r for _, _, r in scored[:k]]
        return _response(query, recs, "semantic", semantic_used=True,
                         reasons_fn=lambda r: [Reason("text", "Совпадение слов запроса с описанием",
                                                      "catalog:synopsis")])


def _grounded_reasons(spec: dict, r: Rec) -> list[Reason]:
    c = spec.get("expected_constraints") or {}
    out = []
    if c.get("countries_any") and r.country:
        out.append(Reason("filter", f"Страна: {r.country}", "catalog:origin_country"))
    labs = [g for g in (c.get("genres_all") or []) + (c.get("tags_all") or []) + (c.get("categories_any") or [])]
    if labs:
        shown = [g for g in r.genres_raw + r.categories_raw if g in labs] or labs
        out.append(Reason("filter", "Жанр/метка: " + ", ".join(shown), "catalog:genres"))
    if (c.get("year_min") is not None or c.get("year_max") is not None) and r.years:
        yr = str(r.year_from) if r.year_from == r.year_to else f"{r.year_from}–{r.year_to}"
        out.append(Reason("filter", f"Год выхода: {yr}", "catalog:year"))
    if c.get("rating_min") is not None:
        out.append(Reason("rating", f"Рейтинг Иви {r.rating}", "catalog:rating"))
    if c.get("age_max") is not None and r.age is not None:
        out.append(Reason("filter", f"Возраст {r.age}+", "catalog:age_restriction"))
    if spec.get("silver"):
        out.append(Reason("text", "Сюжет соответствует запросу (см. описание)", "catalog:synopsis"))
    return out


class ConstraintsOnlyBaseline(_Base):
    """Идеальный разбор жёстких условий + сортировка по рейтингу; без смысла."""

    def search(self, query: str, k: int = 10) -> Response:
        spec = self.by_query.get(query) or {}
        c = spec.get("expected_constraints") or {}
        cons = _constraints_from_spec(c)
        if not any(v not in (None, [], {}) for v in c.values()):
            recs = sorted(self.cat.values(), key=lambda r: (-(r.rating or 0), r.uid))[:k]
        else:
            recs = sorted((r for r in self.cat.values() if satisfies(r, c)),
                          key=lambda r: (-(r.rating or 0), r.uid))[:k]
        return _response(query, recs, "filter", cons, reasons_fn=lambda r: _grounded_reasons(spec, r))


class OracleFilterBaseline(_Base):
    """Подаёт золото: оценка 2 выше 1, затем по рейтингу. Верхняя граница шкалы."""

    def search(self, query: str, k: int = 10) -> Response:
        spec = self.by_query.get(query) or {}
        g = graded_gold(spec, self.cat) if spec else {}
        order = sorted(g, key=lambda u: (-g[u], -(self.cat[u].rating or 0), u))[:k]
        recs = [self.cat[u] for u in order]
        strategy = spec.get("expected_strategy", "filter")
        warnings = []
        if spec.get("expect_warning") or (0 < len(g) < 3):
            warnings.append("Подходящих позиций мало или данных недостаточно для проверки условия.")
        return _response(query, recs, strategy, _constraints_from_spec(spec.get("expected_constraints") or {}),
                         reasons_fn=lambda r: _grounded_reasons(spec, r),
                         semantic_used=strategy in ("semantic", "hybrid"), warnings=warnings)


def random(seed: int = 0) -> RandomBaseline:  # noqa: A001 — имя фабрики для --agent
    return RandomBaseline(seed)


def popularity() -> PopularityBaseline:
    return PopularityBaseline()


def keyword() -> KeywordBaseline:
    return KeywordBaseline()


def constraints_only() -> ConstraintsOnlyBaseline:
    return ConstraintsOnlyBaseline()


def oracle_filter() -> OracleFilterBaseline:
    return OracleFilterBaseline()


BASELINES = {
    "random": random, "popularity": popularity, "keyword": keyword,
    "constraints-only": constraints_only, "oracle-filter": oracle_filter,
}
