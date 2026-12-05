"""Единый слой ранжирования кандидатов (T-0040): источники → взвешенный RRF.

Каждый источник поиска отдаёт упорядоченный список UID; порядок внутри списка задаёт сам источник
(BM25, косинус, точность совпадения реплики). Мягкие предпочтения (тон, «желательно до 2 часов»,
каталожное «желательно», сглаженный рейтинг Иви) не добавляют кандидатов: это ключи по уже найденным
кандидатам, из которых строятся отдельные списки и входят в тот же RRF со своим весом. Жёсткие
условия применяются до слияния (``eligible``). Веса источников и множители по типу плана лежат в
``RankConfig.rrf_weights`` и ``RankConfig.plan_weight_boosts``; этот модуль не содержит ветвлений
по типу запроса. Чистые функции: одинаковые входы дают одинаковый порядок.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Container, Iterable, Mapping, Sequence

from .fusion import RRF_K, Fused, rrf_fuse


def plan_weights(cfg, plan_types: Iterable[str] = ()) -> dict[str, float]:
    """``cfg.rrf_weights`` × множители ``cfg.plan_weight_boosts`` всех типов плана (по порядку).
    cfg — ``RankConfig`` (или любой объект с этими полями). Неизвестный тип плана ничего не меняет."""
    weights = dict(cfg.rrf_weights)
    for kind in dict.fromkeys(plan_types):
        for name, factor in cfg.plan_weight_boosts.get(kind, {}).items():
            weights[name] = weights.get(name, 0.0) * float(factor)
    return weights


@dataclass
class Fusion:
    order: list[Fused]                                     # итоговый порядок кандидатов
    lists: dict[str, list[str]] = field(default_factory=dict)   # фактические списки, вошедшие в RRF
    weights: dict[str, float] = field(default_factory=dict)

    def uids(self) -> list[str]:
        return [f.uid for f in self.order]

    def trace(self, top: int = 10) -> dict:
        return {"method": "weighted_rrf",
                "weights": {n: round(w, 4) for n, w in sorted(self.weights.items()) if n in self.lists},
                "list_sizes": {n: len(v) for n, v in self.lists.items()},
                "top": [{"uid": f.uid, "score": round(f.score, 6),
                         "parts": {n: round(v, 6) for n, v in sorted(f.parts.items())},
                         "ranks": dict(sorted(f.ranks.items()))} for f in self.order[:top]]}


def fuse_sources(sources: Mapping[str, Sequence[str]], weights: Mapping[str, float], *,
                 k: int = RRF_K, candidates: Sequence[str] | None = None,
                 preferences: Mapping[str, Mapping[str, float]] | None = None,
                 eligible: Container[str] | None = None, default_weight: float = 1.0) -> Fusion:
    """Взвешенный RRF по источникам и мягким предпочтениям.

    sources: имя → упорядоченные UID; источник может добавлять кандидатов.
    candidates: явный упорядоченный пул кандидатов (по умолчанию — кандидаты источников с ненулевым
        весом в порядке базового слияния). Порядок пула — запасной порядок для кандидатов без вклада.
    preferences: имя → {uid: ключ}, меньший ключ лучше. Список строится только из кандидатов; равные
        ключи получают одну позицию (вклад одинаков), в списке они стоят в базовом порядке (RRF только по
        источникам), затем по UID.
    eligible: жёсткие условия; не прошедший кандидат исключается из всех списков до слияния.
    Вес 0 отключает список; источник без веса в таблице получает default_weight. Кандидат пула без
    вклада остаётся в выдаче с баллом 0 после остальных, в порядке пула.
    """
    keep = (lambda uid: uid in eligible) if eligible is not None else (lambda uid: True)
    lists: dict[str, list[str]] = {}
    for name, uids in sources.items():
        seen: set[str] = set()
        ordered = [u for u in uids if keep(u) and not (u in seen or seen.add(u))]
        if ordered:
            lists[name] = ordered
    base = rrf_fuse(lists, weights, k=k, default_weight=default_weight)
    base_uids = [f.uid for f in base]
    if candidates is None:
        pool = base_uids
    else:
        given = [u for u in dict.fromkeys(candidates) if keep(u)]
        in_given, in_base = set(given), set(base_uids)
        pool = [u for u in base_uids if u in in_given] + [u for u in given if u not in in_base]
    in_pool = set(pool)
    lists = {n: kept for n, v in lists.items() if (kept := [u for u in v if u in in_pool])}
    position = {uid: i for i, uid in enumerate(pool)}
    tied: dict[str, list[int]] = {}
    for name, keys in (preferences or {}).items():
        members = [u for u in pool if u in keys]
        members.sort(key=lambda u: (keys[u], position[u], u))
        if members:
            lists[name] = members
            # равный ключ — равная позиция (1, 1, 3): предпочтение не различает равных кандидатов
            positions: list[int] = []
            for i, uid in enumerate(members):
                same = i and keys[members[i - 1]] == keys[uid]
                positions.append(positions[-1] if same else i + 1)
            tied[name] = positions
    fused = rrf_fuse(lists, weights, k=k, default_weight=default_weight, ranks=tied)
    seen = {f.uid for f in fused}
    fused.sort(key=lambda f: (-f.score, position.get(f.uid, len(pool)), f.uid))
    tail = [Fused(uid, 0.0) for uid in pool if uid not in seen]
    used = {n: float(weights.get(n, default_weight)) for n in lists}
    return Fusion(fused + tail, {n: v for n, v in lists.items() if used[n]}, used)


def ordered_by(values: Mapping[str, float], *, descending: bool = True) -> dict[str, float]:
    """Ключи предпочтения из «чем больше, тем лучше» (descending) или «чем меньше, тем лучше»."""
    return {uid: (-v if descending else v) for uid, v in values.items()}


__all__ = ["Fusion", "fuse_sources", "ordered_by", "plan_weights", "RRF_K"]
