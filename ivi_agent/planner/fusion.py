"""Единый слой слияния кандидатов: взвешенный Reciprocal Rank Fusion (T-0040).

score(d) = Σ_s w_s / (k + rank_s(d)), rank — позиция в источнике с 1. Источник, не вернувший d, вклада не даёт.
Детерминирован: равные баллы разрешаются по UID. Вклады источников сохраняются для трассы.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

RRF_K = 60


@dataclass
class Fused:
    uid: str
    score: float
    parts: dict[str, float] = field(default_factory=dict)   # источник -> вклад w/(k+rank)
    ranks: dict[str, int] = field(default_factory=dict)     # источник -> позиция (с 1)


def rrf_fuse(lists: Mapping[str, Sequence[str]], weights: Mapping[str, float] | None = None, *,
             k: int = RRF_K, default_weight: float = 1.0) -> list[Fused]:
    """lists: имя источника -> упорядоченные UID (дубликаты внутри источника учитываются по первой позиции).
    weights: имя источника -> вес; нет в таблице — default_weight; вес 0 отключает источник."""
    weights = weights or {}
    acc: dict[str, Fused] = {}
    for name, uids in lists.items():
        w = float(weights.get(name, default_weight))
        if w == 0.0:
            continue
        seen: set[str] = set()
        rank = 0
        for uid in uids:
            if uid in seen:
                continue
            seen.add(uid)
            rank += 1
            f = acc.setdefault(uid, Fused(uid, 0.0))
            part = w / (k + rank)
            f.parts[name] = part
            f.ranks[name] = rank
            f.score += part
    return sorted(acc.values(), key=lambda f: (-f.score, f.uid))
