"""Общий контракт между модулями. Меняет только оркестратор."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .viewer_intent import TonePreference


@dataclass(frozen=True)
class SearchIntent:
    """Verified source spans and a tool chosen by the planner."""

    route: str
    focus: str = ""
    title: str = ""
    situation: str = ""
    goal: str = ""
    tones: tuple[TonePreference, ...] = ()

    def conditions(self, query: str) -> str:
        spans = (self.focus, self.title, self.situation, self.goal, *(tone.text for tone in self.tones))
        for span in sorted(set(spans) - {""}, key=len, reverse=True):
            query = query.replace(span, " ", 1)
        return query.strip(" ,.!?;:…—–\"«»„“”")


@dataclass(frozen=True)
class Item:
    uid: str                      # "m:660058" (movie) | "c:19338" (compilation/сериал)
    id: int
    kind: str                     # "movie" | "series"
    title: str
    synopsis: str
    year_from: Optional[int]
    year_to: Optional[int]        # для фильма == year_from
    genres: tuple[str, ...]       # КАНОНИЧЕСКИЕ жанры (см. docs/DATA.md)
    tags: tuple[str, ...]         # прочие метки каталога: Российские, Дорамы, Для детей...
    categories: tuple[str, ...]   # сырые categories: Фильмы/Сериалы/Мультфильмы/Шоу/...
    age: Optional[int]
    country: Optional[str]        # None если Unknown/пусто
    rating: Optional[float]
    poster: Optional[str]
    url: str                      # ссылка-источник на страницу Иви


@dataclass
class Constraints:
    """Жёсткие условия, извлечённые из запроса. Пусто == без ограничения."""
    kinds: set[str] = field(default_factory=set)            # {"movie","series"}
    genres_all: set[str] = field(default_factory=set)       # канонические жанры (И)
    genres_any: set[str] = field(default_factory=set)       # (ИЛИ)
    genres_not: set[str] = field(default_factory=set)
    tags_all: set[str] = field(default_factory=set)         # напр. "Дорамы", "Аниме"
    tags_not: set[str] = field(default_factory=set)
    countries_any: set[str] = field(default_factory=set)
    countries_not: set[str] = field(default_factory=set)
    categories_any: set[str] = field(default_factory=set)   # напр. "Мультфильмы"
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    age_max: Optional[int] = None                           # "для детей" -> 6, "без 18+" -> 16
    rating_min: Optional[float] = None
    rating_max: Optional[float] = None                      # "рейтинг ниже 6"
    sort: Optional[str] = None                              # None | "rating" | "year_desc" | "year_asc"
    year_ranges_not: set[tuple[int, int]] = field(default_factory=set)
    rating_min_exclusive: bool = False
    rating_max_exclusive: bool = False

    def constrain_rating(self, *, minimum: float | None = None, maximum: float | None = None,
                         exclusive: bool = False) -> None:
        """Intersect rating bounds, preserving a strict comparison on equal thresholds."""
        if minimum is not None and (self.rating_min is None or minimum >= self.rating_min):
            self.rating_min_exclusive = exclusive or (minimum == self.rating_min and self.rating_min_exclusive)
            self.rating_min = minimum
        if maximum is not None and (self.rating_max is None or maximum <= self.rating_max):
            self.rating_max_exclusive = exclusive or (maximum == self.rating_max and self.rating_max_exclusive)
            self.rating_max = maximum

    @property
    def rating_min_sign(self) -> str:
        return ">" if self.rating_min_exclusive else "≥"

    @property
    def rating_max_sign(self) -> str:
        return "<" if self.rating_max_exclusive else "≤"

    def is_empty(self) -> bool:
        return not (self.kinds or self.genres_all or self.genres_any or self.genres_not or self.tags_all
                    or self.tags_not or self.countries_any or self.countries_not or self.categories_any
                    or self.year_min is not None or self.year_max is not None or self.year_ranges_not or self.age_max is not None
                    or self.rating_min is not None or self.rating_max is not None)


@dataclass
class QueryPlan:
    raw: str
    constraints: Constraints
    semantic_text: str                                      # остаток запроса для смыслового поиска ("" если не нужен)
    must_terms: list[str] = field(default_factory=list)     # понятия, обязательные в сюжете (стемы)
    not_terms: list[str] = field(default_factory=list)      # "без войны" -> ["войн"]
    strategy: str = "filter"                                # "filter" | "semantic" | "hybrid"
    reasons: list[str] = field(default_factory=list)        # человекочитаемая трассировка решений роутера
    unparsed: list[str] = field(default_factory=list)       # куски запроса, которые не удалось разобрать
    top_n: Optional[int] = None                             # «топ 5» -> 5


@dataclass
class Reason:
    kind: str        # "filter" | "text" | "theme" | "rating" | "caveat"
    text: str        # короткая фраза для пользователя
    source: str      # "catalog:genres" | "catalog:synopsis" | "enrich:themes" | ...
    url: Optional[str] = None


@dataclass
class Hit:
    item: Item
    score: float
    rank: int
    reasons: list[Reason] = field(default_factory=list)
    score_parts: dict[str, float] = field(default_factory=dict)
    matched_terms: list[str] = field(default_factory=list)


@dataclass
class Response:
    query: str
    plan: QueryPlan
    hits: list[Hit]
    empty: bool                                             # честный пустой ответ
    message: str                                            # сводка/пояснение пользователю (в т.ч. при пустом/малом результате)
    warnings: list[str] = field(default_factory=list)       # нехватка данных, слабая уверенность
    trace: dict = field(default_factory=dict)               # timings_ms, n_after_filters, semantic_used, ...
