"""Схема плана агента: инструменты, их аргументы и ход цикла (контракт T-0040).

Модель отвечает одним JSON по `AgentStep`. Каждый вызов инструмента несёт `source` — дословный
фрагмент реплики, из которого он взят; код проверяет это и значения по справочникам каталога
(`validate.py`). Схема строгая (`extra="forbid"`): лишние поля — отказ, а не молчаливое принятие.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


TONES = ("cozy", "funny", "tense", "dark", "heavy", "romantic")
TONE_PARTS = ("whole", "beginning", "middle", "ending")
SORTS = ("rating", "year_desc", "year_asc", "rt_critic", "rt_audience")
TOOL_NAMES = ("catalog_filter", "title_lookup", "person_search", "catalog_text", "plot_dense",
              "scene_exact", "scene_dense", "tone_profile", "external_rating", "discuss_selection")


class _Call(Strict):
    id: str = Field(description="Короткий идентификатор вызова в пределах хода: c1, c2, …")
    source: str = Field(description="Дословная подстрока последней реплики, из которой взят этот вызов. "
                                    "Пустая строка допустима только если условие унаследовано из истории.")


class CatalogFilter(_Call):
    """Условия каталога. required=true — жёсткое условие (маска), false — мягкое пожелание (ранжирование)."""
    tool: Literal["catalog_filter"] = "catalog_filter"
    required: bool = True
    kinds: list[Literal["movie", "series"]] = []
    categories_any: list[str] = Field([], description="Категории каталога: Фильмы, Сериалы, Мультфильмы, Шоу…")
    genres_all: list[str] = Field([], description="Канонические жанры каталога, все сразу")
    genres_any: list[str] = Field([], description="Хотя бы один из жанров")
    genres_not: list[str] = []
    tags_all: list[str] = Field([], description="Метки каталога: Российские, Дорамы, Аниме, Для детей…")
    tags_not: list[str] = []
    countries_any: list[str] = []
    countries_not: list[str] = []
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    excluded_year_ranges: list[tuple[int, int]] = Field([], description="«не 2024» → [[2024, 2024]]")
    age_max: Optional[int] = Field(None, description="Максимальная возрастная метка: 0, 6, 12, 16, 18")
    rating_min: Optional[float] = Field(None, description="Рейтинг Иви от (0–10)")
    rating_max: Optional[float] = Field(None, description="Рейтинг Иви до (0–10); «не выше 3»")
    min_minutes: Optional[int] = None
    max_minutes: Optional[int] = Field(None, description="Длительность до N минут (фильмы)")
    sort: Optional[Literal["rating", "year_desc", "year_asc", "rt_critic", "rt_audience"]] = Field(
        None, description="Только если пользователь явно просит порядок («самые новые», «по рейтингу»)")
    top_n: Optional[int] = Field(None, description="«топ 5» → 5")


class TitleLookup(_Call):
    tool: Literal["title_lookup"] = "title_lookup"
    title: str
    year: Optional[int] = None
    exclude: bool = Field(False, description="true — исключить тайтл («кроме Брата»)")


class PersonSearch(_Call):
    tool: Literal["person_search"] = "person_search"
    name: str = Field(description="Имя актёра или режиссёра как в реплике")
    role: Literal["actor", "director", "any"] = "any"


class CatalogText(_Call):
    """Лексический поиск по описаниям каталога (BM25 + понятия лексикона)."""
    tool: Literal["catalog_text"] = "catalog_text"
    query: str
    exclude_terms: list[str] = Field([], description="Темы, которых в сюжете быть не должно («без войны»); элемент — слово или фраза, исключаются фильмы, где встречаются все её слова")


class PlotDense(_Call):
    """Смысловой поиск по синопсису (эмбеддинги)."""
    tool: Literal["plot_dense"] = "plot_dense"
    query: str
    exclude_terms: list[str] = []


class SceneExact(_Call):
    """Дословная реплика в субтитрах."""
    tool: Literal["scene_exact"] = "scene_exact"
    quote: str


class SceneDense(_Call):
    """Сцена, описанная своими словами; смысловой поиск по окнам субтитров."""
    tool: Literal["scene_dense"] = "scene_dense"
    description: str


class ToneProfile(_Call):
    """Впечатление от фильма целиком или по частям; situation — обстоятельство зрителя (не сюжет)."""
    tool: Literal["tone_profile"] = "tone_profile"
    tone: Literal["cozy", "funny", "tense", "dark", "heavy", "romantic"]
    part: Literal["whole", "beginning", "middle", "ending"] = "whole"
    excluded: bool = False
    situation: str = ""


class ExternalRating(_Call):
    tool: Literal["external_rating"] = "external_rating"
    provider: Literal["rotten_tomatoes"] = "rotten_tomatoes"
    which: Literal["critic", "audience", "both"] = "both"
    min_percent: Optional[int] = None


class DiscussSelection(_Call):
    """Ответ о текущей подборке без нового поиска (сравнить, почему, расскажи)."""
    tool: Literal["discuss_selection"] = "discuss_selection"
    question: str
    uids: list[str] = []


ToolCall = Annotated[
    Union[CatalogFilter, TitleLookup, PersonSearch, CatalogText, PlotDense, SceneExact, SceneDense,
          ToneProfile, ExternalRating, DiscussSelection],
    Field(discriminator="tool"),
]


class AgentStep(Strict):
    """Один ход агента. Цикл: модель возвращает AgentStep → код исполняет calls и возвращает наблюдения →
    модель решает, нужен ли ещё ход (`done=false`) или можно показывать подборку (`done=true`)."""
    action: Literal["new_search", "refine", "discuss", "clarify", "out_of_scope"] = Field(
        description="new_search — новая подборка (старые условия сбрасываются); refine — уточнение текущей; "
                    "discuss — вопрос о подборке без поиска; clarify — нужен вопрос зрителю; out_of_scope — не про кино")
    calls: list[ToolCall] = Field([], description="Вызовы инструментов этого хода; исполняются параллельно")
    done: bool = Field(True, description="false — после наблюдений нужен ещё один ход (например, результатов 0)")
    clarification: str = Field("", description="Вопрос зрителю при action=clarify")
    note: str = Field("", description="Короткое пояснение выбора для трассы (не показывается как факт)")


class OccasionRequest(Strict):
    occasion_id: str = Field(max_length=40)
    source: str = Field(min_length=1, max_length=160)
    custom: str | None = Field(default=None, max_length=100)
    tones: list[Literal["cozy", "funny", "tense", "dark", "heavy", "romantic"]] = Field(
        default_factory=list, max_length=3, description="Только для custom")


class OccasionStep(AgentStep):
    occasions: list[OccasionRequest] = Field(default_factory=list, max_length=3,
                                             description="Дословно названные поводы просмотра")


# Поля, которые модель обязана указать явно, хотя в Pydantic у них есть значения по умолчанию. Без этого модель
# нередко опускает `required=false` у мягкого пожелания (оно становится жёстким) и `kinds` при слове «фильм».
EXPLICIT_FIELDS = {"CatalogFilter": ("required", "kinds")}


def json_schema(*, occasions: bool = False) -> dict:
    """JSON Schema плана для модели. Разбор ответа не строже: пропущенное поле по-прежнему берёт значение по умолчанию."""
    schema = (OccasionStep if occasions else AgentStep).model_json_schema()
    for name, fields in EXPLICIT_FIELDS.items():
        definition = schema["$defs"][name]
        definition["required"] = list(dict.fromkeys([*definition.get("required", []), *fields]))
    return schema
