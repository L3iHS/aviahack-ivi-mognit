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
              "scene_exact", "scene_dense", "song_lyric", "tone_profile", "external_rating", "discuss_selection")
MAX_CALLS = 6
LOOP_TURNS = 3
MAX_TEXT = 300
MAX_EXCLUDE_TERMS = 8
YEAR_FLOOR, YEAR_CEIL = 1880, 2100
MINUTES_MAX = 600
TOP_N_MAX = 50
STANDARD_AGES = (0, 6, 12, 16, 18)
KIDS_AGE_MAX = 6
TOOL_STATUSES = ("ok", "empty", "not_found", "ambiguous", "unavailable", "no_selection")
OBSERVATIONS = ("Наблюдения после поиска содержат номер хода, размер общей маски и выдачи. Для каждого вызова "
                "видны id, имя, статус, число кандидатов до и после маски, до трёх названий с годом и признак "
                "жёсткости. Размер маски вызова и краткая причина добавляются при наличии. "
                "Статусы: " + ", ".join(TOOL_STATUSES) + ".")
EXCLUDE_TERMS = (f"До {MAX_EXCLUDE_TERMS} слов или коротких фраз с исключёнными темами. Фраза исключает тайтл, "
                 "если в описании встречаются все её слова. Не повторяй слова положительного условия.")


class _Call(Strict):
    id: str = Field(description="Короткий идентификатор вызова в пределах хода: c1, c2, …")
    source: str = Field(description="Дословный фрагмент реплики или истории. При refine и discuss допустима "
                                    "пустая строка для условий из контекста.")
    intent_ids: list[str] = Field(default_factory=list, exclude_if=lambda value: not value,
                                  description="ID активных намерений, которые обслуживает вызов")
    derived: bool = Field(False, exclude_if=lambda value: not value,
                          description="Второй текстовый источник темы или тон открытой ситуации")


class CatalogFilter(_Call):
    """Формат, жанр, метка, страна, год, возраст, рейтинг, длительность и порядок по каталогу."""
    tool: Literal["catalog_filter"] = Field("catalog_filter", description="Имя инструмента")
    required: bool = Field(True, description="true для жёсткой маски, false для пожелания. Укажи явно. "
                                             "Жёсткое и мягкое условия идут отдельными вызовами.")
    kinds: list[Literal["movie", "series"]] = Field([], description="Фильм в любом падеже или «кино про …» — "
        "movie. Сериал — series. Укажи формат в жёстком вызове даже при поиске по сюжету или сцене. "
        "Ставь [] при отсутствии формата и для общего «что посмотреть».")
    categories_any: list[str] = Field([], description="Категории каталога: Фильмы, Сериалы, Мультфильмы, Шоу…")
    genres_all: list[str] = Field([], description="Канонические жанры каталога, все сразу")
    genres_any: list[str] = Field([], description="Хотя бы один из жанров")
    genres_not: list[str] = Field([], description="Исключённые канонические жанры")
    tags_all: list[str] = Field([], description="Все явно названные метки каталога, например Дорамы или Аниме")
    tags_not: list[str] = Field([], description="Исключённые метки каталога")
    countries_any: list[str] = Field([], description="Хотя бы одна страна из справочника, например СССР")
    countries_not: list[str] = Field([], description="Исключённые страны из справочника")
    year_min: Optional[int] = Field(None, description=f"Год от {YEAR_FLOOR} до {YEAR_CEIL} включительно. «После N» → N+1")
    year_max: Optional[int] = Field(None, description=f"Год от {YEAR_FLOOR} до {YEAR_CEIL} включительно. «До N» → N−1")
    excluded_year_ranges: list[tuple[int, int]] = Field([], description="«не 2024» → [[2024, 2024]]")
    age_max: Optional[int] = Field(None, description=f"Верхняя метка из справочника: 0, 6, 12, 16, 18. «Для детей» → "
        f"{KIDS_AGE_MAX} при отсутствии более точного возраста. Ставь жёсткий предел, категория и метка его не заменяют.")
    rating_min: Optional[float] = Field(None, description="Рейтинг Иви от (0–10)")
    rating_max: Optional[float] = Field(None, description="Рейтинг Иви до (0–10); «не выше 3»")
    min_minutes: Optional[int] = Field(None, description=f"Минимальная длительность, от 1 до {MINUTES_MAX} минут")
    max_minutes: Optional[int] = Field(None, description=f"Длительность произведения, от 1 до {MINUTES_MAX} минут. "
        "«До 95 минут» → 95 (required=true); «желательно до 100» → 100, «не на три часа» → 120 (required=false). "
        "Время событий сюжета и продолжительность вечера сюда не попадают.")
    sort: Optional[Literal["rating", "year_desc", "year_asc", "rt_critic", "rt_audience"]] = Field(
        None, description="Только если пользователь явно просит порядок («самые новые», «по рейтингу»)")
    top_n: Optional[int] = Field(None, description=f"Число карточек от 1 до {TOP_N_MAX}. «Топ 5» → 5")


class TitleLookup(_Call):
    """Названный зрителем фильм или сериал. Ищет конкретное произведение и тёзок."""
    tool: Literal["title_lookup"] = Field("title_lookup", description="Имя инструмента")
    title: str = Field(description="Название произведения из реплики")
    year: Optional[int] = Field(None, description="Год выпуска для различения тёзок")
    exclude: bool = Field(False, description="true — исключить тайтл («кроме Брата»)")


class PersonSearch(_Call):
    """Поиск по человеку в титрах. Индекс актёров доступен, поиск по режиссёру возвращает unavailable."""
    tool: Literal["person_search"] = Field("person_search", description="Имя инструмента")
    name: str = Field(description="Имя актёра или режиссёра как в реплике")
    role: Literal["actor", "director", "any"] = Field("any", description="Явно названная роль или any")


class CatalogText(_Call):
    """Лексический поиск по описаниям каталога (BM25 + понятия лексикона)."""
    tool: Literal["catalog_text"] = Field("catalog_text", description="Имя инструмента")
    query: str = Field(description="Ключевые слова зрителя из темы сюжета. Допустима пустая строка для чистого исключения.")
    exclude_terms: list[str] = Field([], description=EXCLUDE_TERMS)


class PlotDense(_Call):
    """Смысловой поиск по синопсису (эмбеддинги)."""
    tool: Literal["plot_dense"] = Field("plot_dense", description="Имя инструмента")
    query: str = Field(description="Описание сюжета или темы для смыслового поиска")
    exclude_terms: list[str] = Field([], description=EXCLUDE_TERMS)


class SceneExact(_Call):
    """Дословная реплика в субтитрах."""
    tool: Literal["scene_exact"] = Field("scene_exact", description="Имя инструмента")
    quote: str = Field(description="Дословная подстрока реплики зрителя с цитатой из фильма")


class SongLyric(_Call):
    """Строка или название песни, которая звучит в фильме. Ищет по индексу песен из фильмов каталога (T-0048)."""
    tool: Literal["song_lyric"] = Field("song_lyric", description="Имя инструмента")
    quote: str = Field(description="Дословная подстрока реплики зрителя: слова или название песни без рамки вопроса")


class SceneDense(_Call):
    """Сцена или видимый кадр своими словами. Поиск по репликам и доступным описаниям кадров."""
    tool: Literal["scene_dense"] = Field("scene_dense", description="Имя инструмента")
    description: str = Field(description="Пересказ сцены и её деталей словами зрителя")


class ToneProfile(_Call):
    """Впечатление от фильма целиком или по частям; situation — обстоятельство зрителя (не сюжет)."""
    tool: Literal["tone_profile"] = Field("tone_profile", description="Имя инструмента")
    tone: Optional[Literal["cozy", "funny", "tense", "dark", "heavy", "romantic"]] = Field(
        None, exclude_if=lambda value: value is None, description=
        "cozy — спокойное и доброе, funny — смешное, tense — напряжённое, dark — мрачное, heavy — тяжёлое, "
        "romantic — романтика. При чистом пожелании к дуге поле можно опустить.")
    arc_ending: Optional[Literal["bright", "not_heavy"]] = Field(
        None, exclude_if=lambda value: value is None,
        description="Мягкое пожелание к финалу по репликам. bright — светлый, not_heavy — без тяжёлого финала.")
    arc_opening: Optional[Literal["slow_then_gripping"]] = Field(
        None, exclude_if=lambda value: value is None,
        description="Мягкое пожелание к началу. slow_then_gripping — медленное начало с дальнейшим ростом интенсивности.")
    arc_shape: Optional[Literal["rags_to_riches", "riches_to_rags", "man_in_hole", "icarus", "cinderella", "oedipus"]] = Field(
        None, exclude_if=lambda value: value is None,
        description="Мягкое пожелание к форме дуги. man_in_hole — падение и подъём, icarus — подъём и падение.")
    part: Literal["whole", "beginning", "middle", "ending"] = Field("whole", description="Всё произведение, начало, середина или финал")
    excluded: bool = Field(False, description="true при явном запрете этого тона")
    situation: str = Field("", description="Обстоятельство зрителя, например «после смены»")


class ExternalRating(_Call):
    """Оценки критиков и зрителей, когда они нужны в запросе."""
    tool: Literal["external_rating"] = Field("external_rating", description="Имя инструмента")
    provider: Literal["rotten_tomatoes"] = Field("rotten_tomatoes", description="Источник оценок Rotten Tomatoes")
    which: Literal["critic", "audience", "both"] = Field("both", description="Оценки критиков, зрителей или обе")
    min_percent: Optional[int] = Field(None, description="Явный нижний порог от 0 до 100. Без порога — мягкий список.")


class DiscussSelection(_Call):
    """Ответ о текущей подборке без нового поиска (сравнить, почему, расскажи)."""
    tool: Literal["discuss_selection"] = Field("discuss_selection", description="Имя инструмента")
    question: str = Field(description="Вопрос зрителя об открытой подборке")
    uids: list[str] = Field([], description="UID из открытой подборки. Пустой список использует подборку целиком.")


ToolCall = Annotated[
    Union[CatalogFilter, TitleLookup, PersonSearch, CatalogText, PlotDense, SceneExact, SceneDense,
          SongLyric, ToneProfile, ExternalRating, DiscussSelection],
    Field(discriminator="tool"),
]


SITUATION_FIELD = ("Дословный фрагмент реплики об обстановке самого зрителя: где он, с кем, что делает или в каком "
                   "состоянии. Это не сюжет фильма. Пусто, если обстановки в реплике нет.")
TOPICS_FIELD = ("Темы, которые зритель хочет видеть в самом фильме: каждая тема — отдельный дословный фрагмент реплики. "
                "Две темы через «и» — два элемента. Обстановка зрителя, запомнившаяся сцена и цитата сюда не входят. "
                "Пустой список, если зритель темы не назвал.")


class AgentStep(Strict):
    """Один ход агента. Цикл: модель возвращает AgentStep → код исполняет calls и возвращает наблюдения →
    модель решает, нужен ли ещё ход (`done=false`) или можно показывать подборку (`done=true`)."""
    action: Literal["new_search", "refine", "discuss", "clarify", "out_of_scope"] = Field(
        description="new_search — новая подборка (старые условия сбрасываются); refine — уточнение текущей; "
                    "discuss — вопрос о подборке без поиска; clarify — нужен вопрос зрителю; out_of_scope — не про кино")
    situation: str = Field("", description=SITUATION_FIELD)
    topics: list[str] = Field([], description=TOPICS_FIELD)
    calls: list[ToolCall] = Field([], description=f"До {MAX_CALLS} вызовов. У поиска и уточнения должен быть "
        "применимый вызов. Для уточняющего вопроса и реплики вне кино оставь список пустым.")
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
EXPLICIT_FIELDS = {"CatalogFilter": ("required", "kinds", "age_max", "max_minutes")}


def json_schema(*, include_intents: bool = False, occasions: bool = False) -> dict:
    """JSON Schema плана для модели. Разбор ответа не строже: пропущенное поле по-прежнему берёт значение по умолчанию."""
    schema = (OccasionStep if occasions else AgentStep).model_json_schema()
    for name in schema["$defs"]:
        definition = schema["$defs"][name]
        if "tool" not in definition["properties"]:
            continue
        fields = EXPLICIT_FIELDS.get(name, ())
        required = ["tool", *definition.get("required", []), *fields]
        if include_intents:
            required = [field for field in required if field != "source"]
            required.append("intent_ids")
            definition["properties"]["source"]["default"] = ""
        else:
            definition["properties"].pop("intent_ids", None)
            definition["properties"].pop("derived", None)
        definition["required"] = list(dict.fromkeys(required))
    return schema
