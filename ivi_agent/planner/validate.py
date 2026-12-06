"""Проверка плана модели кодом (T-0040): схема, справочники каталога, основания в реплике.

Принцип: модель предлагает, код решает. Невалидное значение отбрасывается ПО ПОЛЮ и записывается в
`ValidatedStep.dropped` с причиной; остальной вызов остаётся. Вызов, в котором после этого ничего не
осталось, отбрасывается целиком (`field="*"`). Если не осталось ни одного вызова у `new_search`/`refine`
(или `discuss` без `discuss_selection`, `clarify` без вопроса), `usable=False` и оркестратор уходит в
локальный разбор. Исключение `PlanRejected` — только для ответа, который не разобрать как `AgentStep`.

Коды причин в `Dropped.reason`: source_not_in_utterance, empty_source, not_in_catalog, wrong_field:<поле>,
out_of_range, year_min_gt_year_max, rating_min_gt_rating_max, minutes_min_gt_max, empty_after_validation,
quote_not_in_utterance, unknown_uid, no_open_selection, name_is_catalog_value, person_without_cue,
empty_query, duplicate, over_limit, situation_as_plot, topic_as_scene.

Поля `situation` и `topics` плана — явная разметка модели: обстановка зрителя и темы фильма. Код не определяет смысл
реплики сам: он проверяет согласованность полей (дословность фрагментов, у каждой темы есть вызов, вызов с основанием
внутри обстановки не ищет сюжет, `catalog_text` не склеивает две темы). Противоречия лежат в
`ValidatedStep.contradictions`; цикл один раз просит модель исправить план.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from pydantic import ValidationError

from ..occasions import clean_occasion_query, clean_tool_query
from ..query import parse_query
from ..session_search import (LONG_EVENING, OCCASION_CHILD_AGE, QUOTED_TEXT, SCENE_SUFFIX, TIME, TIME_POSTFIX,
                              _explicit_child_age, parse_duration, split_literal_quote, split_story)
from .schema import (MAX_CALLS, MAX_EXCLUDE_TERMS, MAX_TEXT, MINUTES_MAX, STANDARD_AGES, TOP_N_MAX, YEAR_CEIL,
                     YEAR_FLOOR, AgentStep, CatalogFilter, CatalogText, DiscussSelection, ExternalRating, OccasionStep,
                     PersonSearch, PlotDense, SceneDense, SceneExact, SongLyric, TitleLookup, ToneProfile)

# Признаки того, что в реплике речь о человеке; без них неопознанное «имя» (город, студия) отбрасывается.
_PERSON_CUE = re.compile(
    r"(?<!\w)(?:с|со|от|актер\w*|актрис\w*|режисс\w*|снят\w*|снял\w*|сыграл\w*|игра\w*|участи\w*|роль|роли|"
    r"главн\w*|звезд\w*|фильмограф\w*)(?!\w)")
_MOVIE = re.compile(r"\b(?:фильм(?:а|у|ом|е|ы|ов|ам|ами|ах)?|кино(?=\s+(?:про|о|об|где)\b))\b")
_SERIES = re.compile(r"\bсериал(?:а|у|ом|е|ы|ов|ам|ами|ах)?\b")
_KIDS = re.compile(r"\bдля\s+(?:детей|ребенка)\b")
# Восстановление требует положительного обязательного запроса. Область отрицания/пожелания
# продолжается до границы части фразы: «без фильмов для детей» не задаёт ни формат, ни возраст.
_CLAUSES = re.compile(r"[,.;:!?]|\b(?:но|зато|а)\b", re.I)
_NEGATION = re.compile(r"\b(?:не|без|кроме)\b")
_PREFERENCE = re.compile(r"\b(?:желательно|предпочтительно|лучше|скорее)\b")
_TOPIC = re.compile(r"\b(?:про|о|об)\b")
_RELEASE = re.compile(r"\b(?:вышедш\w*|выход\w*|выпущенн\w*|выпуск\w*|снят\w*)\b")
_YEAR_BOUND = re.compile(r"\b(?:после|позже|до|раньше)\s+(?:18|19|20|21)\d{2}\b")


def norm(text: str) -> str:
    """Регистр, ё→е, знаки препинания и пробелы — для сравнения дословности."""
    return " ".join(re.sub(r"[^\w]+", " ", str(text).lower().replace("ё", "е")).split())


def _literal_pattern(literal: str) -> Optional[re.Pattern]:
    words = [re.escape(word).replace("е", "[её]") for word in norm(literal).split()]
    return re.compile(r"\b" + r"[^\w]+".join(words) + r"\b", re.I) if words else None


def _catalog_frame(text: str, literals: Iterable[str] = ()) -> str:
    text, _ = split_literal_quote(text)
    text = QUOTED_TEXT.sub(" ", text)
    for literal in literals:
        if pattern := _literal_pattern(literal):
            text = pattern.sub(" ", text)
    ending = SCENE_SUFFIX.search(text)
    frame, _ = split_story(text)
    return f"{frame}. {ending[0]}" if ending else frame


def _requests(text: str, pattern: re.Pattern) -> bool:
    for clause in _CLAUSES.split(text):
        clause = norm(clause)
        for match in pattern.finditer(clause):
            prefix = clause[:match.start()]
            if not (_NEGATION.search(prefix) or _PREFERENCE.search(prefix)):
                return True
    return False


def _requested_kind(text: str) -> str | None:
    movie, series = _requests(text, _MOVIE), _requests(text, _SERIES)
    if movie == series:
        return None
    return "movie" if movie else "series"


def _year_bound_phrases(text: str, *, allow_topic: bool = False) -> set[str]:
    phrases = set()
    for clause in _CLAUSES.split(text):
        clause = norm(clause)
        if clause.startswith(("не хочу ", "не ищу ", "в каком фильме ", "в каком сериале ")):
            continue
        for match in _YEAR_BOUND.finditer(clause):
            prefix = clause[:match.start()]
            if _NEGATION.search(prefix) or _PREFERENCE.search(prefix):
                continue
            # Без маркера выпуска дата внутри темы может описывать время действия.
            # Даже «про полицейских после 2020» не доказывает год выпуска.
            topics = list(_TOPIC.finditer(prefix))
            if topics and not allow_topic and not _RELEASE.search(prefix[topics[-1].end():]):
                continue
            phrases.add(match[0])
    return phrases


def _duration_bounds(text: str) -> dict[bool, tuple[int, str]]:
    limits: dict[bool, tuple[int, str]] = {}
    for pattern in (TIME, TIME_POSTFIX, LONG_EVENING):
        for match in pattern.finditer(text):
            # Не делим саму длительность по точкам: «до 1 ч. 30 минут» — один предел.
            prefix = norm(_CLAUSES.split(text[:match.start()])[-1])
            if _NEGATION.search(prefix) or _PREFERENCE.search(prefix):
                continue
            source = match[0].strip()
            _, hard, soft = parse_duration(source)
            for duration in (hard, soft):
                if duration:
                    limit = duration.maximum if duration.inclusive else duration.maximum - 1
                    current = limits.get(duration.preferred)
                    if 1 <= limit <= MINUTES_MAX and (current is None or limit < current[0]):
                        limits[duration.preferred] = limit, source
    return limits


class PlanRejected(ValueError):
    """Ответ не разобрать как AgentStep. reason ∈ {'bad_json', 'schema'}."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


def parse_step(raw: str, *, include_intents: bool = False, occasions: bool = False) -> AgentStep:
    text = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise PlanRejected("bad_json", f"{type(exc).__name__}: {str(exc)[:120]}") from None
    if not isinstance(data, dict):
        raise PlanRejected("schema", "корень ответа не объект")
    calls = data.get("calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            if include_intents:
                call.setdefault("source", "")
            elif {"intent_ids", "derived"} & call.keys():
                raise PlanRejected("schema", "поля намерений вне режима намерений")
    try:
        return (OccasionStep if occasions else AgentStep).model_validate(data)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
        detail = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['type']}" for e in errors[:6])
        raise PlanRejected("schema", f"{len(errors)} ошибок: {detail}") from None


# --- справочники --------------------------------------------------------------------------------

class _Vocab:
    """Допустимые значения: точное совпадение без регистра/ё, затем единственное совпадение по основе (Комедия≈Комедии)."""

    def __init__(self, values: Iterable[str]):
        self.values = sorted({v for v in values if v})
        self._exact = {norm(v): v for v in self.values}
        stems: dict[str, set[str]] = {}
        for v in self.values:
            stems.setdefault(self._stem(v), set()).add(v)
        self._stems = stems

    @staticmethod
    def _stem(value: str) -> str:
        return norm(value).rstrip("аяиыеьйуюо")

    def __contains__(self, value: str) -> bool:
        return norm(value) in self._exact

    def match(self, value: str) -> Optional[str]:
        key = norm(value)
        if key in self._exact:
            return self._exact[key]
        stem = self._stem(value)
        found = self._stems.get(stem, ())
        return next(iter(found)) if len(found) == 1 and len(stem) >= 4 else None


class CatalogDictionary:
    """Справочники текущего каталога для проверки плана. Строится один раз."""

    def __init__(self, *, genres: Counter, tags: Counter, countries: Counter, categories: Counter, ages: set[int],
                 year_range: tuple[int, int], rating_range: tuple[float, float], uids: frozenset[str],
                 titles: frozenset[str], credit_index=None):
        self.genre_counts, self.tag_counts = genres, tags
        self.country_counts, self.category_counts = countries, categories
        self.genres = _Vocab(genres)
        self.tags = _Vocab(tags)
        self.countries = _Vocab(countries)
        self.categories = _Vocab(categories)
        self.ages = tuple(sorted(ages | set(STANDARD_AGES)))
        self.year_range = year_range
        self.rating_range = rating_range
        self.uids = uids
        self.titles = titles
        self.credit_index = credit_index

    @classmethod
    def from_items(cls, items: Iterable, credit_index=None) -> "CatalogDictionary":
        genres, tags, countries, categories = Counter(), Counter(), Counter(), Counter()
        ages: set[int] = set()
        years: list[int] = []
        ratings: list[float] = []
        uids, titles = set(), set()
        for item in items:
            uids.add(item.uid)
            titles.add(norm(item.title))
            genres.update(item.genres)
            tags.update(item.tags)
            categories.update(item.categories)
            if item.country:
                countries[item.country] += 1
            if item.age is not None:
                ages.add(item.age)
            years += [y for y in (item.year_from, item.year_to) if y]
            if item.rating is not None:
                ratings.append(item.rating)
        return cls(genres=genres, tags=tags, countries=countries, categories=categories, ages=ages,
                   year_range=(min(years), max(years)) if years else (YEAR_FLOOR, 2100),
                   rating_range=(min(ratings), max(ratings)) if ratings else (0.0, 10.0),
                   uids=frozenset(uids), titles=frozenset(titles), credit_index=credit_index)

    def hint(self) -> dict:
        """Справочники для промпта (`prompts.build_messages(dictionary_hint=...)`): самые частые значения первыми."""
        def ordered(counter: Counter) -> list[str]:
            return [v for v, _ in sorted(counter.items(), key=lambda p: (-p[1], p[0]))]
        return {"genres": ordered(self.genre_counts), "tags": ordered(self.tag_counts),
                "countries": ordered(self.country_counts), "categories": ordered(self.category_counts),
                "ages": list(self.ages), "year_range": list(self.year_range),
                "rating_range": [self.rating_range[0], self.rating_range[1]]}

    def resolve_person(self, name: str):
        """CreditResolution или None, если индекса кредитов нет."""
        return self.credit_index.resolve(name) if self.credit_index is not None else None


# --- результат ----------------------------------------------------------------------------------

@dataclass
class Dropped:
    call_id: str
    field: str            # имя поля или "*" — вызов отброшен целиком
    value: Any
    reason: str

    def to_dict(self) -> dict:
        return {"call_id": self.call_id, "field": self.field, "value": _jsonable(self.value), "reason": self.reason}


@dataclass
class ValidatedStep:
    step: AgentStep
    dropped: list[Dropped] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    usable: bool = True
    original: Optional[AgentStep] = None
    unresolved_people: list[str] = field(default_factory=list)
    occasions: tuple = ()
    contradictions: list[str] = field(default_factory=list)

    def to_trace(self) -> dict:
        return {
            "usable": self.usable,
            "action": self.step.action,
            "done": self.step.done,
            "clarification": self.step.clarification,
            "note": self.step.note,
            "calls": [c.model_dump(mode="json") for c in self.step.calls],
            "model_calls": [c.model_dump(mode="json") for c in self.original.calls] if self.original else None,
            "dropped": [d.to_dict() for d in self.dropped],
            "notes": list(self.notes),
            "unresolved_people": list(self.unresolved_people),
            "situation": self.step.situation,
            "topics": list(self.step.topics),
            "contradictions": list(self.contradictions),
        }


def _jsonable(value):
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        return str(value)


# --- проверка -----------------------------------------------------------------------------------

_LIST_FIELDS = {
    "genres_all": "genres", "genres_any": "genres", "genres_not": "genres",
    "tags_all": "tags", "tags_not": "tags",
    "countries_any": "countries", "countries_not": "countries",
    "categories_any": "categories",
}


class _Check:
    def __init__(self, step: AgentStep, query: str, history: Sequence[str], dictionary: CatalogDictionary,
                 selection_uids: Iterable[str], restore_fields: bool, occasions: tuple = ()):
        self.step, self.dictionary = step, dictionary
        self.query_n = norm(query)
        self.query = query
        self.utterances = (query, *history)
        self.frames = [_catalog_frame(text) for text in self.utterances]
        self.haystack = " ".join(filter(None, [self.query_n, *(norm(h) for h in history)]))
        self.selection = set(selection_uids)
        self.restore_fields = restore_fields
        self.occasions = occasions
        self.catalogue_query = clean_occasion_query(query, occasions)
        if occasions:
            self.frames[0] = _catalog_frame(self.catalogue_query)
        self.dropped: list[Dropped] = []
        self.notes: list[str] = []
        self.unresolved: list[str] = []
        self.situations: list[Any] = []        # вызовы, которыми обстановка зрителя попала в сюжетный поиск
        self.contradictions: list[str] = []

    def drop(self, call, field_name: str, value, reason: str) -> None:
        self.dropped.append(Dropped(call.id, field_name, value, reason))

    # общие

    def source_ok(self, call) -> bool:
        source = norm(call.source)
        if not source:
            if self.step.action in ("refine", "discuss"):
                return True
            self.drop(call, "source", call.source, "empty_source")
            return False
        # Модель иногда склеивает два фрагмента реплики многоточием: каждый кусок должен быть дословным.
        parts = [norm(part) for part in re.split(r"…|\.{2,}", call.source)]
        parts = [part for part in parts if part]
        if not parts or any(part not in self.haystack for part in parts):
            self.drop(call, "source", call.source, "source_not_in_utterance")
            return False
        return True

    def check_vocab(self, call, update: dict, name: str, values: list[str], vocab: _Vocab, kind: str) -> None:
        kept: list[str] = []
        for value in values:
            matched = vocab.match(value)
            if matched is None:
                other = next((n for n, v in (("genres", self.dictionary.genres), ("tags", self.dictionary.tags),
                                             ("countries", self.dictionary.countries),
                                             ("categories", self.dictionary.categories)) if n != kind and value in v), None)
                self.drop(call, name, value, f"wrong_field:{other}" if other else "not_in_catalog")
                continue
            if matched != value:
                self.notes.append(f"{call.id}.{name}: «{value}» приведено к «{matched}»")
            if matched not in kept:
                kept.append(matched)
        if kept != values:
            update[name] = kept

    def bounded(self, call, update: dict, name: str, value, low, high) -> bool:
        if value is None:
            return True
        if not (low <= value <= high):
            self.drop(call, name, value, "out_of_range")
            update[name] = None
            return False
        return True

    # инструменты

    def catalog_filter(self, call: CatalogFilter) -> Optional[CatalogFilter]:
        d, update = self.dictionary, {}
        for name, kind in _LIST_FIELDS.items():
            self.check_vocab(call, update, name, list(getattr(call, name)), getattr(d, kind), kind)
        year_high = YEAR_CEIL
        for name in ("year_min", "year_max"):
            self.bounded(call, update, name, getattr(call, name), YEAR_FLOOR, year_high)
        lo, hi = update.get("year_min", call.year_min), update.get("year_max", call.year_max)
        if lo is not None and hi is not None and lo > hi:
            self.drop(call, "year_min", lo, "year_min_gt_year_max")
            self.drop(call, "year_max", hi, "year_min_gt_year_max")
            update["year_min"] = update["year_max"] = None
        ranges = [r for r in call.excluded_year_ranges if YEAR_FLOOR <= r[0] <= r[1] <= year_high]
        for r in call.excluded_year_ranges:
            if r not in ranges:
                self.drop(call, "excluded_year_ranges", list(r), "out_of_range")
        if ranges != list(call.excluded_year_ranges):
            update["excluded_year_ranges"] = ranges
        if call.age_max is not None and call.age_max not in d.ages:
            self.drop(call, "age_max", call.age_max, "out_of_range")
            update["age_max"] = None
        for name in ("rating_min", "rating_max"):
            self.bounded(call, update, name, getattr(call, name), 0, 10)
        lo, hi = update.get("rating_min", call.rating_min), update.get("rating_max", call.rating_max)
        if lo is not None and hi is not None and lo > hi:
            self.drop(call, "rating_min", lo, "rating_min_gt_rating_max")
            self.drop(call, "rating_max", hi, "rating_min_gt_rating_max")
            update["rating_min"] = update["rating_max"] = None
        for name in ("min_minutes", "max_minutes"):
            self.bounded(call, update, name, getattr(call, name), 1, MINUTES_MAX)
        lo, hi = update.get("min_minutes", call.min_minutes), update.get("max_minutes", call.max_minutes)
        if lo is not None and hi is not None and lo > hi:
            self.drop(call, "min_minutes", lo, "minutes_min_gt_max")
            self.drop(call, "max_minutes", hi, "minutes_min_gt_max")
            update["min_minutes"] = update["max_minutes"] = None
        self.bounded(call, update, "top_n", call.top_n, 1, TOP_N_MAX)
        if self.restore_fields:
            self.infer_kinds(call, update)
        result = call.model_copy(update=update)
        if self.occasions and result.required and result.source:
            result = self.check_occasion_filter(result)
        constrained = any((result.kinds, result.categories_any, result.genres_all, result.genres_any, result.genres_not,
                           result.tags_all, result.tags_not, result.countries_any, result.countries_not,
                           result.excluded_year_ranges)) or any(
            getattr(result, n) is not None for n in ("year_min", "year_max", "age_max", "rating_min", "rating_max",
                                                     "min_minutes", "max_minutes", "sort", "top_n"))
        if not constrained:
            self.drop(call, "*", call.model_dump(mode="json", exclude={"id", "source", "tool"}), "empty_after_validation")
            return None
        if self.restore_fields and call.required and call.year_min is None and call.year_max is None:
            result = self.restore_year_bound(result)
        if call.required and result != call and any(x.call_id == call.id and x.field != "source" for x in self.dropped):
            self.notes.append(f"{call.id}: жёсткое условие ослаблено после отбрасывания полей, см. dropped")
        return result

    def check_occasion_filter(self, call: CatalogFilter) -> CatalogFilter:
        from .intents import Intent, format_values, grounded_text, numeric_fields

        source = _catalog_frame(clean_tool_query(call.source, self.query, self.occasions))
        if any(match.id == "with_kids" for match in self.occasions):
            source = OCCASION_CHILD_AGE.sub(_explicit_child_age, source)
        parsed = parse_query(source)
        constraints = parsed.constraints
        kinds, categories = format_values(source)
        if norm(source) == "советское":
            kinds.add("movie")
        allowed = {"kinds": kinds, "categories_any": categories,
                   "genres_all": constraints.genres_all | constraints.genres_any,
                   "genres_any": constraints.genres_all | constraints.genres_any,
                   "excluded_year_ranges": constraints.year_ranges_not}
        allowed.update((field, getattr(constraints, field)) for field in _LIST_FIELDS if field not in allowed)
        update = {}
        for field, names in allowed.items():
            kept = []
            for name in getattr(call, field):
                literal = field in _LIST_FIELDS and grounded_text(name, source, flex=True)
                if name in names or literal:
                    kept.append(name)
                else:
                    self.drop(call, field, name, "occasion_derived_condition")
            update[field] = kept
        _, hard_duration, soft_duration = parse_duration(source)
        duration = (numeric_fields(Intent(id="duration", kind="duration", source=source, value=source))
                    if source and (hard_duration or not soft_duration) else {})
        values = {**{field: getattr(constraints, field) for field in
                     ("year_min", "year_max", "age_max", "rating_min", "rating_max", "sort")},
                  "top_n": parsed.top_n, "min_minutes": None, "max_minutes": None, **duration}
        for field, expected in values.items():
            if (value := getattr(call, field)) is not None and value != expected:
                self.drop(call, field, value, "occasion_derived_condition")
                update[field] = None
        return call.model_copy(update=update)

    def infer_kinds(self, call: CatalogFilter, update: dict) -> None:
        """Согласованность ответа модели: жёсткий фильтр, чей собственный `source` называет формат, обязан его нести.
        Модель цитирует «французские фильмы», но оставляет `kinds` пустым — тогда выдача содержит сериалы.
        Правило смотрит только на фрагмент, который модель назвала основанием этого вызова; «фильм или сериал»
        и «не фильм» формат не задают."""
        if not call.required or call.kinds or call.categories_any:
            return
        source = clean_tool_query(call.source, self.query, self.occasions)
        kind = _requested_kind(_catalog_frame(source))
        if kind and any(kind == _requested_kind(frame) for frame in self.frames):
            update["kinds"] = [kind]
            self.notes.append(f"{call.id}.kinds: «{kind}» выведено из основания «{call.source}»")

    def restore_year_bound(self, call: CatalogFilter) -> CatalogFilter:
        """Восстанавливает границу выпуска при явном основании в текущей реплике и вызове."""
        if bound := self.grounded_year_bound(call.source):
            field, value = bound
            self.notes.append(f"{call.id}.{field}: восстановлена явная граница {value}")
            return call.model_copy(update={field: value})
        return call

    def grounded_year_bound(self, source: str, *, proposed: bool = False) -> tuple[str, int] | None:
        source_frame = _catalog_frame(clean_tool_query(source, self.query, self.occasions))
        uttered = _year_bound_phrases(self.frames[0])
        # Составное основание могло опустить тему между форматом и годом. При уже
        # предложенной моделью границе сохраняем её только с прямой привязкой к формату
        # в основании; пропущенное поле по такой неоднозначной реплике не восстанавливаем.
        if not uttered and proposed and _requested_kind(source_frame):
            uttered = _year_bound_phrases(self.frames[0], allow_topic=True)
        if len(uttered) != 1 or not uttered <= _year_bound_phrases(source_frame):
            return None
        phrase, = uttered
        constraints = parse_query(phrase).constraints
        for field in ("year_min", "year_max"):
            value = getattr(constraints, field)
            if value is not None and YEAR_FLOOR <= value <= YEAR_CEIL:
                return field, value
        return None

    def year_bound_from_dropped_call(self) -> dict:
        rejected = {(drop.call_id, drop.value) for drop in self.dropped
                    if drop.field == "source" and drop.reason == "source_not_in_utterance"}
        if not rejected:
            return {}
        for call in self.step.calls:
            if not isinstance(call, CatalogFilter) or not call.required or (call.id, call.source) not in rejected:
                continue
            if bound := self.grounded_year_bound(call.source, proposed=True):
                field, value = bound
                if getattr(call, field) == value:
                    return {field: value}
        return {}

    def restore_catalog_fields(self, calls: list) -> list[CatalogFilter]:
        """Восстанавливает явные условия из реплики при пропуске поля в пригодном плане."""
        if (not calls and not self.occasions) or self.step.action not in ("new_search", "refine"):
            return []
        literals = [call.title for call in calls if isinstance(call, TitleLookup)]
        literals.extend(call.quote for call in calls if isinstance(call, (SceneExact, SongLyric)))
        text = _catalog_frame(self.catalogue_query, literals)
        filters = [c for c in calls if isinstance(c, CatalogFilter)]
        hard = [c for c in filters if c.required]
        soft = [c for c in filters if not c.required]
        args = {}
        if not any(c.kinds or c.categories_any for c in hard) and (kind := _requested_kind(text)):
            args["kinds"] = [kind]
        if all(c.year_min is None and c.year_max is None for c in hard):
            args.update(self.year_bound_from_dropped_call())
        if _requests(text, _KIDS) and all(c.age_max is None for c in hard):
            age = parse_query(text).constraints.age_max
            if age is not None:
                args["age_max"] = age
        limits = _duration_bounds(text)
        if False in limits and all(c.max_minutes is None for c in hard):
            limit, _ = limits[False]
            if all(c.min_minutes is None or c.min_minutes <= limit for c in hard):
                args["max_minutes"] = limit
        recovered = [CatalogFilter(id="", source=self.query, **args)] if args else []
        if True in limits and all(c.max_minutes is None for c in soft):
            limit, source = limits[True]
            recovered.append(CatalogFilter(id="", source=source, required=False, max_minutes=limit))
        if recovered:
            self.notes.extend("catalog_filter: восстановлены " + ", ".join(sorted(call.model_fields_set - {"id", "source", "required"}))
                              for call in recovered)
        return recovered

    def title_lookup(self, call: TitleLookup) -> Optional[TitleLookup]:
        title = call.title.strip()
        if not title or len(title) > MAX_TEXT:
            self.drop(call, "title", call.title, "empty_query" if not title else "out_of_range")
            return None
        update = {"title": title}
        self.bounded(call, update, "year", call.year, YEAR_FLOOR, YEAR_CEIL)
        key = norm(title)
        if key and not any(key in t for t in self.dictionary.titles):
            self.notes.append(f"{call.id}: тайтла «{title}» нет в каталоге (поиск вернёт «не найдено»)")
        return call.model_copy(update=update)

    def person_search(self, call: PersonSearch) -> Optional[PersonSearch]:
        name = call.name.strip()
        if not name or len(name) > 120:
            self.drop(call, "name", call.name, "empty_query")
            return None
        d = self.dictionary
        key = norm(name)
        for vocab in (d.genres, d.tags, d.countries, d.categories):
            if key in vocab:
                self.drop(call, "*", name, "name_is_catalog_value")
                return None
        resolution = d.resolve_person(name)
        if resolution is not None and (resolution.matches or resolution.ambiguous):
            found = [m.name for m in (*resolution.matches, *resolution.ambiguous)]
            self.notes.append(f"{call.id}: «{name}» → {', '.join(found)}" + (" (неоднозначно)" if resolution.ambiguous and not resolution.matches else ""))
        else:
            cue_text = norm(call.source) or self.query_n
            if d.credit_index is not None and not _PERSON_CUE.search(cue_text):
                self.drop(call, "*", name, "person_without_cue")
                return None
            self.unresolved.append(name)
            self.notes.append(f"{call.id}: «{name}» не найден среди актёров и режиссёров каталога")
        return call.model_copy(update={"name": name})

    def text_call(self, call):
        query = call.query.strip()
        terms: list[str] = []
        for term in call.exclude_terms:
            term = term.strip()
            if term and norm(term) not in {norm(t) for t in terms}:
                terms.append(term)
        if len(terms) > MAX_EXCLUDE_TERMS:
            for term in terms[MAX_EXCLUDE_TERMS:]:
                self.drop(call, "exclude_terms", term, "over_limit")
            terms = terms[:MAX_EXCLUDE_TERMS]
        if not query and not terms:
            self.drop(call, "*", call.query, "empty_query")
            return None
        if len(query) > MAX_TEXT:
            self.drop(call, "query", query[:80] + "…", "out_of_range")
            query = query[:MAX_TEXT]
        return call.model_copy(update={"query": query, "exclude_terms": terms})

    def scene_exact(self, call: SceneExact) -> Optional[SceneExact]:
        quote = norm(call.quote)
        if not quote:
            self.drop(call, "*", call.quote, "empty_query")
            return None
        if quote not in self.haystack:
            self.drop(call, "*", call.quote, "quote_not_in_utterance")
            return None
        return call

    def song_lyric(self, call: SongLyric) -> Optional[SongLyric]:
        quote = norm(call.quote)
        if not quote:
            self.drop(call, "*", call.quote, "empty_query")
            return None
        if quote not in self.haystack:
            self.drop(call, "*", call.quote, "quote_not_in_utterance")
            return None
        return call

    def scene_dense(self, call: SceneDense) -> Optional[SceneDense]:
        text = call.description.strip()
        if not text:
            self.drop(call, "*", call.description, "empty_query")
            return None
        if len(text) > MAX_TEXT:
            self.drop(call, "description", text[:80] + "…", "out_of_range")
        return call.model_copy(update={"description": text[:MAX_TEXT]})

    def tone_profile(self, call: ToneProfile) -> Optional[ToneProfile]:
        from ..arc_search import ARC_FIELDS, arc_matches, arcs_enabled, extract_arc

        remainder, grounded = extract_arc(call.source) if arcs_enabled() else (call.source, {})
        if grounded:
            evidence = {(field, value) for text in self.utterances for field, value, match in arc_matches(text)
                        if norm(match.group()) in norm(call.source)}
            grounded = {field: value for field, value in grounded.items() if (field, value) in evidence}
        update = {"situation": call.situation.strip()[:MAX_TEXT]}
        for field in ARC_FIELDS:
            requested = getattr(call, field)
            expected = grounded.get(field)
            if requested is not None and requested != expected:
                self.drop(call, field, requested, "ungrounded_arc_preference")
            update[field] = expected
        if grounded and not remainder:
            update.update(tone=None, excluded=False, situation="")
        if update.get("tone", call.tone) is None and not grounded:
            self.drop(call, "tone", None, "missing_tone_or_arc")
            return None
        return call.model_copy(update=update)

    def external_rating(self, call: ExternalRating) -> Optional[ExternalRating]:
        update = {}
        self.bounded(call, update, "min_percent", call.min_percent, 0, 100)
        return call.model_copy(update=update)

    def discuss_selection(self, call: DiscussSelection) -> Optional[DiscussSelection]:
        if not self.selection:
            self.drop(call, "*", call.uids, "no_open_selection")
            return None
        uids = [u for u in dict.fromkeys(call.uids) if u in self.selection]
        for uid in call.uids:
            if uid not in self.selection:
                self.drop(call, "uids", uid, "unknown_uid")
        if call.uids and not uids:
            self.drop(call, "*", list(call.uids), "unknown_uid")
            return None
        question = call.question.strip()
        if not question:
            question = self.query.strip()
            self.notes.append(f"{call.id}: пустой question заменён репликой")
        return call.model_copy(update={"uids": uids, "question": question})

    def run(self, call):
        if not self.source_ok(call):
            self.drop(call, "*", call.source, "source_not_in_utterance" if norm(call.source) else "empty_source")
            return None
        return getattr(self, "text_call" if isinstance(call, (CatalogText, PlotDense)) else call.tool)(call)


OPEN_TONE_ORDER = ("cozy", "funny", "tense")
TEXT_TOOLS = ("catalog_text", "plot_dense", "scene_dense")


def _inside(part: str, whole: str) -> bool:
    return bool(part) and part in whole


def _overlap(a: str, b: str) -> bool:
    return _inside(a, b) or _inside(b, a)


def check_markup(check: _Check, step: AgentStep, calls: list) -> tuple[AgentStep, list]:
    """Согласованность разметки модели: `situation` и `topics` против вызовов. Возвращает очищенные поля и вызовы."""
    situation = norm(step.situation)
    if situation and situation not in check.haystack:
        check.dropped.append(Dropped("-", "situation", step.situation, "source_not_in_utterance"))
        step, situation = step.model_copy(update={"situation": ""}), ""
    topics = []
    for topic in step.topics:
        if norm(topic) and norm(topic) in check.haystack:
            topics.append(topic.strip())
        else:
            check.dropped.append(Dropped("-", "topics", topic, "source_not_in_utterance"))
    topics = list(dict.fromkeys(topics))
    step = step.model_copy(update={"topics": topics})
    if step.action not in ("new_search", "refine"):
        return step, calls
    topics_n = [norm(t) for t in topics]
    situation_pattern = (_literal_pattern(situation)
                         if topics and not any(_overlap(situation, t) for t in topics_n) else None)
    kept = []
    for call in calls:
        source = norm(call.source)
        in_situation = bool(situation) and _inside(source, situation) and not any(_overlap(source, t) for t in topics_n)
        if call.tool in TEXT_TOOLS and in_situation:
            check.drop(call, "*", call.source, "situation_as_plot")
            check.situations.append(call)
            check.contradictions.append(
                f"{call.id}: основание «{call.source}» — обстановка зрителя (situation), а не сюжет; сюжетные "
                "инструменты по ней не ищут")
            continue
        if call.tool == "scene_dense" and any(_overlap(source, t) for t in topics_n):
            check.drop(call, "*", call.source, "topic_as_scene")
            check.contradictions.append(
                f"{call.id}: «{call.source}» названо темой фильма, а scene_dense ищет запомнившуюся сцену; тему ищут "
                "catalog_text и plot_dense")
            continue
        if isinstance(call, (CatalogText, PlotDense)) and situation_pattern and situation_pattern.search(call.source):
            covered_topics = [topic for topic, topic_n in zip(topics, topics_n) if _overlap(source, topic_n)]
            if covered_topics:
                cleaned, removed = situation_pattern.subn(" ", call.query)
                if removed:
                    query = " ".join(cleaned.split()).strip(" ,.;:!?—–-") or " и ".join(covered_topics)
                    call = call.model_copy(update={"query": query[:MAX_TEXT]})
                    check.notes.append(f"{call.id}: обстановка зрителя исключена из запроса по сюжету")
        kept.append(call)
    for call in kept:
        merged = [t for t, tn in zip(topics, topics_n) if _overlap(norm(call.source), tn)]
        if call.tool == "catalog_text" and call.query.strip() and len(merged) > 1:
            check.contradictions.append(
                f"{call.id}: catalog_text требует все слова сразу, а в его основании несколько тем "
                f"({'; '.join(merged)}); для каждой темы нужен отдельный catalog_text с основанием из одной темы")
    return step, kept


def open_situation_calls(check: _Check, calls: list) -> list:
    """Остались только обстановка зрителя и ни одного поиска: три настроения (правило открытой ситуации)."""
    if not check.situations:
        return []
    if any(c.tool not in ("catalog_filter", "external_rating", "discuss_selection") for c in calls):
        return []
    source = check.situations[0].source.strip()
    check.notes.append("в плане осталась только обстановка зрителя: три настроения")
    return [ToneProfile(id=f"s{n}", source=source, tone=tone, situation=source[:MAX_TEXT])
            for n, tone in enumerate(OPEN_TONE_ORDER, 1)]


def validate_step(step: AgentStep, query: str, dictionary: CatalogDictionary, *,
                  selection_uids: Iterable[str] = (), history: Sequence[str] = (),
                  restore_fields: bool = True, occasions: bool = False) -> ValidatedStep:
    original = step
    matches = ()
    notes = []
    if occasions:
        from .occasion_plan import prepare_occasions

        selection_uids = tuple(selection_uids)
        prepared = prepare_occasions(step, query, has_previous_selection=bool(selection_uids))
        step, matches, notes = prepared.step, prepared.matches, prepared.notes
    check = _Check(step, query, history, dictionary, selection_uids, restore_fields, matches)
    check.notes.extend(notes)
    calls, seen = [], set()
    for call in step.calls:
        result = check.run(call)
        if result is None:
            continue
        key = json.dumps(result.model_dump(mode="json", exclude={"id", "source"}), sort_keys=True, ensure_ascii=False)
        if key in seen:
            check.drop(result, "*", result.model_dump(mode="json", exclude={"id", "source", "tool"}), "duplicate")
            continue
        seen.add(key)
        calls.append(result)
    step, calls = check_markup(check, step, calls)
    calls = [*calls, *open_situation_calls(check, calls)]
    for extra in calls[MAX_CALLS:]:
        check.drop(extra, "*", extra.tool, "over_limit")
    calls = calls[:MAX_CALLS]
    recovered = check.restore_catalog_fields(calls) if restore_fields else []
    if recovered:
        # Восстановленные жёсткие условия важнее хвоста плана, но лимит вызовов остаётся прежним.
        keep = max(0, MAX_CALLS - len(recovered))
        for extra in calls[keep:]:
            check.drop(extra, "*", extra.tool, "over_limit")
        calls = [*calls[:keep], *recovered]
    used: set[str] = set()
    for index, call in enumerate(calls):
        if call.id in used or not call.id:
            new_id = next(f"c{n}" for n in range(index + 1, index + 100) if f"c{n}" not in used)
            check.notes.append(f"id вызова {call.id!r} заменён на {new_id}")
            calls[index] = call = call.model_copy(update={"id": new_id})
        used.add(call.id)
    result_step = step.model_copy(update={"calls": calls})
    if step.action in ("new_search", "refine"):
        plot_sources = [norm(c.source) for c in calls if isinstance(c, (CatalogText, PlotDense)) and c.query]
        for topic in step.topics:
            topic_n = norm(topic)
            if not any(_overlap(source, topic_n) for source in plot_sources):
                check.contradictions.append(f"тема «{topic}» не найдена ни одним вызовом; добавь для неё поисковые вызовы")
        usable = bool(calls or matches)
    elif step.action == "discuss":
        usable = any(c.tool == "discuss_selection" for c in calls)
    elif step.action == "clarify":
        usable = bool(step.clarification.strip())
    else:
        usable = True
    if not usable:
        check.notes.append(f"после проверки не осталось применимых вызовов для action={step.action}")
    return ValidatedStep(step=result_step, dropped=check.dropped, notes=check.notes, usable=usable,
                         original=original, unresolved_people=check.unresolved, occasions=matches,
                         contradictions=check.contradictions)
