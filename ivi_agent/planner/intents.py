"""Проверяемые намерения зрителя до выбора инструментов."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError

from ..data import TAG_VALUES
from ..discussion import _NUMBERED_PAIR, _ORDINAL, _PAIR, discussion_kind
from ..query import _COUNTRY_SPECS, parse_query
from ..session_search import QUOTED_TEXT, parse_duration, split_story
from ..text import normalize_numbers, stem_word
from ..viewer_intent import detect_viewer_intent

DialogAct = Literal["new_search", "refine", "discuss", "clarify", "out_of_scope"]
IntentKind = Literal[
    "format", "genre", "country", "tag", "year", "age", "rating_ivi", "duration", "sort", "title", "person",
    "plot_topic", "scene_quote", "scene_memory", "tone", "situation", "external_rating", "discuss", "other_requirement",
]
IntentValue = str | StrictInt | StrictFloat
MAX_INTENTS = 12
MAX_SOURCE = 200
MAX_VALUE = 120

INTENT_TOOLS: dict[str, tuple[str, ...]] = {
    "format": ("catalog_filter",), "genre": ("catalog_filter",), "country": ("catalog_filter",),
    "tag": ("catalog_filter",), "year": ("catalog_filter",), "age": ("catalog_filter",),
    "rating_ivi": ("catalog_filter",), "duration": ("catalog_filter",), "sort": ("catalog_filter",),
    "title": ("title_lookup",), "person": ("person_search",), "plot_topic": ("catalog_text", "plot_dense"),
    "scene_quote": ("scene_exact", "song_lyric"), "scene_memory": ("scene_dense",), "tone": ("tone_profile",),
    "situation": ("tone_profile",), "external_rating": ("external_rating",), "discuss": ("discuss_selection",),
    "other_requirement": (),
}

_WORDS = re.compile(r"\w+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_PREFERENCE = re.compile(r"\b(?:желательно|предпочтительно|лучше|по возможности|если можно)\b")
_NEGATION = re.compile(r"\b(?:без|кроме|ни|исключ\w*|убери\w*|не(?: про| хочу)?)\b")
_NON_EXCLUSION = re.compile(r"\bне\s+(?:выше|ниже|более|больше|меньше|дольше|длиннее|раньше|позже|ранее|старше|на)\b")
_COVERAGE_MARKERS = {"не", "без", "ни", "до", "после", "от", "только", "кроме", "желательно", "предпочтительно"}
_CATALOG_KINDS = {"format", "genre", "country", "tag", "year", "age", "rating_ivi", "duration", "sort", "person"}
_WORD_POLARITY_KINDS = {"format", "genre", "country", "tag", "person", "title", "plot_topic", "tone", "other_requirement"}
_NUMERIC_KINDS = {"year", "age", "rating_ivi", "duration", "sort", "external_rating"}
_RUNTIME_MIN = re.compile(r"\b(?:от|не менее|не короче)\s+(\d{1,3})\s*(мин\w*|ч\w*)\b", re.I)
_RT_PERCENT = re.compile(r"\b(\d{1,3})\s*%")
_MOVIE_WORDS = {"кино", "кинцо", "кинца", "кинцу", "кинце", "кинчик", "кинчика", "кинчику", "киношку", "киношка"}
_UNSUPPORTED = (
    (re.compile(r"\b(?:без|нет|никакого)\s+(?:насили\w*|кров\w*|жестокост\w*|мат\w*|спойлер\w*)\b", re.I),
     "В доступных данных нельзя проверить это ограничение по содержанию."),
    (re.compile(r"\b(?:до|больше|меньше|от|ровно|не более)\s+\d+\s+(?:сери[йия]|сезон\w*|эпизод\w*)\b", re.I),
     "В доступных данных нельзя проверить это число серий, сезонов или эпизодов."),
    (re.compile(r"\b(?:режисс[её]р\w*|снял[аи]?|снят[оы]?)\b", re.I),
     "В доступных данных нельзя проверить условие о режиссёре."),
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Intent(_Strict):
    id: str = Field(description="Короткий идентификатор намерения, например i1")
    kind: IntentKind
    source: str = Field(description="Один непрерывный дословный фрагмент реплики либо истории")
    value: IntentValue = Field(description="Слова зрителя или число, которое следует из source")
    polarity: Literal["include", "exclude"] = "include"
    strength: Literal["must", "prefer"] = "must"
    subject: Literal["viewer", "character_quote"] = "viewer"
    scope: Literal["whole", "beginning", "middle", "ending"] = "whole"
    relation: Literal["new", "add", "replace", "cancel", "keep"] = "new"
    target: str | None = None


class Alternative(_Strict):
    intent: str
    reading: str


class Clarification(_Strict):
    reason: Literal["missing_target", "conflict", "ambiguous_person"]
    question: str = ""


class IntentFrame(_Strict):
    dialog_act: DialogAct
    intents: list[Intent] = Field(default_factory=list)
    alternatives: list[Alternative] = Field(default_factory=list)
    clarify: Clarification | None = None
    refers_to: list[StrictInt] = Field(default_factory=list, description="Номера карточек подборки с единицы")


class IntentRejected(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class IntentDrop:
    id: str
    reason: str


@dataclass(frozen=True)
class ValidatedFrame:
    dialog_act: DialogAct
    intents: tuple[Intent, ...] = ()
    dropped: tuple[IntentDrop, ...] = ()
    notes: tuple[str, ...] = ()
    uncovered: tuple[str, ...] = ()
    clarify: Clarification | None = None
    refers_to: tuple[int, ...] = ()
    removed: tuple[Intent, ...] = ()
    alternatives: tuple[Alternative, ...] = ()

    def to_trace(self) -> dict:
        return {"dialog_act": self.dialog_act, "intents": [i.model_dump(mode="json") for i in self.intents],
                "dropped": [vars(drop) for drop in self.dropped], "notes": list(self.notes),
                "uncovered": list(self.uncovered), "clarify": self.clarify.model_dump() if self.clarify else None,
                "refers_to": list(self.refers_to), "removed": [i.model_dump(mode="json") for i in self.removed],
                "alternatives": [alternative.model_dump() for alternative in self.alternatives]}

    def public(self) -> list[dict]:
        result = []
        for intent in self.intents:
            item = intent.model_dump(include={"kind", "polarity", "strength", "value", "source"})
            if intent.kind == "other_requirement":
                item["reason"] = _unsupported_reason(intent) or "В доступных данных нельзя проверить это условие."
            result.append(item)
        return result


def intent_schema() -> dict:
    return IntentFrame.model_json_schema()


def parse_frame(content: str) -> IntentFrame:
    text = content.strip()
    if fence := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S):
        text = fence[1]
    try:
        value = json.loads(text)
    except ValueError:
        raise IntentRejected("bad_json") from None
    try:
        return IntentFrame.model_validate(value)
    except ValidationError:
        raise IntentRejected("schema") from None


def _words(text: str) -> list[str]:
    return _WORDS.findall(text.lower().replace("ё", "е"))


def grounded_text(value: str, source: str, *, flex: bool = False) -> bool:
    expected, actual = _words(value), _words(source)
    if not expected or len(expected) > len(actual):
        return False
    width = len(expected)
    for i in range(len(actual) - width + 1):
        chunk = actual[i:i + width]
        if expected == chunk:
            return True
        if flex and all(a == b or stem_word(a) == stem_word(b)
                        or (min(len(a), len(b)) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.83)
                        for a, b in zip(expected, chunk)):
            return True
    return False


def _matches(source: str, text: str) -> list[tuple[int, int]]:
    expected = _words(source)
    words = list(_WORDS.finditer(text))
    actual = [match[0].lower().replace("ё", "е") for match in words]
    width = len(expected)
    return [(words[i].start(), words[i + width - 1].end()) for i in range(len(words) - width + 1)
            if width and actual[i:i + width] == expected]


def _unsupported_reason(intent: Intent) -> str | None:
    for pattern, reason in _UNSUPPORTED:
        if pattern.search(intent.source):
            return reason
    return None


def canonical_country_typo(value: str, candidates: set[str] | None = None) -> str | None:
    text = " ".join(_words(value))
    if len(text) < 7 or " " in text:
        return None
    found = set()
    for country, (adjectives, _) in _COUNTRY_SPECS.items():
        if candidates is not None and country not in candidates:
            continue
        for variant in adjectives:
            prefix = variant.split("*")[0].removeprefix("=")
            if (len(prefix) >= 5 and abs(len(prefix) - len(text)) <= 4
                    and SequenceMatcher(None, prefix, text[:len(prefix)]).ratio() >= 0.85):
                found.add(country)
    return next(iter(found)) if len(found) == 1 else None


def format_values(text: str) -> tuple[set[str], set[str]]:
    code = " ".join(_words(text))
    if code in {"movie", "series"}:
        return {code}, set()
    catalog = parse_query(text).constraints
    kinds = set(catalog.kinds)
    # «полнометражную», «полнометражный» задают формат фильма, а не только метку каталога.
    feature = "Полнометражные" in catalog.tags_all
    if not kinds and not catalog.categories_any and (feature or _MOVIE_WORDS.intersection(_words(text))):
        kinds.add("movie")
    return kinds, catalog.categories_any


def numeric_fields(intent: Intent) -> dict:
    """Безопасные каталожные значения по дословной формулировке."""
    source = normalize_numbers(intent.source)       # «восемьдесят восемь минут», «после 2020-го»
    if intent.kind == "duration":
        _, hard, soft = parse_duration(source)
        duration = soft if intent.strength == "prefer" and soft else hard or soft
        if duration and (not duration.approximate or intent.strength == "prefer"):
            limit = duration.maximum if duration.inclusive else duration.maximum - 1
            if 1 <= limit <= 600:
                return {"max_minutes": limit}
        if match := _RUNTIME_MIN.search(source):
            minutes = int(match[1]) * (60 if match[2].lower().startswith("ч") else 1)
            if 1 <= minutes <= 600:
                return {"min_minutes": minutes}
        return {}
    if intent.kind == "external_rating":
        if match := _RT_PERCENT.search(source):
            percent = int(match[1])
            if 0 <= percent <= 100 and not re.search(r"\b(?:ниже|меньше|не выше|не более|до)\s+\d+", source, re.I):
                return {"min_percent": percent}
        return {}
    if intent.kind not in _NUMERIC_KINDS:
        return {}
    if intent.kind == "rating_ivi" and not re.search(r"рейтинг|оценк", source, re.I):
        source = f"рейтинг {source}"
    parsed = parse_query(source)
    if intent.kind == "sort":
        if parsed.top_n is not None and 1 <= parsed.top_n <= 50:
            return {"top_n": parsed.top_n}
        return {"sort": parsed.constraints.sort} if parsed.constraints.sort else {}
    values = parsed.constraints
    if intent.kind == "year" and intent.polarity == "exclude":
        ranges = sorted((lo, hi) for lo, hi in values.year_ranges_not if 1880 <= lo <= hi <= 2100)
        return {"excluded_year_ranges": ranges} if ranges else {}
    keys, lo, hi = {"year": (("year_min", "year_max"), 1880, 2100), "age": (("age_max",), 0, 18),
                    "rating_ivi": (("rating_min", "rating_max"), 0, 10)}[intent.kind]
    return {key: value for key in keys if (value := getattr(values, key)) is not None and lo <= value <= hi}


def grounded_arc_fields(intent: Intent) -> dict[str, str]:
    from ..arc_search import arc_matches, arcs_enabled

    if intent.kind != "tone" or not isinstance(intent.value, str) or not arcs_enabled():
        return {}
    return {field: value for field, value, span in arc_matches(intent.source)
            if (intent.value == value or (value == "not_heavy" and intent.value in {"dark", "heavy"})
                or grounded_text(intent.value, span.group(), flex=True))}


def _number_grounded(intent: Intent) -> bool:
    number = intent.value
    if isinstance(number, str):
        if grounded_text(number, intent.source, flex=True):
            return True
        if intent.kind == "tone":
            return number in {preference.tone for preference in detect_viewer_intent(intent.source).preferences}
        if intent.kind == "format":
            kinds, categories = format_values(intent.source)
            target_kinds, target_categories = format_values(number)
            return bool(kinds & target_kinds or categories & target_categories)
        if intent.kind in ("genre", "country", "tag"):
            catalog = parse_query(intent.source).constraints
            names = {"genre": catalog.genres_all | catalog.genres_any | catalog.genres_not,
                     "country": catalog.countries_any | catalog.countries_not,
                     "tag": catalog.tags_all | catalog.tags_not}[intent.kind]
            if intent.kind == "country" and not names:
                names = {canonical_country_typo(intent.source)} - {None}
            return any(_words(number) == _words(name) for name in names)
        return False
    if intent.kind not in _NUMERIC_KINDS:
        return False
    stated = {float(match[0].replace(",", ".")) for match in _NUMBER.finditer(normalize_numbers(intent.source))}
    derived = {value for value in numeric_fields(intent).values() if type(value) in (int, float)}
    return number in stated or number in derived


def _scoped_words(intent: Intent, query: str, outside: Sequence[tuple[int, int]]) -> str:
    scoped = _words(intent.source)
    if outside:
        start, end = outside[0]
        matches = _matches(str(intent.value), query[start:end])
        if matches and intent.kind not in _NUMERIC_KINDS:
            pos, stop = matches[0]
            start, end = start + pos, start + stop
            scoped = _words(query[start:end])
        preceding = " ".join(_words(re.split(r"[,.;:!?]", query[:start])[-1])[-4:])
        # Те же отрицательные слова, что и в _NEGATION: «исключи военный жанр», «не из США».
        # «не добавляй детективы», «не предлагайте ужасы»: между «не» и значением может стоять повелительный глагол.
        if re.search(r"\b(?:не|без|ни|кроме|исключ\w*|убери\w*|желательно|предпочтительно|лучше)"
                     r"(?:\s+(?:не|хочу|про|от|до|из|фильм|кино|\w+(?:ай|яй|ей|уй)(?:те)?))*$", preceding):
            scoped = [*_words(preceding), *scoped]
    return " ".join(scoped)


def _discuss_positions(query: str, suggested: Sequence[int], selection_size: int | None) -> tuple[int, ...]:
    text = " ".join(_words(query))
    ranks = tuple(dict.fromkeys(1 if word.startswith("перв") else 2 if word.startswith("втор") else 3
                                for word in _ORDINAL.findall(text)))
    if match := _NUMBERED_PAIR.search(text):
        ranks = tuple(dict.fromkeys(map(int, match.groups())))
    elif not ranks and _PAIR.search(text):
        ranks = (1, 2)
    if not ranks:
        stated = {int(word) for word in _words(query) if word.isdigit() and len(word) <= 2}
        ranks = tuple(dict.fromkeys(pos for pos in suggested if pos in stated))
    return tuple(pos for pos in ranks if 1 <= pos <= (selection_size if selection_size is not None else 50))


def _clarification_for(intents: Sequence[Intent]) -> Clarification | None:
    hard = [intent for intent in intents if intent.strength == "must" and intent.kind != "other_requirement"]
    includes: dict[tuple[str, tuple[str, ...]], Intent] = {}
    for intent in hard:
        if intent.polarity == "include":
            includes[(intent.kind, tuple(_words(str(intent.value))))] = intent
    for intent in hard:
        key = (intent.kind, tuple(_words(str(intent.value))))
        if intent.polarity == "exclude" and key in includes:
            return Clarification(reason="conflict", question=f"Условия «{includes[key].source}» и «{intent.source}» расходятся. Какое оставить?")
    for lower, upper in (("year_min", "year_max"), ("rating_min", "rating_max"), ("min_minutes", "max_minutes")):
        bounds = [(intent, numeric_fields(intent)) for intent in hard if intent.polarity == "include"]
        left = max(((numeric[lower], intent.source) for intent, numeric in bounds if lower in numeric), default=None)
        right = min(((numeric[upper], intent.source) for intent, numeric in bounds if upper in numeric), default=None)
        if left is not None and right is not None and left[0] > right[0]:
            return Clarification(reason="conflict", question=f"Условия «{left[1]}» и «{right[1]}» несовместимы. Какое оставить?")
    return None


def _uncovered(query: str, spans: list[tuple[int, int]]) -> tuple[str, ...]:
    words = list(_WORDS.finditer(query))
    missing: list[str] = []
    group: list[re.Match] = []
    for word in words:
        if any(start <= word.start() and word.end() <= end for start, end in spans):
            if group:
                missing.append(query[group[0].start():group[-1].end()])
                group = []
        else:
            group.append(word)
    if group:
        missing.append(query[group[0].start():group[-1].end()])
    return tuple(part for part in missing if any(word.isdigit() or word in _COVERAGE_MARKERS for word in _words(part)))


def validate_frame(frame: IntentFrame, query: str, history: Sequence[str] = (), active: Sequence[Intent] = (), *,
                   selection_size: int | None = None) -> ValidatedFrame:
    if frame.dialog_act == "out_of_scope" or discussion_kind(query, has_selection=bool(selection_size)) == "out_of_scope":
        return ValidatedFrame("out_of_scope")
    previous = {i.id: i for i in active} if frame.dialog_act == "refine" else {}
    current = dict(previous)
    occupied = set(current)
    inbound: set[str] = set()
    ids: dict[str, str] = {}
    covered: list[tuple[int, int]] = []
    dropped: list[IntentDrop] = []
    removed: list[Intent] = []
    notes: list[str] = []
    quotes = [match.span() for match in QUOTED_TEXT.finditer(query)]
    for raw in frame.intents:
        if len(inbound) >= MAX_INTENTS:
            dropped.append(IntentDrop(raw.id, "over_limit"))
            continue
        if raw.id in inbound:
            dropped.append(IntentDrop(raw.id, "duplicate_id"))
            continue
        inbound.add(raw.id)
        intent = _verified_intent(raw, query, history if frame.dialog_act == "refine" else (), quotes, covered, notes)
        if isinstance(intent, str):
            dropped.append(IntentDrop(raw.id, intent))
            continue
        target = previous.get(intent.target) if intent.target else None
        if target is not None and (target.kind != intent.kind or target.id not in current):
            target = None
        if intent.relation in ("replace", "cancel", "keep") and target is None:
            notes.append(f"{intent.id}: bad_target")
            if intent.relation != "replace":
                dropped.append(IntentDrop(intent.id, "bad_target"))
                continue
        if target is not None and intent.relation in ("keep", "cancel", "replace"):
            ids[raw.id] = target.id
            if intent.relation == "keep":
                continue
            removed.append(current.pop(target.id))
            if intent.relation == "cancel":
                continue
            if target.kind == "title":
                for year in [i for i in current.values() if i.kind == "year"]:
                    numbers = numeric_fields(year)
                    if ("year_min" in numbers and numbers["year_min"] == numbers.get("year_max")
                            and any(_matches(target.source, text) and _matches(year.source, text) for text in history)):
                        removed.append(current.pop(year.id))
                        notes.append(f"{year.id}: year_of_replaced_title")
            new_id = target.id
        else:
            if len(current) >= MAX_INTENTS:
                dropped.append(IntentDrop(intent.id, "over_limit"))
                continue
            new_id = intent.id
            if not re.fullmatch(r"i[1-9]\d{0,3}", new_id) or new_id in occupied:
                new_id = next(f"i{n}" for n in range(1, 1000) if f"i{n}" not in occupied)
            ids[raw.id] = new_id
            occupied.add(new_id)
        current[new_id] = intent.model_copy(update={"id": new_id, "relation": "new", "target": None})
    intents = tuple(current.values())
    clarify = _clarification_for(intents)
    if frame.dialog_act == "clarify" and clarify is None:
        default = Clarification(reason="missing_target", question="Что хотите посмотреть или вспомнить?")
        clarify = frame.clarify if frame.clarify and frame.clarify.question.strip() else default
    refers_to = _discuss_positions(query, frame.refers_to, selection_size) if frame.dialog_act == "discuss" else ()
    alternatives = tuple(a.model_copy(update={"intent": ids[a.intent]}) for a in frame.alternatives[:MAX_INTENTS]
                         if a.intent in ids and ids[a.intent] in current and 0 < len(a.reading) <= MAX_VALUE)
    return ValidatedFrame("clarify" if clarify else frame.dialog_act, intents, tuple(dropped), tuple(notes),
                          _uncovered(query, covered), clarify, refers_to, tuple(removed), alternatives)


def _verified_intent(intent: Intent, query: str, history: Sequence[str], quotes: list[tuple[int, int]],
                     covered: list[tuple[int, int]], notes: list[str]) -> Intent | str:
    if not (0 < len(intent.source.strip()) <= MAX_SOURCE and 0 < len(str(intent.value).strip()) <= MAX_VALUE):
        return "length"
    current = _matches(intent.source, query)
    if not current and not any(_matches(intent.source, text) for text in history):
        return "source_not_found"
    outside = [(start, end) for start, end in current
               if not any(left <= start and end <= right for left, right in quotes)]
    value_locations = [(start + pos, start + stop) for start, end in current
                       for pos, stop in _matches(str(intent.value), query[start:end])]
    value_in_quote = value_locations and all(any(left <= start and end <= right for left, right in quotes)
                                             for start, end in value_locations)
    if intent.kind != "scene_quote" and (intent.subject == "character_quote"
                                         or ((current and not outside or value_in_quote) and intent.kind != "title")):
        return "quote_span_mismatch"
    if intent.relation in ("keep", "cancel"):
        covered.extend(current)
        return intent
    arcs = grounded_arc_fields(intent)
    if arcs:
        from ..arc_search import ARC_SCOPES, arc_matches

        utterances = (query,) if current else tuple(text for text in history if _matches(intent.source, text))
        verified = {(field, value) for text in utterances for field, value, span in arc_matches(text)
                    if grounded_text(span.group(), intent.source)}
        arcs = {field: value for field, value in arcs.items() if (field, value) in verified}
    if not (arcs or _number_grounded(intent)):
        return "value_not_grounded"
    if arcs:
        exclude = "not_heavy" in arcs.values()
        if intent.polarity == "exclude" and not exclude:
            return "polarity_without_source"
        scope = ARC_SCOPES[next(iter(arcs))] if len(arcs) == 1 else intent.scope
        covered.extend(current)
        return intent.model_copy(update={"scope": scope, "strength": "prefer",
                                         "polarity": "exclude" if exclude else "include"})
    if intent.kind == "tag" and isinstance(intent.value, str):
        value = _words(intent.value)
        if not any(value == _words(tag) for tag in TAG_VALUES) and not parse_query(intent.value).constraints.tags_all:
            preferences = detect_viewer_intent(intent.source).preferences
            stated = {preference.tone for preference in detect_viewer_intent(intent.value).preferences}
            matched = [preference for preference in preferences if preference.tone in stated]
            if len(matched) == 1:
                tone = matched[0]
                intent = intent.model_copy(update={"kind": "tone", "scope": tone.part,
                                                   "polarity": "exclude" if tone.excluded else "include",
                                                   "strength": "must" if tone.excluded else "prefer"})
                notes.append(f"{intent.id}: tone_from_viewer_lexicon")
    if intent.kind == "scene_quote":
        if not isinstance(intent.value, str) or not grounded_text(intent.value, intent.source):
            return "quote_not_doslovno"
        covered.extend(current)
        return intent.model_copy(update={"subject": "character_quote", "polarity": "include"})
    if intent.kind in ("year", "duration", "rating_ivi", "age") and outside:
        frame, story = split_story(query)
        if story and _matches(intent.source, story) and not _matches(intent.source, frame):
            return "story_condition"
    evidence = _scoped_words(intent, query, outside)
    if intent.kind == "format" and re.search(r"\bне хочу\b", evidence) and re.search(r"\b(?:про|о)\b", query):
        evidence = " ".join(_words(intent.source))
    negative = bool(_NEGATION.search(_NON_EXCLUSION.sub("", evidence)))
    if intent.kind == "year":
        negative = bool(parse_query(intent.source).constraints.year_ranges_not)
    if intent.kind in _WORD_POLARITY_KINDS | {"year"}:
        if intent.polarity == "exclude" and not negative:
            return "polarity_without_source"
        if intent.polarity == "include" and negative:
            notes.append(f"{intent.id}: polarity=exclude")
            intent = intent.model_copy(update={"polarity": "exclude"})
    if _PREFERENCE.search(evidence) or intent.kind == "situation" or (intent.kind == "tone" and not negative):
        if intent.strength == "must":
            notes.append(f"{intent.id}: strength=prefer")
        intent = intent.model_copy(update={"strength": "prefer"})
    if intent.kind == "duration" and re.search(r"\bне на (?:три|3) часа\b", evidence):
        intent = intent.model_copy(update={"strength": "prefer"})
    if intent.kind == "tone":
        parts = {preference.part for preference in detect_viewer_intent(intent.source).preferences}
        if len(parts) == 1:
            intent = intent.model_copy(update={"scope": next(iter(parts))})
    reason = _unsupported_reason(intent)
    if (intent.kind in _CATALOG_KINDS | {"plot_topic"} and reason
            and (_unsupported_reason(intent.model_copy(update={"source": evidence})) or intent.kind == "person")):
        notes.append(f"{intent.id}: other_requirement")
        intent = intent.model_copy(update={"kind": "other_requirement"})
    covered.extend(current)
    return intent
