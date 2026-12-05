"""Проверка того, какие подтверждённые намерения реализует вызов инструмента."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ..arc_search import ARC_FIELDS, requested_arcs
from ..query import parse_query
from ..text import stem_word
from ..viewer_intent import detect_viewer_intent
from .intents import (INTENT_TOOLS, Intent, canonical_country_typo, format_values, grounded_arc_fields,
                      grounded_text, numeric_fields)
from .schema import MAX_CALLS, AgentStep, CatalogFilter, ToolCall
from .validate import CatalogDictionary, ValidatedStep, norm

_LIST_SLOTS = {
    "format": ("kinds", "categories_any"), "genre": ("genres_all", "genres_any", "genres_not"),
    "country": ("countries_any", "countries_not"), "tag": ("tags_all", "tags_not"),
}
_NUMBER_SLOTS = {
    "year": ("year_min", "year_max", "excluded_year_ranges"), "age": ("age_max",),
    "rating_ivi": ("rating_min", "rating_max"), "duration": ("min_minutes", "max_minutes"),
    "sort": ("sort", "top_n"),
}
_BASE_FIELDS = {"id", "source", "intent_ids", "derived", "tool", "required"}
_OPEN_TONES = {"cozy", "funny", "tense"}
_TOPIC_JOINERS = {"и", "или"}
_TOPIC_PREFIXES = {"про", "о", "об"}


@dataclass(frozen=True)
class Coverage:
    step: AgentStep
    missing: tuple[str, ...]
    notes: tuple[str, ...]
    covered: dict[str, tuple[str, ...]]


def _linked(call: ToolCall, active: Sequence[Intent]) -> tuple[Intent, ...]:
    ids = set(getattr(call, "intent_ids", ()))
    allowed = tuple(intent for intent in active if intent.id in ids and call.tool in INTENT_TOOLS[intent.kind])
    if allowed or ids or not getattr(call, "derived", False):
        return allowed
    if call.tool == "tone_profile" and call.tone in _OPEN_TONES and not any(i.kind == "tone" for i in active):
        return tuple(i for i in active if i.kind == "situation")[:1]
    if call.tool in ("catalog_text", "plot_dense"):
        return tuple(i for i in active if i.kind == "plot_topic" and _topic_matches(call, i))
    return ()


def _metadata(intents: Sequence[Intent]) -> dict:
    return {"source": intents[0].source, "intent_ids": [intent.id for intent in intents]}


def bind_intent_sources(step: AgentStep, active: Sequence[Intent]) -> AgentStep:
    """Подставляет дословный источник перед общей проверкой плана."""
    bound: list[ToolCall] = []
    for call in step.calls:
        intents = _linked(call, active)
        if not intents:
            bound.append(call)
            continue
        if call.tool == "tone_profile" and (requested := requested_arcs((call,))):
            arc_links = [(intent, {key: value for key, value in grounded_arc_fields(intent).items()
                                   if requested.get(key) == value}) for intent in intents]
            arc_links = [(intent, fields) for intent, fields in arc_links if fields]
            if arc_links:
                ordinary = [i for i in intents if not grounded_arc_fields(i)]
                has_ordinary_tone = bool(ordinary and call.tone is not None)
                if has_ordinary_tone:
                    bound.append(call.model_copy(update={**_metadata(ordinary), **dict.fromkeys(ARC_FIELDS)}))
                for index, (intent, fields) in enumerate(arc_links):
                    call_id = f"{call.id}-{index + 1}" if index or has_ordinary_tone else call.id
                    bound.append(call.model_copy(update={**_metadata((intent,)), **dict.fromkeys(ARC_FIELDS), **fields,
                                                         "id": call_id,
                                                         "tone": None, "excluded": False, "situation": ""}))
                continue
        updates = _metadata(intents)
        if isinstance(call, CatalogFilter):
            for intent in intents:
                if intent.kind == "format":
                    for field, value in _format_fields(intent).items():
                        if not getattr(call, field):
                            updates[field] = value
        bound.append(call.model_copy(update=updates))
    return step.model_copy(update={"calls": bound})


def _format_fields(intent: Intent) -> dict:
    kinds, categories = format_values(str(intent.value))
    if categories and intent.polarity == "include":
        return {"categories_any": sorted(categories)}
    if kinds:
        allowed = {"movie", "series"} - kinds if intent.polarity == "exclude" else kinds
        return {"kinds": sorted(allowed)} if allowed else {}
    return {}


def _canonical_list(intent: Intent, dictionary: CatalogDictionary) -> set[str]:
    value = str(intent.value)
    vocabulary = {"genre": dictionary.genres, "country": dictionary.countries, "tag": dictionary.tags}[intent.kind]
    if name := vocabulary.match(value):
        return {name}
    parsed = parse_query(value).constraints
    canonical = {"genre": parsed.genres_all | parsed.genres_any | parsed.genres_not,
                 "country": parsed.countries_any | parsed.countries_not,
                 "tag": parsed.tags_all | parsed.tags_not}[intent.kind]
    if not canonical and intent.kind == "country":
        country = canonical_country_typo(value, set(dictionary.countries.values))
        return {country} if country else set()
    return {name for name in canonical if name in vocabulary}


def _catalog_arguments(call: CatalogFilter, intent: Intent, dictionary: CatalogDictionary) -> dict:
    if intent.kind == "format":
        expected = _format_fields(intent)
        if any(category not in dictionary.categories for category in expected.get("categories_any", ())):
            return {}
        return expected
    if intent.kind in _LIST_SLOTS:
        expected = _canonical_list(intent, dictionary)
        supplied = {value for field in _LIST_SLOTS[intent.kind] for value in getattr(call, field)}
        if not expected or not expected <= supplied:
            return {}
        include, exclude = {"genre": ("genres_all", "genres_not"), "country": ("countries_any", "countries_not"),
                            "tag": ("tags_all", "tags_not")}[intent.kind]
        if intent.kind == "genre" and "или" in norm(intent.source).split():
            include = "genres_any"
        return {include if intent.polarity == "include" else exclude: sorted(expected)}
    if intent.kind in _NUMBER_SLOTS:
        supplied = any(getattr(call, field) not in (None, []) for field in _NUMBER_SLOTS[intent.kind])
        return numeric_fields(intent) if supplied else {}
    return {}


def _merge_arguments(params: dict, new: dict) -> None:
    for key, value in new.items():
        if isinstance(value, list):
            params[key] = list(dict.fromkeys([*params.get(key, ()), *value]))
        elif key.endswith("_min") or key.startswith("min_"):
            params[key] = max(value, params.get(key, value))
        elif key.endswith("_max") or key.startswith("max_"):
            params[key] = min(value, params.get(key, value))
        else:
            params[key] = value


def _catalog_batches(call: CatalogFilter, intents: Sequence[Intent], dictionary: CatalogDictionary) -> list[tuple[ToolCall, tuple[Intent, ...]]]:
    batches = []
    for strength in ("must", "prefer"):
        params: dict = {}
        matched: list[Intent] = []
        for intent in intents:
            if intent.strength != strength:
                continue
            if arguments := _catalog_arguments(call, intent, dictionary):
                _merge_arguments(params, arguments)
                matched.append(intent)
        if matched:
            values = _metadata(matched)
            suffix = "-prefer" if batches else ""
            rebuilt = CatalogFilter(id=f"{call.id}{suffix}", **values, required=(strength == "must"), **params)
            batches.append((rebuilt, tuple(matched)))
    return batches


def _topic_matches(call: ToolCall, intent: Intent) -> bool:
    anchors = [*call.exclude_terms, call.query] if call.tool in ("catalog_text", "plot_dense") else []
    value = str(intent.value)
    if call.tool == "catalog_text" and intent.polarity == "include":
        return any(_same_theme_words(anchor, value) for anchor in anchors)
    return any(grounded_text(value, anchor, flex=True) or grounded_text(anchor, value, flex=True) for anchor in anchors)


def _theme_words(text: str) -> Counter:
    words = norm(text).split()
    if words and words[0] in _TOPIC_PREFIXES:
        words = words[1:]
    return Counter(stem_word(word) for word in words if word not in _TOPIC_JOINERS)


def _same_theme_words(actual: str, expected: str) -> bool:
    offered, wanted = _theme_words(actual), _theme_words(expected)
    if not wanted or offered.total() != wanted.total():
        return False
    remains = list((wanted - offered).elements())
    for word in (offered - wanted).elements():
        candidates = [i for i, other in enumerate(remains) if grounded_text(word, other, flex=True)]
        if len(candidates) != 1:
            return False
        remains.pop(candidates[0])
    return not remains


def _source_theme(intent: Intent) -> str:
    value = str(intent.value)
    width = _theme_words(value).total()
    tokens = list(re.finditer(r"\w+", intent.source))
    for i in range(len(tokens) - width + 1):
        if not width or norm(tokens[i][0]) in _TOPIC_PREFIXES | _TOPIC_JOINERS:
            continue
        for end in range(i + width - 1, len(tokens)):
            piece = intent.source[tokens[i].start():tokens[end].end()]
            if _same_theme_words(piece, value):
                return piece
    return value


def _topic_call(call: ToolCall, intents: Sequence[Intent]) -> tuple[ToolCall, tuple[Intent, ...]] | None:
    matched = tuple(i for i in intents if _topic_matches(call, i))
    if not matched:
        return None
    topics = [_source_theme(intent) for intent in matched if intent.polarity == "include"]
    excluded = [_source_theme(intent) for intent in matched if intent.polarity == "exclude" and intent.strength == "must"]
    covered = tuple(i for i in matched if i.polarity == "include" or i.strength == "must")
    if not covered:
        return None
    return call.model_copy(update={**_metadata(covered), "query": " ".join(dict.fromkeys(topics)),
                                   "exclude_terms": list(dict.fromkeys(excluded))}), covered


def _tone_call(call: ToolCall, intents: Sequence[Intent], active: Sequence[Intent]) -> tuple[ToolCall, tuple[Intent, ...]] | None:
    situations = tuple(intent for intent in intents if intent.kind == "situation")
    tones = tuple(intent for intent in intents if intent.kind == "tone")
    situation = " ".join(str(intent.value) for intent in situations)
    for intent in tones:
        if arcs := grounded_arc_fields(intent):
            supported = {field: value for field, value in arcs.items() if getattr(call, field) == value}
            if supported:
                return call.model_copy(update={**_metadata((intent,)), **dict.fromkeys(ARC_FIELDS), **supported,
                                               "tone": None, "part": "whole", "excluded": False, "situation": ""}), (intent,)
            continue
        preferences = detect_viewer_intent(intent.source).preferences
        candidates = {preference.tone for preference in preferences}
        if str(intent.value) in _OPEN_TONES | {"dark", "heavy", "romantic"}:
            candidates &= {str(intent.value)}
        if call.tone in candidates:
            covered = (intent, *situations)
            return call.model_copy(update={**_metadata(covered), **dict.fromkeys(ARC_FIELDS), "part": intent.scope,
                                           "excluded": intent.polarity == "exclude", "situation": situation}), covered
    if situations and call.tone in _OPEN_TONES and not any(i.kind == "tone" for i in active):
        return call.model_copy(update={**_metadata(situations), **dict.fromkeys(ARC_FIELDS), "part": "whole", "excluded": False,
                                       "situation": situation}), situations
    return None


def _other_call(call: ToolCall, intents: Sequence[Intent], refers_to: Sequence[int],
                selection: Sequence[str]) -> tuple[ToolCall, tuple[Intent, ...]] | None:
    for intent in intents:
        value = str(intent.value)
        fields = _metadata((intent,))
        if call.tool == "title_lookup":
            if intent.strength != "must" or not grounded_text(call.title, value, flex=True):
                continue
            fields.update(title=value, year=None, exclude=intent.polarity == "exclude")
        elif call.tool == "person_search":
            if intent.strength != "must" or intent.polarity != "include" or not grounded_text(call.name, value, flex=True):
                continue
            role = "actor" if re.search(r"\bакт(?:ер|рис)\w*\b", norm(intent.source)) else "any"
            fields.update(name=value, role=role)
        elif call.tool == "scene_exact":
            if intent.subject != "character_quote" or not grounded_text(call.quote, value) or not grounded_text(value, call.quote):
                continue
            fields["quote"] = value
        elif call.tool == "scene_dense":
            if intent.polarity != "include" or not grounded_text(call.description, intent.source, flex=True):
                continue
            fields["description"] = value
        elif call.tool == "external_rating":
            if intent.polarity != "include":
                continue
            text = norm(intent.source)
            critic, audience = "критик" in text, "зрител" in text
            which = "critic" if critic and not audience else "audience" if audience and not critic else "both"
            percent = numeric_fields(intent).get("min_percent") if intent.strength == "must" else None
            if intent.strength == "must" and percent is None:
                continue
            fields.update(which=which, min_percent=percent)
        elif call.tool == "discuss_selection":
            if not selection:
                continue
            fields.update(question=intent.source, uids=[selection[n - 1] for n in refers_to if 1 <= n <= len(selection)])
        else:
            continue
        return call.model_copy(update=fields), (intent,)
    return None


def _call_arguments(call: ToolCall) -> dict:
    return call.model_dump(exclude=_BASE_FIELDS, exclude_defaults=True)


def check_intent_plan(validated_step: ValidatedStep, active: Sequence[Intent], dictionary: CatalogDictionary, *,
                      refers_to: Sequence[int] = (), selection_uids: Sequence[str] = ()) -> Coverage:
    """Оставляет аргументы с основанием, разделяет маски и предпочтения, считает покрытие."""
    step = validated_step.step
    calls: list[ToolCall] = []
    notes: list[str] = []
    covered: dict[str, tuple[str, ...]] = {}
    if validated_step.original:
        for call in validated_step.original.calls:
            if not _linked(call, active):
                notes.append(f"{call.id}: no_intent")
    for call in step.calls:
        intents = _linked(call, active)
        if not intents:
            notes.append(f"{call.id}: no_intent")
            continue
        if isinstance(call, CatalogFilter):
            batches = _catalog_batches(call, intents, dictionary)
        else:
            if call.tool in ("catalog_text", "plot_dense"):
                batch = _topic_call(call, intents)
            elif call.tool == "tone_profile":
                batch = _tone_call(call, intents, active)
            else:
                batch = _other_call(call, intents, refers_to, selection_uids)
            batches = [batch] if batch else []
        if not batches:
            notes.append(f"{call.id}: incompatible_intent_value")
            continue
        changed = len(batches) > 1 or any(_call_arguments(out) != _call_arguments(call) for out, _ in batches)
        if isinstance(call, CatalogFilter) and any(out.required != call.required for out, _ in batches):
            changed = True
        if changed:
            notes.append(f"{call.id}: arguments_checked")
        for out, matched in batches:
            if len(calls) >= MAX_CALLS:
                notes.append(f"{out.id}: over_limit")
                continue
            if out.id in covered:
                new_id = next(f"c{n}" for n in range(1, MAX_CALLS * 2 + 1) if f"c{n}" not in covered)
                out = out.model_copy(update={"id": new_id})
            calls.append(out)
            covered[out.id] = tuple(intent.id for intent in matched)
    seen = {intent for ids in covered.values() for intent in ids}
    expected = [i for i in active if i.kind != "other_requirement"]
    missing = tuple(i.id for i in expected if i.strength == "must" and i.id not in seen)
    notes.extend(f"{i.id}: preference_uncovered" for i in expected if i.strength == "prefer" and i.id not in seen)
    return Coverage(step.model_copy(update={"calls": calls}), missing, tuple(notes), covered)


def plan_catalog_only(active: Sequence[Intent], dictionary: CatalogDictionary) -> AgentStep | None:
    """Эксперимент E для полного набора однозначно поддержанных условий каталога."""
    eligible = [intent for intent in active if intent.kind != "other_requirement"]
    if not eligible or any(intent.kind not in _LIST_SLOTS and intent.kind not in _NUMBER_SLOTS for intent in eligible):
        return None
    calls = []
    for strength in ("must", "prefer"):
        matched = [intent for intent in eligible if intent.strength == strength]
        if not matched:
            continue
        params: dict = {}
        for intent in matched:
            if intent.kind == "format":
                values = _format_fields(intent)
            elif intent.kind in _NUMBER_SLOTS:
                values = numeric_fields(intent)
            else:
                canonical = sorted(_canonical_list(intent, dictionary))
                include, exclude = {"genre": ("genres_all", "genres_not"), "country": ("countries_any", "countries_not"),
                                    "tag": ("tags_all", "tags_not")}[intent.kind]
                values = {include if intent.polarity == "include" else exclude: canonical} if canonical else {}
            if not values:
                return None
            _merge_arguments(params, values)
        calls.append(CatalogFilter(id=f"c{len(calls) + 1}", source=matched[0].source,
                                   intent_ids=[i.id for i in matched], required=(strength == "must"), **params))
    return AgentStep(action="new_search", calls=calls)
