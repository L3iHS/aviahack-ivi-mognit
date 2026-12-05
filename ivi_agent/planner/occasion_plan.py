"""Checked viewing-occasion markers and their contribution to the ordinary RRF."""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, replace

from .schema import AgentStep, CatalogFilter, OccasionStep

OCCASION_CALL_ID = "occasion:preferences"
MODES = ("off", "prompt", "on")


def occasion_mode() -> str:
    mode = os.getenv("IVI_OCCASION", "off").strip().lower()
    return mode if mode in MODES else "off"


PROMPT = """# Повод просмотра
Зритель может выбирать кино под занятие или компанию. «Что под пиво», «фоном», «с пацанами», «на свидание» обозначают повод.
Слова повода не ищи в сюжете. «Про пивоварню», «где герой варит пиво», цитата «Пиво есть?» или название «Свидание» — тема, цитата или название.
Повод задаёт мягкие пожелания. Явное пожелание зрителя главнее; только явно названное условие может быть обязательным.
Повод сам по себе достаточен для new_search. Переформулировка после пустого списка — новый запрос.
«Под пиво, но хочу страшное» — по-прежнему повод, с мягкими ужасами и триллерами.
«Советское кино под пиво» — СССР и формат фильма обязательны, стиль остаётся пожеланием.
«Фоном, пока готовлю» — фон, приготовление еды в сюжет не входит.
«Я хочу отдохнуть и пить пиво» — повод выпить с закусками и явное пожелание отдохнуть."""


def add_prompt(messages: list[dict], mode: str) -> list[dict]:
    rule = PROMPT
    if mode == "on":
        from ..occasions import OCCASIONS

        rule += """\nПередай поводы в occasions, каждый как {occasion_id, source}. source — дословный фрагмент реплики.
Код сам применит мягкие тоны, жанры и длительность. В calls оставь только явно названные условия и сюжет.
«Под пиво что то» и «что под пиво» → action=new_search, occasions=[{occasion_id:"beer_snacks",source:"под пиво"}], calls=[].
«Я хочу отдохнуть и пить пиво» → beer_snacks с source="пить пиво"; явное «отдохнуть» — tone_profile cozy.
«На свидание, но не мелодраму» → date с source="на свидание", мелодрамы исключи через catalog_filter.
Если подходящего кода нет, передай occasion_id="custom", дословный source и короткую custom-трактовку.
Используй только коды ниже. При чистом уточнении условий можно оставить occasions пустым, активный повод сохранится.
"""
        rule += "\n".join(f"- {key}: {spec.label} ({', '.join(spec.phrases[:3])})" for key, spec in OCCASIONS.items())
    else:
        rule += "\nВырази пожелания обычными tone_profile или catalog_filter с required=false. Не добавляй новых полей."
    return [{**messages[0], "content": messages[0]["content"] + "\n\n" + rule}, *messages[1:]]


@dataclass(frozen=True)
class PreparedOccasions:
    step: AgentStep
    matches: tuple
    notes: list[str]


def prepare_occasions(step: AgentStep, query: str, *, has_previous_selection: bool) -> PreparedOccasions:
    from ..occasions import clean_tool_query, detect_occasions, ground_occasion
    from ..session_search import FOLLOW_UP

    matches = {match.id: match for match in detect_occasions(query)}
    notes = []
    if not matches:
        from ..viewer_intent import detect_viewer_intent

        if detect_viewer_intent(query).open_situation:
            return PreparedOccasions(step, (), notes)
    if isinstance(step, OccasionStep):
        for marker in step.occasions:
            match = ground_occasion(query, marker.occasion_id, marker.source, custom=marker.custom)
            if match is None:
                notes.append("occasion_unverified")
            elif any(previous.id != match.id and previous.start < match.end and match.start < previous.end
                     for previous in matches.values()):
                notes.append("occasion_marker_conflicts_with_literal_phrase")
            elif match.id not in matches:
                if match.id == "custom" and marker.tones:
                    match = replace(match, tones=tuple(marker.tones))
                matches[match.id] = match
    active = tuple(matches.values())[:3]
    if not active:
        return PreparedOccasions(step, (), notes)

    calls = []
    for call in step.calls:
        remaining = clean_tool_query(call.source, query, active) if call.source else ""
        if call.source and not remaining.strip(" ,.!?—-") and call.tool not in ("scene_exact", "discuss_selection"):
            notes.append(f"{call.id}: occasion_leaked_to_plot" if call.tool in ("catalog_text", "plot_dense", "scene_dense")
                         else f"{call.id}: occasion_derived_condition")
            continue
        if call.tool in ("catalog_text", "plot_dense"):
            text = clean_tool_query(call.query, query, active)
            excluded = [cleaned for term in call.exclude_terms if (cleaned := clean_tool_query(term, query, active))]
            if text != call.query or excluded != call.exclude_terms:
                notes.append(f"{call.id}: occasion_leaked_to_plot")
                if not text and not excluded:
                    continue
                call = call.model_copy(update={"query": text, "exclude_terms": excluded})
        if call.tool == "catalog_filter" and call.required and call.kinds:
            from ..query import parse_query

            named = parse_query(remaining).constraints.kinds
            if re.search(r"\b(?:кино|кинцо|киношк\w*)\b", remaining, re.I) or remaining.casefold() == "советское":
                named.add("movie")
            kinds = [kind for kind in call.kinds if kind in named]
            if kinds != call.kinds:
                notes.append(f"{call.id}: occasion_derived_format_removed")
                call = call.model_copy(update={"kinds": kinds})
        calls.append(call)
    action = step.action
    if action in ("clarify", "out_of_scope") or (action == "refine" and not has_previous_selection
                                                  and not FOLLOW_UP.match(query)):
        action = "new_search"
    return PreparedOccasions(step.model_copy(update={"action": action, "calls": calls}), active, notes)


def merge_occasions(previous: tuple, current: tuple) -> tuple:
    entries = {item.id: item for item in previous}
    entries.update((item.id, item) for item in current)
    return tuple(entries.values())[-3:]


def make_vote(session, tools, calls: list, allowed: set[str], matches: tuple):
    from ..occasions import occasion_preferences, score_occasion
    from .tools import ToolResult

    tones = tuple(c.tone for c in calls if c.tool == "tone_profile" and not c.excluded)
    ignored_tones = {c.tone for c in calls if c.tool == "tone_profile" and c.excluded}
    filters = [c for c in calls if c.tool == "catalog_filter"]
    genres = tuple(g for c in filters for g in (*c.genres_all, *c.genres_any))
    if {"Ужасы", "Триллеры"}.intersection(genres):
        ignored_tones.update(("funny", "cozy"))
    excluded = tuple(g for c in filters for g in c.genres_not)
    duration = any(c.min_minutes is not None or c.max_minutes is not None for c in filters)
    preferences = occasion_preferences(matches, explicit_tones=tones, excluded_tones=ignored_tones, explicit_genres=genres,
                                       excluded_genres=excluded, explicit_duration=duration)
    prior = tools.by_prior(allowed)
    scores = {}
    for uid in prior:
        runtime = session.credit.runtime(uid)
        seconds = runtime.get("seconds", runtime.get("minutes", 0) * 60) if runtime else None
        scores[uid] = score_occasion(session.items[uid], preferences,
                                     tone_evidence=lambda tone: session._tone_evidence(uid, tone),
                                     runtime_seconds=seconds)

    ordered = sorted(prior, key=lambda uid: -scores[uid].score)
    call = CatalogFilter(id=OCCASION_CALL_ID, source=matches[0].source, required=False)
    result = ToolResult("catalog_filter", call.id, ordered,
                        {uid: list(value.reasons) for uid, value in scores.items() if value.reasons}, soft=True,
                        extra={"derived_from": [f"occasion:{match.id}" for match in matches],
                               "preferences": asdict(preferences)})
    return call, result, preferences
