"""Extract grounded viewer context and tone wishes before catalogue or plot search.

РЕЗЕРВНЫЙ ПУТЬ (T-0040): регулярные выражения разбора реплики в этом модуле дублируют планировщик LLM
(ivi_agent/planner) и используются, если планировщик выключен или недоступен (docs/QUERY.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .mood import TONE_PATTERNS


@dataclass(frozen=True)
class IntentSpan:
    role: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class TonePreference:
    tone: str
    part: str
    excluded: bool
    text: str


@dataclass(frozen=True)
class ViewerIntent:
    remaining_query: str
    situation: str | None
    preferences: tuple[TonePreference, ...]
    spans: tuple[IntentSpan, ...]
    needs_clarification: bool = False

    @property
    def open_situation(self) -> bool:
        return bool(self.situation and not self.preferences and not self.needs_clarification)

    @property
    def tone(self) -> str | None:
        return next((pref.tone for pref in reversed(self.preferences) if not pref.excluded), None)


def _words(pattern: str) -> re.Pattern:
    return re.compile(r"\b(?:" + pattern + r")\b", re.I)


# РЕЗЕРВНЫЙ ПУТЬ (T-0040): используется, если планировщик LLM недоступен
_QUOTES = re.compile(r'«[^»]+»|„[^“]+“|“[^”]+”|"[^"]+"')
_STATE_PREDICATES = r"грустно|тревожно|скучно"
_STATE_MODIFIERS = r"(?:(?:сегодня|сейчас|уже|очень|совсем|так|не)\s+)*"
_SITUATION = _words(
    r"пока\s+(?:складываю\s+бель[её]|глажу\s+бель[её]|готовлю(?:\s+(?:ужин|обед|еду))?|"
    r"мою\s+посуду|убираюсь|ем|завтракаю|ужинаю|работаю)|"
    r"(?:(?:был[аи]?\s+)?(?:тяж[её]л|трудн|сложн|напряж[её]нн)\w*\s+(?:день|недел[яю]|смен[ау])(?:\s+был[аи]?)?)|"
    r"после\s+(?:работы|смены|расставания|разрыва|развода|ссоры|экзамен\w*|сессии)|"
    r"(?:приш[её]л\w*|вернул(?:ся|ась))\s+с\s+(?:работы|смены)|"
    r"(?:сдал[аи]?|закрыл[аи]?)\s+(?:(?:последн\w*|все)\s+)?(?:экзамен\w*|сесси\w*)|"
    r"экзамены\s+вс[её]|(?:экзамены|сессия)\s+(?:позади|законч\w*)|"
    r"(?:наконец\s+)?(?:добрал(?:ся|ась)|вернул(?:ся|ась))\s+домой|"
    r"(?:(?:я|очень|совсем)\s+)*устал(?:а|и)?|"
    rf"(?:мне\s+{_STATE_MODIFIERS})?(?:{_STATE_PREDICATES})|"
    rf"мне\s+{_STATE_MODIFIERS}не\s+по\s+себе|"
    r"на\s+(?:свидани\w*|вечер)|вдво[её]м|в\s+компании\s+друзей|"
    r"с\s+(?:друзьями|мамой|папой|семь[её]й|детьми|реб[её]нком|малышами)"
)
_IRONY = _words(
    r"(?:ну\s+да|ага)[,\s]+[^.!?;]{0,80}?\s+(?:и\s+не\s+хватало|после\s+смены)|"
    r"только\s+[^.!?;]{1,60}?\s+и\s+не\s+хватало"
)
_GOAL = _words(r"(?:хочу|хочется|чтобы)\s+(?:отвлечься|переключиться)")
_EFFECT_GOAL = _words(
    r"(?:(?:хочу|хочется)(?:[,\s]+чтобы)?|чтобы)\s+"
    rf"(?:(?:мне|зрителю)\s+)?(?:не\s+)?(?:(?:было|стало)(?:\s+бы)?\s+)?(?:{_STATE_PREDICATES})"
)
_PLOT_INTRO = _words(r"про|о|об|обо|где|в\s+которо(?:м|й|ых)|там|в\s+сюжете|монолог|реплик\w*|цитат\w*")
_PLOT_BREAK = re.compile(
    r"[.!?;]|\b(?:а|но|зато)\b(?=\s+(?:хочу|хочется|желательно|по\s+настроению)\b)|"
    r",\s*(?=(?:хочу|хочется|желательно|только\s+без|ничего\s+(?:о|об|про))\b)", re.I
)
_PLOT_EXCLUSION = _words(
    r"(?:ничего|ни\s+слова|не(?:\s+хочу(?:\s+(?:фильм|сериал))?)?)\s+(?:о|об|про)\s+"
    r"[^,;.!?]+?(?=\s+(?:но|зато)\b|[,;.!?]|$)"
)
_REPHRASE_EXCLUSION = _words(r"(?:ничего|ни\s+слова|не\s+хочу(?:\s+(?:фильм|сериал))?)\s+(?:о|об|про)")
_WITHOUT = _words(
    r"без\s+[^,;.!?]+?(?=\s+(?:(?:и\s+)?(?:а|но|зато|хочу|хочется|желательно|предпочтительно)|и\s+с)\b|[,;.!?]|$)"
)
_LIST_JOIN = _words(r"и|или|ни")
_PLOT_THEME = _words(r"романтическ\w*\s+(?:лини\w*|сцен\w*|отношени\w*|сюжет\w*|истори\w*)")
_CHARACTER = (
    r"геро(?:й|я|ю|ем|е|ин\w*|и|ев|ям|ями|ях)|персонаж\w*|протагонист\w*|"
    r"врач\w*|доктор\w*|сыщик\w*|полицейск\w*|девушк\w*|пар(?:ень|ня|нем|ню|не)"
)
_CHARACTER_AFTER = re.compile(r"\s+(?:(?:главн\w*|юный|молод\w*)\s+)?(?:" + _CHARACTER + r")\b", re.I)
_CHARACTER_BEFORE = re.compile(
    r"\b(?:" + _CHARACTER + r")(?:,?\s+(?:котор\w*|очень|довольно|слишком|был\w*|будет))*\s+$", re.I
)

_PARTS = {
    "beginning": r"(?:в\s+|с\s+)?начал(?:[оеау]|ом)|сначала|начинается|перв\w*\s+(?:част(?:ь|и|ью)|трет\w*)",
    "middle": r"(?:(?:в|к)\s+)?середин(?:[аеуы]|ой|ою)|втор\w*\s+(?:част(?:ь|и|ью)|трет\w*)",
    "ending": r"(?:в\s+|к\s+)?(?:финал\w*|конц(?:[еау]|ом)|конец|концовк\w*)|под\s+конец|потом|заканчивается|"
              r"последн\w*\s+(?:част(?:ь|и|ью)|трет\w*)",
}
_PART_MARKER = _words("|".join(f"(?P<{part}>{pattern})" for part, pattern in _PARTS.items()))
_PART_LINK = re.compile(
    r"\s*(?:(?:очень|слишком|поскорее|пускай|должн\w*|будет|быть|было|пусть|не|без)\s+)*", re.I
)
_COORDINATION = re.compile(r"\s*(?:и|или|ни)\s*", re.I)
_NEGATIVE_COORDINATION = re.compile(r"\s*,?\s*ни\s*", re.I)

_EXTRA_TONES = {
    "cozy": r"мил(?:ое|ый|ая|ую)|добр(?:ое|ый|ая|ую)|выдохнуть|выключить\s+голову|разгрузить\s+голову|тих\w*|поспокойнее|поуютнее|уют",
    "tense": r"напряжени[еяю]|понапряж[её]ннее",
    "funny": r"(?:просто\s+)?улыб(?:аться|нуться)|поржать|рассмеяться|повеселее|посмешнее",
    "dark": r"чернух[а-я]*",
    "romantic": r"романтик[ауией]",
    "heavy": r"тяж[её]л\w*|эмоциональн\w*\s+тяж[её]л\w*",
}
_TONE_WORDS = {**TONE_PATTERNS, "heavy": _EXTRA_TONES["heavy"]}
_TONE_WORDS["cozy"] = _TONE_WORDS["cozy"].removesuffix(r"|без\s+напряжения")
for _tone in TONE_PATTERNS.keys() & _EXTRA_TONES.keys():
    _TONE_WORDS[_tone] += "|" + _EXTRA_TONES[_tone]
_TONE = _words("|".join(f"(?P<{tone}>{pattern})" for tone, pattern in _TONE_WORDS.items()))
_VIEWER_PREDICATE = re.compile(
    r"\b(?:(?P<goal>чтобы)\s+)?(?P<subject>мне|я)\s+"
    rf"{_STATE_MODIFIERS}(?:(?:был[оа]?|стал[оа]?)\s+)?{_STATE_MODIFIERS}$", re.I
)
_NEGATION = re.compile(
    r"\b(?:без|не(?:\s+(?P<request>хочу|хочется|хотелось\s+бы|нужно|надо|был[оаи]?|долж\w*\s+быть)"
    r"(?:\s+(?:смотреть|посмотреть|включать|включить))?(?:\s+ничего)?)?"
    r"(?:\s+чтобы\s+(?:было|был[аи]?))?|"
    r"(?P<negative_pronoun>ничего|никак(?:ого|ой|их)))\s+(?:(?:ни|очень|слишком|прям)\s+)?$", re.I
)
_NEGATION_AFTER = re.compile(r"\s+не\s+(?:нужно|надо|хочу|хочется|люблю)\b", re.I)
_FILLER = _words(
    r"что\s+(?:бы\s+)?(?:мне\s+)?(?:посмотреть|включить)|(?:посмотреть|включить)(?=\s+(?:что|$))|"
    r"(?:хочу|хочется)(?:\s+(?:посмотреть|включить))?|"
    r"(?:что|чего)[- ](?:нибудь|то)|чтобы(?:\s+(?:был[оаи]?|будет))?|пусть|"
    r"(?:а\s+)?(?:пожалуйста|желательно|предпочтительно|поскорее)"
)
_OPEN_PROMPT = _words(
    r"что\s+(?:бы\s+)?(?:мне\s+)?(?:посмотреть|включить)|"
    r"(?:(?:посоветуй|порекомендуй)\s+)?что[- ]нибудь"
)


def _span(query: str, role: str, start: int, end: int) -> IntentSpan:
    while end > start and query[end - 1].isspace():
        end -= 1
    return IntentSpan(role, query[start:end], start, end)


def _mask(text: str, ranges: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in ranges:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _plot_spans(query: str, outside_quotes: str) -> list[IntentSpan]:
    exclusions = [_span(query, "plot_exclusion", *match.span())
                  for match in _PLOT_EXCLUSION.finditer(outside_quotes)]
    unmarked = _mask(outside_quotes, [(span.start, span.end) for span in exclusions])
    spans = list(exclusions)
    for marker in _PLOT_INTRO.finditer(unmarked):
        if spans and any(span.start <= marker.start() < span.end for span in spans):
            continue
        boundary = _PLOT_BREAK.search(outside_quotes, marker.end())
        end = boundary.start() if boundary else len(query)
        spans.append(_span(query, "plot_property", marker.start(), end))
    return spans


def _part_for(tone: re.Match, markers: list[re.Match], text: str) -> re.Match | None:
    for marker in markers:
        if tone.end() <= marker.start() and _PART_LINK.fullmatch(text[tone.end():marker.start()]):
            return marker
    for marker in reversed(markers):
        if marker.end() <= tone.start() and _PART_LINK.fullmatch(text[marker.end():tone.start()]):
            return marker
    return None


def _coordinated_parts(matches: list[re.Match], markers: list[re.Match], text: str):
    direct = [_part_for(tone, markers, text) for tone in matches]
    parts = list(direct)
    for i, match in enumerate(matches[1:], 1):
        if parts[i] is None and _COORDINATION.fullmatch(text[matches[i - 1].end():match.start()]):
            parts[i] = parts[i - 1]
    for i in range(len(matches) - 2, -1, -1):
        if parts[i] is None and _COORDINATION.fullmatch(text[matches[i].end():matches[i + 1].start()]):
            parts[i] = parts[i + 1]
    return zip(matches, direct, parts)


def _without_terms(query: str, clauses: list[re.Match], removed: list[tuple[int, int]]):
    """Keep a shared negation when one item in its list is moved to tone preferences."""
    visible = _mask(query, removed)
    for clause in clauses:
        bounds = [match.span() for match in _LIST_JOIN.finditer(clause.string, *clause.span())]
        start = clause.start()
        cue_removed = not visible[clause.start():clause.start() + len("без")].strip()
        for end, conjunction_end in [*bounds, (clause.end(), clause.end())]:
            match = re.search(r"\w", visible[start:end])
            if match and (not cue_removed or start != clause.start()):
                yield _span(query, "plot_exclusion", start + match.start(), end), cue_removed
                cue_removed = False
            start = conjunction_end


def _remaining(query: str, removed: list[tuple[int, int]], guarded: list[tuple[int, int]],
               rewrites: list[tuple[int, int, str]]) -> str:
    remaining = _mask(query, removed)
    if removed:
        scan = _mask(remaining, guarded)
        edits = [match.span() for match in _FILLER.finditer(scan)
                 if not re.search(r"\bне\s+$", scan[:match.start()], re.I)]
        remaining = _mask(remaining, edits)
    for start, end, text in sorted(rewrites, reverse=True):
        remaining = remaining[:start] + text + remaining[end:]
    if not removed:
        return remaining
    remaining = re.sub(r"\s+", " ", remaining).strip(" ,.!?;:…—–")
    remaining = re.sub(r"^(?:(?:а|и|но|зато|или)\b[\s,.;]*)+", "", remaining, flags=re.I)
    remaining = re.sub(r"(?:\b(?:а|и|но|зато|или)\b[\s,.;]*)+$", "", remaining, flags=re.I)
    return remaining.strip(" ,.!?;:…—–")


def detect_viewer_intent(query: str) -> ViewerIntent:
    if _OPEN_PROMPT.fullmatch(query.strip(" ,.!?;:…")):
        return ViewerIntent("", None, (), (), needs_clarification=True)
    quoted = [match.span() for match in _QUOTES.finditer(query)]
    outside_quotes = _mask(query, quoted)
    plot_spans = _plot_spans(query, outside_quotes)
    rewrites = [(span.start, span.end, _REPHRASE_EXCLUSION.sub("не про", span.text, count=1))
                for span in plot_spans if span.role == "plot_exclusion"]
    guarded = [*quoted, *((span.start, span.end) for span in plot_spans)]
    own_words = _mask(query, guarded)
    without_clauses = list(_WITHOUT.finditer(own_words))
    for theme in _PLOT_THEME.finditer(own_words):
        if not any(scope.start() <= theme.start() < scope.end() for scope in without_clauses):
            plot_spans.append(_span(query, "plot_property", *theme.span()))
        guarded.append(theme.span())
    own_words = _mask(query, guarded)
    # Explicit irony and first-person affect supply context. They carry no tone wish.
    irony = list(_IRONY.finditer(own_words))
    own_words = _mask(own_words, [match.span() for match in irony])
    effect_goals = list(_EFFECT_GOAL.finditer(own_words))
    goals = [*_GOAL.finditer(own_words), *effect_goals]
    present_state = _mask(own_words, [match.span() for match in goals])
    situations = sorted([*irony, *_SITUATION.finditer(present_state)], key=lambda match: match.start())
    spans = [*plot_spans, *(_span(query, "situation", *match.span()) for match in situations),
             *(_span(query, "viewing_goal", *match.span()) for match in goals)]
    removed = [match.span() for match in [*situations, *goals]]
    affect = _mask(own_words, removed)
    markers = list(_PART_MARKER.finditer(affect))
    preferences = []
    prior_end = 0
    prior_negative = False
    prior_negative_request = False
    for tone, direct_part, part in _coordinated_parts(list(_TONE.finditer(affect)), markers, affect):
        label = tone.lastgroup
        start, end = tone.span()
        left, right = affect[:start], affect[end:]
        character_after = _CHARACTER_AFTER.match(right)
        character_before = _CHARACTER_BEFORE.search(left)
        if character_after or character_before:
            spans.append(_span(query, "plot_property", character_before.start() if character_before else start,
                               end + character_after.end() if character_after else end))
            continue
        subject = _VIEWER_PREDICATE.search(left)
        if subject and (tone[0].lower().endswith("о") or subject["subject"].lower() == "я"):
            start = subject.start()
            if not subject["goal"]:
                spans.append(_span(query, "situation", start, end))
                removed.append((start, end))
                continue
        if direct_part:
            start, end = min(start, direct_part.start()), max(end, direct_part.end())
        if part and tone.end() <= part.start():
            preposition = re.search(r"\bс\s+$", affect[:start], re.I)
            if preposition:
                start = preposition.start()
        negation = _NEGATION.search(affect[:start]) or _NEGATION.search(left)
        if negation and negation.start() < prior_end:
            negation = None
        between = affect[prior_end:start]
        continued = prior_negative and _NEGATIVE_COORDINATION.fullmatch(between)
        request_scope = bool(negation and (negation["request"] or negation["negative_pronoun"])) or bool(
            prior_negative_request and (continued or _COORDINATION.fullmatch(between))
        )
        after = _NEGATION_AFTER.match(affect[end:])
        shared = any(scope.start() <= tone.start() < scope.end() for scope in without_clauses)
        excluded = bool(negation or continued or request_scope or after or shared)
        if negation:
            start = min(start, negation.start())
        if after:
            end += after.end()
        if continued:
            start = prior_end
        span = _span(query, "tone_exclusion" if excluded else "effect", start, end)
        spans.append(span)
        removed.append((start, end))
        preferences.append(TonePreference(label, part.lastgroup if part else "whole", excluded, span.text))
        prior_end, prior_negative = end, excluded
        prior_negative_request = request_scope

    for span, cue_removed in _without_terms(query, without_clauses, removed):
        spans.append(span)
        if cue_removed:
            rewrites.append((span.start, span.start, "без "))
    spans.sort(key=lambda span: (span.start, span.end))
    situation = ", ".join(span.text for span in spans if span.role == "situation") or None
    return ViewerIntent(_remaining(query, removed, guarded, rewrites), situation, tuple(preferences), tuple(spans),
                        needs_clarification=bool(effect_goals and not preferences))
