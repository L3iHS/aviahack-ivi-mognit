"""Search and explanations for one turn of the Seans conversation.

РЕЗЕРВНЫЙ ПУТЬ (T-0040): регулярные выражения разбора реплики в этом модуле дублируют планировщик LLM
(ivi_agent/planner) и используются, если планировщик выключен или недоступен (docs/QUERY.md).
"""

from __future__ import annotations

import json
import csv
import logging
import re
from urllib.parse import urlsplit
from zipfile import BadZipFile
from copy import copy
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from pathlib import Path
from time import perf_counter

from .agent import Agent
from . import bge_retrieval, lexicon
from .credits import ActorMatch, CreditIndex
from .discussion import OUT_OF_SCOPE, discussion_kind
from .enrich import MOOD_RULES
from .film_tone import VERSION as FILM_TONE_VERSION, FilmToneIndex
from .arc_search import ARC_WARNING, arc_labels, arc_votes, arcs_enabled, extract_arc
from .demo_stills import DemoStills, visual_request
from .emotion_arc import EmotionArcIndex
from .index import CONCEPT_GENRES
from .mood import VERSION as MOOD_VERSION, MoodIndex, MoodMatch, detect_mood
from .occasions import (OCCASION_WEIGHT, clean_occasion_query, detect_occasions, occasion_mode, occasion_preferences,
                        occasion_presentation, score_occasion)
from .plot_search import PlotSearch
from .planner.ranking import fuse_sources, plan_weights
from .planner.rerank import (Reranker, RerankSettings, catalogue_expressions, has_catalogue_qualifier, load_configured,
                             plot_document, plot_subject, positive_text, scene_document)
from .query import genre_conflicts, parse_query
from .rank import quality
from .rotten_tomatoes import load_ratings, parse_dual_rating_request
from .scene_search import SceneIndex, number_phrase, supports_quantities
from .scene_vectors import SceneVectorIndex
from .songs import SongIndex, SongSearch, song_reason
from .text import normalize, normalize_numbers, stems, tokens
from .title_parts import numbered_title_aliases, numbered_title_part, verified_parts
from .types import Constraints, Hit, Item, QueryPlan, Reason, Response, SearchIntent
from .viewer_intent import IntentSpan, TonePreference, ViewerIntent, detect_viewer_intent

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOG = logging.getLogger(__name__)
EMPTY = "В текущей подборке ничего не нашли"
SHORT_QUERY_QUESTION = "Какую деталь вы помните — часть названия, актёра или сцену?"
SCENES_UNAVAILABLE = "Поиск по субтитрам сейчас недоступен. Совпадения в репликах и сценах не проверены."
MAX_TURNS = 8
# T-0048: вес слабого совпадения с песней в общем RRF (как у сценового источника); уверенное отвечает само.
WEAK_SONG_WEIGHT = 0.8
# РЕЗЕРВНЫЙ ПУТЬ (T-0040): используется, если планировщик LLM недоступен
FOLLOW_UP = re.compile(
    r"^(?:(?:а\s+|давай\s+|и\s+|можно\s+)?(?:только|без|желательно|обязательно|"
    r"не\s+(?:выше|ниже|дольше|старше|(?:в\s+)?(?:19|20)\d{2})|до|меньше|максимум|после|короче|поспокойнее|поновее|"
    r"(?:с\s+)?рейтинг\w*|с\s+участием|где)|(?:а|и)\s+(?:там|если|с\s+тем\s+же))\b", re.I
)
STORY_FOLLOW_UP = re.compile(r"^(?:а\s+|и\s+)?про\s+(.+)$", re.I)
# РЕЗЕРВНЫЙ ПУТЬ (T-0040): сохраняет явное уточнение подборки по поводу.
OCCASION_FOLLOW_UP = re.compile(r"^(?:(?:а\s+|и\s+)?лучше|давайте\s+без|(?:а\s+)?если|"
                                r"хоч(?:у|ется)\s+(?:посмеяться|поспокойнее)|(?:им|ему|ей)\s+(?:по\s+)?\d+)\b", re.I)
OCCASION_NEW_SEARCH = re.compile(r"^(?:(?:теперь|вообще|другая\s+подборка)\b|нет[,.:])", re.I)
EXPLICIT_SCARY = re.compile(r"^(?P<negative>без\s+|не\s+)?(?P<tone>страшн(?:ое|ого|ую)|страшноватое)[.!?\s]*$", re.I)
OCCASION_CHILD_AGE = re.compile(r"\b(?:реб[её]нку|детям|ему|ей|им)\s+(?:по\s+)?(?P<age>\d{1,2}|шесть)"
                                r"(?:\s+(?:лет|год(?:а)?))?\b", re.I)
OCCASION_OPEN_STATE = re.compile(r"^(?:(?:я\s+)?(?:сдал[аи]?|защитил[аи]?|закрыл[аи]?)\s+"
                                 r"(?:курсов\w+|диплом\w*|проект\w*)|накрыло\s+после\s+(?:расставания|разрыва|ссоры)|"
                                 r"(?:я\s+)?не\s+выспал(?:ся|ась)(?:\s+после\s+[^,.!?;]+)?|"
                                 r"(?:я\s+)?расстал(?:ся|ась)\s+с\s+(?:девушкой|парнем|партн[её]ром)|"
                                 r"весь\s+день\s+на\s+ногах|(?:законч|заверш)ил[аи]?\s+рабочую\s+неделю)[.!?\s]*$", re.I)
RECALL = re.compile(r"\b(?:помню|как называл\w*|что за фильм|найди (?:момент|сцену))\b", re.I)
EPISODE_QUESTION = re.compile(r"^в\s+(?:какой\s+серии|каком\s+эпизоде)\b[\s,:–—]*", re.I)
SCENE_CUE = re.compile(r"\b(?:где|в котором)\b", re.I)
EXPLICIT_SCENE = re.compile(
    r"\b(?:(?:сцен|реплик|цитат)(?:а|у|е|ы|и|ой|ам|ами|ах)|момент(?:а|ом|е|ы)?)\b", re.I,
)
QUOTED_TEXT = re.compile(r'«([^»]+)»|„([^“]+)“|“([^”]+)”|"([^"]+)"')
LITERAL_QUOTE_CUE = re.compile(r"\b(?:реплик\w*|цитат\w*|фраз(?:[ауеы]|ой)|дословн\w*)\b", re.I)
VERBATIM_QUOTE_CUE = re.compile(r"\b(?:дословн\w*|слово\s+в\s+слово|точн\w*\s+цитат\w*)\b", re.I)
QUOTE_QUESTION = re.compile(
    r"^в\s+каком\s+(?P<scope>(?:[\w-]+\s+)*?(?:фильме|сериале|мультфильме))\s+(?:дословно\s+)?"
    r"(?:звучит|звучал[аио]?|говорят|говорили|произносят|произнесли)\b"
    r"(?:\s+(?:реплика|фраза|цитата)\b)?[\s,:–—]*",
    re.I,
)
ADDRESS_PRONOUNS = {"ты", "тебя", "тебе", "вы", "вас", "вам"}
SPEAKER_PRONOUNS = {"я", "мне", "меня", "мы", "нам", "нас"}
VIEWING_REQUEST = re.compile(
    r"^не\s+про\b|\b(?:хочу|хочется|хотел[аи]?\s+бы|ищу|посовет\w+|рекоменд\w+|"
    r"покаж\w+|показать|найди|найти|подбер\w+|подобрать|предложить|посмотреть)\b", re.I,
)
PERSON_CUE = re.compile(
    r"\b(?:акт[её]р\w*|актрис\w*|режисс[её]р\w*|продюсер\w*|студи\w*|с\s+участием)\b",
    re.I,
)
SCENE_PREFIX = re.compile(
    r"^(?:(?:помню|хочу(?:\s+посмотреть)?|ищу|найди|что за|сцен[ауе]|реплик[ауе]|"
    r"произнесли|говорит|фильм|сериал|в котором|где)\b[\s,.:–—]*)+", re.I,
)
SCENE_SUFFIX = re.compile(r"[,.\s]*(?:как называл\w* (?:этот )?(?:фильм|сериал)|что за фильм)[\s?!]*$", re.I)
SCENE_START = re.compile(
    r"\b(?:где|в котор(?:ом|ой)|там)\b[\s,.:–—]*|"
    r"^(?:помню|вспомнил[аи]?|найди|видел[аи]?|ищу)\s+(?:сцен[ауе]|реплик[ауе]|цитат[ауе])\b[\s,.:–—]*",
    re.I,
)
SCENE_FILTER_TAIL = re.compile(
    r"[.,;]\s*(?=(?:только|без|обязательно|желательно|предпочтительно|до\s+\d|"
    r"не\s+(?:выше|дольше|про|о|об))\b)",
    re.I,
)
TITLE_PREFIX = re.compile(r"^(?:(?:хочу посмотреть|посоветуй|покажи|найди|ищу)\s+)?"
                          r"(?:(только)\s+)?(?:(фильм|сериал)\s+)?", re.I)
NAMED_TITLE = re.compile(
    r"^(?:(?:хочу посмотреть|посоветуй|покажи|найди|ищу)\s+)?"
    r"(?:(?:только)\s+)?(?:(фильм|сериал)\s+)?"
    r"(?:по\s+названию|под\s+названием|с\s+названием|название)\s*[:\-–—]?\s*(.+)$", re.I,
)
QUOTED_TITLE_FRAME = re.compile(
    r"^(?:(?:хочу посмотреть|посоветуй|покажи|найди|ищу)\s+)?"
    r"(?:(?:только)\s+)?(фильм|сериал)\s*$", re.I,
)
TITLE_YEAR = re.compile(r"^(.*?)\s*[, (]\s*((?:19|20)\d\d)(?:\s*года?)?\s*\)?$")
TITLE_EXCLUSION = re.compile(r"^(?:без|кроме|исключи(?:ть)?|не)\s+(.+)$", re.I)
YEAR_PREPOSITIONS = {"в", "до", "от", "по", "после", "с"}
AGE_BOUND = re.compile(r"\bне\s+(?:выше|старше|больше)\s+(\d{1,2})\s*\+", re.I)
RELEASE_YEAR_MARKER = re.compile(
    r"\b(?:вышедш\w+|снят\w+|выпущенн\w+)\s+(?=(?:(?:в|до|после|с)\s+)?(?:19|20)\d{2}\b)", re.I,
)
PREFERENCE_MARKER = re.compile(r"\b(?:желательно|предпочтительно)\b", re.I)
PREFERENCE_END = re.compile(
    r"[;!?]|(?<!\d)[,.]|[,.](?!\d)|\b(?:но|однако|обязательно|только|желательно|предпочтительно)\b", re.I,
)
RATING_SOURCE = re.compile(r"\b(рейтинг\w*|оценк[аиуе])\s+иви\b", re.I)
PROFESSION_TOPICS = {"doctors", "it", "police", "lawyers", "teachers", "cooking", "journalists",
                     "bloggers", "actors", "musicians", "art", "writers", "aviation", "scientists", "firefighters"}
FILLER = {"который", "которую", "которые", "которое", "выбрать", "давай", "настроение", "что-нибудь", "что-то"}
PART_NAMES = {"whole": "Настроение", "beginning": "Начало", "middle": "Середина", "ending": "Финал"}
OPEN_TONES = (("cozy", "Спокойное"), ("funny", "Смешное"), ("tense", "Напряжённое"))
_TIME_AMOUNT = (r"(?:\d{1,3}\s*ч(?:ас(?:а|ов)?)?\.?\s*(?:\d{1,2}\s*(?:мин(?:ут[ыа]?)?\.?)?)?|"
                r"\d{1,3}\s*мин(?:ут[ыа]?)?\.?|(?:полутора|полтора|два|двух|двумя)\s+час\w*|часа\s+(?:полтора|два)|час(?:а)?)")
_TIME_BOUND = r"(?:до|максимум|меньше|не\s+(?:дольше|более|длиннее|больше))"
TIME = re.compile(r"(?P<soft>желательно|лучше|предпочтительно)?\s*(?P<bound>" + _TIME_BOUND
                  + r")\s+(?P<amount>" + _TIME_AMOUNT + r")\b", re.I)
TIME_POSTFIX = re.compile(r"(?P<soft>желательно|лучше|предпочтительно)?\s*(?P<amount>" + _TIME_AMOUNT
                          + r")\s*[,—–-]?\s*(?P<bound>максимум|не\s+(?:больше|дольше))\b", re.I)
TIME_APPROX = re.compile(
    r"\b(?:(?:желательно|лучше|предпочтительно)\s+)?(?:на\s+)?"
    r"(?:(?:около|примерно)\s+(?P<estimate>" + _TIME_AMOUNT + r")|(?P<inverted>часа\s+(?:полтора|два)|полтора\s+часа))\b",
    re.I,
)
SHORT_RUNTIME_PREFIX = re.compile(r"\b(?:недолг|непродолжительн|коротк)(?:ую|ий|ая|ое|ой)\s*[,—–:-]?\s*$", re.I)
LONG_EVENING = re.compile(r"\b(?:только\s+)?не\s+на\s+(?:три|3)\s+часа\b", re.I)
UNVERIFIABLE = re.compile(
    r"\b(?:без\s+(?:насилия|жестокости|крови|мата)|не\s+ж[её]стк(?:ое|ий|ую))\b|"
    r"\bв\s+оригинальной\s+озвучке\b|"
    r"\b(?:до|свыше|меньше|больше)\s+\d+\s+(?:серий|сезонов)\b", re.I,
)
ROMANTIC_BREAKUP = re.compile(r"\bна\s+(?:грани|пороге)\s+(?:развода|расставания)\b", re.I)


@dataclass(frozen=True)
class Duration:
    maximum: int
    preferred: bool
    inclusive: bool = True
    approximate: bool = False


@dataclass
class SceneReason(Reason):
    start_ms: int = 0
    end_ms: int = 0
    time_label: str = "время в дорожке"
    release: str = ""
    manifest_ref: str = ""
    match_kind: str = "lexical"
    uid: str = ""
    track_file: str = ""
    sha256: str = ""


@dataclass
class ConversationResult:
    response: Response
    context: dict
    interpretation: dict
    clarification: dict | None = None
    suggestions: tuple[dict, ...] = ()
    discussion_kind: str | None = None
    search_intents: tuple[SearchIntent | None, ...] = ()
    assistant_sources: tuple[dict, ...] = ()
    assistant_mode: str = "local"

    @property
    def status(self) -> str:
        if self.clarification:
            return "needs_clarification"
        return "ok" if self.response.hits else "no_results"


class InvalidContext(ValueError):
    pass


def _context_turns(context: dict | None) -> list[str]:
    previous = context.get("turns", []) if context else []
    if not isinstance(previous, list) or len(previous) > MAX_TURNS or not all(
        isinstance(turn, str) and 0 < len(turn) <= 500 for turn in previous
    ):
        raise InvalidContext("Некорректный контекст поиска.")
    return previous


def continuation(query: str, context: dict | None) -> list[str]:
    previous = _context_turns(context)
    keep_previous = bool(context and (context.get("refine") is True or context.get("awaiting") is True))
    if not previous or not (keep_previous or FOLLOW_UP.match(query) or STORY_FOLLOW_UP.match(query)
                            or TIME_APPROX.fullmatch(query.strip(" .!?"))):
        return [query]
    if len(previous) >= MAX_TURNS:
        raise InvalidContext("Для новой подборки начните новый поиск.")
    return [*previous, query]


def _occasion_viewer_intent(query: str, *, with_occasion: bool = False, parsed: ViewerIntent | None = None) -> ViewerIntent:
    if OCCASION_OPEN_STATE.fullmatch(query):
        return ViewerIntent("", query, (), (IntentSpan("situation", query, 0, len(query)),))
    mood = parsed if parsed is not None else detect_viewer_intent(query)
    if with_occasion and (explicit := EXPLICIT_SCARY.fullmatch(mood.remaining_query)):
        mention = TonePreference("tense", "whole", bool(explicit["negative"]), explicit.group().strip())
        return replace(mood, remaining_query="", preferences=(*mood.preferences, mention))
    return mood


def _explicit_child_age(match: re.Match) -> str:
    value = 6 if match["age"].casefold() == "шесть" else int(match["age"])
    return f"до {value}+" if 0 <= value <= 18 else match.group()


def _minutes(amount: str) -> int:
    amount = amount.lower()
    values = [int(value) for value in re.findall(r"\d+", amount)]
    if not values:
        maximum = 90 if "полтор" in amount or "полутор" in amount else (
            120 if re.search(r"\b(?:два|двух|двумя)\b", amount) else 60
        )
    elif re.search(r"\d\s*ч", amount):
        maximum = values[0] * 60 + (values[1] if len(values) > 1 else 0)
    else:
        maximum = values[0]
    return maximum


def parse_duration(query: str) -> tuple[str, Duration | None, Duration | None]:
    # «восемьдесят восемь минут» -> 88 минут. Остаток запроса возвращается в исходной записи,
    # если в нём не нашлось длительности.
    numeric = normalize_numbers(query)
    if numeric != query:
        rest, hard, soft = _parse_duration(numeric)
        return (rest, hard, soft) if hard or soft else _parse_duration(query)
    return _parse_duration(query)


def _parse_duration(query: str) -> tuple[str, Duration | None, Duration | None]:
    limits = []
    for pattern in (TIME, TIME_POSTFIX):
        spans = []
        for match in pattern.finditer(query):
            limits.append(Duration(_minutes(match["amount"]), bool(match["soft"]), match["bound"].lower() != "меньше"))
            qualifier = SHORT_RUNTIME_PREFIX.search(query[:match.start()])
            spans.append((qualifier.start() if qualifier else match.start(), match.end()))
        for start, end in reversed(spans):
            query = query[:start] + " " + query[end:]
    # A running time describes the selection. Times inside remembered speech
    # or a scene description describe events in that story.
    scene = SCENE_START.search(query)
    quoted = [part.span() for part in QUOTED_TEXT.finditer(query)]
    estimates = list(TIME_APPROX.finditer(query))
    for match in reversed(estimates):
        if (scene and match.start() >= scene.start()) or any(a <= match.start() < b for a, b in quoted):
            continue
        limits.append(Duration(_minutes(match["estimate"] or match["inverted"]), preferred=True, approximate=True))
        query = query[:match.start()] + " " + query[match.end():]
    if LONG_EVENING.search(query):
        limits.append(Duration(120, preferred=True))
        query = LONG_EVENING.sub(" ", query)

    def tightest(preferred: bool) -> Duration | None:
        return min((limit for limit in limits if limit.preferred == preferred),
                   key=lambda limit: (limit.maximum, limit.inclusive), default=None)

    return query.strip(), tightest(False), tightest(True)


def split_story(text: str) -> tuple[str, str]:
    text = SCENE_SUFFIX.sub("", text)
    quote = QUOTED_TEXT.search(text)
    if quote:
        frame = f"{text[:quote.start()]} {text[quote.end():]}"
        if EXPLICIT_SCENE.search(frame) or RECALL.search(frame):
            return frame, next(part.strip() for part in quote.groups() if part is not None)
    marker = SCENE_START.search(text)
    if marker is None:
        return text, ""
    story, *tail = SCENE_FILTER_TAIL.split(text[marker.end():], maxsplit=1)
    story = SCENE_PREFIX.sub("", story).strip(" ,.?!;")
    if not story:
        return text, ""
    return ". ".join([text[:marker.start()].strip(" ,.;"), *tail]).strip(" ."), story


def requires_verbatim_quote(text: str, quote: str) -> bool:
    outer = QUOTED_TEXT.sub(" ", text) if QUOTED_TEXT.search(text) else text.replace(quote, " ", 1)
    return bool(VERBATIM_QUOTE_CUE.search(outer))


def split_literal_quote(text: str) -> tuple[str, str]:
    quote = QUOTED_TEXT.search(text)
    if quote:
        outer = f"{text[:quote.start()]} {text[quote.end():]}".strip(" ,.?!;")
        # A question about the origin of quoted speech can follow the quotation.
        source = re.fullmatch(r"[\s—–,:-]*(?:это\s+)?из\s+какого\s+(фильма|сериала|мультфильма)", outer, re.I)
        if source:
            scope = {"фильма": "фильм", "сериала": "сериал", "мультфильма": "мультфильм"}[source[1].lower()]
            return scope, next(part.strip() for part in quote.groups() if part is not None)
        if (not outer or QUOTE_QUESTION.match(outer) or LITERAL_QUOTE_CUE.search(outer)
                or (quote.start() == 0 and FOLLOW_UP.match(outer))):
            return outer, next(part.strip() for part in quote.groups() if part is not None)
    question = QUOTE_QUESTION.match(text)
    if question:
        quote_text, *tail = SCENE_FILTER_TAIL.split(text[question.end():], maxsplit=1)
        if quote_text := quote_text.strip(" ,.?!;"):
            return ". ".join([question["scope"], *tail]), quote_text
    unquoted = re.match(
        r"^(?:(?:найди|ищу|помню)\s+)?(?:цитат[ау]|реплик[ау]|фраз[ау])\b[\s,:–—]+(.+)$", text, re.I)
    if unquoted:
        quote_text, *tail = SCENE_FILTER_TAIL.split(unquoted[1], maxsplit=1)
        return ". ".join(tail), quote_text.strip(" ,.?!;")
    return text, ""


def split_catalog_preferences(text: str) -> tuple[str, list[tuple[str, Constraints]]]:
    """A preference scoped to a catalogue clause changes rank, even if no title satisfies it."""
    retained = list(text)
    preferences = []
    for marker in PREFERENCE_MARKER.finditer(text):
        boundary = PREFERENCE_END.search(text, marker.end())
        end = boundary.start() if boundary else len(text)
        clause = text[marker.end():end].strip()
        plan = parse_query(RELEASE_YEAR_MARKER.sub("", RATING_SOURCE.sub(r"\1", clause))) if clause else None
        if plan and not plan.constraints.is_empty() and not (plan.semantic_text or plan.unparsed or plan.not_terms):
            preferences.append((clause, plan.constraints))
        else:
            end = marker.end()
        retained[marker.start():end] = " " * (end - marker.start())
    return "".join(retained), preferences


def refine_catalog(plan: QueryPlan, turns: list[str], parse_intent=detect_mood, *, strict_quote: bool = False) -> None:
    if len(turns) < 2:
        return
    merged: dict = {}
    for turn in turns:
        cleaned, _, _ = parse_duration(parse_intent(turn).remaining_query)
        filters = AGE_BOUND.sub(r"до \1+", cleaned)
        if not strict_quote:
            filters, _ = split_story(filters)
        filters, _ = split_catalog_preferences(filters)
        parsed = parse_query(RATING_SOURCE.sub(r"\1", filters)).constraints
        # A later turn can reverse the polarity of a genre. Only remove the
        # earlier condition; contradictory instructions in one turn stay visible.
        for field_name in ("genres_all", "genres_any"):
            merged[field_name] = merged.get(field_name, set()) - parsed.genres_not
        old_exclusions = merged.get("genres_not", set())
        merged["genres_not"] = (old_exclusions - parsed.genres_all - parsed.genres_any) | parsed.genres_not
        # A negative follow-up can correct the previously requested release year.
        old_lo, old_hi = merged.get("year_min"), merged.get("year_max")
        if old_lo is not None and old_hi is not None and any(
            lo <= old_lo <= old_hi <= hi for lo, hi in parsed.year_ranges_not
        ):
            merged.update(year_min=None, year_max=None)
        if parsed.year_min is not None or parsed.year_max is not None:
            merged.update(year_min=parsed.year_min, year_max=parsed.year_max)
        for atom in fields(Constraints):
            value = getattr(parsed, atom.name)
            if atom.name == "genres_not":
                continue
            if atom.name == "year_ranges_not":
                merged.setdefault(atom.name, set()).update(value)
                continue
            if atom.name.endswith("_exclusive"):
                if getattr(parsed, atom.name.removesuffix("_exclusive")) is not None:
                    merged[atom.name] = value
                continue
            if value is not None and value != set():
                merged[atom.name] = value
    original_genre_conflicts = set(genre_conflicts(plan.constraints))
    plan.constraints = replace(plan.constraints, **merged)
    plan.reasons = [reason for reason in plan.reasons if reason not in original_genre_conflicts]
    plan.reasons.extend(genre_conflicts(plan.constraints))


def _interpretation(plan, actors, strict_duration, preferred_duration, tone_preferences) -> dict[str, list[str]]:
    constraints = plan.constraints
    strict = []
    preferences = []
    for field_name, label in (
        ("countries_any", "Страна"), ("countries_not", "Исключить страну"),
        ("genres_all", "Жанр"), ("genres_any", "Любой жанр"), ("genres_not", "Исключить жанр"),
        ("tags_all", "Метка"), ("tags_not", "Исключить метку"), ("categories_any", "Категория"),
    ):
        values = getattr(constraints, field_name)
        if values:
            strict.append(f"{label} · {', '.join(sorted(values))}")
    if constraints.kinds:
        strict.extend("Фильмы" if value == "movie" else "Сериалы" for value in sorted(constraints.kinds))
    if constraints.year_min is not None and constraints.year_min == constraints.year_max:
        strict.append(f"Год · {constraints.year_min}")
    else:
        if constraints.year_min is not None:
            strict.append(f"С {constraints.year_min} года")
        if constraints.year_max is not None:
            strict.append(f"До {constraints.year_max} года включительно")
    if constraints.age_max is not None:
        strict.append(f"Возрастная метка до {constraints.age_max}+")
    for lo, hi in sorted(constraints.year_ranges_not):
        strict.append(f"Исключить год · {lo}" if lo == hi else f"Исключить годы · {lo}–{hi}")
    if constraints.rating_min is not None:
        op = "выше" if constraints.rating_min_exclusive else "от"
        strict.append(f"Рейтинг Иви {op} {constraints.rating_min:g}")
    if constraints.rating_max is not None:
        op = "ниже" if constraints.rating_max_exclusive else "до"
        strict.append(f"Рейтинг Иви {op} {constraints.rating_max:g}")
    strict.extend(f"Актёр · {actor.name}" for actor in actors)
    for duration, labels in ((strict_duration, strict), (preferred_duration, preferences)):
        if duration:
            label = "Около" if duration.approximate else ("До" if duration.inclusive else "Меньше")
            labels.append(f"{label} {duration.maximum} минут")
    for wanted in tone_preferences:
        label = MOOD_RULES.get(f"mood.{wanted.tone}", ("эмоционально тяжёлое",))[0]
        prefix = PART_NAMES[wanted.part]
        preferences.append(f"{prefix} · {'избегать: ' if wanted.excluded else ''}{label}")
    return {"strict": strict, "preferences": preferences}


class SessionSearch:
    def __init__(self, base: Agent, scenes_path: Path | None = DATA_DIR / "scenes.db", *,
                 scene_vectors: Path | None = None, scene_model: Path | None = None,
                 plot_vectors: Path | None = None, tone_mode: str = "profile",
                 original_titles_path: Path | None = None, bge_index=None, planner=None, reranker: Reranker | None = None,
                 songs: SongIndex | None = None, songs_path: Path | None = None):
        """planner: None — по окружению (`IVI_PLANNER`, см. planner/router.py); False — только локальный разбор;
        объект с методом search(query, context, selection) — свой маршрутизатор (PlannerRouter)."""
        if tone_mode not in {"legacy", "structured_legacy", "profile"}:
            raise ValueError(f"Unknown tone mode: {tone_mode}")
        self.base = base
        self.bge_index = bge_index
        self.stills = DemoStills.load(base.items)
        self.arc_enabled = arcs_enabled()
        self.emotion_arcs = EmotionArcIndex.load(base.items) if self.arc_enabled else EmotionArcIndex()
        self.reranker = reranker if reranker is not None else load_configured(RerankSettings.from_env())
        self.credit = CreditIndex(base.items)
        self.tone_mode = tone_mode
        self.mood = MoodIndex(base.items, base.enrichment)
        self.film_tone = FilmToneIndex(base.items) if tone_mode == "profile" else None
        self.scene = SceneIndex(scenes_path) if scenes_path is not None and scenes_path.is_file() else None
        # T-0048: песни из фильмов; без файла индекса поиск по песням просто не срабатывает.
        self.songs = songs if songs is not None else SongIndex.load(songs_path, base.items)
        try:
            self.plot = PlotSearch(base.items, index_path=plot_vectors,
                                   model_path=scene_model if plot_vectors is not None else None)
        except (BadZipFile, EOFError, OSError, KeyError, TypeError, ValueError):
            LOG.warning("Could not load optional plot vectors", exc_info=True)
            self.plot = PlotSearch(base.items)
        self.vectors = None
        if self.scene is not None and scene_vectors is not None and scene_model is not None:
            try:
                self.vectors = SceneVectorIndex(scene_vectors, scenes_path, scene_model)
            except (BadZipFile, EOFError, OSError, KeyError, TypeError, ValueError):
                LOG.warning("Could not load optional scene vectors", exc_info=True)
        self.cfg = replace(base.cfg, relax=False, allow_partial=False)
        # Weak quality prior for fusion: Иви rating (smoothed per cfg.rating_prior) and recency.
        self.quality = quality(base.index, self.cfg)
        self.items = {item.uid: item for item in base.items}
        self.rt_ratings = load_ratings(self.items)
        self.by_title: dict[str, list[Item]] = {}
        self.movie_ids = {item.id for item in base.items if item.kind == "movie"}
        for item in base.items:
            self.by_title.setdefault(normalize(item.title), []).append(item)
        self.original_title_sources: dict[tuple[str, str], str] = {}
        aliases_path = original_titles_path if original_titles_path is not None else DATA_DIR / "ivi_original_titles.csv"
        if aliases_path.is_file():
            with aliases_path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    item = self.items.get(row.get("uid"))
                    original = (row.get("original_title") or "").strip()
                    source = (row.get("source_url") or "").strip()
                    try:
                        url = urlsplit(source)
                        path_match = re.fullmatch(r"/watch/([A-Za-z0-9][A-Za-z0-9_-]*)/?", url.path)
                        slug = path_match[1] if path_match else ""
                        valid_url = (url.scheme == "https" and url.hostname in {"ivi.ru", "www.ivi.ru"}
                                     and not url.username and not url.password and url.port in (None, 443)
                                     and item is not None and bool(slug) and (not slug.isdigit() or int(slug) == item.id)
                                     and not url.query and not url.fragment)
                    except ValueError:
                        valid_url = False
                    if not item or row.get("title") != item.title or not original or not valid_url:
                        continue
                    key = normalize(original)
                    if not key:
                        continue
                    if item.uid not in {candidate.uid for candidate in self.by_title.get(key, [])}:
                        self.by_title.setdefault(key, []).append(item)
                    self.original_title_sources[key, item.uid] = source
        for alias, key in numbered_title_aliases(self.by_title).items():
            self.by_title[alias] = self.by_title[key]
            for item in self.by_title[key]:
                if source := self.original_title_sources.get((key, item.uid)):
                    self.original_title_sources[alias, item.uid] = source
        # Preserve every word, including prepositions, when resolving an inflected title.
        self.inflected_titles: dict[tuple[str, ...], set[str]] = {}
        for key in self.by_title:
            if len(key.split()) >= 2:
                self.inflected_titles.setdefault(tuple(stems(key, drop_stop=False)), set()).add(key)
        self.related_parts = verified_parts(base.items, self.credit)
        stories_path = DATA_DIR / "story_facts.jsonl"
        self.story_facts = []
        if stories_path.is_file():
            for line in stories_path.read_text(encoding="utf-8").splitlines():
                fact = json.loads(line)
                item = self.items.get(fact["uid"])
                if item and (item.title, item.year_from) == (fact["title"], fact["year"]):
                    reason = Reason("story", fact["text"], fact["source"], fact["url"])
                    self.story_facts.append((item.uid, frozenset(stems(reason.text)), reason))
        self.planner = None
        if planner is None:
            from .planner.router import router_from_env

            self.planner = router_from_env(self)
        elif planner is not False:
            self.planner = planner
            if getattr(planner, "session", True) is None:
                planner.session = self

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
        if self.vectors is not None:
            self.vectors.close()

    def _rerank_plot_document(self, uid: str) -> str | None:
        return plot_document(self.items[uid], (reason.text for source_uid, _, reason in self.story_facts if source_uid == uid))

    def _tone_evidence(self, uid: str, tone: str, part: str = "whole") -> MoodMatch | None:
        if self.film_tone and self.film_tone.has_axis(uid, tone):
            return self.film_tone.evidence(uid, tone, part)
        return self.mood.evidence(uid, tone) if part == "whole" and tone != "heavy" else None

    def _open_selection(self, hits: list[Hit]) -> tuple[list[Hit], tuple[dict, ...], list[str]]:
        selected = []
        used = set()
        suggestions = []
        offered = []
        for tone, label in OPEN_TONES:
            for hit in hits:
                if hit.item.uid in used:
                    continue
                if match := self._tone_evidence(hit.item.uid, tone):
                    hit.reasons.insert(0, Reason("mood", match.text, match.source, match.url))
                    selected.append(hit)
                    used.add(hit.item.uid)
                    suggestions.append({"label": label, "query": label})
                    offered.append(tone)
                    break
        return selected, tuple(suggestions), offered

    def is_exact_title(self, query: str) -> bool:
        """Check the whole query against titles, aliases and unambiguous numbered forms."""
        return bool(self._title_key(query))

    def _title_key(self, query: str) -> str:
        key = normalize(query)
        if key and key in self.by_title:
            return key
        if numbered_title_part(key):
            variants = self.inflected_titles.get(tuple(stems(key, drop_stop=False)), ())
            if len(variants) == 1:
                return next(iter(variants))
        return ""

    def _title(self, query: str) -> tuple[list[Item], str, bool, str]:
        if key := self._title_key(query):
            return self.by_title[key], "", False, key
        prefix = TITLE_PREFIX.match(query)
        only, kind = prefix.groups()
        candidate = query[prefix.end():]
        if candidate != query and (key := self._title_key(candidate)):
            return self.by_title[key], kind or "", bool(only), key
        year = TITLE_YEAR.fullmatch(candidate)
        if year and year[1].casefold() not in YEAR_PREPOSITIONS:
            if key := self._title_key(year[1]):
                return self.by_title[key], f"{kind or ''} {year[2]} года".strip(), True, key
        return [], query, False, ""

    def title_reason(self, item: Item, key: str, *, partial: bool = False) -> Reason:
        original_url = self.original_title_sources.get((key, item.uid))
        if original_url and key != normalize(item.title):
            text = "Совпадает часть оригинального названия" if partial else "Совпадает оригинальное название"
            return Reason("title", text, "ivi:original_title", original_url)
        text = "Совпадает часть названия" if partial else "Совпадает название"
        return Reason("title", text, "catalog:title", item.url)

    def title_substring_matches(self, fragment: str) -> dict[str, Reason]:
        needle = normalize(fragment)
        matches: dict[str, Reason] = {}
        if needle:
            for key, items in self.by_title.items():
                if needle not in key:
                    continue
                for item in items:
                    if item.uid not in matches or key == normalize(item.title):
                        matches[item.uid] = self.title_reason(item, key, partial=True)
        return matches

    def _bare_quote(self, query: str) -> bool:
        """Recognize short dialogue without taking over a catalogue or mood request."""
        words = tokens(query, drop_stop=False)
        if not 2 <= len(words) <= 16:
            return False
        addressed = bool(ADDRESS_PRONOUNS.intersection(words))
        if (self.scene and 1 < len(number_phrase(query)) <= 4 and not any(cue.search(query) for cue in
                (VIEWING_REQUEST, FOLLOW_UP, RECALL, EXPLICIT_SCENE, PERSON_CUE, TIME))):
            plan = parse_query(query)
            if plan.constraints.is_empty() and not plan.top_n and self.scene.search(query, limit=1, exact_only=True):
                return True
        if not addressed and not SPEAKER_PRONOUNS.intersection(words):
            # Two ordinary catalogue words often occur incidentally in dialogue.
            return bool(self.scene and len(words) == 2 and len(tokens(query)) == 2
                        and all(w not in self.base.index.vocab for w in stems(query))
                        and self.scene.is_distinctive_exclamation(words))
        if any(cue.search(query) for cue in (VIEWING_REQUEST, FOLLOW_UP, RECALL, EXPLICIT_SCENE, PERSON_CUE)):
            return False
        if self.tone_mode != "legacy":
            intent = detect_viewer_intent(query)
            if intent.situation or intent.preferences:
                return False
        mood = detect_mood(query)
        if mood.tone or TIME.search(query) or not parse_query(query).constraints.is_empty() or UNVERIFIABLE.search(query):
            return False
        # A first-person sentence can also describe the viewer. Require a track match.
        return addressed or bool(self.scene and self.scene.search(query, limit=1, exact_only=True))

    def dialogue_fragment(self, query: str, *, prompted: bool = False) -> str:
        """Use a bare fragment that can be checked without consuming catalogue conditions."""
        if self.scene is None or self.is_exact_title(query) or discussion_kind(query, has_selection=prompted):
            return ""
        if not prompted and not self._bare_quote(query):
            return ""
        if (2 <= len(tokens(query, drop_stop=False)) <= 16
                and self.preserves_conditions(query, SearchIntent("quote", query))):
            return query
        return ""

    def preserves_conditions(self, query: str, intent: SearchIntent) -> bool:
        remaining = intent.conditions(query)
        if remaining == query:
            return True
        # A quoted subject supplies the lookup text. Metadata conditions
        # are read from the rest of the original request, before LLM masking.
        subject = intent.focus if intent.route == "quote" else intent.title
        outside = QUOTED_TEXT.sub(
            lambda match: " " if any(group and group.strip() == subject for group in match.groups())
            else match[0], query)
        approved_filter_text, approved_quote = split_literal_quote(outside)
        if approved_quote and approved_quote == subject and intent.route == "quote":
            outside = approved_filter_text
        before, strict_before, _ = parse_duration(outside)
        after, strict_after, _ = parse_duration(remaining)
        if strict_before and strict_before != strict_after:
            return False
        before, _ = split_catalog_preferences(before)
        after, _ = split_catalog_preferences(after)
        if any(match[0] not in after for match in UNVERIFIABLE.finditer(before)):
            return False
        source = self.credit.resolve(before)
        target = self.credit.resolve(after)
        if any(getattr(source, part) != getattr(target, part) for part in ("matches", "ambiguous", "excluded", "unknown")):
            return False
        def filter_plan(text):
            text = detect_viewer_intent(text).remaining_query
            return parse_query(AGE_BOUND.sub(r"до \1+", RELEASE_YEAR_MARKER.sub("", text)))

        source_plan, target_plan = filter_plan(before), filter_plan(after)
        if (source_plan.top_n is not None and source_plan.top_n != target_plan.top_n
                or not set(source_plan.not_terms) <= set(target_plan.not_terms)):
            return False
        source_fields, target_fields = source_plan.constraints, target_plan.constraints
        for field in fields(Constraints):
            if (field.name.endswith("_exclusive")
                    and getattr(source_fields, field.name.removesuffix("_exclusive")) is None):
                continue
            value = getattr(source_fields, field.name)
            if value is not None and value != set() and value != getattr(target_fields, field.name):
                return False
        return True

    def quoted_line(self, query: str) -> tuple[str, str] | None:
        """Recover one complete quoted line when a track actually contains it."""
        excerpts = list(QUOTED_TEXT.finditer(query))
        if self.scene is None or len(excerpts) != 1:
            return None
        excerpt = excerpts[0]
        line = next(group.strip() for group in excerpt.groups() if group is not None)
        if (self.is_exact_title(line) or len(tokens(line, drop_stop=False)) < 2
                or not self.scene.search(line, limit=1, exact_only=True)):
            return None
        outer = (query[:excerpt.start()] + " " + query[excerpt.end():]).strip()
        return outer, line

    def _title_intent(self, query: str) -> tuple[str, str, str] | None:
        """Explicit title, optionally followed by existing kind/year constraints."""
        named = NAMED_TITLE.fullmatch(query.strip())
        if named:
            kind, candidate = named.groups()
            candidate = candidate.strip(" ,.:;?!")
            quoted = QUOTED_TEXT.match(candidate)
            if quoted:
                title = next(part.strip() for part in quoted.groups() if part is not None)
                return title, kind or "", candidate[quoted.end():].strip(" ,.;")
            return candidate, kind or "", ""
        quoted = QUOTED_TEXT.search(query)
        if not quoted:
            return None
        before = query[:quoted.start()].strip()
        after = query[quoted.end():].strip(" ,.;")
        frame = QUOTED_TITLE_FRAME.fullmatch(before)
        if frame or re.fullmatch(r"хочу посмотреть|посоветуй|покажи|найди|ищу", before, re.I):
            return next(part.strip() for part in quoted.groups() if part is not None), frame[1] if frame else "", after
        if not before and not after:
            title = next(part.strip() for part in quoted.groups() if part is not None)
            if self._bare_quote(title) or (self.scene and (self.scene.recover_quote(title) or
                    (len(tokens(title, drop_stop=False)) > 2 and self.scene.search(title, limit=1, exact_only=True)))):
                return None
            return title, "", ""
        return None

    def _actor_options(self, actors: tuple[ActorMatch, ...]) -> dict[str, ActorMatch]:
        options = {}
        for actor in actors:
            item = max((self.items[uid] for uid in actor.uids), key=lambda it: (it.rating or 0, it.uid))
            option = f"{actor.name} · «{item.title}»"
            if option in options:
                option += f" ({actor.person_id})"
            options[option] = actor
        return options

    def _resolve_actors(self, turns: list[str], awaiting: bool):
        for index, turn in enumerate(turns[1:], 1):
            if " · «" not in turn and not (awaiting and index == len(turns) - 1):
                continue
            previous = self.credit.resolve(". ".join(turns[:index]))
            if not previous.ambiguous:
                continue
            options = self._actor_options(previous.ambiguous)
            choice = options.get(turn)
            if choice is None:
                answer = self.credit.resolve(turn)
                if len(answer.matches) == 1 and answer.matches[0] in previous.ambiguous:
                    choice = answer.matches[0]
            if choice is not None:
                remaining = self.credit.resolve(". ".join([previous.remaining_query, *turns[index + 1:]]))
                matches = {actor.person_id: actor for actor in (*previous.matches, choice, *remaining.matches)}
                result = replace(remaining, matches=tuple(matches.values()),
                                 unknown=(*previous.unknown, *remaining.unknown),
                                 excluded=(*previous.excluded, *remaining.excluded))
                canonical = next(label for label, actor in options.items() if actor == choice)
                return result, [*turns[:index], *turns[index + 1:]], (turn, canonical)
        return self.credit.resolve(". ".join(turns)), turns, None

    def search(self, query: str, context: dict | None = None, *, intent: SearchIntent | None = None,
               previous_intents: tuple[SearchIntent | None, ...] = (), retry_focus: str = "",
               use_planner: bool = True, selection: list[Hit] | None = None) -> ConversationResult:
        """intent — шаг, уже выбранный агентским циклом (agent_loop); тогда планировщик T-0040 не вызывается.
        selection — карточки открытой подборки (для планировщика: обсуждение и контекст модели).

        T-0048: уверенно узнанная строка песни отвечает сама, слабое совпадение добавляется в обычную выдачу."""
        lookup = None if retry_focus else self.song_lookup(query, context, intent)
        if lookup is not None and lookup[0].status == "match":
            return self.song_search(query, context, intent, lookup=lookup)
        result = self._search(query, context, intent=intent, previous_intents=previous_intents,
                              retry_focus=retry_focus, use_planner=use_planner, selection=selection)
        if lookup is not None and lookup[0].status == "weak":
            self._add_weak_song(result, lookup[0])
        return result

    def _search(self, query: str, context: dict | None = None, *, intent: SearchIntent | None = None,
                previous_intents: tuple[SearchIntent | None, ...] = (), retry_focus: str = "",
                use_planner: bool = True, selection: list[Hit] | None = None) -> ConversationResult:
        if (use_planner and self.planner is not None and intent is None and not retry_focus
                and not any(previous_intents)):
            return self.planner.search(query, context, selection)
        kind = None if intent else discussion_kind(query, has_selection=bool(context and context.get("turns")))
        if kind and not self.is_exact_title(query):
            previous = {"turns": _context_turns(context)}
            if context and context.get("awaiting") is True:
                previous["awaiting"] = True
            message = OUT_OF_SCOPE if kind == "out_of_scope" else (
                "У меня нет карточек этой подборки. Повторите поиск, чтобы обсудить варианты."
            )
            response = Response(query, QueryPlan(query, Constraints(), ""), [], True, message,
                                trace={"discussion_kind": kind})
            return ConversationResult(response, previous, {}, discussion_kind=kind)
        occasions_enabled = occasion_mode() == "on" and self.tone_mode != "legacy"
        if occasions_enabled and context:
            known_previous = {match.id for turn in _context_turns(context) for match in detect_occasions(turn)}
            current = detect_occasions(query) if not self._title(query)[0] else ()
            continuation_cue = (FOLLOW_UP.match(query) or STORY_FOLLOW_UP.match(query)
                                or TIME_APPROX.fullmatch(query.strip(" .!?")) or OCCASION_FOLLOW_UP.match(query))
            if OCCASION_NEW_SEARCH.match(query) or (context.get("occasion_empty") and not continuation_cue):
                context = None
            elif known_previous and (OCCASION_FOLLOW_UP.match(query) or (
                    current and not clean_occasion_query(query, current) and
                    not known_previous.intersection(match.id for match in current))):
                context = {**context, "refine": True}
        turns = continuation(query, context)
        history = previous_intents if len(previous_intents) == len(turns) - 1 else (None,) * (len(turns) - 1)
        intents = (*history, intent)
        full_query = ". ".join(turns)
        direct = []
        exact_only = False
        search_turns = []
        recovered_quote = ""
        literal_quote = ""
        quoted_story = ""
        episode_question = False
        excluded_titles = {}
        missing_title = None
        title_key = ""
        title_fragment = ""
        partial_title_reasons = {}
        search_route = ""
        planned_moods = []
        occasion_matches = []
        for index, (text, directive) in enumerate(zip(turns, intents)):
            matches = ()
            if directive:
                # The planner chooses an operation and copies the source spans.
                # The remaining user text still goes through catalogue validation.
                if directive.route in {"quote", "plot", "scene", "episode"} or directive.focus:
                    search_route = "plot" if directive.route == "mood" else directive.route
                    literal_quote = directive.focus if search_route == "quote" else ""
                    quoted_story = "" if literal_quote else directive.focus
                    recovered_quote = ""
                    episode_question = search_route == "episode"
                if title := directive.title:
                    titles, remainder, only, matched_key = self._title(title)
                    if not titles:
                        variants = self.inflected_titles.get(tuple(stems(title, drop_stop=False)), ())
                        if len(variants) == 1:
                            matched_key = next(iter(variants))
                            titles, remainder = self.by_title[matched_key], ""
                    if titles and not remainder:
                        direct, exact_only, title_key = titles, only or bool(TITLE_PREFIX.match(text)[1]), matched_key
                        title_fragment, partial_title_reasons = "", {}
                        missing_title = None
                    elif substring_matches := self.title_substring_matches(title):
                        direct = [self.items[uid] for uid in substring_matches]
                        exact_only, title_key = True, ""
                        title_fragment, partial_title_reasons = title, substring_matches
                        missing_title = None
                    else:
                        direct, missing_title = [], title
                        title_fragment, partial_title_reasons = "", {}
                if directive.situation or directive.goal or directive.tones:
                    planned_moods.append(directive)
                conditions = directive.conditions(text)
                if occasions_enabled and not directive.title:
                    occasion_matches.extend(detect_occasions(directive.situation))
                    if matches := detect_occasions(conditions):
                        occasion_matches.extend(matches)
                        conditions = clean_occasion_query(conditions, matches)
                if conditions:
                    search_turns.append(conditions)
                continue
            if index and (followup := STORY_FOLLOW_UP.fullmatch(text)):
                text = "где " + followup[1]
            if occasions_enabled and not self._title(text)[0] and (matches := detect_occasions(text)):
                occasion_matches.extend(matches)
                text = clean_occasion_query(text, matches)
                if not text:
                    continue
            if frame := EPISODE_QUESTION.match(text):
                episode_question = True
                plot = text[frame.end():].strip(" ,:–—?")
                scope = re.match(r'^сериала\s+(«[^»]+»|"[^"]+")\s*[,–—:]?\s*', plot, re.I)
                title = " " + scope[1] if scope else ""
                plot = plot[scope.end():] if scope else plot
                speech = re.match(r"^(?:дословно\s+)?(?:звучит|говорят|произносят)\b"
                                  r"(?:\s+(?:реплика|фраза|цитата))?[\s,:–—]*(.+)$", plot, re.I)
                if speech:
                    literal_quote = speech[1].strip(' "«»')
                    text = f"сериал{title}"
                else:
                    text = f"сериал{title}, где {plot}"
            titles, remainder, only, matched_key = self._title(text)
            title_intent = None if titles else self._title_intent(text)
            fragment = ""
            if title_intent:
                candidate, kind, tail = title_intent
                if candidate:
                    lookup = " ".join(part for part in (kind, candidate, tail) if part)
                    titles, remainder, only, matched_key = self._title(lookup)
                    candidate_key = normalize(candidate)
                    if candidate_key not in self.by_title:
                        variants = self.inflected_titles.get(tuple(stems(candidate, drop_stop=False)), ())
                        if len(variants) == 1:
                            candidate_key = next(iter(variants))
                    if not titles and (known := self.by_title.get(candidate_key)):
                        titles, remainder, only, matched_key = known, " ".join(part for part in (kind, tail) if part), True, candidate_key
                    if not titles:
                        fragment, remainder = candidate, " ".join(part for part in (kind, tail) if part)
            if not titles and not fragment and "," in text:
                head, tail = text.split(",", 1)
                if FOLLOW_UP.match(tail.strip()):
                    titles, remainder, only, matched_key = self._title(head)
                    if titles:
                        remainder = " ".join(filter(None, (remainder, tail.strip())))
            if not titles and not fragment and (limit := TIME.search(text) or TIME_APPROX.search(text)):
                titles, remainder, only, matched_key = self._title(text[:limit.start()].rstrip(" ,"))
                if titles:
                    remainder = f"{remainder} {text[limit.start():]}".strip()
            if not titles and not title_intent and index == 0 and not QUOTED_TEXT.search(text):
                prefix = TITLE_PREFIX.match(text)
                candidate = text[prefix.end():]
                if len(tokens(candidate, drop_stop=False)) >= 2:
                    fragment, remainder = candidate, prefix[2] or ""
            substring_matches = self.title_substring_matches(fragment)
            if substring_matches and (title_intent or not (self._bare_quote(fragment) or
                                                           (self.scene and self.scene.recover_quote(fragment)))):
                titles, only = [self.items[uid] for uid in substring_matches], True
            elif fragment and title_intent:
                direct, missing_title = [], fragment
                title_fragment, partial_title_reasons = "", {}
                continue
            if titles:
                missing_title = None
                direct, exact_only = titles, only
                title_key = matched_key
                title_fragment, partial_title_reasons = fragment, substring_matches
                if not remainder:
                    continue
                text = remainder
            negative = TITLE_EXCLUSION.fullmatch(text)
            if direct and negative:
                omitted = self.by_title.get(normalize(negative[1]), ())
                scoped = {part for item in direct for part in self.related_parts.get(item.uid, {})}
                if omitted and (QUOTED_TEXT.fullmatch(negative[1]) or
                                any(item in direct or item.uid in scoped for item in omitted)):
                    excluded_titles.update((item.uid, item.title) for item in omitted)
                    continue
            filters, quote = split_literal_quote(text)
            if not (quote or titles or index) and not split_story(filters)[1]:
                if matched := self.quoted_line(text):
                    filters, quote = matched
            if quote:
                verbatim = requires_verbatim_quote(text, quote)
                recovered_quote = self.scene.recover_quote(quote) if self.scene and not verbatim else ""
            elif index == 0 and not titles and not matches:
                head, comma, tail = text.partition(",")
                scoped = bool(comma and FOLLOW_UP.match(tail.strip()))
                candidate = head.strip() if scoped else text
                if self.scene and not any(cue.search(candidate) for cue in
                                          (VIEWING_REQUEST, FOLLOW_UP, RECALL, EXPLICIT_SCENE, PERSON_CUE)):
                    recovered_quote = self.scene.recover_quote(candidate)
                if recovered_quote or self._bare_quote(candidate):
                    filters, quote = tail.strip() if scoped else "", candidate
            if quote:
                literal_quote = quote
            elif (quoted := QUOTED_TEXT.search(filters)):
                frame = filters[:quoted.start()] + " " + filters[quoted.end():]
                if RECALL.search(frame) or EXPLICIT_SCENE.search(frame):
                    quoted_story = next(part for part in quoted.groups() if part is not None)
                    filters = frame.strip()
            if filters:
                search_turns.append(filters)
        credit, search_turns, choice = self._resolve_actors(search_turns, bool(context and context.get("awaiting") is True))
        if choice and query == choice[0]:
            turns[-1] = choice[1]
        legacy = self.tone_mode == "legacy"
        parse_intent = detect_mood if legacy else detect_viewer_intent
        remaining, arc_requests = extract_arc(credit.remaining_query) if self.arc_enabled else (credit.remaining_query, {})
        mood = parse_intent(remaining)
        if legacy:
            tone_preferences = (TonePreference(mood.tone, "whole", False, ""),) if mood.tone else ()
            viewer_trace = {}
        else:
            if occasions_enabled:
                parse_intent = partial(_occasion_viewer_intent, with_occasion=bool(occasion_matches))
                mood = parse_intent(remaining, parsed=mood)
            if planned_moods:
                situation = next((directive.situation for directive in reversed(planned_moods)
                                  if directive.situation), mood.situation)
                preferences = (*mood.preferences, *(pref for directive in planned_moods for pref in directive.tones))
                mood = replace(mood, situation=situation, preferences=preferences,
                               needs_clarification=mood.needs_clarification and not preferences)
            tone_preferences = tuple({(pref.tone, pref.part, pref.excluded): pref
                                      for pref in mood.preferences}.values())
            viewer_trace = {"viewer_intent": {**asdict(mood), "open_situation": mood.open_situation}}
            if planned_moods:
                viewer_trace["viewer_intent"]["planned"] = [
                    {"turn": i, "situation": directive.situation, "goal": directive.goal,
                     "effect": [asdict(tone) for tone in directive.tones]}
                    for i, directive in enumerate(intents) if directive in planned_moods]
        positive = tuple(wanted for wanted in tone_preferences if not wanted.excluded)
        negative = tuple(wanted for wanted in tone_preferences if wanted.excluded)
        cleaned, strict_duration, preferred_duration = parse_duration(mood.remaining_query)
        cleaned = AGE_BOUND.sub(r"до \1+", cleaned)
        if occasion_matches and re.fullmatch(r"(?:только\s+)?советское", cleaned.strip(), re.I):
            cleaned = "советский фильм"
        if any(match.id == "with_kids" for match in occasion_matches):
            cleaned = OCCASION_CHILD_AGE.sub(_explicit_child_age, cleaned)
        strict_quote = bool(literal_quote)
        recall = search_route in {"scene", "episode"} if search_route else bool(RECALL.search(full_query))
        explicit_scene = strict_quote or recall or (not search_route and bool(EXPLICIT_SCENE.search(cleaned)))
        scene_intent = explicit_scene or bool(SCENE_CUE.search(cleaned))
        filters, supplied_story = (cleaned, "") if strict_quote else split_story(cleaned)
        if quoted_story:
            if not supplied_story or normalize(supplied_story) in normalize(quoted_story):
                supplied_story = quoted_story
            elif normalize(quoted_story) not in normalize(supplied_story):
                supplied_story = f"{supplied_story} {quoted_story}"
        rt_request = parse_dual_rating_request(filters)
        if rt_request:
            filters = rt_request.remaining_query
        filters, catalog_preferences = split_catalog_preferences(filters)
        if scene_intent and not supplied_story and not PERSON_CUE.search(filters):
            filters = filters.lower()
        filters = RATING_SOURCE.sub(r"\1", RELEASE_YEAR_MARKER.sub("", filters))
        plan = parse_query(filters)
        refine_catalog(plan, search_turns, parse_intent, strict_quote=strict_quote)
        if rt_request:
            if not (direct or plan.constraints.kinds or plan.constraints.categories_any):
                plan.constraints.kinds.add("movie")
            plan.reasons.append(rt_request.label)
        story = literal_quote or SCENE_PREFIX.sub("", supplied_story or plan.semantic_text).strip()
        if intent and intent.route in {"title", "mood"} and not (literal_quote or supplied_story):
            story = ""
        # The catalogue parser consumes standalone numerals. Keep unbound
        # quantities from plot text, so a word such as «балла» cannot suffice.
        head, comma, tail = turns[0].partition(",")
        scoped_head = head if comma and FOLLOW_UP.match(tail.strip()) else ""
        unfiltered = (not (plan.top_n or rt_request or strict_duration or preferred_duration)
                      and plan.constraints.is_empty() and not VIEWING_REQUEST.search(cleaned))
        quantity_story = supplied_story or scoped_head or (cleaned if unfiltered else "")
        numbered = number_phrase(quantity_story) if not (strict_quote or direct) else ()
        if numbered:
            story = quantity_story
        elif not (strict_quote or direct or plan.top_n) and story:
            # A leading format can coexist with a numeric phrase. Require
            # its unit to survive parsing, so years/ratings stay filters.
            original = number_phrase(cleaned)
            if len(original) <= 5:
                remaining = set(stems(story))
                numbered = tuple(part for i, word in enumerate(original[:-1])
                                 if word.isdigit() and remaining.intersection(stems(original[i + 1]))
                                 for part in original[i:i + 2])
        parsed_words = set(number_phrase(plan.semantic_text))
        quantities = numbered if (len(numbered) <= 4 and
                                  any(w.isdigit() and w not in parsed_words for w in numbered)) else ()
        if not strict_quote and not (set(tokens(story)) - FILLER):
            story = ""
            plan.semantic_text = ""
            plan.strategy = "filter"
        else:
            plan.semantic_text = story
            if supplied_story or strict_quote:
                if not strict_quote:
                    story_plan = parse_query(story.lower())
                    plan.must_terms = story_plan.must_terms
                    plan.not_terms = list(dict.fromkeys([*plan.not_terms, *story_plan.not_terms]))
                scoped = replace(plan.constraints, kinds=set())
                plan.strategy = "hybrid" if not scoped.is_empty() else "semantic"
        # A short explicit subject belongs to the whole story. A line of dialogue
        # or one episode can mention a profession in an otherwise unrelated title.
        topic = None
        if (not (explicit_scene or direct) and len(tokens(story)) == 1
                and re.search(r"\b(?:про|о|об)\s+" + re.escape(story) + r"\b", cleaned, re.I)):
            concepts = lexicon.concept_ids_in_query(story)
            if len(concepts) == 1 and concepts[0] in PROFESSION_TOPICS:
                topic = concepts[0]
        open_selection = not legacy and mood.open_situation and not (story or direct or negative or rt_request or arc_requests)
        interpretation = _interpretation(plan, credit.matches, strict_duration, preferred_duration, tone_preferences)
        interpretation["preferences"].extend(arc_labels(arc_requests))
        if rt_request:
            interpretation["strict"].append(rt_request.label)
        occasion_view = None
        if occasion_matches:
            open_selection = False
            catalog_genres = {genre for _, criteria in catalog_preferences for genre in criteria.genres_all | criteria.genres_any}
            occasion_hint = occasion_preferences(
                occasion_matches, explicit_tones=(preference.tone for preference in positive),
                excluded_tones=(preference.tone for preference in negative),
                explicit_genres=plan.constraints.genres_all | plan.constraints.genres_any | catalog_genres,
                excluded_genres=plan.constraints.genres_not, explicit_duration=bool(strict_duration or preferred_duration),
            )
            occasion_view = occasion_presentation(occasion_matches, occasion_hint, path="local")
            viewer_trace["occasion"] = occasion_view.trace
            interpretation["occasion"] = list(occasion_view.labels)
            interpretation["preferences"].extend(occasion_view.preferences)
        interpretation["preferences"].extend(text for text, _ in catalog_preferences)
        if not legacy and mood.situation:
            interpretation["situation"] = [mood.situation]
        if not legacy and plan.not_terms:
            plot_exclusions = [span.text for span in mood.spans if span.role == "plot_exclusion"]
            interpretation["strict"].extend(f"Исключить из сюжета · {text}" for text in plot_exclusions)
        if strict_quote:
            interpretation["preferences"].append(f"Реплика · {story}")
        elif story:
            interpretation["preferences"].append(f"Сюжет · {story}")
        if strict_quote:
            interpretation["strict"].append("Близкая по написанию реплика" if recovered_quote else "Дословная реплика")
        title_reasons = dict(partial_title_reasons) if title_fragment else {
            item.uid: self.title_reason(item, title_key) for item in direct
        }
        if len(direct) == 1 and not (exact_only or story or strict_duration):
            title_reasons.update(self.related_parts.get(direct[0].uid, {}))
        if direct:
            if title_fragment:
                interpretation["strict"].insert(0, f"Часть названия · {title_fragment}")
            else:
                scope = "Название или другая часть" if len(title_reasons) > len(direct) else "Название"
                interpretation["strict"].insert(0, f"{scope} · {direct[0].title}")
        for title in dict.fromkeys(excluded_titles.values()):
            interpretation["strict"].append(f"Исключить название · {title}")
        next_context = {"turns": turns}

        def reply(hits=None, clarification=None, trace=None, warnings=None, suggestions=(), message_override=None):
            hits = hits or []
            message = clarification["question"] if clarification else (
                f"В подборке: {len(hits)}" if hits else EMPTY
            )
            if not hits and not clarification and SCENES_UNAVAILABLE in (warnings or ()):
                message = "Не удалось проверить совпадения в субтитрах"
            if message_override:
                message = message_override
            if open_selection and hits:
                message = "Подборка с разным настроением" if len(hits) > 1 else "Вариант для просмотра"
            elif 0 < len(hits) < 5:
                count = "одно совпадение" if len(hits) == 1 else f"{len(hits)} совпадения"
                message = f"В текущей подборке нашлось только {count}."
            if strict_quote and hits and not clarification:
                if any(getattr(reason, "match_kind", "") == "numeric" for hit in hits for reason in hit.reasons):
                    interpretation["strict"] = [("Реплика с тем же числом" if label == "Дословная реплика" else label)
                                                for label in interpretation["strict"]]
                    message = "Реплика найдена в доступных субтитрах. Число совпадает, запись отличается."
                else:
                    message = ("Похожая реплика найдена в доступных субтитрах." if recovered_quote else
                               "Реплика найдена в доступных субтитрах.")
            if len(hits) > 1 and direct and len({normalize(hit.item.title) for hit in hits}) == 1:
                versions = [(("Фильм" if hit.item.kind == "movie" else "Сериал"), hit.item.year_from) for hit in hits]
                if all(year for _, year in versions) and len(set(versions)) == len(versions):
                    message = "Какую версию хотите посмотреть?"
                    suggestions = tuple({"label": f"{kind} {year} года", "query": f"Только {kind.lower()} {year} года"}
                                        for kind, year in versions)
                    next_context["awaiting"] = True
            if clarification:
                next_context["awaiting"] = True
            if occasions_enabled and not hits:
                next_context["occasion_empty"] = True
            if occasion_view is not None and not clarification and not strict_quote and not missing_title:
                message = occasion_view.message(len(hits)) if message_override is None else message
                warnings = list(dict.fromkeys([*(warnings or []), *occasion_view.warnings]))
                suggestions = suggestions or occasion_view.suggestions
            versions = {"mood": MOOD_VERSION, "scenes": self.scene.metadata["version"] if self.scene else None,
                        "scene_vectors": self.vectors.metadata["version"] if self.vectors else None,
                        "plot_vectors": self.plot.vector_version,
                        "bge_m3": self.bge_index.metadata["corpus_sha256"] if self.bge_index is not None else None,
                        "film_tone": FILM_TONE_VERSION if self.film_tone else None}
            response = Response(query, plan, hits, not hits, message, warnings or [],
                                {"indexes": versions, **viewer_trace, **(trace or {})})
            return ConversationResult(response, next_context, interpretation, clarification, suggestions,
                                      search_intents=intents)

        if missing_title:
            return reply(trace={"why_empty": "title_not_in_catalog"},
                         message_override=f"Название «{missing_title}» не найдено в доступном каталоге")
        if credit.ambiguous:
            return reply(clarification={
                "question": "Какого актёра вы имеете в виду?",
                "options": list(self._actor_options(credit.ambiguous))[:5],
            })
        if unsupported := UNVERIFIABLE.search(". ".join(search_turns)):
            return reply(trace={"why_empty": "unsupported_required_condition"},
                         warnings=[f"По доступным данным не могу надёжно проверить условие «{unsupported[0]}»."])
        if credit.unknown or credit.excluded or any(
            reason.startswith(("UNSUPPORTED:", "CONFLICT:")) for reason in plan.reasons
        ):
            return reply(trace={"why_empty": "unsupported_required_condition"})
        has_requirements = not plan.constraints.is_empty() or bool(
            credit.matches or strict_duration or direct or plan.not_terms or rt_request
        )
        explicit = has_requirements or bool(preferred_duration or catalog_preferences or occasion_matches)
        if not (explicit or tone_preferences or story or plan.constraints.sort or open_selection):
            if not arc_requests:
                return reply(clarification={
                    "question": "Что хочется посмотреть — что-то спокойное, смешное или напряжённое?",
                    "options": [label for _, label in OPEN_TONES],
                })
        eligible = self._eligible(plan, credit.matches)
        if rt_request:
            if not self.rt_ratings:
                return reply(trace={"why_empty": "rotten_tomatoes_unavailable"},
                             message_override="Оценки Rotten Tomatoes сейчас недоступны.")
            matching_rt = {uid for uid, rating in self.rt_ratings.items() if rt_request.accepts(rating)}
        if direct:
            eligible.intersection_update(title_reasons)
            eligible.difference_update(excluded_titles)
        if strict_duration and eligible:
            with_runtime = {uid: value for uid in eligible if (value := self.credit.runtime(uid))}
            if not with_runtime:
                return reply(trace={"why_empty": "missing_duration"},
                             warnings=["У подходящих позиций пока нет подтверждённой длительности."])
            eligible = {uid for uid, value in with_runtime.items() if _within_duration(value, strict_duration)}
        if (not legacy and mood.situation and not (story or direct or plan.constraints.kinds
                                                   or plan.constraints.categories_any or occasion_matches)):
            movies = {uid for uid in eligible if self.items[uid].kind == "movie"
                      and "Шоу" not in self.items[uid].categories}
            eligible = movies or eligible
        if not eligible:
            year = plan.constraints.year_min
            suggestions = ()
            if year is not None and year == plan.constraints.year_max and not (strict_duration or story):
                relaxed = replace(plan, constraints=replace(plan.constraints, year_max=None))
                options = self._eligible(relaxed, credit.matches)
                if direct:
                    options.intersection_update(title_reasons)
                    options.difference_update(excluded_titles)
                if rt_request:
                    options.intersection_update(matching_rt)
                if options:
                    suggestions = ({"label": f"С {year} года", "query": f"Только с {year} года"},)
            return reply(trace={"why_empty": "no_catalogue_candidates"}, suggestions=suggestions)
        if rt_request:
            eligible.intersection_update(matching_rt)
            if not eligible:
                return reply(trace={"why_empty": "no_matching_rotten_tomatoes_ratings"},
                             message_override="В текущей подборке нет позиций с такими оценками Rotten Tomatoes.")
        if negative:
            eligible = {uid for uid in eligible if not any(
                self._tone_evidence(uid, wanted.tone, wanted.part) for wanted in negative
            )}
            if not eligible:
                return reply(trace={"why_empty": "excluded_mood"})
        tone_matches = {}
        light_comedy = {pref.tone for pref in positive if pref.part == "whole"} >= {"cozy", "funny"}
        if positive:
            require_all = any(wanted.part != "whole" for wanted in positive) or not (has_requirements or story or occasion_matches)
            for uid in eligible:
                description = self.mood.light_comedy(uid) if light_comedy else None
                matches = []
                for wanted in positive:
                    if description and wanted.part == "whole" and wanted.tone in {"cozy", "funny"}:
                        matches.append(description)
                    elif match := self._tone_evidence(uid, wanted.tone, wanted.part):
                        matches.append(match)
                if matches and (not require_all or len(matches) == len(positive)):
                    tone_matches[uid] = matches
            if require_all:
                eligible.intersection_update(tone_matches)
            if not eligible:
                return reply(trace={"why_empty": "no_supported_mood_match"})

        warnings = []
        if strict_quote:
            hits, trace, sources = self._retrieve_story([], story, eligible, explicit_scene, recall, strict_quote,
                                                        recovered_quote=recovered_quote)
            trace["n_after_filters"] = len(eligible)
        elif direct and not story:
            matching_titles = sorted((self.items[uid] for uid in eligible),
                                     key=lambda item: (title_reasons[item.uid].kind != "title",
                                                       item.year_from or 9999, item.uid))
            hits = [
                Hit(item, 1.0 if title_reasons[item.uid].kind == "title" else 0.5, index, [title_reasons[item.uid]])
                for index, item in enumerate(matching_titles, 1)
            ]
            sources = {"title_lookup": [hit.item.uid for hit in hits]}
            trace = {"strategy": "title", "n_after_filters": len(eligible)}
        else:
            started = perf_counter()
            # Preferences rerank the full eligible pool before the requested top N.
            rank_plan = plan
            if plan.top_n and (topic or catalog_preferences or preferred_duration or strict_duration or credit.matches
                               or rt_request or occasion_matches):
                rank_plan = copy(plan)
                rank_plan.top_n = None
            base_query = " ".join(filter(None, (filters, story))) if rt_request else cleaned
            base = self.base.search(base_query, k=len(eligible), plan=rank_plan, cfg=self.cfg, allowed_uids=eligible)
            warnings = base.warnings
            if preferred_duration or strict_duration or occasion_matches:
                warnings = [warning for warning in warnings if not warning.startswith("Запрос без условий:")]
            if legacy and positive and not story and not explicit:
                tone_plan = parse_query(credit.remaining_query)
                tone_prior = self.base.search(credit.remaining_query, k=len(eligible), plan=tone_plan,
                                              allowed_uids=eligible)
                if tone_prior.hits:
                    # The legacy tone prior orders the catalogue source itself; fusion follows below.
                    by_uid = {hit.item.uid: hit for hit in tone_prior.hits}
                    base.hits = [*by_uid.values(), *(hit for hit in base.hits if hit.item.uid not in by_uid)]
                    base.trace = {**base.trace, "tone_catalogue_prior": len(by_uid),
                                  "semantic_used": tone_prior.trace["semantic_used"]}
            stages = {"catalogue": _stage([hit.item.uid for hit in base.hits], started, "used")}
            catalogue_source = "catalog_text" if base.trace.get("semantic_used") else "catalog_filter"
            hits, extra_trace, sources = self._retrieve_story(
                base.hits, story, eligible, explicit_scene, recall, strict_quote, episode_question, topic=topic,
                catalogue_source=catalogue_source, route=search_route, retry_focus=retry_focus,
                scene_cue=scene_intent, stills_allowed=not direct and (scene_intent or visual_request(cleaned)))
            stages.update(extra_trace.pop("retrieval"))
            trace = {**base.trace, **extra_trace, "n_after_filters": len(eligible), "retrieval": stages}

        hits = [hit for hit in hits if hit.item.uid in eligible]
        # A filter follow-up narrows the original phrase without turning an
        # incidental dialogue mention into a catalogue title or plot match.
        head, separator, tail = turns[0].partition(",")
        bare_phrase = head.strip() if not separator or FOLLOW_UP.match(tail.strip()) else ""
        phrase_size = len(tokens(bare_phrase, drop_stop=False))
        bare_request = (1 <= phrase_size <= 4 and bool(story) and not (direct or scene_intent or tone_preferences or occasion_matches)
                        and not any(cue.search(bare_phrase) for cue in (VIEWING_REQUEST, FOLLOW_UP, RECALL, PERSON_CUE)))
        ambiguous_short = bare_request and (not explicit or normalize(story) == normalize(bare_phrase))
        if ambiguous_short:
            # A bare name can occur in an unrelated film's dialogue. A quote
            # request opens that route explicitly; a bare plot phrase can
            # still match a catalogue synopsis, theme or editorial description.
            hits = [hit for hit in hits if any(r.kind != "scene" for r in hit.reasons)]
        if trace.get("retrieval", {}).get("bge_m3", {}).get("status") == "unavailable":
            warnings.append("Поиск по смыслу в описаниях и субтитрах сейчас недоступен.")
        if episode_question:
            hits = [hit for hit in hits if any(getattr(r, "layer", "") == "episode" for r in hit.reasons)]
            for hit in hits:
                hit.reasons.sort(key=lambda r: getattr(r, "layer", "") != "episode")
        if (scene_intent and trace.get("retrieval", {}).get("subtitles_fts", {}).get("status") == "no_index"):
            if trace["retrieval"]["bge_m3"]["status"] == "used":
                warnings.append("Дословный поиск по субтитрам сейчас недоступен.")
            else:
                warnings.append(SCENES_UNAVAILABLE)
        # Hard conditions narrow the candidates before fusion: a title whose
        # topic is incidental or whose evidence lacks the requested numbers
        # never enters the ranked lists.
        topic_levels = {}
        if topic:
            for hit in hits:
                if level := self._topic_support(hit.item, topic):
                    topic_levels[hit.item.uid] = level
                    hit.score_parts["topic_support"] = level
            hits = [hit for hit in hits if hit.item.uid in topic_levels]
        preference_masks = [self.base.index.filter_mask(criteria) for _, criteria in catalog_preferences]
        light_tone = light_comedy and not (direct or story)
        # Soft preferences become ranked lists over the found candidates (smaller key is better).
        genre_led = bool(strict_duration and plan.constraints.genres_all and not (
            direct or story or plan.constraints.categories_any or plan.constraints.tags_all))
        preferences = {name: {} for name in ("tone", "runtime_pref", "catalog_pref", "credits", "ivi_top_250",
                                             "external_rating", "primary_genre", "ivi_rating")}
        if occasion_matches:
            preferences["occasion_pref"] = {}
        specifics_of = {}
        for hit in hits:
            uid = hit.item.uid
            specifics = []
            if occasion_matches:
                runtime = self.credit.runtime(uid)
                seconds = runtime.get("seconds", runtime.get("minutes", 0) * 60) if runtime else None
                scored = score_occasion(hit.item, occasion_hint, tone_evidence=lambda tone: self._tone_evidence(uid, tone),
                                        runtime_seconds=seconds)
                preferences["occasion_pref"][uid] = -scored.score
                specifics.extend(scored.reasons)
            if rt_request:
                specifics.append(self.rt_ratings[uid].reason())
                preferences["external_rating"][uid] = (-self.rt_ratings[uid].critic, -self.rt_ratings[uid].audience)
            matches = tone_matches.get(uid, ())
            if light_tone:
                meta = self.mood.meta.get(uid)
                if (meta and "топ-250" in meta.shields
                        and any(match.source == "mood:ivi-description" for match in matches)):
                    preferences["ivi_top_250"][uid] = 0.0
            for tone in matches:
                reason = Reason("mood", tone.text, tone.source, tone.url)
                if reason not in specifics:
                    specifics.append(reason)
            if matches:
                preferences["tone"][uid] = -sum(tone.score for tone in matches) / len(positive)
            cast_roles = 0
            for actor in credit.matches:
                if evidence := self.credit.evidence(uid, actor):
                    specifics.append(Reason(
                        "actor", f"В ролях — {evidence['name']}", evidence["source"], evidence["url"]
                    ))
                    cast_roles += evidence["source"] == "ivi:cast"
            if cast_roles:
                preferences["credits"][uid] = -cast_roles
            if (strict_duration or preferred_duration) and (runtime := self.credit.runtime(uid)):
                actual_seconds = runtime.get("seconds", runtime["minutes"] * 60)
                approximate = preferred_duration and preferred_duration.approximate
                preferred_match = preferred_duration and (approximate or _within_duration(runtime, preferred_duration))
                if strict_duration or preferred_match:
                    minutes, seconds = divmod(actual_seconds, 60)
                    length = f"{minutes} мин" + (f" {seconds} с" if seconds else "")
                    specifics.append(Reason(
                        "filter", f"Длительность — {length}", "ivi:duration", runtime["url"]
                    ))
                    if approximate:
                        distance = abs(actual_seconds - preferred_duration.maximum * 60)
                        hit.score_parts["runtime_distance_seconds"] = distance
                        preferences["runtime_pref"][uid] = distance
                    elif preferred_match:
                        preferences["runtime_pref"][uid] = 0.0
            if wanted := sum(bool(mask[self.base.index.uid_pos[uid]]) for mask in preference_masks):
                preferences["catalog_pref"][uid] = -wanted
            if uid in preferences["ivi_top_250"]:
                specifics.append(Reason("rating", "На карточке Иви есть отметка «Топ-250».",
                                        "ivi:shield", self.mood.meta[uid].source_url))
            # On a genre-led search with a running-time limit, prefer ordinary
            # features whose primary catalogue genre matches, then the Иви rating.
            if genre_led:
                preferences["ivi_rating"][uid] = -(hit.item.rating or 0.0)
                if ("Фильмы" in hit.item.categories and hit.item.genres
                        and hit.item.genres[0] in plan.constraints.genres_all):
                    preferences["primary_genre"][uid] = 0.0
            specifics_of[uid] = specifics
        if quantities:
            hits = [hit for hit in hits if any(supports_quantities(reason.text, quantities)
                                               for reason in (*specifics_of[hit.item.uid], *hit.reasons))]
        preferences["topic_support"] = {uid: -level for uid, level in topic_levels.items()}
        preferences["rating_prior"] = {hit.item.uid: -float(self.quality[self.base.index.uid_pos[hit.item.uid]])
                                       for hit in hits}
        plan_types = [plan.strategy]
        for kind, active in (
            ("title", bool(direct)), ("scene_exact", explicit_scene), ("recall", recall),
            ("person", bool(credit.matches)), ("tone", bool(positive)), ("light_comedy", light_tone),
            ("runtime", bool(preferred_duration)),
            ("runtime_only", bool(preferred_duration and preferred_duration.approximate
                                  and not (open_selection or positive or story or catalog_preferences))),
            ("catalog_pref", bool(catalog_preferences)), ("external_rating", bool(rt_request)),
            ("topic", bool(topic)), ("genre_runtime", genre_led),
        ):
            if active:
                plan_types.append(kind)
        if arc_requests and not strict_quote:
            votes = arc_votes(self.emotion_arcs, (hit.item.uid for hit in hits), arc_requests)
            trace["arc"] = votes.trace(arc_requests)
            preferences["arc"] = {uid: i for i, uid in enumerate(votes.positive)}
            preferences["arc_against"] = {uid: i for i, uid in enumerate(votes.opposite)}
            for uid, reasons in votes.reasons.items():
                specifics_of[uid].extend(reasons)
            if not votes.checked and hits:
                warnings.append(ARC_WARNING)
        rt_order = (rt_request and not (direct or story or positive or preferred_duration or catalog_preferences)
                    and (plan.constraints.sort is None or
                         (plan.constraints.sort == "rating" and not RATING_SOURCE.search(cleaned))))
        query_texts = None
        rerank_skip = None
        if self.reranker.active:
            constraints = plan.constraints
            if direct or strict_quote:
                rerank_skip = "skipped:exact_match"
            elif constraints.sort or rt_order:
                rerank_skip = "skipped:explicit_sort"
            elif plan.strategy == "filter" and not open_selection:
                rerank_skip = "skipped:pure_filter"
            else:
                filters = (*constraints.genres_all, *constraints.genres_any, *constraints.genres_not,
                           *constraints.categories_any, *constraints.tags_all, *constraints.tags_not,
                           *constraints.countries_any, *constraints.countries_not)
                expressions = catalogue_expressions(
                    full_query, years=(constraints.year_min, constraints.year_max,
                                       *(year for pair in constraints.year_ranges_not for year in pair)),
                    rating=constraints.rating_min is not None or constraints.rating_max is not None,
                    age=constraints.age_max is not None, duration=bool(strict_duration or preferred_duration),
                    top=plan.top_n is not None)
                value = positive_text(plan.semantic_text, exclusions=plan.not_terms, filters=filters,
                                      formats=bool(constraints.kinds or constraints.categories_any), expressions=expressions)
                if not scene_intent:
                    value = plot_subject(value, source=full_query,
                                         catalogue_selection=has_catalogue_qualifier(constraints) and not plan.not_terms)
                query_texts = {"scene" if scene_intent else "plot": value}
        hits = self._fuse(hits, sources, preferences, plan_types, trace, query_texts=query_texts, rerank_skip=rerank_skip)
        # After fusion only the explicit order the viewer asked for changes the list.
        if rt_order:
            hits.sort(key=lambda hit: (-self.rt_ratings[hit.item.uid].critic,
                                      -self.rt_ratings[hit.item.uid].audience, hit.item.uid))
        elif plan.constraints.sort and not open_selection:
            criterion = {
                "rating": lambda item: -(item.rating or 0),
                "year_desc": lambda item: -(item.year_from or 0),
                "year_asc": lambda item: item.year_from or 9999,
            }[plan.constraints.sort]
            hits.sort(key=lambda hit: (criterion(hit.item), -hit.score))
        suggestions = ()
        if open_selection:
            hits, suggestions, offered = self._open_selection(hits)
            trace["strategy"] = "open_tone_selection"
            trace["offered_tones"] = offered
            warnings = [warning for warning in warnings if not warning.startswith("Запрос без условий")]
        if negative and hits:
            warnings.append("Исключили фильмы с подтверждёнными текстовыми признаками нежелательного тона. "
                            "Для оставшихся фильмов данных может быть недостаточно.")
        for hit in hits:
            hit.reasons = specifics_of[hit.item.uid] + hit.reasons
            if hit.item.kind == "series" and hit.item.id in self.movie_ids:
                original_url = hit.item.url
                bound_url = bge_retrieval.canonical_series_url(self.bge_index, hit.item.uid)
                hit.item = replace(hit.item, url=bound_url or "")
                hit.reasons = [
                    replace(reason, url=bound_url) if reason.url == original_url else reason for reason in hit.reasons
                ]
        if plan.top_n is not None:
            hits = hits[:plan.top_n]
        for position, hit in enumerate(hits, 1):
            hit.rank = position
            hit.score = round(hit.score, 6)
        if not hits:
            trace["why_empty"] = "subtitles_unavailable" if SCENES_UNAVAILABLE in warnings else "no_supported_match"
        # Catalogue spelling hypotheses can be unrelated to the final result,
        # particularly when another retriever supplied the synopsis or scene.
        if corrections := trace.get("corrections"):
            evidence = {word for hit in hits[:10] for reason in hit.reasons
                        for word in stems(reason.text)}
            supported = [(src, dst) for src, dst in corrections.items() if set(stems(dst)) & evidence]
            warnings = [warning for warning in warnings if not warning.startswith("Исправлены опечатки:")]
            if supported:
                warnings.append("При поиске учтены варианты написания: " +
                                ", ".join(f"{src} → {dst}" for src, dst in supported))
        ambiguous_short = ambiguous_short and not hits
        if ambiguous_short:
            interpretation["preferences"] = [value for value in interpretation["preferences"] if not value.startswith("Сюжет · ")]
        if not hits and not strict_quote and not direct and self.scene:
            phrase = bare_phrase if bare_request else story
            if (2 <= len(tokens(phrase, drop_stop=False)) <= 4 and
                    normalize(phrase) in normalize(full_query) and
                    self.scene.search(phrase, eligible, limit=1, exact_only=True)):
                suggestions = (*suggestions, {"label": "Искать как реплику",
                                              "query": f"Дословная реплика «{phrase}»"})
        trace["selected_uids"] = [hit.item.uid for hit in hits[:10]]
        if bge_trace := trace.get("retrieval", {}).get("bge_m3"):
            bge_trace["selected_uids"] = [
                hit.item.uid for hit in hits[:10] if any(getattr(r, "retrieval", "") == "bge-m3" for r in hit.reasons)
            ]
        if ambiguous_short and phrase_size == 1 and len(turns) == 1 and not explicit and not suggestions:
            next_context["turns"] = []
            return reply(clarification={"question": SHORT_QUERY_QUESTION, "options": []},
                         trace=trace, warnings=warnings)
        return reply(hits, trace=trace, warnings=warnings, suggestions=suggestions,
                     message_override=f"По запросу «{query}» ничего не нашли. Можно уточнить название или описать сюжет." if ambiguous_short else None)

    def song_lookup(self, query: str, context: dict | None = None,
                    intent: SearchIntent | None = None) -> tuple[SongSearch, list[str]] | None:
        """Песня в этой реплике или в предыдущей реплике той же подборки (T-0048).

        Возвращает результат поиска и остальные реплики, из которых берутся условия каталога."""
        if not self.songs or discussion_kind(query, has_selection=bool(context and context.get("turns"))):
            return None
        turns = continuation(query, context)
        for index in range(len(turns) - 1, -1, -1):
            found = self.songs.search(turns[index], encoder=self.bge_index)
            if found.status == "none":
                continue
            # Точное название фильма или явный выбор «название» агентом остаются поиском по каталогу.
            if not found.query.cue and (self.is_exact_title(turns[index]) or (intent and intent.route == "title")):
                return None
            return found, [turn for i, turn in enumerate(turns) if i != index]
        return None

    def song_search(self, query: str, context: dict | None = None, intent: SearchIntent | None = None, *,
                    lookup: tuple[SongSearch, list[str]] | None = None) -> ConversationResult | None:
        """Ответ по уверенно узнанной песне или None, если песни в реплике нет."""
        started = perf_counter()
        lookup = lookup or self.song_lookup(query, context, intent)
        if lookup is None or lookup[0].status != "match":
            return None
        found, others = lookup
        parsed = found.query
        filter_text = ". ".join(text for text in (found.rest, *others) if text)
        parsed_filters = parse_query(AGE_BOUND.sub(r"до \1+", filter_text)) if filter_text else None
        constraints = parsed_filters.constraints if parsed_filters else Constraints()
        plan = QueryPlan(query, constraints, parsed.fragment, strategy="song",
                         reasons=list(parsed_filters.reasons) if parsed_filters else [])
        interpretation = _interpretation(plan, (), None, None, ())
        interpretation["preferences"].append(f"Песня · {found.matches[0].quote or parsed.fragment}")
        turns = continuation(query, context)
        trace = {"strategy": "song", "song": found.trace(),
                 "indexes": {"songs": self.songs.version, "scenes": self.scene.metadata["version"] if self.scene else None}}
        eligible = self._eligible(plan, ())
        by_uid: dict[str, list] = {}
        for match in found.matches:
            by_uid.setdefault(match.song.uid, []).append(match)
        hits, filtered = [], []
        for uid, matches in by_uid.items():
            item = self.items.get(uid)
            if item is None:
                continue
            if uid not in eligible:
                filtered.append((item, matches[0]))
                continue
            hits.append(Hit(item, round(matches[0].confidence, 6), len(hits) + 1,
                            [song_reason(match) for match in matches[:3]],
                            {"song": round(matches[0].confidence, 6)}))
        scene_uids = self._attach_song_scenes(hits, found, eligible)
        trace["retrieval"] = {"songs": _stage([hit.item.uid for hit in hits], started, "used"),
                              "subtitles_fts": _stage(scene_uids, started, "used" if self.scene else "no_index")}
        trace["n_after_filters"] = len(eligible)
        trace["selected_uids"] = [hit.item.uid for hit in hits[:10]]
        warnings = []
        if hits:
            first = hits[0].reasons[0]
            if len(by_uid) - len(filtered) == 1:
                message = (f"Песня «{first.song_title}» звучит в фильме «{hits[0].item.title}»."
                           if first.verified else
                           f"Песня «{first.song_title}» связана с фильмом «{hits[0].item.title}», "
                           "но эта связь пока не подтверждена источниками.")
            else:
                message = f"Цитата похожа на песни из нескольких фильмов: {len(hits)}."
            if any(match.kind == "lyric" and match.method == "hash" for match in found.matches):
                warnings.append("Совпадение найдено по фрагментам текста песни. Полный текст в каталоге не хранится.")
        elif filtered:
            item, match = filtered[0]
            year = f" ({item.year_from})" if item.year_from else ""
            message = (f"Песня «{match.song.title}» звучит в фильме «{item.title}»{year}, "
                       "но этот фильм не подходит под условия запроса.")
            trace["why_empty"] = "song_filtered_out"
        else:
            message = EMPTY
            trace["why_empty"] = "song_not_in_catalog"
        response = Response(query, plan, hits, not hits, message, warnings, trace)
        return ConversationResult(response, {"turns": turns}, interpretation, search_intents=(None,) * len(turns))

    def _add_weak_song(self, result: ConversationResult, found: SongSearch) -> None:
        """Слабое совпадение с песней — ещё один источник обычной выдачи (взвешенный RRF, как у соседних
        инструментов), а не перехват запроса. Условия каталога этой выдачи сохраняются."""
        response = result.response
        if result.clarification or result.discussion_kind:
            return
        allowed = self._eligible(QueryPlan(response.query, response.plan.constraints, ""), ())
        # Песня, которую уже вернул инструмент планировщика song_lyric, второй раз не учитывается.
        present = {reason.source for hit in response.hits for reason in hit.reasons if reason.kind == "song"}
        songs = [match for match in found.matches if match.song.uid in allowed and match.song.uid in self.items
                 and f"song:{match.song.id}" not in present]
        if not songs:
            return
        k = self.cfg.rrf_k
        scores = {hit.item.uid: 1.0 / (k + rank) for rank, hit in enumerate(response.hits, 1)}
        by_uid = {hit.item.uid: hit for hit in response.hits}
        for rank, match in enumerate(songs, 1):
            uid = match.song.uid
            hit = by_uid.get(uid)
            if hit is None:
                hit = by_uid[uid] = Hit(self.items[uid], 0.0, 0)
            hit.reasons.insert(0, song_reason(match))
            part = WEAK_SONG_WEIGHT * match.confidence / (k + rank)
            hit.score_parts["fusion.song_weak"] = round(part, 6)
            scores[uid] = scores.get(uid, 0.0) + part
        if not response.hits:
            response.message = (f"Похоже на песню «{songs[0].song.title}» из фильма «{self.items[songs[0].song.uid].title}». "
                                "Совпала только часть слов.")
        order = sorted(by_uid.values(), key=lambda hit: -scores[hit.item.uid])
        for position, hit in enumerate(order, 1):
            hit.rank = position
        response.hits = order
        response.empty = not order
        if order and response.trace.get("why_empty"):
            response.trace.pop("why_empty")
        response.trace["song"] = {**found.trace(), "mode": "weak_source", "weight": WEAK_SONG_WEIGHT}

    def _attach_song_scenes(self, hits: list[Hit], found: SongSearch, eligible: set[str]) -> list[str]:
        """Если строка песни есть и в субтитрах, добавляет фрагмент дорожки к той же карточке."""
        quote = next((match.quote for match in found.matches if match.kind == "lyric" and match.quote), "")
        if self.scene is None or not quote or len(tokens(quote, drop_stop=False)) < 3:
            return []
        try:
            scenes = self.scene.search(quote, eligible, limit=10, exact_only=True)
        except Exception:  # noqa: BLE001 - субтитры только дополняют найденную песню
            LOG.warning("Subtitle lookup for a song quote failed", exc_info=True)
            return []
        by_uid = {hit.item.uid: hit for hit in hits}
        for scene in scenes:
            hit = by_uid.get(scene.uid)
            if hit is None:
                hit = Hit(self.items[scene.uid], 0.0, len(hits) + 1)
                hits.append(hit)
                by_uid[scene.uid] = hit
            if not any(reason.kind == "scene" for reason in hit.reasons):
                hit.reasons.append(SceneReason("scene", scene.text, f"subtitles:{scene.source}", scene.source_url,
                                               scene.start_ms, scene.end_ms, scene.time_label, scene.release,
                                               scene.manifest_ref, scene.match_kind, scene.uid, scene.srt_file,
                                               scene.sha256))
        return [scene.uid for scene in scenes]

    def _topic_support(self, item, topic):
        if set(item.genres).intersection(CONCEPT_GENRES.get(topic, ())) or any(
            cid == topic for cid, _ in lexicon.find_concepts(item.title, side="q")
        ):
            return 2
        meta = self.mood.meta.get(item.uid)
        vocabulary = lexicon.topic_vocabulary(topic)
        synopsis = vocabulary.intersection(stems(item.synopsis))
        if len(synopsis) >= 2:
            return 2
        description = vocabulary.intersection(stems(meta.description)) if meta else set()
        # The short and long synopsis often paraphrase the same passing mention.
        return int(len(description) >= 2)

    def _eligible(self, plan, actors) -> set[str]:
        mask = self.base.index.filter_mask(plan.constraints)
        eligible = {item.uid for item, keep in zip(self.base.items, mask) if keep}
        for actor in actors:
            eligible.intersection_update(actor.uids)
        if plan.not_terms:
            excluded, _ = self.base.index.exclusion_mask(plan, self.cfg.semantic)
            eligible.difference_update(item.uid for item, skip in zip(self.base.items, excluded) if skip)
            if self.tone_mode != "legacy" and "любв" in plan.not_terms:
                # The love lexicon misses explicit relationship breakups without a love word.
                eligible = {uid for uid in eligible if not ROMANTIC_BREAKUP.search(self.items[uid].synopsis)}
        return eligible

    def _retrieve_story(self, catalogue_hits, story, eligible, explicit_scene, recall, strict_quote,
                        episode_question=False, *, recovered_quote="", topic=None, catalogue_source="catalog_text",
                        route="", retry_focus="", scene_cue=False, stills_allowed=False):
        lookup = retry_focus or story
        requested = set(stems(lookup))
        started = perf_counter()
        plots = self.plot.search(lookup, eligible, limit=16) if requested and not strict_quote else []
        plot_status = "exact_quote_only" if strict_quote else ("used" if requested else "no_story")
        stages = {"synopses": _stage([p.uid for p in plots], started, plot_status)}
        started = perf_counter()
        use_dialogue = not (topic or route == "plot")
        scenes = (self.scene.search(recovered_quote or lookup, eligible, limit=30, exact_only=strict_quote)
                  if self.scene is not None and use_dialogue and (requested or strict_quote) else [])
        if recovered_quote:
            scenes = [replace(scene, match_kind="lexical") for scene in scenes]
        lexical_status = ("whole_title_topic" if not use_dialogue else "no_story" if not (requested or strict_quote)
                          else ("used" if self.scene is not None else "no_index"))
        stages["subtitles_fts"] = _stage([s.uid for s in scenes], started, lexical_status)
        facts = [
            (uid, reason) for uid, words, reason in self.story_facts
            if not strict_quote and uid in eligible and len(requested & words) >= max(2, (len(requested) + 1) // 2)
        ]

        started = perf_counter()
        dense = []
        if self.vectors is None:
            vector_status = "disabled"
        elif strict_quote:
            vector_status = "exact_quote_only"
        elif not requested:
            vector_status = "no_story"
        elif any(scene.match_kind == "exact" for scene in scenes):
            vector_status = "exact_lexical_match"
        elif not explicit_scene:
            vector_status = "plot_intent"
        elif len(requested) < 2:
            vector_status = "short_query"
        else:
            try:
                dense = self.vectors.search(lookup, eligible, limit=8)
                vector_status = "used"
            except (ImportError, OSError, RuntimeError, ValueError):
                LOG.warning("Optional scene vector search failed", exc_info=True)
                vector_status = "unavailable"
        stages["subtitles_e5"] = _stage([s.uid for s in dense], started, vector_status)
        check_stills = self.stills.status != "off" and stills_allowed and not (strict_quote or episode_question) and bool(requested)
        query_vector = self.stills.query_vector(self.bge_index, lookup) if check_stills else None
        semantic, stages["bge_m3"] = bge_retrieval.retrieve(
            self.bge_index, lookup, eligible, self.items, self.movie_ids, strict_quote=strict_quote,
            episode_only=episode_question, topic=topic, synopsis_only=route == "plot", query_vector=query_vector)
        hits, sources = self._combine(catalogue_hits, plots, scenes, dense, facts, recall, explicit_scene, semantic,
                                      catalogue_source=catalogue_source, scene_cue=scene_cue)
        if check_stills:
            frames, stages["stills_bge"] = self.stills.search(self.bge_index, lookup, eligible, query_vector=query_vector)
            by_uid = {hit.item.uid: hit for hit in hits}
            for _, reason in frames:
                if reason.uid not in by_uid:
                    hit = Hit(self.items[reason.uid], 0.0, 0)
                    by_uid[reason.uid] = hit
                    hits.append(hit)
                by_uid[reason.uid].reasons.insert(0, reason)
                sources.setdefault("stills_bge", []).append(reason.uid)
        return hits, {"scene_candidates": len(scenes) + len(dense), "external_story_facts": len(facts),
                      "scene_vector_search": vector_status, "retrieval": stages}, sources

    def _combine(self, catalogue_hits, plots, scenes, dense, facts, recall, explicit_scene, semantic=(), *,
                 catalogue_source="catalog_text", scene_cue=False):
        """Attach the evidence of every retriever and return its ranked candidate list.

        Returns the hits (catalogue order, then new candidates) and ``{source: [uid, …]}``; each
        source keeps its own order. Scores are assigned later by one weighted RRF (``_fuse``)."""
        hits = {hit.item.uid: hit for hit in catalogue_hits}
        sources = {catalogue_source: list(hits)} if hits else {}
        if self.bge_index is None and catalogue_hits and not explicit_scene and not facts:
            plots = ()
        if not plots and not scenes and not dense and not facts and not semantic:
            return list(catalogue_hits), sources
        for match in plots:
            item = self.items[match.uid]
            hit = hits.setdefault(match.uid, Hit(item, 0.0, 0))
            hit.reasons.insert(0, Reason("story", f"Похожее описание в каталоге. {match.excerpt}",
                                         "catalog:synopsis", item.url))
            sources.setdefault("plot_lexical" if match.match_kind == "lexical" else "plot_dense", []).append(match.uid)

        # Subtitles are evidence for a quote or a described scene. A bare list of themes («X и Y») or a
        # story without such a cue matches common words in unrelated dialogue, so subtitles only explain
        # titles that the catalogue, synopses or facts already found, and never become candidates alone.
        attach_only = not (explicit_scene or scene_cue)
        for stream, dense_stream in ((scenes, False), (dense, True)):
            seen = set()
            for scene in stream:
                uid = scene.uid
                if uid in seen or (attach_only and uid not in hits):
                    continue
                seen.add(uid)
                hit = hits.setdefault(uid, Hit(self.items[uid], 0.0, 0))
                if not any(reason.kind == "scene" for reason in hit.reasons):
                    text = f"Похожий фрагмент реплик. {scene.text}" if scene.match_kind == "semantic" else scene.text
                    reason = SceneReason("scene", text, f"subtitles:{scene.source}", scene.source_url,
                                         scene.start_ms, scene.end_ms, scene.time_label, scene.release,
                                         scene.manifest_ref, scene.match_kind, scene.uid, scene.srt_file, scene.sha256)
                    hit.reasons.insert(0 if explicit_scene or not hit.reasons else 1, reason)
                if not attach_only:
                    name = ("scene_dense" if dense_stream else
                            "scene_exact" if scene.match_kind == "exact" else "scene_lexical")
                    sources.setdefault(name, []).append(uid)
        for uid, reason in facts:
            hit = hits.setdefault(uid, Hit(self.items[uid], 0.0, 0))
            hit.reasons.insert(0, reason)
            sources.setdefault("story_facts", []).append(uid)
        # A long series or a densely overlapping subtitle track still gets
        # just one BGE rank vote. Keep each independently sourced explanation.
        for _, reason in semantic:
            uid = reason.uid
            hit = hits.setdefault(uid, Hit(self.items[uid], 0.0, 0))
            sources.setdefault("bge_m3", []).append(uid)
            if hit.reasons and hit.reasons[0].kind in {"scene", "story", "episode"}:
                hit.reasons.append(reason)
            else:
                hit.reasons.insert(0, reason)
        return list(hits.values()), sources

    def _fuse(self, hits, sources, preferences, plan_types, trace, *, query_texts=None, rerank_skip=None):
        """One weighted RRF over the retrievers and soft preferences (``planner.ranking``).

        Weights come from ``RankConfig.rrf_weights`` scaled by ``plan_weight_boosts`` for the plan
        types. Each source's contribution is kept in ``score_parts`` and ``trace["fusion"]``."""
        weights = plan_weights(self.cfg, plan_types)
        if "occasion_pref" in preferences:
            weights.setdefault("occasion_pref", OCCASION_WEIGHT)
        fusion = fuse_sources(sources, weights, k=self.cfg.rrf_k,
                              candidates=[hit.item.uid for hit in hits], preferences=preferences)
        by_uid = {hit.item.uid: hit for hit in hits}
        second_stage = None
        if query_texts is not None or rerank_skip is not None:
            def document(uid, kind):
                return (self._rerank_plot_document(uid) if kind == "plot"
                        else scene_document(uid, by_uid[uid].reasons))

            result = self.reranker.rank(fusion.order, query_texts=query_texts or {}, documents=document,
                                        rank_cfg=self.cfg, deadline=float("inf"), skip=rerank_skip)
            trace["rerank"] = result.trace
            if result.status == "used":
                fusion.order = result.order
                second_stage = {"method": "weighted_rrf", "lists": result.trace["lists"],
                                "weights": result.trace["weights"], "partial": result.trace["partial"]}
        fused = []
        for entry in fusion.order:
            hit = by_uid[entry.uid]
            hit.score = entry.score
            hit.score_parts.update({name if name.startswith("rerank.") else f"fusion.{name}": round(part, 6)
                                    for name, part in entry.parts.items()})
            fused.append(hit)
        trace["fusion"] = {**fusion.trace(), "plan_types": list(dict.fromkeys(plan_types))}
        if second_stage is not None:
            trace["fusion"]["second_stage"] = second_stage
        return fused


def _stage(uids: list[str], started: float, status: str) -> dict:
    return {"status": status, "count": len(uids), "candidate_uids": list(dict.fromkeys(uids))[:12],
            "ms": round((perf_counter() - started) * 1000, 2)}


def _within_duration(runtime, duration: Duration) -> bool:
    seconds = runtime.get("seconds", runtime["minutes"] * 60)
    limit = duration.maximum * 60
    return seconds <= limit if duration.inclusive else seconds < limit
