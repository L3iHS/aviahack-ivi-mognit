"""Search and explanations for one turn of the Seans conversation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from time import perf_counter

from .agent import Agent
from .credits import ActorMatch, CreditIndex
from .enrich import MOOD_RULES
from .film_tone import VERSION as FILM_TONE_VERSION, FilmToneIndex
from .mood import VERSION as MOOD_VERSION, MoodIndex, MoodMatch, detect_mood
from .plot_search import PlotSearch
from .query import parse_query
from .scene_search import SceneIndex
from .scene_vectors import SceneVectorIndex
from .text import normalize, stems, tokens
from .title_parts import verified_parts
from .types import Constraints, Hit, Item, QueryPlan, Reason, Response
from .viewer_intent import TonePreference, detect_viewer_intent

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOG = logging.getLogger(__name__)
EMPTY = "В текущей подборке ничего не нашли"
MAX_TURNS = 8
FOLLOW_UP = re.compile(
    r"^(?:(?:а\s+|давай\s+|и\s+|можно\s+)?(?:только|без|желательно|обязательно|"
    r"не\s+(?:выше|ниже|дольше|старше)|до|меньше|максимум|после|короче|поспокойнее|поновее|"
    r"с\s+участием|где)|(?:а|и)\s+(?:там|если|с\s+тем\s+же))\b", re.I
)
RECALL = re.compile(r"\b(?:помню|как называл\w*|что за фильм|найди (?:момент|сцену))\b", re.I)
SCENE_CUE = re.compile(r"\b(?:где|в котором)\b", re.I)
EXPLICIT_SCENE = re.compile(
    r"\b(?:(?:сцен|реплик|цитат)(?:а|у|е|ы|и|ой|ам|ами|ах)|момент(?:а|ом|е|ы)?)\b", re.I,
)
QUOTED_TEXT = re.compile(r'«([^»]+)»|„([^“]+)“|“([^”]+)”|"([^"]+)"')
LITERAL_QUOTE_CUE = re.compile(r"\b(?:реплик\w*|цитат\w*|фраз(?:[ауеы]|ой)|дословн\w*)\b", re.I)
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
TITLE_YEAR = re.compile(r"^(.*?)\s*[, (]\s*((?:19|20)\d\d)(?:\s*года?)?\s*\)?$")
TITLE_EXCLUSION = re.compile(r"^(?:без|кроме|исключи(?:ть)?|не)\s+(.+)$", re.I)
YEAR_PREPOSITIONS = {"в", "до", "от", "по", "после", "с"}
AGE_BOUND = re.compile(r"\bне\s+(?:выше|старше|больше)\s+(\d{1,2})\s*\+", re.I)
RELEASE_YEAR_MARKER = re.compile(
    r"\b(?:вышедш\w+|снят\w+|выпущенн\w+)\s+(?=(?:(?:в|до|после|с)\s+)?(?:19|20)\d{2}\b)", re.I,
)
PREFERENCE_MARKER = re.compile(r"\b(?:желательно|предпочтительно)\b", re.I)
RATING_SOURCE = re.compile(r"\b(рейтинг\w*|оценк[аиуе])\s+иви\b", re.I)
FILLER = {"выбрать", "давай", "настроение", "что-нибудь", "что-то"}
PART_NAMES = {"whole": "Настроение", "beginning": "Начало", "middle": "Середина", "ending": "Финал"}
OPEN_TONES = (("cozy", "Спокойное"), ("funny", "Смешное"), ("tense", "Напряжённое"))
TIME = re.compile(
    r"(?P<soft>желательно|лучше|предпочтительно)?\s*"
    r"(?P<bound>до|максимум|меньше|не\s+(?:дольше|более|длиннее|больше))\s+"
    r"(?P<amount>(?:\d{1,3}\s*ч(?:ас(?:а|ов)?)?\.?\s*(?:\d{1,2}\s*(?:мин(?:ут[ыа]?)?\.?)?)?)|"
    r"(?:\d{1,3}\s*мин(?:ут[ыа]?)?\.?)|(?:полутора|полтора|двух|двумя)\s+час\w*|час(?:а)?)\b",
    re.I,
)
UNVERIFIABLE = re.compile(
    r"\bбез\s+(?:насилия|жестокости|крови|мата)\b|\bв\s+оригинальной\s+озвучке\b|"
    r"\b(?:до|свыше|меньше|больше)\s+\d+\s+(?:серий|сезонов)\b", re.I,
)
ROMANTIC_BREAKUP = re.compile(r"\bна\s+(?:грани|пороге)\s+(?:развода|расставания)\b", re.I)


@dataclass(frozen=True)
class Duration:
    maximum: int
    preferred: bool
    inclusive: bool = True


@dataclass
class SceneReason(Reason):
    start_ms: int = 0
    end_ms: int = 0
    time_label: str = "время в дорожке"
    release: str = ""
    manifest_ref: str = ""
    match_kind: str = "lexical"


@dataclass
class ConversationResult:
    response: Response
    context: dict
    interpretation: dict
    clarification: dict | None = None
    suggestions: tuple[dict, ...] = ()

    @property
    def status(self) -> str:
        if self.clarification:
            return "needs_clarification"
        return "ok" if self.response.hits else "no_results"


class InvalidContext(ValueError):
    pass


def continuation(query: str, context: dict | None) -> list[str]:
    previous = context.get("turns", []) if context else []
    if not isinstance(previous, list) or len(previous) > MAX_TURNS or not all(
        isinstance(turn, str) and 0 < len(turn) <= 500 for turn in previous
    ):
        raise InvalidContext("Некорректный контекст поиска.")
    keep_previous = bool(context and (context.get("refine") is True or context.get("awaiting") is True))
    if not previous or not (keep_previous or FOLLOW_UP.match(query)):
        return [query]
    if len(previous) >= MAX_TURNS:
        raise InvalidContext("Для новой подборки начните новый поиск.")
    return [*previous, query]


def parse_duration(query: str) -> tuple[str, Duration | None]:
    candidates = list(TIME.finditer(query))
    if not candidates:
        return query, None

    match = candidates[-1]
    amount = match["amount"].lower()
    values = [int(value) for value in re.findall(r"\d+", amount)]
    if not values:
        maximum = 90 if amount.startswith(("полутора", "полтора")) else (
            120 if amount.startswith(("двух", "двумя")) else 60
        )
    elif re.search(r"\d\s*ч", amount):
        maximum = values[0] * 60 + (values[1] if len(values) > 1 else 0)
    else:
        maximum = values[0]
    inclusive = match["bound"].lower() != "меньше"
    return TIME.sub(" ", query).strip(), Duration(maximum, bool(match["soft"]), inclusive)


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


def split_literal_quote(text: str) -> tuple[str, str]:
    quote = QUOTED_TEXT.search(text)
    if quote:
        outer = f"{text[:quote.start()]} {text[quote.end():]}".strip(" ,.?!;")
        if (not outer or QUOTE_QUESTION.match(outer) or LITERAL_QUOTE_CUE.search(outer)
                or (quote.start() == 0 and FOLLOW_UP.match(outer))):
            return outer, next(part.strip() for part in quote.groups() if part is not None)
    question = QUOTE_QUESTION.match(text)
    if question:
        quote_text, *tail = SCENE_FILTER_TAIL.split(text[question.end():], maxsplit=1)
        if quote_text := quote_text.strip(" ,.?!;"):
            return ". ".join([question["scope"], *tail]), quote_text
    return text, ""


def refine_catalog(plan: QueryPlan, turns: list[str], parse_intent=detect_mood, *, strict_quote: bool = False) -> None:
    if len(turns) < 2:
        return
    merged: dict = {}
    for turn in turns:
        cleaned, _ = parse_duration(parse_intent(turn).remaining_query)
        filters = AGE_BOUND.sub(r"до \1+", cleaned)
        if not strict_quote:
            filters, _ = split_story(filters)
        parsed = parse_query(RATING_SOURCE.sub(r"\1", filters)).constraints
        if parsed.year_min is not None or parsed.year_max is not None:
            merged.update(year_min=parsed.year_min, year_max=parsed.year_max)
        for atom in fields(Constraints):
            value = getattr(parsed, atom.name)
            if value is not None and value != set():
                merged[atom.name] = value
    plan.constraints = replace(plan.constraints, **merged)


def _interpretation(plan, actors, duration, tone_preferences) -> dict[str, list[str]]:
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
    if constraints.rating_min is not None:
        strict.append(f"Рейтинг Иви от {constraints.rating_min:g}")
    if constraints.rating_max is not None:
        strict.append(f"Рейтинг Иви до {constraints.rating_max:g}")
    strict.extend(f"Актёр · {actor.name}" for actor in actors)
    if duration:
        label = "До" if duration.inclusive else "Меньше"
        (preferences if duration.preferred else strict).append(f"{label} {duration.maximum} минут")
    for wanted in tone_preferences:
        label = MOOD_RULES.get(f"mood.{wanted.tone}", ("эмоционально тяжёлое",))[0]
        prefix = PART_NAMES[wanted.part]
        preferences.append(f"{prefix} · {'избегать: ' if wanted.excluded else ''}{label}")
    return {"strict": strict, "preferences": preferences}


class SessionSearch:
    def __init__(self, base: Agent, scenes_path: Path = DATA_DIR / "scenes.db", *,
                 scene_vectors: Path | None = None, scene_model: Path | None = None,
                 plot_vectors: Path | None = None, tone_mode: str = "profile"):
        if tone_mode not in {"legacy", "structured_legacy", "profile"}:
            raise ValueError(f"Unknown tone mode: {tone_mode}")
        self.base = base
        self.credit = CreditIndex(base.items)
        self.tone_mode = tone_mode
        self.mood = MoodIndex(base.items, base.enrichment)
        self.film_tone = FilmToneIndex(base.items) if tone_mode == "profile" else None
        self.scene = SceneIndex(scenes_path) if scenes_path.is_file() else None
        try:
            self.plot = PlotSearch(base.items, index_path=plot_vectors,
                                   model_path=scene_model if plot_vectors is not None else None)
        except (OSError, KeyError, ValueError):
            LOG.warning("Could not load optional plot vectors", exc_info=True)
            self.plot = PlotSearch(base.items)
        self.vectors = None
        if scene_vectors is not None and scene_model is not None:
            try:
                self.vectors = SceneVectorIndex(scene_vectors, scenes_path, scene_model)
            except (OSError, KeyError, ValueError):
                LOG.warning("Could not load optional scene vectors", exc_info=True)
        self.cfg = replace(base.cfg, relax=False, allow_partial=False)
        self.items = {item.uid: item for item in base.items}
        self.by_title: dict[str, list[Item]] = {}
        self.movie_ids = {item.id for item in base.items if item.kind == "movie"}
        for item in base.items:
            self.by_title.setdefault(normalize(item.title), []).append(item)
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

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
        if self.vectors is not None:
            self.vectors.close()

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

    def _title(self, query: str) -> tuple[list[Item], str, bool]:
        if items := self.by_title.get(normalize(query)):
            return items, "", False
        prefix = TITLE_PREFIX.match(query)
        only, kind = prefix.groups()
        candidate = query[prefix.end():]
        if items := self.by_title.get(normalize(candidate)):
            return items, kind or "", bool(only)
        year = TITLE_YEAR.fullmatch(candidate)
        if year and year[1].casefold() not in YEAR_PREPOSITIONS:
            items = self.by_title.get(normalize(year[1]), [])
            if items:
                return items, f"{kind or ''} {year[2]} года".strip(), True
        return [], query, False

    def _bare_quote(self, query: str) -> bool:
        """Recognize short dialogue without taking over a catalogue or mood request."""
        words = tokens(query, drop_stop=False)
        if not 2 <= len(words) <= 16:
            return False
        addressed = bool(ADDRESS_PRONOUNS.intersection(words))
        if not addressed and not SPEAKER_PRONOUNS.intersection(words):
            return False
        if any(cue.search(query) for cue in (VIEWING_REQUEST, FOLLOW_UP, RECALL, EXPLICIT_SCENE, PERSON_CUE)):
            return False
        mood = detect_mood(query)
        _, duration = parse_duration(query)
        if mood.tone or duration or not parse_query(query).constraints.is_empty() or UNVERIFIABLE.search(query):
            return False
        # A first-person sentence can also describe the viewer. Require a track match.
        return addressed or bool(self.scene and self.scene.search(query, limit=1, exact_only=True))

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

    def search(self, query: str, context: dict | None = None) -> ConversationResult:
        turns = continuation(query, context)
        full_query = ". ".join(turns)
        direct = []
        exact_only = False
        search_turns = []
        literal_quote = ""
        excluded_titles = {}
        for index, text in enumerate(turns):
            titles, remainder, only = self._title(text)
            if not titles and "," in text:
                head, tail = text.split(",", 1)
                if FOLLOW_UP.match(tail.strip()):
                    titles, remainder, only = self._title(head)
                    if titles:
                        remainder = " ".join(filter(None, (remainder, tail.strip())))
            if titles:
                direct, exact_only = titles, only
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
            if not quote and index == 0 and self._bare_quote(text):
                filters, quote = "", text
            if quote:
                literal_quote = quote
            if filters:
                search_turns.append(filters)
        credit, search_turns, choice = self._resolve_actors(search_turns, bool(context and context.get("awaiting") is True))
        if choice and query == choice[0]:
            turns[-1] = choice[1]
        legacy = self.tone_mode == "legacy"
        parse_intent = detect_mood if legacy else detect_viewer_intent
        mood = parse_intent(credit.remaining_query)
        if legacy:
            tone_preferences = (TonePreference(mood.tone, "whole", False, ""),) if mood.tone else ()
            viewer_trace = {}
        else:
            tone_preferences = mood.preferences
            viewer_trace = {"viewer_intent": {**asdict(mood), "open_situation": mood.open_situation}}
        positive = tuple(wanted for wanted in tone_preferences if not wanted.excluded)
        negative = tuple(wanted for wanted in tone_preferences if wanted.excluded)
        cleaned, duration = parse_duration(mood.remaining_query)
        cleaned = AGE_BOUND.sub(r"до \1+", cleaned)
        if tone_preferences:
            cleaned = PREFERENCE_MARKER.sub(" ", cleaned)
        strict_quote = bool(literal_quote)
        recall = bool(RECALL.search(full_query))
        explicit_scene = strict_quote or recall or bool(EXPLICIT_SCENE.search(cleaned))
        scene_intent = explicit_scene or bool(SCENE_CUE.search(cleaned))
        filters, supplied_story = (cleaned, "") if strict_quote else split_story(cleaned)
        if scene_intent and not supplied_story and not PERSON_CUE.search(filters):
            filters = filters.lower()
        filters = RATING_SOURCE.sub(r"\1", RELEASE_YEAR_MARKER.sub("", filters))
        plan = parse_query(filters)
        refine_catalog(plan, search_turns, parse_intent, strict_quote=strict_quote)
        story = literal_quote or SCENE_PREFIX.sub("", supplied_story or plan.semantic_text).strip()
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
        open_selection = not legacy and mood.open_situation and not (story or direct or negative)
        interpretation = _interpretation(plan, credit.matches, duration, tone_preferences)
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
            interpretation["strict"].append("Дословная реплика")
        title_reasons = {item.uid: Reason("title", "Совпадает название", "catalog:title", item.url) for item in direct}
        if len(direct) == 1 and not (exact_only or story):
            title_reasons.update(self.related_parts.get(direct[0].uid, {}))
        if direct:
            scope = "Название или другая часть" if len(title_reasons) > len(direct) else "Название"
            interpretation["strict"].insert(0, f"{scope} · {direct[0].title}")
        for title in dict.fromkeys(excluded_titles.values()):
            interpretation["strict"].append(f"Исключить название · {title}")
        next_context = {"turns": turns}

        def reply(hits=None, clarification=None, trace=None, warnings=None, suggestions=()):
            hits = hits or []
            message = clarification["question"] if clarification else (
                f"В подборке: {len(hits)}" if hits else EMPTY
            )
            if open_selection and hits:
                message = "Подборка с разным настроением" if len(hits) > 1 else "Вариант для просмотра"
            elif 0 < len(hits) < 5:
                count = "одно совпадение" if len(hits) == 1 else f"{len(hits)} совпадения"
                message = f"В текущей подборке нашлось только {count}."
            if clarification:
                next_context["awaiting"] = True
            versions = {"mood": MOOD_VERSION, "scenes": self.scene.metadata["version"] if self.scene else None,
                        "scene_vectors": self.vectors.metadata["version"] if self.vectors else None,
                        "plot_vectors": self.plot.vector_version,
                        "film_tone": FILM_TONE_VERSION if self.film_tone else None}
            response = Response(query, plan, hits, not hits, message, warnings or [],
                                {"indexes": versions, **viewer_trace, **(trace or {})})
            return ConversationResult(response, next_context, interpretation, clarification, suggestions)

        if credit.ambiguous:
            return reply(clarification={
                "question": "Какого актёра вы имеете в виду?",
                "options": list(self._actor_options(credit.ambiguous))[:5],
            })
        if credit.unknown or credit.excluded or UNVERIFIABLE.search(". ".join(search_turns)) or any(
            reason.startswith(("UNSUPPORTED:", "CONFLICT:")) for reason in plan.reasons
        ):
            return reply(trace={"why_empty": "unsupported_required_condition"})
        explicit = not plan.constraints.is_empty() or bool(credit.matches or duration or direct or plan.not_terms)
        if not (explicit or tone_preferences or story or plan.constraints.sort or open_selection):
            return reply(clarification={
                "question": "Что хочется посмотреть — что-то спокойное, смешное или напряжённое?",
                "options": [label for _, label in OPEN_TONES],
            })
        eligible = self._eligible(plan, credit.matches)
        if direct:
            eligible.intersection_update(title_reasons)
            eligible.difference_update(excluded_titles)
        if duration and not duration.preferred and eligible:
            with_runtime = {uid: value for uid in eligible if (value := self.credit.runtime(uid))}
            if not with_runtime:
                return reply(trace={"why_empty": "missing_duration"},
                             warnings=["У подходящих позиций пока нет подтверждённой длительности."])
            eligible = {uid for uid, value in with_runtime.items() if _within_duration(value, duration)}
        if (not legacy and mood.situation and not (story or direct or plan.constraints.kinds
                                                   or plan.constraints.categories_any)):
            movies = {uid for uid in eligible if self.items[uid].kind == "movie"
                      and "Шоу" not in self.items[uid].categories}
            eligible = movies or eligible
        if not eligible:
            year = plan.constraints.year_min
            suggestions = ()
            if year is not None and year == plan.constraints.year_max and not (duration or story):
                relaxed = replace(plan, constraints=replace(plan.constraints, year_max=None))
                options = self._eligible(relaxed, credit.matches)
                if direct:
                    options.intersection_update(title_reasons)
                    options.difference_update(excluded_titles)
                if options:
                    suggestions = ({"label": f"С {year} года", "query": f"Только с {year} года"},)
            return reply(trace={"why_empty": "no_catalogue_candidates"}, suggestions=suggestions)
        if negative:
            eligible = {uid for uid in eligible if not any(
                self._tone_evidence(uid, wanted.tone, wanted.part) for wanted in negative
            )}
            if not eligible:
                return reply(trace={"why_empty": "excluded_mood"})
        tone_matches = {}
        if positive:
            require_all = any(wanted.part != "whole" for wanted in positive) or not (explicit or story)
            for uid in eligible:
                matches = [match for wanted in positive
                           if (match := self._tone_evidence(uid, wanted.tone, wanted.part)) is not None]
                if matches and (not require_all or len(matches) == len(positive)):
                    tone_matches[uid] = matches
            if require_all:
                eligible.intersection_update(tone_matches)
            if not eligible:
                return reply(trace={"why_empty": "no_supported_mood_match"})

        warnings = []
        if strict_quote:
            hits, trace = self._retrieve_story([], story, eligible, explicit_scene, recall, strict_quote)
            trace["n_after_filters"] = len(eligible)
        elif direct and not story:
            matching_titles = sorted((self.items[uid] for uid in eligible),
                                     key=lambda item: (title_reasons[item.uid].kind != "title",
                                                       item.year_from or 9999, item.uid))
            hits = [
                Hit(item, 1.0 if title_reasons[item.uid].kind == "title" else 0.5, index, [title_reasons[item.uid]])
                for index, item in enumerate(matching_titles, 1)
            ]
            trace = {"strategy": "title", "n_after_filters": len(eligible)}
        else:
            started = perf_counter()
            base = self.base.search(
                cleaned, k=len(eligible), plan=plan, cfg=self.cfg, allowed_uids=eligible
            )
            warnings = base.warnings
            if legacy and positive and not story and not explicit:
                tone_plan = parse_query(credit.remaining_query)
                tone_prior = self.base.search(credit.remaining_query, k=len(eligible), plan=tone_plan,
                                              allowed_uids=eligible)
                if tone_prior.hits:
                    by_uid = {hit.item.uid: hit for hit in tone_prior.hits}
                    base.hits = [*by_uid.values(), *(hit for hit in base.hits if hit.item.uid not in by_uid)]
                    for rank, hit in enumerate(base.hits, 1):
                        hit.score = 1 / (10 + rank)
                    base.trace = {**base.trace, "tone_catalogue_prior": len(by_uid),
                                  "semantic_used": tone_prior.trace["semantic_used"]}
            stages = {"catalogue": _stage([hit.item.uid for hit in base.hits], started, "used")}
            hits, extra_trace = self._retrieve_story(base.hits, story, eligible, explicit_scene, recall, strict_quote)
            stages.update(extra_trace.pop("retrieval"))
            trace = {**base.trace, **extra_trace, "n_after_filters": len(eligible), "retrieval": stages}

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
            specifics = []
            matches = tone_matches.get(hit.item.uid, ())
            for tone in matches:
                specifics.append(Reason("mood", tone.text, tone.source, tone.url))
                hit.score += tone.score / len(positive)
            for actor in credit.matches:
                if evidence := self.credit.evidence(hit.item.uid, actor):
                    specifics.append(Reason(
                        "actor", f"В ролях — {evidence['name']}", evidence["source"], evidence["url"]
                    ))
            if duration and (runtime := self.credit.runtime(hit.item.uid)):
                if not duration.preferred or _within_duration(runtime, duration):
                    minutes, seconds = divmod(runtime.get("seconds", runtime["minutes"] * 60), 60)
                    length = f"{minutes} мин" + (f" {seconds} с" if seconds else "")
                    specifics.append(Reason(
                        "filter", f"Длительность — {length}", "ivi:duration", runtime["url"]
                    ))
                    if duration.preferred:
                        hit.score += 0.1
            hit.reasons = specifics + hit.reasons
            if hit.item.kind == "series" and hit.item.id in self.movie_ids:
                original_url = hit.item.url
                hit.item = replace(hit.item, url="")
                hit.reasons = [
                    replace(reason, url=None) if reason.url == original_url else reason for reason in hit.reasons
                ]
        if plan.constraints.sort and not open_selection:
            criterion = {
                "rating": lambda item: -(item.rating or 0),
                "year_desc": lambda item: -(item.year_from or 0),
                "year_asc": lambda item: item.year_from or 9999,
            }[plan.constraints.sort]
            hits.sort(key=lambda hit: (criterion(hit.item), -hit.score))
        elif not open_selection and (positive or (duration and duration.preferred)):
            hits.sort(key=lambda hit: -hit.score)
        if plan.top_n is not None:
            hits = hits[:plan.top_n]
        for position, hit in enumerate(hits, 1):
            hit.rank = position
            hit.score = round(hit.score, 4)
        if not hits:
            trace["why_empty"] = "no_supported_match"
        trace["selected_uids"] = [hit.item.uid for hit in hits[:10]]
        return reply(hits, trace=trace, warnings=warnings if hits else None, suggestions=suggestions)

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

    def _retrieve_story(self, catalogue_hits, story, eligible, explicit_scene, recall, strict_quote):
        requested = set(stems(story))
        started = perf_counter()
        plots = self.plot.search(story, eligible, limit=16) if requested and not strict_quote else []
        plot_status = "exact_quote_only" if strict_quote else ("used" if requested else "no_story")
        stages = {"synopses": _stage([p.uid for p in plots], started, plot_status)}
        started = perf_counter()
        scenes = (self.scene.search(story, eligible, limit=30, exact_only=strict_quote)
                  if self.scene is not None and (requested or strict_quote) else [])
        lexical_status = ("no_story" if not (requested or strict_quote)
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
                dense = self.vectors.search(story, eligible, limit=8)
                vector_status = "used"
            except (ImportError, OSError, RuntimeError, ValueError):
                LOG.warning("Optional scene vector search failed", exc_info=True)
                vector_status = "unavailable"
        stages["subtitles_e5"] = _stage([s.uid for s in dense], started, vector_status)
        hits = self._combine(catalogue_hits, plots, scenes, dense, facts, recall, explicit_scene)
        return hits, {"scene_candidates": len(scenes) + len(dense), "external_story_facts": len(facts),
                      "scene_vector_search": vector_status, "retrieval": stages}

    def _combine(self, catalogue_hits, plots, scenes, dense, facts, recall, explicit_scene):
        hits = {hit.item.uid: hit for hit in catalogue_hits}
        if catalogue_hits and not explicit_scene and not facts:
            plots = ()
        if not plots and not scenes and not dense and not facts:
            return catalogue_hits
        scores = {hit.item.uid: 1.4 / (10 + hit.rank) for hit in catalogue_hits}
        for rank, match in enumerate(plots, 1):
            item = self.items[match.uid]
            hit = hits.setdefault(match.uid, Hit(item, 0.0, 0))
            hit.reasons.insert(0, Reason("story", f"Похожее описание в каталоге. {match.excerpt}",
                                         "catalog:synopsis", item.url))
            weight = (0.8 + match.score) if match.match_kind == "lexical" else (0.35 + match.score)
            scores[match.uid] = scores.get(match.uid, 0.0) + weight / (10 + rank)

        attach_only = not explicit_scene and bool(hits or facts)
        for stream, weight in ((scenes, 2.5 if recall else 1.2), (dense, 0.8)):
            seen = set()
            for rank, scene in enumerate(stream, 1):
                uid = scene.uid
                if uid in seen or (attach_only and uid not in hits):
                    continue
                seen.add(uid)
                hit = hits.setdefault(uid, Hit(self.items[uid], 0.0, 0))
                if not any(reason.kind == "scene" for reason in hit.reasons):
                    text = f"Похожий фрагмент реплик. {scene.text}" if scene.match_kind == "semantic" else scene.text
                    reason = SceneReason("scene", text, f"subtitles:{scene.source}", scene.source_url,
                                         scene.start_ms, scene.end_ms, scene.time_label, scene.release,
                                         scene.manifest_ref, scene.match_kind)
                    hit.reasons.insert(0 if explicit_scene or not hit.reasons else 1, reason)
                if not attach_only:
                    vote = 3.2 if explicit_scene and scene.match_kind == "exact" else weight
                    scores[uid] = scores.get(uid, 0.0) + vote / (10 + rank)
        for rank, (uid, reason) in enumerate(facts, 1):
            hit = hits.setdefault(uid, Hit(self.items[uid], 0.0, 0))
            hit.reasons.insert(0, reason)
            scores[uid] = scores.get(uid, 0.0) + (2.5 if recall else 1.2) / (10 + rank)
        for uid, hit in hits.items():
            hit.score = scores[uid]
        return sorted(hits.values(), key=lambda hit: (-hit.score, hit.item.uid))


def _stage(uids: list[str], started: float, status: str) -> dict:
    return {"status": status, "count": len(uids), "candidate_uids": list(dict.fromkeys(uids))[:12],
            "ms": round((perf_counter() - started) * 1000, 2)}


def _within_duration(runtime, duration: Duration) -> bool:
    seconds = runtime.get("seconds", runtime["minutes"] * 60)
    limit = duration.maximum * 60
    return seconds <= limit if duration.inclusive else seconds < limit
