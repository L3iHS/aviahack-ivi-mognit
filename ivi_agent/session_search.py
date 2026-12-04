"""Search and explanations for one turn of the Seans conversation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .agent import Agent
from .credits import ActorMatch, CreditIndex
from .enrich import MOOD_RULES
from .mood import VERSION as MOOD_VERSION, MoodIndex, detect_mood
from .query import parse_query
from .scene_search import SceneIndex
from .scene_vectors import SceneVectorIndex
from .text import normalize, stems, tokens
from .types import Constraints, Hit, Item, QueryPlan, Reason, Response

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOG = logging.getLogger(__name__)
EMPTY = "В текущей подборке ничего не нашли"
MAX_TURNS = 8
FOLLOW_UP = re.compile(
    r"^(?:(?:а\s+|давай\s+|и\s+|можно\s+)?(?:только|без|желательно|обязательно|"
    r"не\s+(?:выше|ниже|дольше|старше)|до|после|короче|поспокойнее|поновее|"
    r"с\s+участием|где)|(?:а|и)\s+(?:там|если|с\s+тем\s+же))\b", re.I
)
RECALL = re.compile(r"\b(?:помню|как называл\w*|что за фильм|найди (?:момент|сцену))\b", re.I)
SCENE_CUE = re.compile(r"\b(?:сцен[ауеы]|реплик[ауеы]|цитат[ауеы]|где|в котором)\b", re.I)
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
    r"[.,;]\s*(?=(?:только|без|обязательно|желательно|предпочтительно|до\s+\d|не\s+(?:выше|дольше))\b)",
    re.I,
)
TITLE_PREFIX = re.compile(r"^(?:хочу посмотреть|посоветуй|покажи|найди|ищу)\s+(?:(?:фильм|сериал)\s+)?", re.I)
TITLE_YEAR = re.compile(r"^(.*?)\s*[, (]\s*((?:19|20)\d\d)(?:\s*года?)?\s*\)?$")
AGE_BOUND = re.compile(r"\bне\s+(?:выше|старше|больше)\s+(\d{1,2})\s*\+", re.I)
RELEASE_YEAR_MARKER = re.compile(
    r"\b(?:вышедш\w+|снят\w+|выпущенн\w+)\s+(?=(?:(?:в|до|после|с)\s+)?(?:19|20)\d{2}\b)", re.I,
)
PREFERENCE_MARKER = re.compile(r"\b(?:желательно|предпочтительно)\b", re.I)
FILLER = {"выбрать", "давай", "настроение", "что-нибудь", "что-то"}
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


@dataclass(frozen=True)
class Duration:
    maximum: int
    preferred: bool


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
    if not previous or not (context.get("awaiting") is True or FOLLOW_UP.match(query)):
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
    maximum -= match["bound"].lower() == "меньше"
    return TIME.sub(" ", query).strip(), Duration(maximum, bool(match["soft"]))


def split_story(text: str) -> tuple[str, str]:
    text = SCENE_SUFFIX.sub("", text)
    marker = SCENE_START.search(text)
    if marker is None:
        return text, ""
    story, *tail = SCENE_FILTER_TAIL.split(text[marker.end():], maxsplit=1)
    story = SCENE_PREFIX.sub("", story).strip(" ,.?!;")
    if not story:
        return text, ""
    return ". ".join([text[:marker.start()].strip(" ,.;"), *tail]).strip(" ."), story


def refine_catalog(plan: QueryPlan, turns: list[str]) -> None:
    if len(turns) < 2:
        return
    merged: dict = {}
    for turn in turns:
        cleaned, _ = parse_duration(detect_mood(turn).remaining_query)
        filters, _ = split_story(AGE_BOUND.sub(r"до \1+", cleaned))
        parsed = parse_query(filters).constraints
        if parsed.year_min is not None or parsed.year_max is not None:
            merged.update(year_min=parsed.year_min, year_max=parsed.year_max)
        for atom in fields(Constraints):
            value = getattr(parsed, atom.name)
            if value is not None and value != set():
                merged[atom.name] = value
    plan.constraints = replace(plan.constraints, **merged)


def _interpretation(plan, actors, duration, mood) -> dict[str, list[str]]:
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
        (preferences if duration.preferred else strict).append(f"До {duration.maximum} минут")
    if mood:
        preferences.append(f"Настроение · {MOOD_RULES['mood.' + mood][0]}")
    return {"strict": strict, "preferences": preferences}


class SessionSearch:
    def __init__(self, base: Agent, scenes_path: Path = DATA_DIR / "scenes.db", *,
                 scene_vectors: Path | None = None, scene_model: Path | None = None):
        self.base = base
        self.credit = CreditIndex(base.items)
        self.mood = MoodIndex(base.items, base.enrichment)
        self.scene = SceneIndex(scenes_path) if scenes_path.is_file() else None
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

    def _title(self, query: str) -> tuple[list[Item], str]:
        candidate = TITLE_PREFIX.sub("", query)
        for value in (query, candidate):
            items = self.by_title.get(normalize(value), [])
            if items:
                return items, ""
        year = TITLE_YEAR.fullmatch(candidate)
        if year:
            items = self.by_title.get(normalize(year[1]), [])
            if items:
                return items, f"{year[2]} года"
        return [], query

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
        direct, first = self._title(turns[0])
        search_turns = [text for text in (first, *turns[1:]) if text]
        credit, search_turns, choice = self._resolve_actors(search_turns, bool(context and context.get("awaiting") is True))
        if choice and query == choice[0]:
            turns[-1] = choice[1]
        mood = detect_mood(credit.remaining_query)
        cleaned, duration = parse_duration(mood.remaining_query)
        cleaned = AGE_BOUND.sub(r"до \1+", cleaned)
        if mood.tone:
            cleaned = PREFERENCE_MARKER.sub(" ", cleaned)
        recall = bool(RECALL.search(full_query))
        scene_intent = recall or bool(SCENE_CUE.search(cleaned))
        filters, supplied_story = split_story(cleaned)
        if scene_intent and not supplied_story and not PERSON_CUE.search(filters):
            filters = filters.lower()
        filters = RELEASE_YEAR_MARKER.sub("", filters)
        plan = parse_query(filters)
        refine_catalog(plan, search_turns)
        story = SCENE_PREFIX.sub("", supplied_story or plan.semantic_text).strip()
        if not (set(tokens(story)) - FILLER):
            story = ""
            plan.semantic_text = ""
            plan.strategy = "filter"
        else:
            plan.semantic_text = story
            if supplied_story:
                story_plan = parse_query(story.lower())
                plan.must_terms = story_plan.must_terms
                plan.not_terms = list(dict.fromkeys([*plan.not_terms, *story_plan.not_terms]))
                scoped = replace(plan.constraints, kinds=set())
                plan.strategy = "hybrid" if not scoped.is_empty() else "semantic"
        interpretation = _interpretation(plan, credit.matches, duration, mood.tone)
        if story:
            interpretation["preferences"].append(f"Сюжет · {story}")
        if direct:
            interpretation["strict"].insert(0, f"Название · {direct[0].title}")
        next_context = {"turns": turns}

        def reply(hits=None, clarification=None, trace=None, warnings=None, suggestions=()):
            hits = hits or []
            message = clarification["question"] if clarification else (
                f"В подборке: {len(hits)}" if hits else EMPTY
            )
            if 0 < len(hits) < 5:
                count = "одно совпадение" if len(hits) == 1 else f"{len(hits)} совпадения"
                message = f"В текущей подборке нашлось только {count}."
            if clarification:
                next_context["awaiting"] = True
            versions = {"mood": MOOD_VERSION, "scenes": self.scene.metadata["version"] if self.scene else None,
                        "scene_vectors": self.vectors.metadata["version"] if self.vectors else None}
            response = Response(query, plan, hits, not hits, message, warnings or [],
                                {"indexes": versions, **(trace or {})})
            return ConversationResult(response, next_context, interpretation, clarification, suggestions)

        if credit.ambiguous:
            return reply(clarification={
                "question": "Какого актёра вы имеете в виду?",
                "options": list(self._actor_options(credit.ambiguous))[:5],
            })
        if credit.unknown or credit.excluded or UNVERIFIABLE.search(full_query) or any(
            reason.startswith(("UNSUPPORTED:", "CONFLICT:")) for reason in plan.reasons
        ):
            return reply(trace={"why_empty": "unsupported_required_condition"})
        explicit = not plan.constraints.is_empty() or bool(credit.matches or duration or direct or plan.not_terms)
        if not explicit and not mood.tone and not story and not plan.constraints.sort:
            return reply(clarification={
                "question": "Что хочется посмотреть — что-то спокойное, смешное или напряжённое?",
                "options": ["Спокойное", "Смешное", "Напряжённое"],
            })
        eligible = self._eligible(plan, credit.matches)
        if direct:
            eligible.intersection_update(item.uid for item in direct)
        if duration and not duration.preferred and eligible:
            with_runtime = {uid: value for uid in eligible if (value := self.credit.runtime(uid))}
            if not with_runtime:
                return reply(trace={"why_empty": "missing_duration"},
                             warnings=["У подходящих позиций пока нет подтверждённой длительности."])
            eligible = {uid for uid, value in with_runtime.items() if value["minutes"] <= duration.maximum}
        if not eligible:
            year = plan.constraints.year_min
            suggestions = ()
            if year is not None and year == plan.constraints.year_max and not (duration or story):
                relaxed = replace(plan, constraints=replace(plan.constraints, year_max=None))
                options = self._eligible(relaxed, credit.matches)
                if direct:
                    options.intersection_update(item.uid for item in direct)
                if options:
                    suggestions = ({"label": f"С {year} года", "query": f"Только с {year} года"},)
            return reply(trace={"why_empty": "no_catalogue_candidates"}, suggestions=suggestions)
        tone_matches = {}
        if mood.tone:
            tone_matches = {
                uid: match for uid in eligible if (match := self.mood.evidence(uid, mood.tone)) is not None
            }
            if not explicit and not story:
                eligible.intersection_update(tone_matches)
            if not eligible:
                return reply(trace={"why_empty": "no_supported_mood_match"})

        warnings = []
        if direct and not story:
            matching_titles = [item for item in direct if item.uid in eligible]
            hits = [
                Hit(item, 1.0, index, [Reason("title", "Совпадает название", "catalog:title", item.url)])
                for index, item in enumerate(matching_titles, 1)
            ]
            trace = {"strategy": "title", "n_after_filters": len(eligible)}
        else:
            base = self.base.search(
                cleaned, k=len(eligible), plan=plan, cfg=self.cfg, allowed_uids=eligible
            )
            warnings = base.warnings
            if mood.tone and not story and not explicit:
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
            scenes = []
            if self.scene is not None and story:
                scenes = self.scene.search(story, eligible, limit=30)
            requested = set(stems(story))
            facts = [
                (uid, reason) for uid, words, reason in self.story_facts
                if uid in eligible and len(requested & words) >= max(2, (len(requested) + 1) // 2)
            ]
            vector_status = "disabled" if self.vectors is None else "not_needed"
            if self.vectors is not None and len(requested) >= 3 and not scenes and not facts:
                try:
                    scenes = self.vectors.search(story, eligible, limit=8)
                    vector_status = "used"
                except (ImportError, OSError, RuntimeError, ValueError):
                    LOG.warning("Optional scene vector search failed", exc_info=True)
                    vector_status = "unavailable"
            hits = self._combine(base.hits, scenes, facts, recall, scene_intent)
            trace = {**base.trace, "scene_candidates": len(scenes), "external_story_facts": len(facts),
                     "n_after_filters": len(eligible), "scene_vector_search": vector_status}

        for hit in hits:
            specifics = []
            if tone := tone_matches.get(hit.item.uid):
                specifics.append(Reason("mood", tone.text, tone.source, tone.url))
                hit.score += tone.score
            for actor in credit.matches:
                if evidence := self.credit.evidence(hit.item.uid, actor):
                    specifics.append(Reason(
                        "actor", f"В ролях — {evidence['name']}", evidence["source"], evidence["url"]
                    ))
            if duration and (runtime := self.credit.runtime(hit.item.uid)):
                if not duration.preferred or runtime["minutes"] <= duration.maximum:
                    specifics.append(Reason(
                        "filter", f"Длительность — {runtime['minutes']} мин", "ivi:duration", runtime["url"]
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
        if plan.constraints.sort:
            criterion = {
                "rating": lambda item: -(item.rating or 0),
                "year_desc": lambda item: -(item.year_from or 0),
                "year_asc": lambda item: item.year_from or 9999,
            }[plan.constraints.sort]
            hits.sort(key=lambda hit: (criterion(hit.item), -hit.score))
        elif mood.tone or (duration and duration.preferred):
            hits.sort(key=lambda hit: -hit.score)
        if plan.top_n is not None:
            hits = hits[:plan.top_n]
        for position, hit in enumerate(hits, 1):
            hit.rank = position
            hit.score = round(hit.score, 4)
        if not hits:
            trace["why_empty"] = "no_supported_match"
        return reply(hits, trace=trace, warnings=warnings if hits else None)

    def _eligible(self, plan, actors) -> set[str]:
        mask = self.base.index.filter_mask(plan.constraints)
        eligible = {item.uid for item, keep in zip(self.base.items, mask) if keep}
        for actor in actors:
            eligible.intersection_update(actor.uids)
        if plan.not_terms:
            excluded, _ = self.base.index.exclusion_mask(plan, self.cfg.semantic)
            eligible.difference_update(item.uid for item, skip in zip(self.base.items, excluded) if skip)
        return eligible

    def _combine(self, catalogue_hits, scenes, facts, recall, scene_intent):
        hits = {hit.item.uid: hit for hit in catalogue_hits}
        if not scenes and not facts:
            return catalogue_hits
        attach_only = not scene_intent and bool(catalogue_hits) and not facts
        scores = {hit.item.uid: 1 / (10 + hit.rank) for hit in catalogue_hits}
        for rank, scene in enumerate(scenes, 1):
            uid = scene.uid
            hit = hits.get(uid)
            if hit is None:
                if attach_only:
                    continue
                hit = Hit(self.items[uid], 0.0, 0)
                hits[uid] = hit
            if any(reason.kind == "scene" for reason in hit.reasons):
                continue
            semantic = scene.match_kind == "semantic"
            text = f"Похожий фрагмент реплик. {scene.text}" if semantic else scene.text
            hit.reasons.insert(0, SceneReason(
                "scene", text, f"subtitles:{scene.source}", scene.source_url,
                scene.start_ms, scene.end_ms, scene.time_label, scene.release, scene.manifest_ref, scene.match_kind,
            ))
            weight = 0.8 if semantic else (2.5 if recall else 1.2)
            scores[uid] = scores.get(uid, 0.0) + weight / (10 + rank)
        if attach_only:
            return catalogue_hits
        for rank, (uid, reason) in enumerate(facts, 1):
            hit = hits.setdefault(uid, Hit(self.items[uid], 0.0, 0))
            hit.reasons.insert(0, reason)
            scores[uid] = scores.get(uid, 0.0) + (2.5 if recall else 1.2) / (10 + rank)
        for uid, hit in hits.items():
            hit.score = scores[uid]
        return sorted(hits.values(), key=lambda hit: (-hit.score, hit.item.uid))
