"""Shared, grounded viewing-occasion preferences for both search paths."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .data import CANONICAL_GENRES, TAG_VALUES
from .mood import MoodMatch
from .text import stem_word, stems
from .types import Item, Reason

VERSION = "viewing-occasions-v1"
OCCASION_WEIGHT = 2.5
DATA = Path(__file__).resolve().parents[1] / "data" / f"{VERSION}.json"
TONE_LABELS = MappingProxyType({"cozy": "спокойное", "funny": "смешное", "tense": "напряжённое",
                                "dark": "мрачное", "heavy": "эмоционально тяжёлое", "romantic": "романтичное"})


@dataclass(frozen=True)
class OccasionSpec:
    id: str
    label: str
    phrases: tuple[str, ...]
    prefer_tones: tuple[str, ...]
    prefer_genres: tuple[str, ...]
    prefer_tags: tuple[str, ...]
    prefer_kinds: tuple[str, ...]
    avoid_genres: tuple[str, ...]
    avoid_tones: tuple[str, ...]
    max_minutes: int | None
    attention: str
    company: str
    audience_age: tuple[int | None, int | None]
    explain: str
    refine: tuple[tuple[str, str], ...]
    limits: tuple[str, ...]
    priority: int


@dataclass(frozen=True)
class OccasionMatch:
    id: str
    source: str
    start: int
    end: int
    custom: str | None = None
    tones: tuple[str, ...] = ()


@dataclass(frozen=True)
class OccasionPreferences:
    tones: tuple[str, ...] = ()
    genres: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    avoid_genres: tuple[str, ...] = ()
    avoid_tones: tuple[str, ...] = ()
    max_minutes: int | None = None
    min_age: int | None = None
    max_age: int | None = None
    attention: str | None = None
    company: str | None = None


@dataclass(frozen=True)
class OccasionScore:
    score: float
    reasons: tuple[Reason, ...]


@dataclass(frozen=True)
class OccasionPresentation:
    trace: dict
    labels: tuple[str, ...]
    preferences: tuple[str, ...]
    warnings: tuple[str, ...]
    suggestions: tuple[dict[str, str], ...]
    explanation: str

    def message(self, total: int) -> str:
        count = f"В подборке: {total}." if total else "По указанным условиям совпадений пока нет."
        return " ".join((self.explanation, count, *self.warnings,
                         "Можно уточнить выбор кнопкой ниже." if self.suggestions else "")).strip()


def _words(text: str) -> list[re.Match]:
    return list(re.finditer(r"\w+", text))


def _signature(text: str) -> tuple[str, ...]:
    return tuple(stem_word(word.group()) for word in _words(text))


def _load_specs(path: Path) -> dict[str, OccasionSpec]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != VERSION:
        raise ValueError(f"Неизвестная версия справочника поводов: {data['version']}")
    specs = {}
    phrases = {}
    catalog_fields = {"genres": set(CANONICAL_GENRES), "tones": set(TONE_LABELS), "tags": set(TAG_VALUES),
                      "kinds": {"movie", "series"}}
    for raw in data["occasions"]:
        prefer, avoid = raw["prefer"], raw["avoid"]
        id = raw["id"]
        if id in specs or not re.fullmatch(r"[a-z][a-z_]+", id) or id == "custom":
            raise ValueError(f"Некорректный ID повода {id}")
        for field, values in (("genres", [*prefer["genres_any"], *avoid["genres"]]),
                              ("tones", [*prefer["tones"], *avoid["tones"]]),
                              ("tags", prefer["tags_any"]), ("kinds", prefer["kinds_any"])):
            if set(values) - catalog_fields[field]:
                raise ValueError(f"Неизвестное значение {field} у повода {id}")
        refine = tuple((option["label"], option["query"]) for option in raw["refine"])
        if (not raw["label"].strip() or not raw["explain"].strip() or not raw["phrases"]
                or not 3 <= len(refine) <= 4 or any(not label.strip() or not query.strip() for label, query in refine)):
            raise ValueError(f"У повода {id} нет описания, фраз или уточнений")
        if raw["attention"] not in {"low", "normal", "high"} or raw["company"] not in {
            "solo", "group", "couple", "family", "unknown",
        }:
            raise ValueError(f"Некорректный контекст повода {id}")
        max_minutes = raw["duration"]["max_minutes"]
        age = raw["audience_age"]["min"], raw["audience_age"]["max"]
        if max_minutes is not None and (type(max_minutes) is not int or not 1 <= max_minutes <= 600):
            raise ValueError(f"Некорректная длительность повода {id}")
        if any(value is not None and (type(value) is not int or not 0 <= value <= 18) for value in age):
            raise ValueError(f"Некорректный возраст повода {id}")
        for phrase in raw["phrases"]:
            if not (key := tuple(word.group().casefold().replace("ё", "е") for word in _words(phrase))) or key in phrases:
                raise ValueError(f"Повторяющаяся или пустая фраза у повода {id}: {phrase}")
            phrases[key] = id
        specs[id] = OccasionSpec(id, raw["label"], tuple(raw["phrases"]), tuple(prefer["tones"]),
                                  tuple(prefer["genres_any"]), tuple(prefer["tags_any"]), tuple(prefer["kinds_any"]),
                                  tuple(avoid["genres"]), tuple(avoid["tones"]), max_minutes, raw["attention"],
                                  raw["company"], age, raw["explain"], refine, tuple(raw["limits"]), raw["priority"])
    if not 15 <= len(specs) <= 25:
        raise ValueError("В справочнике требуется от 15 до 25 поводов")
    return specs


OCCASIONS = MappingProxyType(_load_specs(DATA))
_PHRASES_BY_START: dict[str, list[tuple[tuple[str, ...], OccasionSpec]]] = {}
for _entry in OCCASIONS.values():
    for _phrase in _entry.phrases:
        _stems = _signature(_phrase)
        _PHRASES_BY_START.setdefault(_stems[0], []).append((_stems, _entry))

_QUOTES = re.compile(r'«[^»]+»|„[^“]+“|“[^”]+”|"[^"]+"|(?<!\w)\'[^\']+\'(?!\w)')
_PLOT_INTERROGATION = re.compile(r"\bв\s+каком\s+(?:фильме|сериале)\b.*?\b(?:звучит|говорят|говорили|произносят)\b", re.I)
_PLOT_OR_TITLE = re.compile(
    r"\b(?:про|о|об|где|там\s+где|(?:в|к|на)\s+котор\w+|в\s+сюжете|монолог|"
    r"реплик\w*|цитат\w*|под\s+названием|по\s+названию|с\s+названием|название)\b", re.I)
_PLOT_BREAK = re.compile(r"[.!?;]|(?:,\s*|\b(?:а|но|зато)\s+)(?=(?:мне|нам|хочу|хочется|давай|"
                         r"желательно|только|чтобы\s+(?:посмотреть|включить)|под\s+(?:пиво|пиццу)|фоном)\b)", re.I)
_NEGATED = re.compile(r"\b(?:не|без|не\s+(?:надо|хочу|нужно|подбирай)|никак(?:ого|ой|их))\s*$", re.I)
_STATE = re.compile(r"\b(?:расста(?:лся|лась|лись|вани\w*)|поругал(?:ся|ась|ись)|"
                    r"поссорил(?:ся|ась|ись)|помирил(?:ся|ась|ись))\s*$", re.I)
_CUSTOM = re.compile(r"\b(?:под\s+(?:шашлык\w*|дожд\w*(?:\s+за\s+окном)?|вязани\w*|сборку\s+пазл\w*|"
                     r"чашку\s+какао|раскрашивание\s+\w+)|на\s+дачу(?:\s+без\s+интернета)?|"
                     r"на\s+(?:ночн\w+\s+)?дежур\w*|на\s+скамейке(?:\s+у\s+\w+)?|"
                     r"для\s+домашн\w*\s+пикник\w*)\b", re.I)
_COOKING_BACKGROUND = re.compile(r"\bпока\s+(?:готовлю|убираюсь|разбираю|мою)\s+(?:еду|ужин|обед|посуду|кухню)\b", re.I)
_FEAR_COMPANY = re.compile(r"\b(?:страшн\w*|пуг\w*|испуг\w*|напрячься|покричать)\b[^.!?;]{0,40}"
                           r"\b(?:с\s+(?:друзьями|подругами|пацанами)|всей\s+(?:компанией|тусой)|на\s+компанию)\b|"
                           r"\bс\s+(?:друзьями|подругами|пацанами)\s+(?:испуг\w*|пуг\w*)\b", re.I)
_LAUGH_EVENING = re.compile(r"\b(?:вечер\w*\s+(?:от\s+души\s+)?(?:поржать|посмеяться|поугорать|похохотать)|"
                            r"(?:поржать|посмеяться|поугорать|похохотать)\s+вечер\w*)\b", re.I)
_BINGE_WEEKEND = re.compile(r"\b(?:сезон\s+за\s+выходные|(?:залипнуть\s+на|на)\s+(?:пару|два)\s+дня(?:\s+залипнуть)?)\b", re.I)
_QUERY_FILLER = re.compile(r"\b(?:я\s+(?:хочу|хотел[аи]?\s+бы)|мы\s+хотим|отдельно\s+глянуть|"
                           r"посоветуйте?|посмотр(?:еть|им)|гляну(?:ть|ть\s+бы)|выбрать|поставить|врубить|"
                           r"включи(?:ть)?|покажи|подбери|дай|скачать\s+глянуть|плиз|пожалуйста|особо|для\s+настроения|"
                           r"ч[её]нибудь|ч[её]нить|ченить|чтонибудь|чтото|"
                           r"(?:что|чего|ч[её]|чо)(?:[\s-]*(?:то|нибудь|нить))?|кино(?:шк[ауи]|е)?|кинцо)\b", re.I)
_EDGE_FILLER = re.compile(r"^(?:(?:и|а|но|бы|я|мы|мне|нам|кажется|хочется|хочу|хотим|чтобы)\b[\s,.:;!?—–-]*)+|"
                          r"(?:[\s,.:;!?—–-]+\b(?:и|а|но|бы|хочу|хочется|чтобы|хотим))+$", re.I)
_TOOL_GLUE = re.compile(r"\b(?:(?:про|о|об|под|с|на|для|пока|чтобы|и|а|но)\b\s*)+(?=[,.;:!?]|$)", re.I)


def _overlaps(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start < high and end > low for low, high in spans)


def _plot_ranges(text: str, quotes: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    # Tags and delimiters inside quoted dialogue or names have no syntactic role.
    raw = list(text)
    for start, end in quotes:
        raw[start:end] = " " * (end - start)
    outside = "".join(raw)
    markers = (*_PLOT_OR_TITLE.finditer(outside), *_PLOT_INTERROGATION.finditer(outside))
    return tuple((marker.start(), (end.start() if (end := _PLOT_BREAK.search(outside, marker.end())) else len(text)))
                 for marker in markers)


def _valid_span(query: str, start: int, end: int, protected: Sequence[tuple[int, int]]) -> bool:
    prefix = query[:start]
    return not (_overlaps(start, end, protected) or _NEGATED.search(prefix) or _STATE.search(prefix))


def _protected(text: str) -> tuple[tuple[int, int], ...]:
    quotes = tuple(match.span() for match in _QUOTES.finditer(text))
    return quotes + _plot_ranges(text, quotes)


def occasion_mode() -> str:
    """The flag is evaluated per request so a fallback uses the same mode as the router."""
    from os import environ

    return environ.get("IVI_OCCASION", "off").strip().casefold()


def detect_occasions(query: str, *, allow_custom: bool = True) -> tuple[OccasionMatch, ...]:
    """РЕЗЕРВНЫЙ ПУТЬ (T-0040). Сопоставляет основы слов вне сюжета и цитаты."""
    spans = _words(query)
    keys = [stem_word(word.group()) for word in spans]
    protected = _protected(query)
    possible = []
    for i, word in enumerate(spans):
        for phrase, spec in _PHRASES_BY_START.get(keys[i], ()):
            n = len(phrase)
            if tuple(keys[i:i + n]) != phrase:
                continue
            start, end = word.start(), spans[i + n - 1].end()
            if re.search(r"[,.;:!?]", query[start:end]) or not _valid_span(query, start, end, protected):
                continue
            possible.append(OccasionMatch(spec.id, query[start:end], start, end))
    for matcher, id in ((_COOKING_BACKGROUND, "background"), (_FEAR_COMPANY, "scare_group"),
                        (_LAUGH_EVENING, "laugh_evening"), (_BINGE_WEEKEND, "binge_weekend")):
        for match in matcher.finditer(query):
            start, end = match.span()
            if _valid_span(query, start, end, protected):
                possible.append(OccasionMatch(id, match.group(), start, end))
    if allow_custom:
        for match in _CUSTOM.finditer(query):
            start, end = match.span()
            if _valid_span(query, start, end, protected):
                possible.append(OccasionMatch("custom", match.group(), start, end, custom=match.group(),
                                              tones=("cozy", "funny")))
    accepted = []
    for match in sorted(possible, key=lambda match: (-(match.end - match.start), match.start, match.id)):
        if not any(match.start < other.end and match.end > other.start for other in accepted):
            accepted.append(match)
    return tuple(sorted(accepted, key=lambda match: match.start))


def ground_occasion(query: str, occasion_id: str, source: str, *, custom: str | None = None,
                    tones: Iterable[str] = ()) -> OccasionMatch | None:
    """Confirm a model marker against a literal viewer phrase outside protected contexts."""
    if occasion_id not in OCCASIONS and occasion_id != "custom":
        return None
    source = source.strip()
    if not source or len(source) > 160:
        return None
    protected = _protected(query)
    if occasion_id == "custom" and not (custom and custom.strip()):
        return None
    for match in re.finditer(r"(?<!\w)" + re.escape(source) + r"(?!\w)", query, re.I):
        start, end = match.span()
        if _valid_span(query, start, end, protected):
            label = " ".join(custom.split())[:120] if occasion_id == "custom" and custom is not None else None
            return OccasionMatch(occasion_id, match.group(), start, end, label,
                                 tuple(dict.fromkeys(tone for tone in tones if tone in TONE_LABELS)) if label else ())
    return None


def _strip_filler(chars: list[str]) -> str:
    cleaned = "".join(chars)
    protected = _protected(cleaned)
    for phrase in _QUERY_FILLER.finditer(cleaned):
        if not _overlaps(*phrase.span(), protected):
            chars[phrase.start():phrase.end()] = " " * len(phrase.group())
    cleaned = " ".join("".join(chars).split()).strip(" ,.;:!?—–-🍺😴")
    return _EDGE_FILLER.sub("", cleaned).strip(" ,.;:!?—–-🍺😴")


def clean_occasion_query(query: str, matches: Sequence[OccasionMatch]) -> str:
    """Cut only grounded spans and surrounding request filler; preserve the other clauses."""
    if not matches:
        return query
    chars = list(query)
    for match in matches:
        chars[match.start:match.end] = " " * (match.end - match.start)
    return _strip_filler(chars)


def clean_tool_query(text: str, viewer_query: str, matches: Sequence[OccasionMatch]) -> str:
    """Remove occasion terms from positive LLM tool text; a viewer's explicit topic can reuse them."""
    if not matches:
        return text
    quotes = tuple(match.span() for match in _QUOTES.finditer(viewer_query))
    supported = {word for start, end in _plot_ranges(viewer_query, quotes) for word in stems(viewer_query[start:end])}
    banned = {word for match in matches for word in stems(match.source)} - supported
    chars = list(text)
    for word in _words(text):
        if stem_word(word.group()) in banned:
            chars[word.start():word.end()] = " " * len(word.group())
    return _TOOL_GLUE.sub("", _strip_filler(chars)).strip(" ,.;:!?—–-")


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _specs(matches: Sequence[OccasionMatch]) -> list[OccasionSpec]:
    ids = _unique(match.id for match in matches if match.id in OCCASIONS)
    return sorted((OCCASIONS[id] for id in ids), key=lambda spec: -spec.priority)


def occasion_preferences(matches: Sequence[OccasionMatch], *, explicit_tones: Iterable[str] = (),
                         excluded_tones: Iterable[str] = (),
                         explicit_genres: Iterable[str] = (), excluded_genres: Iterable[str] = (),
                         explicit_duration: bool = False) -> OccasionPreferences:
    specs = _specs(matches)
    tones, genres, exclusions = set(explicit_tones), set(explicit_genres), set(excluded_genres)
    tone_exclusions = set(excluded_tones)
    known_tones = (tone for spec in specs for tone in spec.prefer_tones)
    custom_tones = (tone for match in matches if match.id == "custom" for tone in match.tones)
    inferred_tones = _unique(tone for tone in (*known_tones, *custom_tones) if tone not in tone_exclusions)
    inferred_genres = _unique(genre for spec in specs for genre in spec.prefer_genres if genre not in exclusions)
    if tones:
        inferred_tones = ()
    if genres:
        inferred_genres = ()
    avoid_tones = _unique(tone for spec in specs for tone in spec.avoid_tones if tone not in {*tones, *inferred_tones})
    avoid_genres = _unique(genre for spec in specs for genre in spec.avoid_genres if genre not in {*genres, *inferred_genres})
    minutes = min((spec.max_minutes for spec in specs if spec.max_minutes is not None), default=None)
    min_age = max((spec.audience_age[0] for spec in specs if spec.audience_age[0] is not None), default=None)
    max_age = min((spec.audience_age[1] for spec in specs if spec.audience_age[1] is not None), default=None)
    if min_age is not None and max_age is not None and min_age > max_age:
        min_age = max_age = None
    primary = specs[0] if specs else None
    company = next((spec.company for spec in specs if spec.company != "unknown"), "unknown") if specs else None
    return OccasionPreferences(inferred_tones, inferred_genres,
                               _unique(tag for spec in specs for tag in spec.prefer_tags),
                               _unique(kind for spec in specs for kind in spec.prefer_kinds), avoid_genres, avoid_tones,
                               None if explicit_duration else minutes, min_age, max_age,
                               primary.attention if primary else None, company)


def score_occasion(item: Item, preferences: OccasionPreferences, *,
                   tone_evidence: Callable[[str], MoodMatch | None] | None = None,
                   runtime_seconds: int | None = None) -> OccasionScore:
    """Evidence-based rank contribution across an existing eligible pool, including negative values."""
    reasons = []
    score = 0.0
    genres = set(item.genres)
    preferred = [genre for genre in preferences.genres if genre in genres]
    if preferred:
        score += 1.8 + (0.25 if item.genres[0] in preferred else 0)
        reasons.append(Reason("occasion", f"Подходит по жанру Иви · {preferred[0]}", "catalog:genres", item.url))
    if genres.intersection(preferences.avoid_genres) and "Комедии" not in preferred:
        score -= 2.0
    if tags := [tag for tag in preferences.tags if tag in item.tags]:
        score += 0.85
        reasons.append(Reason("occasion", f"Подходит по метке Иви · {tags[0]}", "catalog:tags", item.url))
    if item.kind in preferences.kinds:
        score += 0.9
        label = "Сериал" if item.kind == "series" else "Фильм"
        reasons.append(Reason("occasion", f"Подходит по формату Иви · {label}", "catalog:kind", item.url))
    if item.age is not None and ((preferences.min_age is not None and item.age < preferences.min_age)
                                 or (preferences.max_age is not None and item.age > preferences.max_age)):
        score -= 0.9
    if item.kind == "movie" and runtime_seconds is not None and preferences.max_minutes is not None:
        minutes = runtime_seconds // 60
        if runtime_seconds <= preferences.max_minutes * 60:
            score += 0.28
            reasons.append(Reason("occasion", f"Подходит по хронометражу Иви · {minutes} мин", "ivi:duration", item.url))
        else:
            score -= min(0.7, (minutes - preferences.max_minutes) / 80)
    if tone_evidence is not None:
        negative = [match.score for tone in preferences.avoid_tones if (match := tone_evidence(tone)) is not None]
        if negative and "Комедии" not in preferred:
            score -= 0.9 * max(negative)
        positive = [match for tone in preferences.tones if (match := tone_evidence(tone)) is not None
                    and "Интерпретация каталога" not in match.text]
        if positive:
            best = max(positive, key=lambda match: match.score)
            score += 0.65 * best.score
            reasons.append(Reason("occasion", best.text, best.source, best.url))
    return OccasionScore(round(score, 4), tuple(reasons))


def occasion_presentation(matches: Sequence[OccasionMatch], preferences: OccasionPreferences, *,
                          path: str) -> OccasionPresentation:
    specs = _specs(matches)
    primary = next((match for match in reversed(matches) if specs and match.id == specs[0].id), matches[-1])
    custom = next((match.custom for match in matches if match.custom), None)
    labels = _unique(f"«{match.source}» · {OCCASIONS[match.id].label if match.id in OCCASIONS else 'Своя трактовка'}"
                     for match in matches)
    groups = []
    if preferences.tones:
        groups.append("Настроение · " + ", ".join(TONE_LABELS[tone] for tone in preferences.tones))
    if preferences.genres:
        groups.append("Жанры · " + ", ".join(preferences.genres))
    if preferences.tags:
        groups.append("Метки · " + ", ".join(preferences.tags))
    if preferences.kinds:
        groups.append("Форматы · " + ", ".join("Сериалы" if kind == "series" else "Фильмы" for kind in preferences.kinds))
    if preferences.max_minutes:
        groups.append(f"Желательно до {preferences.max_minutes} минут")
    if preferences.attention == "low":
        groups.append("Можно отвлекаться от просмотра")
    warnings = _unique(limit for spec in specs for limit in spec.limits)
    options = specs[0].refine if specs else (("Спокойнее", "Хочется поспокойнее"), ("Посмеяться", "Хочу посмеяться"),
                                           ("Боевик", "Желательно боевик"))
    suggestions = tuple({"label": label, "query": query} for label, query in options)
    label = specs[0].explain if specs else f"Понял «{primary.custom or primary.source}» как повод для просмотра. Это моя трактовка."
    summary = []
    if preferences.tones:
        summary.append(", ".join(TONE_LABELS[tone] for tone in preferences.tones))
    if preferences.genres:
        summary.append(", ".join(genre.lower() for genre in preferences.genres))
    if summary:
        label += " В приоритете " + " или ".join(summary) + "."
    trace = {"id": primary.id, "source": primary.source, "custom": custom, "version": VERSION, "path": path,
             "matches": [{"id": match.id, "source": match.source, "custom": match.custom} for match in matches],
             "derived": {"required": False, "tones": list(preferences.tones), "genres_any": list(preferences.genres),
                         "tags_any": list(preferences.tags), "kinds_any": list(preferences.kinds),
                         "avoid_genres": list(preferences.avoid_genres), "avoid_tones": list(preferences.avoid_tones),
                         "prefer_max_minutes": preferences.max_minutes, "prefer_min_age": preferences.min_age,
                         "prefer_max_age": preferences.max_age, "attention": preferences.attention,
                         "company": preferences.company}}
    return OccasionPresentation(trace, labels, tuple(groups), warnings, suggestions, label)
