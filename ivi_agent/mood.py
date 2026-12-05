"""Conservative tone interpretations; offline build: python -m ivi_agent.mood build.

Scores describe textual evidence, not editing, psychology or guaranteed exclusions.
Subtitle aggregates require lexical signals in three separated quarters of a track.
No dialogue is stored in the derived artifact.

РЕЗЕРВНЫЙ ПУТЬ (T-0040): регулярные выражения разбора реплики в этом модуле дублируют планировщик LLM
(ivi_agent/planner) и используются, если планировщик выключен или недоступен (docs/QUERY.md).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .enrich import DARK_CONCEPTS, DARK_GENRES, MOOD_RULES, concepts_with_evidence, moods
from .ivi_scrape import SCRAPE_DIR, IviMeta, load_mood_inputs, read_scrape

ROOT = Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT / "data/mood_profiles.jsonl"
VERSION = "mood-text-v2"


@dataclass(frozen=True)
class MoodIntent:
    remaining_query: str
    tone: str | None = None
    needs_clarification: bool = False


@dataclass(frozen=True)
class MoodMatch:
    score: float
    text: str
    source: str
    url: str | None


# Canonical values deliberately align with enrich.py rule suffixes.
# РЕЗЕРВНЫЙ ПУТЬ (T-0040): используется, если планировщик LLM недоступен
TONE_PATTERNS = {
    "cozy": r"спокойн\w*|уютн\w*|расслаб\w*|ненапряж\w*|л[её]гк\w*|отдохнуть|без\s+напряжения",
    "tense": r"напряж[её]н\w*|нервн\w*|захватывающ\w*|адреналин\w*",
    "funny": r"вес[её]л\w*|смешн\w*|посмеяться",
    "romantic": r"романтич\w*",
    "dynamic": r"динамич\w*|драйвов\w*",
    "dark": r"мрачн\w*|жутк\w*",
    "touching": r"трогательн\w*|поплакать",
    "thoughtful": r"вдумчив\w*|познавательн\w*",
}
STATE = re.compile(r"\b(?:устал\w*|грустно|тревожно|скучно|после\s+работы|приш[её]л\w*\s+с\s+работы)\b", re.I)


def detect_mood(query: str) -> MoodIntent:
    state = bool(STATE.search(query))
    remaining = STATE.sub(" ", query)
    found = []
    for tone, pattern in TONE_PATTERNS.items():
        for match in re.finditer(r"\b(?:" + pattern + r")\b", remaining, re.I):
            # A negated request cannot become a positive tone preference.
            if re.search(r"\b(?:не|никак\w*)(?:\s+(?:хочу|нужно|надо))?\s+$", remaining[:match.start()], re.I):
                continue
            found.append((match.start(), match.end(), tone))
    tone = max(found)[2] if found else None
    for start, end, _ in sorted(found, reverse=True):
        remaining = remaining[:start] + " " + remaining[end:]
    remaining = re.sub(r"\s+", " ", remaining).strip(" ,.!?;:")
    return MoodIntent(remaining, tone, state and tone is None)


# Теги-рубрики Иви (beerkas_tones) как подтверждение тона. Жанровые теги не создают тон сами,
# если он противоречит жанрам и понятиям описания (см. _apply_ivi_signals).
TAG_TONES = {
    "romantic": {"романтика", "мелодрамы", "мелодрама"},
    "funny": {"комедии", "комедия", "комедийные", "юмористические"},
    "tense": {"триллеры", "детективы", "детектив", "криминал", "ужасы", "катастрофы", "тру-крайм", "мистические"},
    "dynamic": {"боевики", "боевик", "приключения", "вестерн"},
    "dark": {"ужасы", "военные", "военный", "тру-крайм", "фильм-нуар"},
    "thoughtful": {"документальные", "биография", "исторические", "история", "научпоп", "познавательные",
                   "хочу всё знать", "артхаус", "духовное", "живая природа"},
    "cozy": {"семейные", "для детей", "для всей семьи", "сказки", "детское", "про животных"},
}
LIGHT_SHIELDS = {"простой сюжет", "посмотреть за раз"}   # лёгкий просмотр, усиливает уже найденный лёгкий тон
LIGHT_TONES = {"cozy", "romantic", "funny"}
# Одиночное упоминание в длинном описании («бабушка боится маньяков») не делает тайтл мрачным:
# такие понятия из полного текста берутся только при тёмном или напряжённом жанре.
HEAVY_CONCEPTS = DARK_CONCEPTS | {"thriller_mood", "race_against_time", "kidnap", "terror", "maniac",
                                  "horror_mood", "survival"}
TONE_ORDER = [rule.removeprefix("mood.") for rule in MOOD_RULES]


def _apply_ivi_signals(item, tones, sources, concepts, meta):
    """Дополнить тона сигналами карточки Иви; вернуть тона в стабильном порядке."""
    tags = set(meta.tones)
    age = item.age if item.age is not None else 99
    for tone, names in TAG_TONES.items():
        hit = sorted(tags & names)
        if not hit:
            continue
        if tone == "cozy" and (age > 16 or {"tense", "dark"} & tones or set(concepts) & DARK_CONCEPTS):
            continue
        tones.add(tone)
        sources.setdefault(tone, []).extend("тег Иви: " + name for name in hit)
    if "на реальных событиях" in meta.shields:
        tones.add("thoughtful")
        sources.setdefault("thoughtful", []).append("плашка Иви: на реальных событиях")
    light = sorted(LIGHT_SHIELDS & set(meta.shields))
    for tone in sorted(LIGHT_TONES & tones):
        if light and not ({"tense", "dark"} & tones):
            sources.setdefault(tone, []).extend("плашка Иви: " + name for name in light)
    return [t for t in TONE_ORDER if t in tones]


def _catalog_profile(item, enrichment=None, meta=None):
    meta = meta or IviMeta()
    concepts = dict(getattr(enrichment, "concepts", {}) or concepts_with_evidence(item.synopsis))
    if meta.text:
        # Полное описание длиннее каталожного синопсиса и находит больше понятий.
        heavy_ok = bool(set(item.genres) & DARK_GENRES)
        concepts.update({k: v for k, v in concepts_with_evidence(meta.text).items()
                         if k not in concepts and (heavy_ok or k not in HEAVY_CONCEPTS)})
    _, rules = moods(item, concepts)
    tones = {r.removeprefix("mood.") for r in rules}
    sources = {tone: ["жанры и описание"] for tone in tones}
    ordered = _apply_ivi_signals(item, tones, sources, concepts, meta)
    profile = {"uid": item.uid, "version": VERSION, "catalog_sha256": _profile_hash(item, meta),
               "tones": ordered, "genres": list(item.genres), "concepts": sorted(concepts),
               "subtitle": None}
    if meta.text or meta.tones or meta.shields:
        profile["ivi"] = {"text_chars": len(meta.text), "tags": list(meta.tones), "shields": list(meta.shields),
                          "sources": {t: sources[t] for t in ordered}}
    return profile


def _catalog_hash(item):
    raw = json.dumps([item.synopsis, item.genres, item.age], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _profile_hash(item, meta=None):
    """Хэш входов профиля: без данных Иви совпадает с _catalog_hash."""
    if not meta or not (meta.text or meta.tones or meta.shields):
        return _catalog_hash(item)
    raw = json.dumps([item.synopsis, item.genres, item.age, meta.description, meta.synopsis,
                      meta.shields, meta.tones], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


# Editorial descriptions can name the tone of a work directly. Bind the
# modifier to the genre noun so that a kind character is not a kind film.
_LIGHT_COMEDY = re.compile(
    r"\b(?P<modifier>добр(?:ая|ой|ую)|душевн\w*|добродушн\w*|л[её]гк\w*|"
    r"жизнерадостн\w*|вес[её]л\w*|замечательн\w*|семейн\w*)\s+"
    r"(?:(?:семейн\w*|приключенческ\w*|анимационн\w*|романтическ\w*|"
    r"праздничн\w*|оптимистичн\w*)\s+){0,2}комеди(?:я|ю|и|ей|й)\b", re.I,
)


class MoodIndex:
    def __init__(self, items, enrichment=None, profiles_path=PROFILES_PATH, meta=None):
        self.items = {item.uid: item for item in items}
        self.meta = load_mood_inputs(self.items.values()) if meta is None else meta
        self.profiles = {}
        if profiles_path and Path(profiles_path).is_file():
            for line in Path(profiles_path).read_text().splitlines():
                profile = json.loads(line)
                uid = profile["uid"]
                if (uid in self.items and profile.get("version") == VERSION
                        and profile.get("catalog_sha256") == _profile_hash(self.items[uid], self.meta.get(uid))):
                    self.profiles[uid] = profile
        for uid, item in self.items.items():
            if uid not in self.profiles:
                self.profiles[uid] = _catalog_profile(item, (enrichment or {}).get(uid), self.meta.get(uid))

    def light_comedy(self, uid: str) -> MoodMatch | None:
        """Direct evidence for a joint request for warmth and humour."""
        meta = self.meta.get(uid)
        item = self.items[uid]
        if (not meta or "Комедии" not in item.genres or set(item.genres) & DARK_GENRES
                or item.age is None or item.age > 16):
            return None
        best = None
        for text in (meta.synopsis, meta.description):
            for match in _LIGHT_COMEDY.finditer(text):
                modifier = match["modifier"].lower()
                family_only = modifier.startswith("семейн")
                if family_only and "Семейные" not in item.genres:
                    continue
                # Genre corroborates the editorial wording. A bare family label
                # is weaker than a direct description of the viewing experience.
                score = 0.65 if family_only else 0.85
                if "Семейные" in item.genres:
                    score += 0.15
                candidate = MoodMatch(score, f"В описании Иви — «{match.group()}».",
                                      "mood:ivi-description", meta.source_url or item.url)
                if best is None or candidate.score > best.score:
                    best = candidate
        return best

    def evidence(self, uid: str, tone: str) -> MoodMatch | None:
        profile = self.profiles.get(uid)
        tone = tone.removeprefix("mood.")
        if not profile:
            return None
        item = self.items[uid]
        subtitle = profile.get("subtitle")
        # Dark dialogue signals lower confidence in an otherwise cozy catalogue.
        if tone == "cozy" and subtitle and subtitle.get("tones"):
            return None
        if tone in profile["tones"]:
            from .enrich import MOOD_RULES
            label = MOOD_RULES["mood." + tone][0]
            genres = ", ".join(profile["genres"])
            concepts = "есть признаки в описании" if profile["concepts"] else ""
            ivi = [x.split(": ", 1)[1] for x in profile.get("ivi", {}).get("sources", {}).get(tone, [])
                   if not x.startswith("жанры")]
            basis = "; ".join(x for x in ("жанры: " + genres if genres else "", concepts,
                                           "теги и плашки Иви: " + ", ".join(dict.fromkeys(ivi)) if ivi else "") if x)
            return MoodMatch(0.65, f"Текстовые признаки: {label} ({basis}). Интерпретация каталога.",
                             "mood:catalog", item.url)
        if subtitle and tone in subtitle.get("tones", []):
            count = len(subtitle["bins"])
            return MoodMatch(0.5, f"Признаки угрозы в репликах: {count} разнесённых частей дорожки. "
                             "Интерпретация текста субтитров, не оценка всего фильма.",
                             "mood:subtitles", subtitle["url"])
        return None


def build_profiles(items, manifest_path=ROOT / "subtitles/manifest.csv", srt_dir=ROOT / "subtitles", meta=None):
    """Return reproducible compact profiles bound to catalogue and track hashes."""
    from .scene_search import SRT_PARSER_VERSION, parse_srt
    items = list(items)
    if meta is None:
        meta = read_scrape(items, SCRAPE_DIR) if (SCRAPE_DIR / "meta").is_dir() else load_mood_inputs(items)
    profiles = {item.uid: _catalog_profile(item, None, meta.get(item.uid)) for item in items}
    seen = set()
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            if row.get("status") != "saved" or row.get("subtitle_source") != "OpenSubtitles":
                continue
            uid = "m:" + str(int(row["ivi_id"]))
            if uid not in profiles:
                continue
            filename = row.get("srt_file", "")
            if filename != row["ivi_id"] + ".ru.srt" or uid in seen:
                raise ValueError(f"Invalid or duplicate track binding: {uid}")
            seen.add(uid)
            path = Path(srt_dir) / filename
            if not path.is_file():
                continue
            raw = path.read_bytes()
            cues, _ = parse_srt(raw.decode("utf-8-sig"))
            bins = {}
            end = max((cue[2] for cue in cues), default=0)
            # Author-defined threat lexicon; isolated mention never labels a track.
            for _, start, _, text in cues:
                signals = sorted(set(re.findall(r"\b(?:убий\w*|убью|убить|похит\w*|заложник\w*|террорист\w*|маньяк\w*)\b", text.lower())))
                if signals:
                    bucket = min(3, start * 4 // max(1, end))
                    bins.setdefault(bucket, set()).update(signals)
            separated = len(bins) >= 3
            profiles[uid]["subtitle"] = {
                "sha256": hashlib.sha256(raw).hexdigest(), "file": filename,
                "srt_parser": SRT_PARSER_VERSION,
                "manifest_row": line, "release": row.get("release", ""),
                "url": row.get("source_url", ""), "cue_count": len(cues),
                "bins": sorted(bins), "signals": sorted(set().union(*bins.values())) if bins else [],
                "tones": ["tense"] if separated else [],
                "rule": "threat-words-in-at-least-3-of-4-time-quarters-v1"}
    return [profiles[uid] for uid in sorted(profiles)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--manifest", type=Path, default=ROOT / "subtitles/manifest.csv")
    parser.add_argument("--srt-dir", type=Path, default=ROOT / "subtitles")
    parser.add_argument("--output", type=Path, default=PROFILES_PATH)
    args = parser.parse_args()
    from .data import load_catalog
    profiles = build_profiles(load_catalog(), args.manifest, args.srt_dir)
    args.output.write_text("".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in profiles))
    print(json.dumps({"version": VERSION, "catalog": len(profiles),
                      "tracks": sum(p["subtitle"] is not None for p in profiles),
                      "track_tone": sum(bool(p["subtitle"] and p["subtitle"]["tones"]) for p in profiles)}))


if __name__ == "__main__":
    main()
