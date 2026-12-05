"""Offline schemas and source bindings for the six runtime JSONL artifacts."""
from __future__ import annotations

import json
import re

from . import film_tone, mood
from .enrich import SOURCE_HOW
from .scene_search import SRT_PARSER_VERSION

# Slug URLs and publisher pages individually verified in CAST_ENRICHMENT.md and DEMO.md.
IVI_SLUGS = {"m:575950": "akira", "m:543790": "graf-monte-kristo", "m:573916": "ryitsari-neba"}
STORY_SOURCES = {("m:573916", "pathe:plot"):
                 "https://www.pathehome.com/fr/fr/film/phf-4BBFLSBMGB/les-chevaliers-du-ciel"}


def _require(condition, field):
    if not condition:
        raise ValueError(f"missing, invalid or mismatched {field}")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _strings(value):
    return isinstance(value, list) and all(_text(v) for v in value)


def _equal(left, right):
    # JSON booleans and numbers are distinct even though True == 1 in Python.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _enriched(row, item):
    concepts = row.get("concepts")
    _require(isinstance(concepts, dict) and all(_text(k) and _text(v) for k, v in concepts.items()), "concepts")
    extras = row.get("extras")
    _require(isinstance(extras, dict), "extras")
    for field in ("format", "format_basis", "synopsis_len"):
        _require(_text(extras.get(field)), f"extras.{field}")
    _require(extras["synopsis_len"] == str(len(item.synopsis or "")), "extras.synopsis_len")
    for field in ("decade", "era", "franchise_key", "sequel_number"):
        _require(field not in extras or _text(extras[field]), f"extras.{field}")
    _require(_strings(extras.get("flags")), "extras.flags")
    for field in ("related", "audience", "audience_rules", "mood", "mood_rules"):
        _require(field not in extras or _strings(extras[field]), f"extras.{field}")
    sources = row.get("sources")
    _require(isinstance(sources, list) and sources, "sources")
    for src in sources:
        _require(isinstance(src, dict), "sources[]")
        sid = src.get("source_id")
        _require(_text(sid) and sid.partition("#")[0] in SOURCE_HOW, "sources[].source_id")
        _require(src.get("confidence") in ("high", "medium"), "sources[].confidence")
        _require(src.get("url") == item.url, "sources[].url")


def _tone(row, item, tracks, directory, film, meta):
    _require(row.get("version") == (film_tone.VERSION if film else mood.VERSION), "version")
    if film:
        _require(row.get("catalog_sha256") == mood._catalog_hash(item), "catalog_sha256")
        _require(_equal(row.get("catalog"), film_tone._catalog_view(item)), "catalog")
    else:
        expected = mood._catalog_profile(item, meta=meta)
        for field in ("catalog_sha256", "tones", "genres", "concepts"):
            _require(_equal(row.get(field), expected[field]), field)
        _require(("ivi" in row) == ("ivi" in expected) and _equal(row.get("ivi"), expected.get("ivi")), "ivi")
    _require("subtitle" in row, "subtitle")
    track = row["subtitle"]
    if track is None:
        return
    expected = tracks.get(item.uid)
    _require(isinstance(track, dict) and expected is not None, "subtitle binding")
    legacy_separators = "srt_parser" not in track
    _require(legacy_separators or track["srt_parser"] == SRT_PARSER_VERSION, "subtitle.srt_parser")
    for field in ("file", "url", "sha256", "manifest_row", "release"):
        _require(_equal(track.get(field), expected[field]), f"subtitle.{field}")
    if not film:
        count_field = "legacy_cue_count" if legacy_separators else "cue_count"
        _require(_equal(track.get("cue_count"), expected[count_field]), "subtitle.cue_count")
        bins = track.get("bins")
        _require(isinstance(bins, list) and all(type(b) is int and 0 <= b < 4 for b in bins)
                 and bins == sorted(set(bins)), "subtitle.bins")
        for field in ("signals", "tones"):
            _require(_strings(track.get(field)), f"subtitle.{field}")
        _require(track.get("rule") == "threat-words-in-at-least-3-of-4-time-quarters-v1", "subtitle.rule")
        return
    generated = film_tone._track_view(expected, directory / expected["file"], None, None,
                                      legacy_separators=legacy_separators)
    for field in ("source", "parts", "axes", "coverage"):
        _require(generated and _equal(track.get(field), generated[field]), f"subtitle.{field}")
    _require("emotion_model" in track, "subtitle.emotion_model")
    model = track["emotion_model"]
    if model is not None:
        _require(isinstance(model, dict) and _text(model.get("id")), "subtitle.emotion_model.id")
        observations = model.get("observations")
        _require(isinstance(observations, dict) and "whole" in observations, "subtitle.emotion_model.observations")
        for part, obs in observations.items():
            _require(part in (*film_tone.PARTS, "whole") and isinstance(obs, dict), "emotion_model part")
            n = obs.get("sampled_cues")
            _require(type(n) is int and n > 0, "emotion_model.sampled_cues")
            scores = obs.get("mean_label_scores")
            _require(isinstance(scores, dict) and scores and all(_text(k) and type(v) in (float, int)
                     and 0 <= v <= 1 for k, v in scores.items()), "emotion_model.mean_label_scores")


def _people(people, official, field):
    _require(isinstance(people, list), field)
    seen = set()
    for person in people:
        _require(isinstance(person, dict), f"{field}[]")
        if official:
            key = person.get("url")
            _require(_text(key) and re.fullmatch(r"https://www\.ivi\.ru/person/[\w-]+", key), f"{field}[].url")
            _require(_text(person.get("name")), f"{field}[].name")
        else:
            key = person.get("person_id")
            _require(_text(key) and re.fullmatch(r"Q[1-9]\d*", key), f"{field}[].person_id")
            _require(_text(person.get("name_en")) or _text(person.get("name_ru")), f"{field}[].name")
            for lang in ("name_en", "name_ru"):
                _require(lang not in person or isinstance(person[lang], str), f"{field}[].{lang}")
            _require("aliases" not in person or _strings(person["aliases"]), f"{field}[].aliases")
        _require(key not in seen, f"duplicate {field} entry")
        seen.add(key)


def validate_record(filename, row, item, tracks, directory, meta=None):
    if filename == "enriched.jsonl":
        _enriched(row, item)
    elif filename in ("mood_profiles.jsonl", "film_tone_profiles.jsonl"):
        _tone(row, item, tracks, directory, filename == "film_tone_profiles.jsonl", meta)
    else:
        _require(row.get("title") == item.title and "year" in row and _equal(row["year"], item.year_from),
                 "title/year")
        if filename == "story_facts.jsonl":
            _require(_text(row.get("text")), "text")
            source = row.get("source")
            _require(_text(source) and (item.uid, source) in STORY_SOURCES, "source")
            _require(row.get("url") == STORY_SOURCES[item.uid, source], "url")
        elif filename == "cast.wikidata.jsonl":
            work = row.get("work_id")
            _require(_text(work) and re.fullmatch(r"Q[1-9]\d*", work), "work_id")
            _require(row.get("source_url") == f"https://www.wikidata.org/wiki/{work}#P161", "source_url")
            _require(row.get("match") in ("ivi_id", "imdb_title_year"), "match")
            _people(row.get("cast"), False, "cast")
        elif filename == "credits.ivi.jsonl":
            url = row.get("ivi_url")
            urls = [item.url]
            if item.uid in IVI_SLUGS:
                urls.append("https://www.ivi.ru/watch/" + IVI_SLUGS[item.uid])
            _require(url in urls, "ivi_url")
            _require(row.get("credits_url") == url + "/person", "credits_url")
            minutes = row.get("runtime_minutes")
            _require(type(minutes) is int and minutes > 0, "runtime_minutes")
            if "runtime_seconds" in row:
                seconds = row["runtime_seconds"]
                _require(type(seconds) is int and seconds > 0 and seconds // 60 == minutes,
                         "runtime_seconds (exact runtime disagrees with minutes)")
            _require("cast_incomplete" not in row or type(row["cast_incomplete"]) is bool, "cast_incomplete")
            _people(row.get("cast"), True, "cast")
            if "dub_cast" in row:
                _people(row["dub_cast"], True, "dub_cast")
