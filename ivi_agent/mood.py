"""Conservative tone interpretations; offline build: python -m ivi_agent.mood build.

Scores describe textual evidence, not editing, psychology or guaranteed exclusions.
Subtitle aggregates require lexical signals in three separated quarters of a track.
No dialogue is stored in the derived artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .enrich import concepts_with_evidence, moods

ROOT = Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT / "data/mood_profiles.jsonl"
VERSION = "mood-text-v1"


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


def _catalog_profile(item, enrichment=None):
    concepts = dict(getattr(enrichment, "concepts", {}) or concepts_with_evidence(item.synopsis))
    _, rules = moods(item, concepts)
    return {"uid": item.uid, "version": VERSION, "catalog_sha256": _catalog_hash(item),
            "tones": [r.removeprefix("mood.") for r in rules],
            "genres": list(item.genres), "concepts": sorted(concepts), "subtitle": None}


def _catalog_hash(item):
    raw = json.dumps([item.synopsis, item.genres, item.age], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class MoodIndex:
    def __init__(self, items, enrichment=None, profiles_path=PROFILES_PATH):
        self.items = {item.uid: item for item in items}
        self.profiles = {uid: _catalog_profile(item, (enrichment or {}).get(uid))
                         for uid, item in self.items.items()}
        if profiles_path and Path(profiles_path).is_file():
            for line in Path(profiles_path).read_text().splitlines():
                profile = json.loads(line)
                uid = profile["uid"]
                if (uid in self.items and profile.get("version") == VERSION
                        and profile.get("catalog_sha256") == _catalog_hash(self.items[uid])):
                    self.profiles[uid] = profile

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
            basis = "; ".join(x for x in ("жанры: " + genres if genres else "",
                                           concepts) if x)
            return MoodMatch(0.65, f"Текстовые признаки: {label} ({basis}). Интерпретация каталога.",
                             "mood:catalog", item.url)
        if subtitle and tone in subtitle.get("tones", []):
            count = len(subtitle["bins"])
            return MoodMatch(0.5, f"Признаки угрозы в репликах: {count} разнесённых частей дорожки. "
                             "Интерпретация текста субтитров, не оценка всего фильма.",
                             "mood:subtitles", subtitle["url"])
        return None


def build_profiles(items, manifest_path=ROOT / "subtitles/manifest.csv", srt_dir=ROOT / "subtitles"):
    """Return reproducible compact profiles bound to catalogue and track hashes."""
    from .scene_search import parse_srt
    profiles = {item.uid: _catalog_profile(item) for item in items}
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
