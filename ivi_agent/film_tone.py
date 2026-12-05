"""Build source-backed film tone profiles offline from catalogue and SRT data."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from .mood import ROOT, MoodMatch, _catalog_hash, build_profiles as build_legacy_profiles
from .scene_search import SRT_PARSER_VERSION, parse_srt

VERSION = "film-tone-v1"
FILM_TONE_PATH = ROOT / "data/film_tone_profiles.jsonl"
PARTS = ("beginning", "middle", "ending")
PART_LABELS = {"beginning": "В начале дорожки", "middle": "В середине дорожки", "ending": "В конце дорожки"}
AXIS_LABELS = {"warmth": "поддержки и теплоты", "humor": "юмора и смеха",
               "tension": "страха и угрозы", "heaviness": "утраты и тяжёлых событий"}
TONE_AXES = {"cozy": "warmth", "funny": "humor", "tense": "tension", "dark": "heaviness", "heavy": "heaviness"}
GENRE_SUPPORT = {
    "warmth": {"Семейные", "Сказки", "Про животных"}, "humor": {"Комедии"},
    "tension": {"Триллеры", "Ужасы", "Тру-крайм", "Катастрофы"},
    "heaviness": {"Ужасы", "Военные", "Тру-крайм"},
}
CATALOG_PATTERNS = {
    "warmth": r"т[её]пл(?:ая|ые|ый)\s+истори\w*|добрая\s+сказка|семейн\w+\s+праздник\w*|вер\w+\s+в\s+чуд\w*|дружб\w*|взаимопомощ\w*",
    "humor": r"комедийн\w+|комеди(?:я|и|ю)|смешн\w+|юмор\w*|уморительн\w+",
    "tension": r"смертельн\w+\s+(?:угроз\w+|игр\w+|опасност\w+)|похища\w+|заложник\w*|маньяк\w*|теракт\w*|под\s+угрозой",
    "heaviness": r"гибел\w*|гибнет|смерть\w*|утрат\w*|смертельн\w+\s+болез\w+|оплакива\w+|траге[дт]\w+",
}
CUE_PATTERNS = {
    "warmth": {
        "reassurance": r"вс[её] будет хорошо|я (?:рядом|с тобой)(?=[,.!?—–]|$)|не бойся|мы справимся",
        "affection": r"я тебя люблю|люблю тебя|я горжусь тобой|как я рад[а]? тебя видеть",
    },
    "humor": {
        "laughter": r"(?:громкий )?смех|сме[её]тся|смеются|хохоч\w*|ха-ха(?:-ха)?",
        "joke": r"(?:это|я|он|она) (?:просто )?шут(?:ка|ит|ил[а]?|чу)|расскажу анекдот",
    },
    "tension": {
        "threat": r"заложник\w*|маньяк\w*|террорист\w*|(?:я|он|они) (?:вас |тебя |нас )?убь[еёю]\w*|(?:вас|тебя|нас) убь[еёю]\w*",
        "alarm": r"на помощь|помогите|бежим|осторожно|нам угрож\w+",
    },
    "heaviness": {
        "loss": r"он погиб|она погибла|они погибли|он умер|она умерла|они умерли|похорон\w*|скончал[а]?ся|скончалась",
        "grief": r"соболезну\w+|мне жаль твою потерю|скорб\w*|оплакива\w+",
    },
}
CATALOG_MATCHERS = {axis: re.compile(r"\b(?:" + pattern + r")\b", re.I)
                    for axis, pattern in CATALOG_PATTERNS.items()}
CUE_MATCHERS = {axis: {rule: re.compile(r"\b(?:" + pattern + r")\b", re.I)
                       for rule, pattern in rules.items()} for axis, rules in CUE_PATTERNS.items()}
TIME_BUCKETS = 6
MODEL_CUES_PER_PART = 16


def _catalog_view(item):
    axes = {}
    for axis, matcher in CATALOG_MATCHERS.items():
        genres = sorted(set(item.genres) & GENRE_SUPPORT[axis])
        matches = list(matcher.finditer(item.synopsis))[:3]
        support = [{"field": "genres", "value": genre} for genre in genres]
        support.extend({"field": "synopsis", "range": list(match.span()), "value": match.group()}
                       for match in matches)
        score = 0.6 if genres and matches else 0.45 if matches else 0.35 if genres else None
        axes[axis] = {"score": score, "support": support}
    return {"source": "ivi-catalog", "url": item.url,
            "coverage": {"synopsis_chars": len(item.synopsis), "genres": len(item.genres)},
            "axes": axes}


def _time_bucket(start: int, end: int, count: int) -> int:
    return min(count - 1, start * count // end)


def _time_label(milliseconds: int) -> str:
    minutes, seconds = divmod(milliseconds // 1000, 60)
    return f"{minutes}:{seconds:02d}"


def _track_part(cues, start, end):
    def bucket(ts):
        return _time_bucket(max(0, ts - start), max(1, end - start), TIME_BUCKETS)

    occupied = {bucket(cue[1]) for cue in cues}
    axes = {}
    for axis, matchers in CUE_MATCHERS.items():
        matches = defaultdict(list)
        for cue_id, cue_start, cue_end, text in cues:
            rules = [rule for rule, matcher in matchers.items() if matcher.search(text)]
            if rules:
                matches[bucket(cue_start)].append({"cue_id": cue_id, "start_ms": cue_start,
                                                   "end_ms": cue_end, "rules": rules})
        # A burst of near-identical lines provides only one time bucket of support.
        supported = len(matches) >= 2 and len(occupied) >= 3
        axes[axis] = {"score": round(0.35 + 0.35 * len(matches) / TIME_BUCKETS, 3) if supported else None,
                      "matching_cues": sum(map(len, matches.values())), "matching_buckets": len(matches),
                      "support": [rows[0] for _, rows in sorted(matches.items())]}
    return {"range_ms": [start, end], "coverage": {"valid_cues": len(cues), "occupied_buckets": len(occupied),
                                                   "total_buckets": TIME_BUCKETS}, "axes": axes}


def _sample_cues(cues):
    if len(cues) <= MODEL_CUES_PER_PART:
        return cues
    last = len(cues) - 1
    return [cues[i * last // (MODEL_CUES_PER_PART - 1)] for i in range(MODEL_CUES_PER_PART)]


def _track_emotions(by_part, score_dialogue):
    samples = [(part, cue) for part, cues in by_part.items() for cue in _sample_cues(cues)]
    if not samples:
        return {}
    scores = list(score_dialogue([cue[3] for _, cue in samples]))
    if len(scores) != len(samples) or any(not row or any(not isfinite(value) or not 0 <= value <= 1
                                                         for value in row.values()) for row in scores):
        raise ValueError("Invalid emotion scores for subtitle cues")
    labels = set(scores[0])
    if any(row.keys() != labels for row in scores):
        raise ValueError("Emotion labels differ between subtitle cues")
    sums = defaultdict(Counter)
    counts = Counter()
    for (part, _), row in zip(samples, scores, strict=True):
        for key in (part, "whole"):
            counts[key] += 1
            sums[key].update(row)
    return {key: {"sampled_cues": counts[key],
                  "mean_label_scores": {label: round(value / counts[key], 4) for label, value in total.items()}}
            for key, total in sums.items()}


def _track_view(metadata, path, score_dialogue, model_id, *, legacy_separators=False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError(f"Subtitle changed while building the profile: {path.name}")
    cues, invalid = parse_srt(raw.decode("utf-8-sig"), legacy_separators=legacy_separators)
    end = max((cue[2] for cue in cues), default=0)
    if not end:
        return None
    by_part = {part: [] for part in PARTS}
    for cue in cues:
        by_part[PARTS[_time_bucket(cue[1], end, len(PARTS))]].append(cue)
    # Round up the cut points to match integer timestamps assigned by _time_bucket.
    boundaries = [(end * i + len(PARTS) - 1) // len(PARTS) for i in range(len(PARTS) + 1)]
    parts = {part: _track_part(by_part[part], boundaries[i], boundaries[i + 1])
             for i, part in enumerate(PARTS)}
    whole = {}
    for axis in CUE_MATCHERS:
        observations = {part: value["axes"][axis] for part, value in parts.items()}
        known = [row["score"] for row in observations.values() if row["score"] is not None]
        whole[axis] = {"score": round(sum(known) / len(known), 3) if len(known) >= 2 else None,
                       "supported_parts": [part for part, row in observations.items() if row["score"] is not None],
                       "matching_cues": sum(row["matching_cues"] for row in observations.values())}
    return {**{k: metadata[k] for k in ("file", "url", "sha256", "manifest_row", "release")},
            "source": "OpenSubtitles", "coverage": {"first_cue_ms": cues[0][1], "last_cue_ms": end,
                                                     "valid_cues": len(cues), "invalid_blocks": invalid},
            "parts": parts, "axes": whole,
            "emotion_model": {"id": model_id, "observations": _track_emotions(by_part, score_dialogue)}
            if score_dialogue else None}


def build_profiles(items, manifest_path=ROOT / "subtitles/manifest.csv", srt_dir=ROOT / "subtitles", *,
                   score_dialogue=None, model_id=None):
    """Record independent catalogue and track observations for the selected titles."""
    if bool(score_dialogue) != bool(model_id):
        raise ValueError("Emotion scoring requires both a callable and a model identifier")
    items = sorted(items, key=lambda item: item.uid)
    tracks = {row["uid"]: row["subtitle"] for row in build_legacy_profiles(items, manifest_path, srt_dir)
              if row["subtitle"] is not None} if manifest_path else {}
    profiles = []
    for item in items:
        metadata = tracks.get(item.uid)
        track = _track_view(metadata, Path(srt_dir) / metadata["file"], score_dialogue, model_id) if metadata else None
        if track is not None:
            track["srt_parser"] = SRT_PARSER_VERSION
        profiles.append({"uid": item.uid, "version": VERSION, "catalog_sha256": _catalog_hash(item),
                         "catalog": _catalog_view(item), "subtitle": track})
    return profiles


class FilmToneIndex:
    def __init__(self, items, profiles_path=FILM_TONE_PATH):
        self.profiles = {}
        if not profiles_path or not Path(profiles_path).is_file():
            return
        items_by_uid = {item.uid: item for item in items}
        with Path(profiles_path).open(encoding="utf-8") as handle:
            for line in handle:
                profile = json.loads(line)
                item = items_by_uid.get(profile["uid"])
                if item and profile.get("version") == VERSION and profile.get("catalog_sha256") == _catalog_hash(item):
                    self.profiles[item.uid] = profile

    def has_axis(self, uid, tone) -> bool:
        return uid in self.profiles and tone.removeprefix("mood.") in TONE_AXES

    def evidence(self, uid, tone, part="whole", excluded=False) -> MoodMatch | None:
        # Observations are positive signals only. Unknown or sparse coverage cannot support an absence.
        axis = TONE_AXES.get(tone.removeprefix("mood."))
        profile = self.profiles.get(uid)
        if excluded or not (axis and profile):
            return None
        track = profile["subtitle"]
        if part != "whole":
            scoped = track["parts"].get(part) if track else None
            if not scoped or scoped["axes"][axis]["score"] is None:
                return None
            row = scoped["axes"][axis]
            if axis == "warmth" and (tension := scoped["axes"]["tension"]["score"]) is not None and tension >= row["score"]:
                return None
            sample_times = ", ".join(_time_label(row["support"][i]["start_ms"]) for i in (0, -1))
            return MoodMatch(row["score"], f"{PART_LABELS[part]} в репликах есть признаки {AXIS_LABELS[axis]} "
                             f"в {row['matching_buckets']} разнесённых интервалах (например, {sample_times}).",
                             "mood:subtitle-part", track["url"])
        catalog = profile["catalog"]
        if axis == "warmth" and (catalog["axes"]["tension"]["score"] is not None
                                or catalog["axes"]["heaviness"]["score"] is not None
                                or (track and track["axes"]["tension"]["score"] is not None)):
            return None
        if track and track["axes"][axis]["score"] is not None:
            row = track["axes"][axis]
            count = len(row["supported_parts"])
            return MoodMatch(row["score"], f"В репликах есть признаки {AXIS_LABELS[axis]} в {count} частях дорожки "
                             "из трёх.", "mood:subtitles", track["url"])
        row = catalog["axes"][axis]
        if row["score"] is None:
            return None
        basis = ", ".join(dict.fromkeys(f"«{entry['value']}»" for entry in row["support"]))
        return MoodMatch(row["score"], f"Признаки {AXIS_LABELS[axis]} по карточке Иви ({basis}).",
                         "mood:catalog", catalog["url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--uid", action="append", required=True, help="Catalogue UID, repeat for each title")
    parser.add_argument("--manifest", type=Path, default=ROOT / "subtitles/manifest.csv")
    parser.add_argument("--srt-dir", type=Path, default=ROOT / "subtitles")
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--emotion-model", type=Path, help="Local directory for the optional emotion checkpoint")
    parser.add_argument("--output", type=Path, default=FILM_TONE_PATH)
    args = parser.parse_args()
    from .data import load_catalog

    items = [item for item in load_catalog() if item.uid in args.uid]
    missing = set(args.uid) - {item.uid for item in items}
    if missing:
        parser.error("Unknown catalogue UID: " + ", ".join(sorted(missing)))
    if args.catalog_only and args.emotion_model:
        parser.error("Emotion scoring requires subtitle tracks")
    scorer = None
    if args.emotion_model:
        from .emotion_model import RussianEmotionClassifier
        scorer = RussianEmotionClassifier(args.emotion_model)
    profiles = build_profiles(items, None if args.catalog_only else args.manifest, args.srt_dir,
                              score_dialogue=scorer, model_id=scorer.model_id if scorer else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for profile in profiles:
                handle.write(json.dumps(profile, ensure_ascii=False, sort_keys=True) + "\n")
            handle.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps({"version": VERSION, "catalog": len(profiles),
                      "tracks": sum(row["subtitle"] is not None for row in profiles)}))


if __name__ == "__main__":
    main()
