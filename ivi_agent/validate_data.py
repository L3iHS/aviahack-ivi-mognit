"""Audit the local data snapshot without writes, downloads or model dependencies.

Run with `python -m ivi_agent.validate_data` from the repository root.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from .data import _build
from .scene_search import _time, parse_srt

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_STATES = {"saved", "no_russian_subtitles", "unmatched", "ambiguous", "no_valid_russian_srt"}
SUBTITLE_SOURCES = {"OpenSubtitles", "LordFilm"}
_TIMING_IN_TEXT = re.compile(
    r"(?<!\S)(\d+:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d+:\d{2}:\d{2}[,.]\d{3})(?!\S)"
)


def _positive_number(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _url(value, hosts=None):
    if not isinstance(value, str):
        return False
    try:
        parts = urlsplit(value)
        return bool(parts.scheme == "https" and parts.hostname and parts.path
                    and (hosts is None or parts.hostname in hosts))
    except ValueError:
        return False


def _catalog(path, errors):
    uri = path.resolve().as_uri() + "?mode=ro"
    keys = {}
    counts = {}
    items = {}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        integrity = db.execute("PRAGMA quick_check").fetchall()
        if integrity != [("ok",)]:
            errors.append(f"SQLite quick_check: {integrity}")
        for table, prefix, kind, year_field in (
            ("movie", "m", "movie", "year"),
            ("compilation", "c", "series", "years"),
        ):
            rows = db.execute(
                f"SELECT id,title,synopsis,{year_field},genres,categories,age_restriction,"
                f"origin_country,ivi_rating,poster FROM {table}"
            ).fetchall()
            counts[table] = len(rows)
            counts_by_id = Counter(row[0] for row in rows)
            if not rows:
                errors.append(f"{table}: empty table")
            for id_, duplicates in counts_by_id.items():
                if not _positive_number(id_) or duplicates > 1:
                    errors.append(f"{table}: invalid or duplicate ID {id_!r}")
            keys[prefix] = {id_ for id_ in counts_by_id if _positive_number(id_)}
            for row in rows:
                if row[0] in keys[prefix]:
                    item = _build(kind, row)
                    items[item.uid] = item
    expected_keys = {f"{prefix}:{id_}" for prefix, ids in keys.items() for id_ in ids}
    if set(items) != expected_keys or len(items) != sum(counts.values()):
        errors.append("Normalized catalog keys do not match SQLite rows")
    collisions = {}
    for id_ in sorted(keys["m"] & keys["c"]):
        collisions[id_] = {uid: items[uid].title for uid in (f"m:{id_}", f"c:{id_}") if uid in items}
    completeness = {}
    for kind in ("movie", "series"):
        group = [item for item in items.values() if item.kind == kind]
        fields = ("title", "synopsis", "year_from", "genres", "tags", "categories", "age",
                  "country", "rating", "poster", "url")
        completeness[kind] = {
            field: sum(getattr(item, field) in (None, "", ()) for item in group) for field in fields
        }
        if completeness[kind]["title"]:
            errors.append(f"{kind}: missing title")
    return items, {"rows": counts, "normalized_keys": len(items),
                   "sqlite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "numeric_id_collisions": collisions, "missing_fields": completeness}


def _nested_timing_in_cue_text(cues):
    """Count valid SRT timing markers embedded in parsed text as a warning."""
    affected_cues = timing_markers = 0
    example_cue_id = None
    for cue_id, _, _, text in cues:
        if "-->" not in text:
            continue
        markers_in_cue = 0
        for marker in _TIMING_IN_TEXT.finditer(text):
            try:
                start, end = map(_time, marker.groups())
            except ValueError:
                continue
            if start is not None and end is not None and end > start:
                markers_in_cue += 1
        if markers_in_cue:
            affected_cues += 1
            timing_markers += markers_in_cue
            # The parser can treat an arbitrary preceding line as an ID.
            if example_cue_id is None and cue_id.isdecimal():
                example_cue_id = cue_id
    if not affected_cues:
        return None
    return {"parsed_cues": len(cues), "affected_cues": affected_cues, "timing_markers": timing_markers,
            "example_cue_id": example_cue_id}


def _subtitles(directory, movies, errors):
    manifest = directory / "manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    stats = defaultdict(Counter)
    seen, files = set(), set()
    hashes = defaultdict(list)
    nested_timing_by_source = defaultdict(dict)
    imdb_runtimes = 0
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"ivi_id", "title", "year", "status", "subtitle_source", "srt_file", "imdb_id",
                    "imdb_runtime_minutes", "source_url", "release", "opensubtitles_id",
                    "lordfilm_page", "lordfilm_track", "cues"}
        missing = required - set(reader.fieldnames or ())
        if missing or len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise ValueError(f"{manifest.name}: invalid header, missing fields {sorted(missing)}")
        for row_number, row in enumerate(reader, 2):
            context = f"manifest.csv:{row_number}"
            if None in row or None in row.values():
                errors.append(f"{context}: malformed CSV row")
                continue
            uid = f"m:{row['ivi_id']}"
            item = movies.get(uid)
            if item is None or uid in seen:
                errors.append(f"{context}: unknown or duplicate movie key {uid}")
                continue
            seen.add(uid)
            if row["title"] != item.title or row["year"] != str(item.year_from or ""):
                errors.append(f"{context}: title or year disagrees with catalog for {uid}")
            status, source, filename = row["status"], row["subtitle_source"], row["srt_file"]
            stats["manifest_status"][status] += 1
            if row["imdb_runtime_minutes"]:
                if (not row["imdb_runtime_minutes"].isdecimal()
                        or int(row["imdb_runtime_minutes"]) <= 0 or not row["imdb_id"]):
                    errors.append(f"{context}: invalid IMDb runtime or missing IMDb ID")
                else:
                    imdb_runtimes += 1
            if status not in MANIFEST_STATES:
                errors.append(f"{context}: unknown subtitle status {status!r}")
            if status != "saved":
                if filename or source:
                    errors.append(f"{context}: unexpected track on an unsaved row")
                continue
            stats["saved_tracks"][source] += 1
            if source not in SUBTITLE_SOURCES or not _url(row["source_url"]):
                errors.append(f"{context}: invalid subtitle source or source URL")
            if source == "OpenSubtitles" and (
                not row["opensubtitles_id"].isdecimal() or not row["release"].strip()
            ):
                errors.append(f"{context}: missing OpenSubtitles release or source ID")
            if source == "LordFilm" and (not _url(row["lordfilm_page"]) or not row["lordfilm_track"]):
                errors.append(f"{context}: missing LordFilm page or track")
            if (not row["cues"].isdecimal() or int(row["cues"]) <= 0
                    or filename != f"{item.id}.ru.srt" or filename in files):
                errors.append(f"{context}: invalid cue count or track binding for {uid}")
                continue
            files.add(filename)
            path = directory / filename
            try:
                raw = path.read_bytes()
                cues, invalid = parse_srt(raw.decode("utf-8-sig"))
            except (OSError, UnicodeError) as exc:
                errors.append(f"{context}: {filename}: {exc}")
                continue
            hashes[hashlib.sha256(raw).hexdigest()].append(uid)
            if not cues:
                errors.append(f"{context}: {filename} has no usable cues")
                continue
            stats["usable_tracks"][source] += 1
            stats["valid_cues"][source] += len(cues)
            stats["dropped_blocks"][source] += invalid
            if len(cues) != int(row["cues"]):
                stats["cue_count_differences"][source] += 1
            if warning := _nested_timing_in_cue_text(cues):
                nested_timing_by_source[source][uid] = warning
    absent = sorted(movies.keys() - seen)
    if absent:
        errors.append(f"manifest.csv: missing {len(absent)} movies, first keys {absent[:10]}")
    actual = {p.name for p in directory.iterdir() if p.suffix.lower() == ".srt" and p.is_file()}
    if unexpected := sorted(actual - files):
        errors.append(f"Unmanifested SRT files: {unexpected}")
    nested_timing = {
        source: {"affected_tracks": len(tracks),
                 "affected_cues": sum(track["affected_cues"] for track in tracks.values()),
                 "timing_markers": sum(track["timing_markers"] for track in tracks.values()),
                 "by_uid": tracks}
        for source, tracks in nested_timing_by_source.items()
    }
    return {**stats, "manifest_sha256": digest, "manifest_movies": len(seen), "actual_srt_files": len(actual),
            "identical_tracks": sorted(sorted(uids) for uids in hashes.values() if len(uids) > 1),
            "imdb_runtime_rows": imdb_runtimes,
            "fts_eligible_tracks": stats["usable_tracks"]["OpenSubtitles"],
            "fts_excluded_source_tracks": stats["saved_tracks"]["LordFilm"],
            "warnings": {"nested_timing_in_cue_text": nested_timing}}


def _jsonl(path, items, errors):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                errors.append(f"{path.name}:{i}: {exc}")
                continue
            uid = row.get("uid") if isinstance(row, dict) else None
            if not isinstance(uid, str) or uid not in items or uid in rows:
                errors.append(f"{path.name}:{i}: unknown or duplicate key {uid!r}")
                continue
            item = items[uid]
            if ("title" in row and row["title"] != item.title
                    or "year" in row and row["year"] != item.year_from):
                errors.append(f"{path.name}:{i}: title or year mismatch for {uid}")
            rows[uid] = row
    if not rows:
        errors.append(f"{path.name}: no valid rows")
    return rows


def _credits(directory, movies, errors):
    coverage, cast_uids, runtime, exact_runtime = {}, set(), 0, 0
    for filename, official in (("cast.wikidata.jsonl", False), ("credits.ivi.jsonl", True)):
        rows = _jsonl(directory / filename, movies, errors)
        stats = Counter(rows=len(rows), titles_with_cast=0, cast_links=0)
        hosts = {"www.ivi.ru", "www.ivi.tv", "ivi.ru", "ivi.tv"} if official else {"www.wikidata.org"}
        for uid, row in rows.items():
            context = f"{filename} {uid}"
            urls = ("ivi_url", "credits_url") if official else ("source_url",)
            if ("title" not in row or "year" not in row
                    or not all(_url(row.get(field), hosts) for field in urls)):
                errors.append(f"{context}: title, year or source links missing or invalid")
            if official:
                minutes, seconds = row.get("runtime_minutes"), row.get("runtime_seconds")
                if not _positive_number(minutes):
                    errors.append(f"{context}: expected a positive runtime from Ivi")
                else:
                    runtime += 1
                if "runtime_seconds" in row:
                    if not _positive_number(seconds) or seconds // 60 != minutes:
                        errors.append(f"{context}: exact runtime disagrees with minutes")
                    else:
                        exact_runtime += 1
            cast = row.get("cast")
            if not isinstance(cast, list) or not all(isinstance(person, dict) for person in cast):
                errors.append(f"{context}: malformed cast")
                continue
            identities = set()
            for person in cast:
                identity = person.get("url" if official else "person_id")
                name = person.get("name") if official else person.get("name_ru") or person.get("name_en")
                if (not isinstance(identity, str) or not identity.strip() or identity in identities
                        or not isinstance(name, str) or not name.strip()
                        or official and not _url(identity, hosts)):
                    errors.append(f"{context}: invalid or duplicate cast entry")
                    continue
                identities.add(identity)
            if identities:
                stats["titles_with_cast"] += 1
                stats["cast_links"] += len(identities)
                cast_uids.add(uid)
        coverage[filename] = dict(stats)
    return {**coverage, "titles_with_any_cast": len(cast_uids), "ivi_runtime_rows": runtime,
            "ivi_runtime_rows_with_seconds": exact_runtime}


def validate(root, list_keys=False):
    """Report the snapshot and errors. Coverage gaps are represented by counts."""
    root = Path(root)
    errors = []
    report = {"errors": errors}
    data = root / "data"
    try:
        items, report["catalog"] = _catalog(data / "ivi.db", errors)
        if list_keys:
            report["catalog"]["keys"] = sorted(items)
        movies = {uid: item for uid, item in items.items() if item.kind == "movie"}
        for filename in ("enriched.jsonl", "mood_profiles.jsonl", "story_facts.jsonl"):
            rows = _jsonl(data / filename, items, errors)
            report.setdefault("enrichment_rows", {})[filename] = len(rows)
            if filename != "story_facts.jsonl" and set(rows) != set(items):
                errors.append(f"{filename}: coverage does not match normalized catalog")
        report["subtitles"] = _subtitles(root / "subtitles", movies, errors)
        report["credits"] = _credits(data, movies, errors)
    except (OSError, sqlite3.Error, UnicodeError, csv.Error, ValueError, TypeError, OverflowError) as exc:
        errors.append(str(exc))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="directory with data/ and subtitles/")
    parser.add_argument("--list-keys", action="store_true", help="include all normalized catalog keys")
    args = parser.parse_args()
    report = validate(args.root, list_keys=args.list_keys)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
