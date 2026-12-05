import csv
import json
import sqlite3

import pytest

from ivi_agent import film_tone, mood
from ivi_agent.data import load_catalog
from ivi_agent.enrich import build_enrichment, write_enrichment
from ivi_agent.scene_search import SRT_PARSER_VERSION
from ivi_agent.validate_data import main, validate
from ivi_agent.validate_records import STORY_SOURCES


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    subtitles = tmp_path / "subtitles"
    subtitles.mkdir()
    with sqlite3.connect(data / "ivi.db") as db:
        for table, year, value, title in (
            ("movie", "year", 2024, "Фильм"),
            ("compilation", "years", "[]", "Сериал"),
        ):
            db.execute(f"""CREATE TABLE {table} (
                id INTEGER, title TEXT, synopsis TEXT, {year}, genres TEXT, categories TEXT,
                age_restriction INTEGER, origin_country TEXT, ivi_rating REAL, poster TEXT
            )""")
            db.execute(f"INSERT INTO {table} VALUES (1, ?, NULL, ?, '[]', '[]', 0, 'Unknown', 8, NULL)",
                       (title, value))
    items = load_catalog(data / "ivi.db")
    write_enrichment(build_enrichment(items), data / "enriched.jsonl")
    profiles = [mood._catalog_profile(it) for it in items]
    (data / "mood_profiles.jsonl").write_text("".join(json.dumps(row) + "\n" for row in profiles))
    tones = film_tone.build_profiles(items, manifest_path=None)
    (data / "film_tone_profiles.jsonl").write_text("".join(json.dumps(row) + "\n" for row in tones))
    url = "https://example.org/stories/movie-one"
    monkeypatch.setitem(STORY_SOURCES, ("m:1", "fixture:plot"), url)
    story = {"uid": "m:1", "title": "Фильм", "year": 2024, "text": "Сюжет.",
             "source": "fixture:plot", "url": url}
    (data / "story_facts.jsonl").write_text(json.dumps(story) + "\n")
    wikidata = {"uid": "m:1", "title": "Фильм", "year": 2024, "work_id": "Q1", "match": "ivi_id",
                "source_url": "https://www.wikidata.org/wiki/Q1#P161",
                "cast": [{"person_id": "Q2", "name_en": "Actor"}]}
    ivi = {"uid": "m:1", "title": "Фильм", "year": 2024,
           "ivi_url": "https://www.ivi.ru/watch/1", "credits_url": "https://www.ivi.ru/watch/1/person",
           "cast": [], "runtime_minutes": 93, "runtime_seconds": 5590}
    for file, record in (("cast.wikidata.jsonl", wikidata), ("credits.ivi.jsonl", ivi)):
        (data / file).write_text(json.dumps(record) + "\n", encoding="utf-8")
    with (subtitles / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as file:
        row = dict(ivi_id=1, title="Фильм", year=2024, status="saved", subtitle_source="LordFilm",
                   srt_file="1.ru.srt", imdb_id="tt111", imdb_runtime_minutes=90,
                   source_url="https://example.org/1.srt", release="", opensubtitles_id="",
                   lordfilm_page="https://example.org/1", lordfilm_track="Русский", cues=2)
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    (subtitles / "1.ru.srt").write_text(
        "1\n00:00:01,000 --> 00:00:01,000\nДефект\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nРеплика\n", encoding="utf-8",
    )
    return tmp_path


def test_catalog_collisions_and_coverage_gaps(snapshot):
    report = validate(snapshot, list_keys=True)
    assert report["errors"] == []
    assert report["catalog"]["keys"] == ["c:1", "m:1"]
    assert report["catalog"]["numeric_id_collisions"] == {1: {"m:1": "Фильм", "c:1": "Сериал"}}
    assert report["catalog"]["missing_fields"]["series"]["synopsis"] == 1
    assert report["catalog"]["missing_fields"]["series"]["age"] == 0
    assert report["subtitles"]["fts_eligible_tracks"] == 0
    assert report["subtitles"]["fts_excluded_source_tracks"] == 1
    assert report["subtitles"]["dropped_blocks"] == {"LordFilm": 1}
    assert report["subtitles"]["warnings"]["nested_timing_in_cue_text"] == {}
    assert report["credits"]["ivi_runtime_rows"] == 1


@pytest.mark.parametrize(("cue_id", "example_cue_id"), [("1", "1"), ("Служебная строка", None)])
def test_unnumbered_nested_timing_is_reported_without_cue_text(snapshot, monkeypatch, capsys, cue_id, example_cue_id):
    (snapshot / "subtitles" / "1.ru.srt").write_text(
        f"{cue_id}\n00:00:01,000 --> 00:00:02,000\nПервая реплика.\n"
        "00:00:02,000 --> 00:00:03,000\nВторая реплика.\n"
        "00:00:03.000-->00:00:04.000\nТретья реплика.\n"
        "4\n00:00:04,000 --> 00:00:04,000\nНулевой интервал.\n\n"
        "Служебная строка\n00:00:05,000 --> 00:00:06,000\nЧетвёртая реплика.\n"
        "00:00:06,000 --> 00:00:07,000 X1:000\nПятая реплика.\n"
        "7\n00:60:00,000 --> 01:01:00,000\nНекорректные минуты.\n\n"
        "8\n00:00:08,000 --> 00:00:09,000\nСтрелка --> сама по себе.\n", encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["validate_data", "--root", str(snapshot)])
    assert main() == 0
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["errors"] == []
    assert report["subtitles"]["valid_cues"] == {"LordFilm": 3}
    assert report["subtitles"]["warnings"]["nested_timing_in_cue_text"] == {
        "LordFilm": {
            "affected_tracks": 1,
            "affected_cues": 2,
            "timing_markers": 3,
            "by_uid": {"m:1": {
                "parsed_cues": 3, "affected_cues": 2, "timing_markers": 3, "example_cue_id": example_cue_id,
            }},
        },
    }
    assert "Первая реплика" not in output
    assert "Служебная строка" not in output


def test_integrity_errors_are_reported_with_nonzero_status(snapshot, monkeypatch, capsys):
    (snapshot / "subtitles" / "1.ru.srt").rename(snapshot / "subtitles" / "another.srt")
    credits = snapshot / "data" / "credits.ivi.jsonl"
    row = json.loads(credits.read_text())
    row["runtime_seconds"] = 60
    credits.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr("sys.argv", ["validate_data", "--root", str(snapshot)])
    assert main() == 1
    errors = json.loads(capsys.readouterr().out)["errors"]
    assert any("1.ru.srt" in error for error in errors)
    assert any("Unmanifested SRT" in error for error in errors)
    assert any("exact runtime disagrees" in error for error in errors)


def test_missing_sqlite_does_not_create_file(snapshot):
    db = snapshot / "data" / "ivi.db"
    db.unlink()
    assert validate(snapshot)["errors"]
    assert not db.exists()


@pytest.mark.parametrize(("filename", "path", "replacement", "diagnosis"), [
    ("story_facts.jsonl", ("text",), None, "text"),
    ("story_facts.jsonl", ("url",), "https://example.org/stories/other", "url"),
    ("enriched.jsonl", ("concepts",), [], "concepts"),
    ("enriched.jsonl", ("extras", "flags"), "short", "extras.flags"),
    ("enriched.jsonl", ("sources", 0, "url"), "https://www.ivi.ru/watch/2", "sources[].url"),
    ("mood_profiles.jsonl", ("tones",), None, "tones"),
    ("mood_profiles.jsonl", ("catalog_sha256",), "0" * 64, "catalog_sha256"),
    ("mood_profiles.jsonl", ("subtitle",), {}, "subtitle binding"),
    ("film_tone_profiles.jsonl", ("catalog",), None, "catalog"),
    ("film_tone_profiles.jsonl", ("catalog", "url"), "https://www.ivi.ru/watch/2", "catalog"),
    ("credits.ivi.jsonl", ("ivi_url",), "https://www.ivi.ru/watch/2", "ivi_url"),
    ("credits.ivi.jsonl", ("credits_url",), "https://www.ivi.ru/watch/2/person", "credits_url"),
    ("credits.ivi.jsonl", ("runtime_minutes",), True, "runtime_minutes"),
    ("cast.wikidata.jsonl", ("source_url",), "https://www.wikidata.org/wiki/Q2#P161", "source_url"),
    ("cast.wikidata.jsonl", ("cast", 0, "person_id"), None, "person_id"),
])
def test_bad_row_identifies_physical_line_uid_and_field(snapshot, monkeypatch, capsys, filename,
                                                        path, replacement, diagnosis):
    target = snapshot / "data" / filename
    rows = list(map(json.loads, target.read_text().splitlines()))
    node = rows[-1]
    uid = node["uid"]
    for field in path[:-1]:
        node = node[field]
    if replacement is None:
        del node[path[-1]]
    else:
        node[path[-1]] = replacement
    target.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr("sys.argv", ["validate_data", "--root", str(snapshot)])
    assert main() == 1
    errors = json.loads(capsys.readouterr().out)["errors"]
    assert any(msg.startswith(f"{filename}:{len(rows)}: {uid}:") and diagnosis in msg for msg in errors)


def test_open_subtitles_profiles_bound_to_manifest_and_srt(snapshot):
    directory = snapshot / "subtitles"
    manifest = directory / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    row.update(subtitle_source="OpenSubtitles", opensubtitles_id="100", release="Test")
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    (directory / "1.ru.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nПервая реплика.\n"
        "2\n00:00:02,000 --> 00:00:03,000\nВторая реплика.\n", encoding="utf-8",
    )
    data = snapshot / "data"
    items = load_catalog(data / "ivi.db")
    for module, name in ((mood, "mood_profiles.jsonl"), (film_tone, "film_tone_profiles.jsonl")):
        (data / name).write_text("".join(json.dumps(r) + "\n" for r in module.build_profiles(items, manifest, directory)))
    assert not validate(snapshot)["errors"]
    for name in ("mood_profiles.jsonl", "film_tone_profiles.jsonl"):
        path = data / name
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert rows[-1]["subtitle"]["srt_parser"] == SRT_PARSER_VERSION
        rows[-1]["subtitle"]["url"] = "https://example.org/2.srt"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    errors = validate(snapshot)["errors"]
    for name in ("mood_profiles.jsonl", "film_tone_profiles.jsonl"):
        assert any(err.startswith(f"{name}:2: m:1:") and "subtitle.url" in err for err in errors)


def test_mood_v2_verifies_ivi_inputs_from_raw_and_packaged_projection(snapshot, tmp_path_factory):
    from ivi_agent.ivi_scrape import INPUTS_FILE, load_mood_inputs, write_mood_inputs

    data = snapshot / "data"
    items = load_catalog(data / "ivi.db")
    scrape = data / "ivi_scrape"
    header = '---\nid: 1\nkind: movie\ntitle: "Фильм"\nsource_url: "https://www.ivi.ru/watch/1"\n'
    desc = scrape / "description/movie/1.md"
    meta = scrape / "meta/movie/1.md"
    desc.parent.mkdir(parents=True)
    meta.parent.mkdir(parents=True)
    desc.write_text(header + '---\n\n## description\nСемейная история.')
    meta.write_text(header + 'shields: ["Простой сюжет"]\nbeerkas_tones: ["Комедии"]\n---\n')
    assert write_mood_inputs(items, scrape, data / INPUTS_FILE) == 1
    source = load_mood_inputs(items, data, audit=True)
    profiles = [mood._catalog_profile(it, meta=source.get(it.uid)) for it in items]
    target = data / "mood_profiles.jsonl"
    def save():
        target.write_text("".join(json.dumps(row) + "\n" for row in profiles))

    save()
    assert validate(snapshot)["errors"] == []
    raw_only = tmp_path_factory.mktemp("raw-cards") / "ivi_scrape"
    scrape.rename(raw_only)
    assert load_mood_inputs(items, data) == source
    assert validate(snapshot)["errors"] == []
    profiles[-1]["ivi"]["sources"]["funny"] = ["тег Иви: посторонняя рубрика"]
    save()
    assert any("mood_profiles.jsonl:2: m:1:" in e and e.endswith("ivi") for e in validate(snapshot)["errors"])
    profiles[-1] = mood._catalog_profile(items[-1], meta=source["m:1"])
    save()
    raw_only.rename(scrape)
    desc.write_text(desc.read_text().replace("Семейная история.", "Устаревший текст."))
    assert any(INPUTS_FILE in e and "m:1" in e for e in validate(snapshot)["errors"])
    write_mood_inputs(items, scrape, data / INPUTS_FILE)
    assert any("mood_profiles.jsonl:2: m:1:" in e and "catalog_sha256" in e for e in validate(snapshot)["errors"])
    desc.write_text(desc.read_text().replace("kind: movie", "kind: series"))
    assert any("source identity mismatch for m:1" in e for e in validate(snapshot)["errors"])
