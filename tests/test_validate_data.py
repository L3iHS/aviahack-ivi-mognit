import csv
import json
import sqlite3

import pytest

from ivi_agent.validate_data import main, validate


@pytest.fixture
def snapshot(tmp_path):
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
    for file in ("enriched.jsonl", "mood_profiles.jsonl"):
        (data / file).write_text('{"uid": "m:1"}\n{"uid": "c:1"}\n', encoding="utf-8")
    (data / "story_facts.jsonl").write_text('{"uid": "m:1"}\n', encoding="utf-8")
    wikidata = {"uid": "m:1", "title": "Фильм", "year": 2024,
                "source_url": "https://www.wikidata.org/wiki/Q1",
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
    assert report["credits"]["ivi_runtime_rows"] == 1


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
