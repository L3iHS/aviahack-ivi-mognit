import csv
import json
from dataclasses import replace

import pytest

from ivi_agent.film_tone import FilmToneIndex, build_profiles
from ivi_agent.types import Item


FILM = Item(uid="m:1", id=1, kind="movie", title="Пример", synopsis="Тёплая история о дружбе.",
            year_from=2025, year_to=2025, genres=("Семейные",), tags=(), categories=(), age=6,
            country=None, rating=None, poster=None, url="https://www.ivi.ru/watch/1")
TRACK_URL = "https://example.test/1"


def _write_track(tmp_path, cues):
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ivi_id", "status", "subtitle_source", "srt_file", "source_url"])
        writer.writeheader()
        writer.writerow(dict(ivi_id="1", status="saved", subtitle_source="OpenSubtitles", srt_file="1.ru.srt",
                             source_url=TRACK_URL))

    def time(seconds):
        return f"00:{seconds // 60:02d}:{seconds % 60:02d},000"

    (tmp_path / "1.ru.srt").write_text("\n\n".join(
        f"{i}\n{time(start)} --> {time(start + 1)}\n{text}" for i, (start, text) in enumerate(cues, 1)))
    return manifest


def _load(tmp_path, profile, item=FILM):
    output = tmp_path / "profiles.jsonl"
    output.write_text(json.dumps(profile, ensure_ascii=False) + "\n")
    return FilmToneIndex([item], output)


def test_time_order_and_track_provenance(tmp_path):
    manifest = _write_track(tmp_path, [(1, "Я рядом."), (11, "Я горжусь тобой."), (21, "Добрый день."),
                                      (40, "Обычная строка."), (61, "На помощь!"), (71, "Осторожно!"),
                                      (89, "Обычная строка.")])
    profile, = build_profiles([FILM], manifest, tmp_path)
    track = profile["subtitle"]
    assert len(track["sha256"]) == 64
    assert track["manifest_row"] == 2
    assert track["parts"]["middle"]["coverage"]["valid_cues"] == 1
    assert track["parts"]["middle"]["axes"]["tension"]["score"] is None
    assert track["parts"]["ending"]["axes"]["tension"]["support"][0]["start_ms"] == 61000
    assert track["axes"]["tension"]["score"] is None
    assert "Я горжусь тобой" not in json.dumps(track, ensure_ascii=False)
    index = _load(tmp_path, profile)
    assert index.evidence(FILM.uid, "cozy", "beginning").url == TRACK_URL
    assert index.evidence(FILM.uid, "tense", "ending").source == "mood:subtitle-part"
    assert "1:01, 1:11" in index.evidence(FILM.uid, "tense", "ending").text
    assert index.evidence(FILM.uid, "tense", "beginning") is None
    assert index.evidence(FILM.uid, "tense", "ending", excluded=True) is None


def test_catalog_only_covers_whole_and_checks_revision(tmp_path):
    profile, = build_profiles([FILM], None)
    assert profile["subtitle"] is None
    axis = profile["catalog"]["axes"]["warmth"]
    assert axis["support"][1]["value"] == "Тёплая история"
    idx = _load(tmp_path, profile)
    assert idx.evidence(FILM.uid, "cozy").url == FILM.url
    assert idx.has_axis(FILM.uid, "cozy")
    assert not idx.has_axis(FILM.uid, "dynamic")
    assert idx.evidence(FILM.uid, "cozy", "beginning") is None
    assert idx.evidence(FILM.uid, "heavy") is None
    assert _load(tmp_path, profile, replace(FILM, synopsis="Новая аннотация")).profiles == {}


def test_model_tracks_ordered_samples_separately_from_observable_axes(tmp_path):
    cues = [(i, f"Реплика {i}") for i in range(90)]
    manifest = _write_track(tmp_path, cues)

    def score(texts):
        indexes = [int(text.split()[-1]) for text in texts]
        assert indexes == sorted(set(indexes))
        assert len(indexes) == 48
        return [{"fear": 1.0} for _ in texts]

    profile, = build_profiles([FILM], manifest, tmp_path, score_dialogue=score, model_id="test-model")
    track = profile["subtitle"]
    assert track["emotion_model"]["id"] == "test-model"
    assert track["emotion_model"]["observations"]["ending"] == {"sampled_cues": 16, "mean_label_scores": {"fear": 1}}
    assert track["parts"]["beginning"]["axes"]["tension"]["score"] is None
    assert _load(tmp_path, profile).evidence(FILM.uid, "tense", "beginning") is None
    with pytest.raises(ValueError, match="Invalid emotion scores"):
        build_profiles([FILM], manifest, tmp_path, score_dialogue=lambda texts: [], model_id="bad-model")
