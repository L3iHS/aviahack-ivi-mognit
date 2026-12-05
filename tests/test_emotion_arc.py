import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from ivi_agent.emotion_arc import (
    ArcAnalysis, ArcParams, EmotionArcIndex, VERSION, Window, dialogue_windows, read_track,
)
from ivi_agent.emotion_model import LABELS, MAX_TOKENS, MODEL_REPO, MODEL_REVISION, WEIGHTS_SHA256
from ivi_agent.mood import _catalog_hash
from ivi_agent.types import Item


def _token_counts(texts):
    return [len(text.split()) + 2 for text in texts]


def test_temporal_and_token_boundaries_keep_all_dialogue():
    long = " ".join(["повтор"] * 160)
    cues = [("1", 0, 1000, "первая"), ("2", 2000, 4000, "вторая"), ("3", 25000, 27000, long),
            ("4", 28000, 30000, "четвёртая"), ("5", 48500, 58000, "пятая"),
            ("6", 50000, 51000, "шестая"), ("7", 79100, 81000, "седьмая")]
    windows = dialogue_windows(cues, ArcParams(), _token_counts)
    assert [window.cue_ids for window in windows] == [("1", "2"), ("3",), ("3",), ("4",), ("5", "6"), ("7",)]
    assert all(count <= MAX_TOKENS for count in _token_counts([window.text for window in windows]))
    assert " ".join(window.text for window in windows) == " ".join(cue[3] for cue in cues)


def test_track_checks_sha_before_parse_and_drops_credits(tmp_path: Path):
    raw = ("1\n00:00:00,000 --> 00:00:01,000\n<i>Первая строка.</i>\n\n"
           "2\n00:00:01,000 --> 00:00:02,000\nРусские субтитры на сайте\n\n"
           "3\n00:00:02,000 --> 00:00:03,000\nЭкранная вставка\n\n"
           "4\n00:00:05,000 --> 00:00:04,000\nПовреждённая.\n\n"
           "5\n00:00:03,000 --> 00:00:04,000\nПоследняя строка.\n").encode()
    track = tmp_path / "1.ru.srt"
    track.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_track(track, "0" * 64)
    cues, meta = read_track(track, hashlib.sha256(raw).hexdigest(), ["3"])
    assert [cue[3] for cue in cues] == ["Первая строка.", "Последняя строка."]
    assert meta == {"first_cue_ms": 0, "last_cue_ms": 4000, "valid_cues": 2,
                    "invalid_blocks": 1, "discarded_non_dialogue": 2}


def _synthetic(*, sparse_ending=False):
    cues, windows, scores = [], [], []
    for i in range(20):
        start = i * 10_000
        specs = [(0, 500), (3000, 3500)] if i < 5 else [(0, 2000), (1000, 8000)]
        if i >= 17 and sparse_ending:
            specs = [(0, 1000)]
        if i == 19:
            specs[-1] = (specs[-1][0], 10_000)
        for offset, end in specs:
            cue = (str(len(cues)), start + offset, start + end, "Текст")
            cues.append(cue)
            windows.append(Window(cue[1], cue[2], cue[3], (cue[0],)))
            positive = 0.1 + 0.8 * i / 19
            if i >= 17 and sparse_ending:
                positive = 0
            scores.append((0.8 if i < 5 else 0.4, positive, 1 - positive, positive, 1 - positive, 1 - positive, 1 - positive))
    return cues, windows, scores


def test_monotonic_arc_beats_shuffle_and_union_coverage_ignores_overlap():
    cues, windows, scores = _synthetic()
    analysis = ArcAnalysis(cues, windows, ArcParams())
    record = analysis.describe(scores)
    assert record["shape"]["code"] == "rags_to_riches"
    assert record["shape"]["fit"] > 0.98
    assert analysis.check_shape(scores, record["shape"]["fit"])["p"] <= 0.05
    assert record["ending"]["class"] == "bright"
    assert record["opening"]["class"] == "slow"
    assert record["points"][7]["coverage"] == pytest.approx(0.8)
    assert record["points"][0]["range_ms"] == [0, 10_000]
    assert record["points"][-1]["range_ms"] == [190_000, 200_000]


def test_sparse_interpolation_cannot_support_an_ending():
    cues, windows, scores = _synthetic(sparse_ending=True)
    record = ArcAnalysis(cues, windows, ArcParams()).describe(scores)
    assert record["ending"]["class"] == "unknown"
    assert record["ending_lift"] is None
    assert all(point["sparse"] and point["valence"] == -1 for point in record["points"][-3:])
    assert all(point["valence_smooth"] == record["points"][16]["valence_smooth"] for point in record["points"][-3:])
    assert record["points"][16]["valence_smooth"] > 0


def test_max_difference_applies_to_each_window_before_aggregation():
    cues, windows, scores = _synthetic()
    scores[:2] = [(0, 0.8, 0, 0, 0, 0, 0), (0, 0, 0, 0.8, 0, 0, 0)]
    params = replace(ArcParams(), valence="max_positive_minus_max_negative")
    point = ArcAnalysis(cues, windows, params).describe(scores)["points"][0]
    assert point["valence"] == pytest.approx(0.8)
    assert point["labels_mean"]["happiness"] == pytest.approx(0.4)


def _index_files(tmp_path):
    item = Item("m:1", 1, "movie", "Тест", "Описание", 2012, 2012, (), (), (), 12, None, None, None, "")
    raw = b"subtitle fixture"
    (tmp_path / "1.ru.srt").write_bytes(raw)
    manifest, artifact = tmp_path / "manifest.csv", tmp_path / "arcs.jsonl"
    fields = ["status", "subtitle_source", "ivi_id", "srt_file", "release", "source_url", "imdb_id", "match"]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerow(("saved", "OpenSubtitles", 1, "1.ru.srt", "Release", "", "tt001", "title_and_year"))
    record = {"uid": item.uid, "version": VERSION, "catalog_sha256": _catalog_hash(item),
              "model": {"id": f"{MODEL_REPO}@{MODEL_REVISION}:sha256:{'a' * 64}",
                        "weights_sha256": WEIGHTS_SHA256, "labels": list(LABELS)},
              "track": {"file": "1.ru.srt", "release": "Release", "sha256": hashlib.sha256(raw).hexdigest(),
                        "imdb_id": "tt001", "match": "title_and_year"},
              "params": {"points": 20},
              "points": [{"i": i, "sparse": i == 5, "valence_smooth": 0.5,
                          "range_ms": [100, 500], "text": "Скрытый текст"} for i in range(20)],
              "shape": {"code": "cinderella", "fit": 0.7, "runner_up": {"code": "icarus", "fit": 0.5,
                                                                      "text": "Спойлер"}},
              "ending": {"class": "bright"}, "opening": {"class": "unknown"}}
    artifact.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return item, manifest, artifact, record


def test_public_and_preferences_are_optional_spoiler_free(tmp_path):
    item, manifest, path, _ = _index_files(tmp_path)
    index = EmotionArcIndex.load([item], path, manifest_path=manifest)
    assert index.status == "ready"
    assert index.health()["issues"] == {}
    arc = index.public(item.uid)
    assert len(arc["points"]) == 20
    assert arc["points"][5] == {"valence_smooth": 0.5, "sparse": True}
    assert arc["shape"]["runner_up"] == {"code": "icarus", "fit": 0.5}
    assert not {"track", "ending", "opening"}.intersection(arc)
    assert index.public("m:2") is None
    assert index.match("m:2", arc_ending="bright") is None
    bright = index.match(item.uid, arc_ending="bright")
    assert bright.direction == 1 and bright.field == "arc_ending"
    assert not any(token in bright.reason for token in ('"', "«", "01:", "Скрытый текст"))
    assert index.match(item.uid, arc_opening="slow_then_gripping") is None
    assert not index.known(item.uid, "arc_opening")
    assert index.known(item.uid, "arc_ending")
    assert index.match(item.uid, arc_shape="oedipus").direction == -1
    assert index.match(item.uid, arc_shape="icarus") is None


@pytest.mark.parametrize("outcome,expected_bright,expected_not_heavy", [
    ("mixed", None, 1), ("heavy", -1, -1), ("unknown", None, None),
])
def test_known_ending_classes_do_not_turn_unknown_into_evidence(tmp_path, outcome, expected_bright, expected_not_heavy):
    item, manifest, path, record = _index_files(tmp_path)
    record["ending"]["class"] = outcome
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    index = EmotionArcIndex.load([item], path, manifest_path=manifest)
    assert getattr(index.match(item.uid, arc_ending="bright"), "direction", None) == expected_bright
    assert getattr(index.match(item.uid, arc_ending="not_heavy"), "direction", None) == expected_not_heavy


@pytest.mark.parametrize("what,diagnostic", [
    ("release", "track_mismatch"), ("track", "track_mismatch"), ("version", "version_mismatch"),
    ("catalog", "catalog_mismatch"), ("duplicate", "duplicate_uid"), ("missing", "artifact_missing"),
    ("bad_plot", "invalid_record"), ("manifest", "manifest_unavailable"), ("missing_track", "track_unavailable"),
])
def test_invalid_artifact_degrades_without_evidence(tmp_path, what, diagnostic):
    item, manifest, artifact, record = _index_files(tmp_path)
    if what == "release":
        manifest.write_text(manifest.read_text().replace("Release", "Different"))
    elif what == "track":
        (tmp_path / "1.ru.srt").write_bytes(b"new edition")
    elif what == "version":
        record["version"] = "obsolete"
        artifact.write_text(json.dumps(record))
    elif what == "catalog":
        item = replace(item, synopsis="Обновлённое описание")
    elif what == "duplicate":
        artifact.write_text(artifact.read_text() * 2)
    elif what == "missing":
        artifact.unlink()
    elif what == "bad_plot":
        record["points"][0]["valence_smooth"] = float("nan")
        artifact.write_text(json.dumps(record))
    elif what == "manifest":
        manifest.unlink()
    elif what == "missing_track":
        (tmp_path / "1.ru.srt").unlink()
    index = EmotionArcIndex.load([item], artifact, manifest_path=manifest)
    assert index.status == "unavailable"
    assert index.health()["issues"] == {diagnostic: 1}
    assert index.public(item.uid) is None
    assert index.match(item.uid, arc_ending="not_heavy") is None


@pytest.mark.parametrize("query", ["„всё закончилось хорошо“ — откуда эта реплика?", "чтобы не закончилось хорошо",
                                    "не хочу светлый финал", "не хочу, чтобы закончилось хорошо"])
def test_ending_preference_requires_unquoted_positive_evidence(query, monkeypatch):
    from collections import Counter

    from ivi_agent.arc_search import extract_arc
    from ivi_agent.planner.schema import AgentStep, ToneProfile
    from ivi_agent.planner.validate import CatalogDictionary, validate_step

    monkeypatch.setenv("IVI_EMOTION_ARCS", "on")
    source = next(phrase for phrase in ("всё закончилось хорошо", "закончилось хорошо", "светлый финал") if phrase in query)
    call = ToneProfile(id="c1", source=source, arc_ending="bright")
    dictionary = CatalogDictionary(genres=Counter(), tags=Counter(), countries=Counter(), categories=Counter(),
                                   ages=set(), year_range=(1880, 2100), rating_range=(0, 10), uids=frozenset(),
                                   titles=frozenset())
    assert extract_arc(query)[1] == {}
    result = validate_step(AgentStep(action="new_search", calls=[call]), query, dictionary)
    assert not result.usable and not result.step.calls
