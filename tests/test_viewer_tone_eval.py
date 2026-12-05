import json
from copy import deepcopy

import pytest

from eval.viewer_tone import MODES, packets, summarize


def make_report():
    examples = []
    for number in range(3):
        example = {"id": f"sample-{number}", "query": f"Запрос {number}", "goal": "Выбрать фильм",
                   "variants": {}}
        for mode in MODES:
            example["variants"][mode] = {
                "status": "ok", "clarification": None, "suggestions": [], "interpretation": {},
                "message": "В подборке: 1", "warnings": [],
                "top3": [{"rank": 1, "uid": "m:1", "title": "Фильм", "year": 2020, "url": "https://example.test/1",
                          "reasons": [{"text": "Основание", "url": "https://example.test/1"}]}],
            }
        examples.append(example)
    return {"dataset": {"catalog_items": 1}, "cases": examples}


def load_packets(tmp_path):
    packets(make_report(), tmp_path, seed=3)
    key, first, second = [json.loads((tmp_path / f"{name}.json").read_text())
                          for name in ("key", "reviewer-1", "reviewer-2")]
    return key, first, second


def fill_ratings(packet, key, reviewer):
    packet["reviewer"] = reviewer
    for review in packet["reviews"]:
        for variant in review["variants"]:
            mode = key["packets"][packet["packet_id"]][variant["id"]]["mode"]
            variant["ratings"] = dict(situation_as_plot=False, unnecessary_clarification=False)
            variant["cards"][0]["ratings"] = dict(relevance=2 if mode == "profile" else 0,
                                                  preference_violation="unknown", reason_useful=True)


def test_packets_are_blind_and_compute_paired_top3_metrics(tmp_path):
    key, first, second = load_packets(tmp_path)
    assert first["packet_id"] != second["packet_id"]
    assert [r["query"] for r in first["reviews"]] != [r["query"] for r in second["reviews"]]
    assert not set(key["packets"][first["packet_id"]]) & set(key["packets"][second["packet_id"]])
    assert all(mode not in json.dumps(first) for mode in MODES)
    fill_ratings(first, key, "Первый")
    fill_ratings(second, key, "Второй")
    report = summarize(key, [first, second])
    assert report["paired_profile_gain"] == {"mean": 0.3333, "known": 6, "unknown": 0,
                                             "wins": 6, "ties": 0, "losses": 0}
    assert report["by_mode"]["profile"]["preference_violation"] == {
        "positive": 0, "known": 0, "unknown": 6, "rate": None,
    }
    assert report["reviewer_agreement"]["reason_useful"]["rate"] == 1
    assert report["reviewer_agreement"]["preference_violation"]["unknown"] == 12


def test_summarize_rejects_missing_ratings_and_reviewer_reuse(tmp_path):
    key, first, second = load_packets(tmp_path)
    fill_ratings(first, key, "Первый")
    fill_ratings(second, key, "Второй")
    corrupted = deepcopy(second)
    corrupted["reviews"][0]["variants"][0]["ratings"]["situation_as_plot"] = None
    with pytest.raises(ValueError, match="situation_as_plot"):
        summarize(key, [first, corrupted])
    second["reviewer"] = " первый "
    with pytest.raises(ValueError, match="distinct reviewer identifiers"):
        summarize(key, [first, second])
