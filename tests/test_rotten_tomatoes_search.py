import csv
import json
from pathlib import Path

import pytest

from ivi_agent.agent import Agent
from ivi_agent.rotten_tomatoes import RATINGS_PATH, load_ratings, parse_dual_rating_request
from ivi_agent.session_search import SessionSearch


@pytest.fixture(scope="module")
def session():
    search = SessionSearch(Agent(), None)
    yield search
    search.close()


def test_human_case_filters_and_explains_both_ratings(session):
    cases = Path(__file__).resolve().parents[1] / "eval/human_cases/human_cases_10.jsonl"
    case = next(case for case in map(json.loads, cases.read_text().splitlines()) if case["id"] == "H09")
    result = session.search(case["query"])
    hits = result.response.hits

    assert result.status == "ok"
    assert result.response.plan.semantic_text == ""
    assert {hit.item.uid for hit in hits} == set(case["valid_set_exhaustive"])
    assert [hit.item.uid for hit in hits[:3]] == [row["uid"] for row in case["ideal_top3"]]
    assert "Rotten Tomatoes · критики от 95%, зрители от 90%" in result.interpretation["strict"]
    with RATINGS_PATH.open(encoding="utf-8", newline="") as source:
        observations = {row["uid"]: row for row in csv.DictReader(source)}
    for hit in hits:
        observation = observations[hit.item.uid]
        reason = hit.reasons[0]
        assert reason.source == "rottentomatoes:ratings"
        assert reason.url == observation["rt_url"]
        assert reason.text == (f"Rotten Tomatoes · критики {observation['tomatometer']}%, "
                               f"зрители {observation['popcornmeter']}%")

    followup = session.search("Только с 1990 года", result.context)
    assert {hit.item.uid for hit in followup.response.hits} == {
        hit.item.uid for hit in hits if hit.item.year_from >= 1990
    }


def test_explicit_thresholds_and_catalogue_filters(session):
    query = "Топ 2 триллеров с высокими оценками у зрителей и критиков по Rotten Tomatoes"
    hits = session.search(query).response.hits
    assert [hit.item.uid for hit in hits] == ["m:99990", "m:100051"]
    assert all("Триллеры" in hit.item.genres for hit in hits)

    higher = session.search("Фильмы по Rotten Tomatoes, томатометр не ниже 97%, попкорнометр от 93%, без документалок")
    assert [hit.item.uid for hit in higher.response.hits] == ["m:99990"]
    assert "Rotten Tomatoes · критики от 97%, зрители от 93%" in higher.interpretation["strict"]

    named = session.search("Фильм «Взлом на миллион», томатометр от 99 и попкорнометр от 94")
    assert named.response.empty
    assert named.response.trace["why_empty"] == "no_matching_rotten_tomatoes_ratings"


@pytest.mark.parametrize("query", [
    "Фильмы, которые хвалят критики и зрители по IMDb",
    "Фильмы, которые не хвалят критики и зрители по Rotten Tomatoes",
    "Фильм про Rotten Tomatoes, который хвалят критики и зрители",
    "Фильмы без рейтинга на Rotten Tomatoes, которые хвалят и критики, и зрители",
    "Фильмы, которые хвалят и критики, и зрители, не ориентируюсь на Rotten Tomatoes",
    "Сериалы с томатометром от 99%, Rotten Tomatoes",
    "Фильмы по Rotten Tomatoes, томатометр от 101%, попкорнометр от 90%",
])
def test_unrecognized_rating_requests_do_not_activate_dual_ratings(query):
    assert parse_dual_rating_request(query) is None


def test_missing_snapshot_and_ordinary_ivi_rating(session, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "rt_ratings", load_ratings(session.items, tmp_path / RATINGS_PATH.name))
    unavailable = session.search("Фильмы по Rotten Tomatoes, томатометр от 95% и попкорнометр от 90%")
    assert unavailable.status == "no_results"
    assert unavailable.response.trace["why_empty"] == "rotten_tomatoes_unavailable"

    hits = session.search("Фильмы с рейтингом Иви выше 8").response.hits
    assert hits
    assert all(hit.item.rating >= 8 for hit in hits)
    assert not any(reason.source == "rottentomatoes:ratings" for hit in hits for reason in hit.reasons)
