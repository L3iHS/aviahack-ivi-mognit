import gzip
import json
import re
from pathlib import Path

import pytest

from ivi_agent.agent import Agent
from ivi_agent.cast_runtime import PACKAGED, export
from ivi_agent.data import load_catalog
from ivi_agent.ivi_scrape import SCRAPE_DIR
from ivi_agent.session_search import SessionSearch, parse_duration
from ivi_agent.viewer_intent import detect_viewer_intent


CASES = {case["id"]: case for line in (Path(__file__).resolve().parents[1]
         / "eval/human_cases/human_cases_10.jsonl").read_text().splitlines() if (case := json.loads(line))}


@pytest.fixture(scope="module")
def session():
    search = SessionSearch(Agent(), None)
    yield search
    search.close()


def test_projection_reproduces_from_role_specific_cards(tmp_path):
    output = tmp_path / PACKAGED.name
    export(load_catalog(), SCRAPE_DIR, output)
    with gzip.open(output) as actual, gzip.open(PACKAGED) as packaged:
        assert actual.read() == packaged.read()


def test_difficult_week_and_comic_relief(session):
    case = CASES["H01"]
    result = session.search(case["query"])
    assert result.response.plan.semantic_text == ""
    assert result.interpretation["situation"] == ["Тяжёлая неделя была"]
    assert "До 120 минут" in result.interpretation["preferences"]
    assert all(any(reason.kind == "mood" for reason in hit.reasons) for hit in result.response.hits)
    hits = result.response.hits[:3]
    assert [hit.item.uid for hit in hits] == [row["uid"] for row in case["ideal_top3"]]
    for hit in hits:
        source = session.mood.meta[hit.item.uid]
        reason = next(reason for reason in hit.reasons if reason.source == "mood:ivi-description")
        quote = reason.text.split("«", 1)[1].split("»", 1)[0]
        assert quote in source.synopsis or quote in source.description
        assert reason.url == source.source_url
        assert session.credit.runtime(hit.item.uid)["minutes"] <= 120


def test_surname_runtime_and_age_match_all_eligible_cast(session):
    case = CASES["H02"]
    for query in (case["query"], "Фильмы с Константином Хабенским до 90 минут без 18+"):
        result = session.search(query)
        hits = result.response.hits
        assert result.response.plan.semantic_text == ""
        assert result.response.plan.constraints.age_max == 16
        assert [hit.item.uid for hit in hits[:3]] == [row["uid"] for row in case["ideal_top3"]]
        assert {hit.item.uid for hit in hits} == set(case["valid_set_exhaustive"])
        for hit in hits:
            assert {"ivi:cast", "ivi:duration"} <= {r.source for r in hit.reasons if r.url}


def test_colloquial_duration_boundaries():
    assert parse_duration("часа полтора максимум")[1].maximum == 90
    assert parse_duration("100 минут, не больше")[1].maximum == 100
    assert parse_duration("не на три часа")[1] is None
    assert parse_duration("не на три часа")[2].maximum == 120
    assert parse_duration("не больше полутора часов")[1].maximum == 90
    assert detect_viewer_intent("фильм про доброго героя после тяжёлой недели").preferences == ()


def test_surname_needs_cast_context(session):
    assert not session.credit.resolve("про Хабенского").matches
    assert session.credit.resolve("с Петровым").ambiguous
    assert session.credit.resolve("с хабенским").matches
    assert not session.credit.resolve("кино с папой").matches
    assert not session.credit.resolve("сказка с котом").ambiguous


def test_colloquial_french_comedy_filters(session):
    case = CASES["H10"]
    result = session.search(case["query"])
    hits = result.response.hits
    assert result.response.plan.semantic_text == ""
    assert {hit.item.uid for hit in hits} == set(case["valid_set_exhaustive"])
    assert [hit.item.uid for hit in hits[:3]] == [row["uid"] for row in case["ideal_top3"]]
    for hit in hits:
        runtime = session.credit.runtime(hit.item.uid)
        assert runtime["minutes"] <= 90 and hit.item.age <= 16
        assert hit.item.country == "Франция" and "Комедии" in hit.item.genres


def test_cute_medical_drama_tone_stays_out_of_plot(session):
    case = CASES["H08"]
    result = session.search(case["query"])
    assert result.response.plan.semantic_text == "врачей"
    top = result.response.hits[:3]
    assert len(top) == 3
    for hit in top:
        assert hit.item.kind == "series" and hit.item.country == "Южная Корея"
        assert ("Медицинские" in hit.item.genres
                or re.search(r"врач|доктор|хирург|больниц|интерн", hit.item.synopsis, re.I))
        assert set(hit.item.genres) & {"Комедии", "Мелодрамы"}
        assert not set(hit.item.genres) & {"Триллеры", "Детективы", "Криминал"}
        assert hit.item.uid not in {row["uid"] for row in case["must_not_top3"]}


def test_p161_credits_remain_searchable_unless_role_is_verified(session):
    credit = session.credit
    for line in (SCRAPE_DIR.parent / "cast.wikidata.jsonl").read_text().splitlines():
        row = json.loads(line)
        for person in row["cast"]:
            pid = person["person_id"]
            review = credit.role_reviews.get((row["uid"], pid))
            if review:
                assert review["role"] == "narrator" and review["source_url"] and review["source_label"]
            else:
                assert row["uid"] in credit._uids[pid]
