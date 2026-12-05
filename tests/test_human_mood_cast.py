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


def test_unsupported_desired_effect_asks_for_tone_instead_of_open_selection(session):
    result = session.search("Мне грустно, хочу, чтобы мне не было грустно")

    assert result.response.plan.semantic_text == ""
    assert result.interpretation["situation"] == ["Мне грустно"]
    assert result.clarification and not result.response.hits


def test_surname_runtime_and_age_match_all_eligible_cast(session):
    case = CASES["H02"]
    for query in ("Есть что-нибудь с Хабенским до 16+ и до полутора часов?",
                  "Фильмы с Константином Хабенским до 90 минут без 18+"):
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


def test_child_horror_checks_catalog_and_applies_age(session):
    result = session.search(CASES["H06"]["query"]).response
    assert not result.hits
    assert result.plan.semantic_text == ""
    assert result.trace["why_empty"] == "no_catalogue_candidates"
    assert result.plan.constraints.age_max == 6
    assert result.plan.constraints.countries_any == {"Япония"}
    assert result.plan.constraints.genres_all == {"Ужасы"}
    canadian = session.search("Посоветуйте канадский ужастик, который можно показать шестилетнему ребёнку.").response
    assert "m:554939" in {hit.item.uid for hit in canadian.hits}
    assert all(hit.item.age <= 6 and "Ужасы" in hit.item.genres for hit in canadian.hits)


def test_inflected_title_offers_versions_with_results(session):
    result = session.search(CASES["H07"]["query"])
    assert result.response.trace["strategy"] == "title"
    assert result.clarification is None and "версию" in result.response.message
    assert {hit.item.uid for hit in result.response.hits} == {"m:478494", "c:7305"}
    assert len(result.suggestions) == 2
    for option in result.suggestions:
        chosen = session.search(option["query"], result.context).response
        assert len(chosen.hits) == 1
        assert str(chosen.hits[0].item.year_from) in option["label"]
    assert not session.search("Брат").suggestions


@pytest.mark.parametrize(("phrase", "minutes"), [
    ("часа полтора", 90), ("часа два", 120), ("около 90 минут", 90), ("примерно полтора часа", 90),
])
def test_approximate_duration_is_a_preference_for_nearby_verified_times(session, phrase, minutes):
    result = session.search(f"Подбери фильмы {phrase}")
    assert result.response.plan.semantic_text == ""
    assert f"Около {minutes} минут" in result.interpretation["preferences"]
    assert not any("длительности" in warning for warning in result.response.warnings)
    distances = [hit.score_parts.get("runtime_distance_seconds", float("inf")) for hit in result.response.hits]
    assert len(distances) > 3 and distances == sorted(distances) and distances[0] < 60
    assert any(hit.item.uid for hit in result.response.hits if (runtime := session.credit.runtime(hit.item.uid))
               and runtime["minutes"] > minutes)
    for hit in result.response.hits:
        reasons = [reason for reason in hit.reasons if reason.source == "ivi:duration"]
        assert bool(reasons) == bool(session.credit.runtime(hit.item.uid))


def test_approximate_runtime_preserves_limits_quotes_and_conflicts(session):
    strict = session.search("Фильм часа полтора максимум").interpretation
    assert "До 90 минут" in strict["strict"] and not strict["preferences"]
    quote = "Мы ждали часа полтора"
    quoted = session.search(f"Ищу фильм с репликой «{quote}»")
    assert quoted.response.plan.semantic_text == quote
    assert "Около 90 минут" not in quoted.interpretation["preferences"]
    assert not session.search("Ужасы без ужасов, около 90 минут").response.hits
    previous = session.search("Французские комедии")
    refined = session.search("часа полтора", previous.context)
    assert "Около 90 минут" in refined.interpretation["preferences"]
    assert refined.response.plan.constraints.countries_any == {"Франция"}
