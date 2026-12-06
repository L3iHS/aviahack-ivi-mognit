import json
from dataclasses import replace

import pytest

from ivi_agent.agent import Agent
from ivi_agent.occasions import (
    OCCASIONS,
    TONE_LABELS,
    VERSION,
    clean_occasion_query,
    clean_tool_query,
    detect_occasions,
    ground_occasion,
    occasion_preferences,
    occasion_presentation,
    score_occasion,
)
from ivi_agent.planner.contract import version_fields
from ivi_agent.planner.llm import LLMResult
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.planner.schema import json_schema
from ivi_agent.planner.validate import CatalogDictionary, parse_step, validate_step
from ivi_agent.session_search import SessionSearch
from ivi_agent.types import Item


@pytest.fixture(scope="module")
def session():
    runtime = SessionSearch(Agent(), scenes_path=None, planner=False)
    yield runtime
    runtime.close()


def test_catalogue_specs_use_planner_tone_enum_and_distinct_phrases():
    assert VERSION == "viewing-occasions-v1"
    assert 15 <= len(OCCASIONS) <= 25
    definitions = json_schema(occasions=True)["$defs"]
    tone = definitions["ToneProfile"]["properties"]["tone"]
    tone_enum = next(option["enum"] for option in tone.get("anyOf", [tone]) if "enum" in option)
    occasion_enum = definitions["OccasionRequest"]["properties"]["tones"]["items"]["enum"]
    assert set(TONE_LABELS) == set(tone_enum) == set(occasion_enum)
    assert len({phrase.casefold() for spec in OCCASIONS.values() for phrase in spec.phrases}) == sum(
        len(spec.phrases) for spec in OCCASIONS.values())
    assert all(spec.explain and 3 <= len(spec.refine) <= 4 for spec in OCCASIONS.values())


@pytest.mark.parametrize("query", ["Фильм «Свидание»", "цитата “что под пиво”", "герои в фильме про друзей пьют под пиво",
                                   "фильм, в котором едут в автобусе", "не фоном: смотрю внимательно", "я рассталась с парнем"])
def test_contexts_that_are_not_occasions_preserve_viewer_words(query):
    assert not detect_occasions(query)
    assert clean_occasion_query(query, ()) == query


def test_model_marker_requires_literal_context_and_custom_metadata():
    assert ground_occasion("под пиво", "beer_snacks", "пивко") is None
    assert ground_occasion("фильм про то, что смотрят под пиво", "beer_snacks", "под пиво") is None
    assert ground_occasion("фильм «На свидание»", "date", "на свидание") is None
    assert ground_occasion("под гренки", "custom", "под гренки") is None
    marker = ground_occasion("Под гренки", "custom", "под гренки", custom="Лёгкий вечер", tones=("funny", "unknown"))
    assert marker and marker.source == "Под гренки" and marker.tones == ("funny",)
    view = occasion_presentation((marker,), occasion_preferences((marker,)), path="llm")
    assert "моя трактовка" in view.message(3) and view.trace["derived"]["required"] is False


def test_cleaning_preserves_the_explicit_story_and_no_lonely_request_terms():
    viewer_query = "под пиво, хочу фильм про врача и пивоварню"
    matches = detect_occasions(viewer_query)
    assert clean_occasion_query(viewer_query, matches) == "фильм про врача и пивоварню"
    assert clean_tool_query("врач и пивоварня под пиво", viewer_query, matches) == "врач и пивоварня"
    pure = "ПОД ПИВО ЧТО ТО 🍺"
    assert not clean_tool_query("под пиво что то", pure, detect_occasions(pure))
    dual = "под пиво, фильм про пиво и пивоварение"
    assert clean_tool_query("пиво и пивоварение", dual, detect_occasions(dual)) == "пиво и пивоварение"


def test_explicit_tone_genre_and_runtime_replace_inferred_preferences():
    matches = detect_occasions("под пиво, хочу страшное")
    choices = occasion_preferences(matches, explicit_tones=("tense",), explicit_genres=("Драмы",), explicit_duration=True)
    assert not choices.tones and not choices.genres and choices.max_minutes is None
    assert "Драмы" not in choices.avoid_genres and "Документальные" in choices.avoid_genres
    assert choices.attention == "low"


def test_occasion_ranking_gives_positive_and_negative_evidence_without_filter():
    comedy = Item("m:1", 1, "movie", "Example", "", 2020, 2020, ("Комедии",), (), ("Фильмы",), 16, None, 7.0, None, "https://example.test/1")
    drama = replace(comedy, uid="m:2", genres=("Драмы", "Биография"))
    preferences = occasion_preferences(detect_occasions("под пиво"))
    appropriate = score_occasion(comedy, preferences, runtime_seconds=90 * 60)
    unsuitable = score_occasion(drama, preferences, runtime_seconds=210 * 60)
    assert appropriate.score > 0 > unsuitable.score
    assert {reason.source for reason in appropriate.reasons} == {"catalog:genres", "ivi:duration"}
    assert all(reason.url == comedy.url for reason in appropriate.reasons)


def test_local_switch_and_three_p0_queries(monkeypatch, session):
    queries = ("под пиво что то", "что под пиво", "я хочу отдохнуть и пить пиво")
    monkeypatch.setenv("IVI_OCCASION", "off")
    old = session.search(queries[0]).response
    assert old.empty and "occasion" not in old.trace
    monkeypatch.setenv("IVI_OCCASION", "on")
    context = None
    for query in queries:
        result = session.search(query, context)
        context = result.context
        response = result.response
        assert response.hits and context["turns"] == [query]
        assert response.trace["occasion"]["id"] == "beer_snacks"
        assert not response.plan.semantic_text and response.plan.constraints.is_empty()
        assert len(result.suggestions) in (3, 4) and result.interpretation["occasion"]
        assert all(any(reason.kind == "occasion" for reason in hit.reasons) for hit in response.hits[:3])
        assert all("Комедии" in hit.item.genres or "Драмы" not in hit.item.genres for hit in response.hits[:3])
        assert all(hit.item.age is None or hit.item.age >= 12 for hit in response.hits[:3])


def test_local_context_reset_then_refine_preserves_explicit_constraints(monkeypatch, session):
    monkeypatch.setenv("IVI_OCCASION", "on")
    empty = session.search('фильм «Котята эпохи палеолита»')
    assert empty.context["occasion_empty"]
    recovered = session.search("под пиво что то", {**empty.context, "refine": True})
    assert recovered.context["turns"] == ["под пиво что то"] and recovered.response.hits
    omit_action = session.search("только не боевики", recovered.context)
    joined = session.search("с друзьями", omit_action.context)
    assert joined.response.trace["occasion"]["id"] == "friends_group"
    assert {x["id"] for x in joined.response.trace["occasion"]["matches"]} == {"friends_group", "beer_snacks"}
    assert joined.response.plan.constraints.genres_not == {"Боевики"}
    assert all("Боевики" not in hit.item.genres for hit in joined.response.hits)


def test_local_requirements_and_open_situation(monkeypatch, session):
    monkeypatch.setenv("IVI_OCCASION", "on")
    soviet = session.search("советское под пиво").response
    assert soviet.plan.constraints.countries_any == {"СССР"} and soviet.plan.constraints.kinds == {"movie"}
    assert soviet.trace["occasion"]["derived"]["required"] is False
    family = session.search("с ребёнком")
    assert family.response.plan.constraints.age_max is None
    assert session.search("с ребёнком, ему 6 лет").response.plan.constraints.age_max == 6
    scary = session.search("под пиво, но хочу страшное").response
    assert scary.hits and scary.trace["occasion"]["derived"]["tones"] == []
    assert not scary.plan.semantic_text and scary.plan.constraints.is_empty()
    exams = session.search("экзамены всё!").response
    assert exams.trace["strategy"] == "open_tone_selection" and "occasion" not in exams.trace


def test_occasion_contract_preserves_intent_and_one_stage_schemas():
    schema = json_schema(include_intents=True, occasions=True)
    assert "occasions" in schema["properties"]
    assert "intent_ids" in schema["$defs"]["CatalogFilter"]["required"]
    assert "tool" not in schema["$defs"]["OccasionRequest"]["required"]
    assert "occasions" not in json_schema()["properties"]
    assert len({version_fields(mode)["planner_contract_version"] for mode in ("off", "prompt", "on")}) == 3


def test_mixed_occasion_step_only_keeps_explicit_hard_fields(session):
    query = "Советский фильм под пиво, желательно до 90 минут"
    plan = {"action": "new_search", "occasions": [{"occasion_id": "beer_snacks", "source": "под пиво"}],
            "calls": [{"id": "c1", "tool": "catalog_filter", "source": query, "required": True,
                       "kinds": ["movie"], "countries_any": ["СССР"], "genres_all": ["Комедии"],
                       "age_max": 12, "max_minutes": 90},
                      {"id": "c2", "tool": "catalog_text", "source": "под пиво", "query": "пиво"}]}
    dictionary = CatalogDictionary.from_items(session.base.items)
    checked = validate_step(parse_step(json.dumps(plan), occasions=True), query, dictionary, occasions=True)
    assert checked.usable and checked.occasions[0].id == "beer_snacks"
    hard, soft = checked.step.calls
    assert hard.kinds == ["movie"] and hard.countries_any == ["СССР"]
    assert not hard.genres_all and hard.age_max is None and hard.max_minutes is None
    assert not soft.required and soft.max_minutes == 90
    assert any("occasion_leaked_to_plot" in note for note in checked.notes)


def test_mixed_occasion_remains_soft_in_bound_intent_plan(monkeypatch, session):
    monkeypatch.setenv("IVI_OCCASION", "on")
    monkeypatch.setenv("IVI_INTENT", "on")
    monkeypatch.setenv("IVI_INTENT_VARIANT", "B3")

    class Client:
        model = "scripted"
        def complete(self, messages, schema, *, name, timeout):
            query = json.loads(messages[-1]["content"])["query"]
            if name == "intent_frame":
                assert query == "советский фильм"
                output = {"dialog_act": "new_search", "intents": [
                    {"id": "i1", "kind": "country", "source": "советский", "value": "СССР"},
                    {"id": "i2", "kind": "format", "source": "фильм", "value": "movie"},
                ]}
            else:
                assert query == "советский фильм под пиво"
                assert "occasions" in schema["properties"]
                output = {"action": "new_search", "calls": [
                    {"id": "c1", "tool": "catalog_filter", "intent_ids": ["i1", "i2"],
                     "required": True, "kinds": ["movie"], "countries_any": ["СССР"]}
                ], "occasions": [{"occasion_id": "beer_snacks", "source": "под пиво"}]}
            return LLMResult(json.dumps(output, ensure_ascii=False), model=self.model)

    result = PlannerRouter(session, client=Client()).search("советский фильм под пиво")
    assert result.response.trace.get("planner") == "llm"
    assert result.response.trace["occasion"]["id"] == "beer_snacks"
    assert result.response.trace["intent"]["variant"] == "B3"
    assert result.response.plan.constraints.countries_any == {"СССР"}
    assert result.response.plan.constraints.kinds == {"movie"}
    assert result.response.plan.constraints.genres_all == set()
