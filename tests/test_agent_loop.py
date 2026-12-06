"""Regressions for model decisions at the production search boundary."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from ivi_agent.agent import Agent
from ivi_agent.agent_loop import AgentLoop
from ivi_agent.router_client import ModelUnavailable
from ivi_agent.scene_search import build_scene_index
from ivi_agent.server import State
from ivi_agent.session_search import SessionSearch
from ivi_agent.types import SearchIntent


def plan(operation="search", route="catalogue", **fields):
    source = fields.pop("focus", "")
    about = fields.pop("source_about", "film" if source else "none")
    return {"operation": operation, "route": route, "source": source, "source_about": about, "topics": [],
            "title": "", "situation": "", "goal": "", "tones": [], "ranks": [], "question": "", **fields}


class Planner:
    model = "test-planner"
    provider = "test"

    def __init__(self, *steps):
        self.steps = deque(steps)
        self.calls = []

    def complete(self, name, schema, instruction, facts, *, deadline):
        self.calls.append((name, facts))
        response = self.steps.popleft()
        if isinstance(response, ModelUnavailable):
            raise response
        return (response(facts) if callable(response) else response), {"prompt_tokens": 25}


UNKNOWN = {"status": "unknown", "citations": [], "retry_focus": ""}


def cite_first(packet):
    first = packet["evidence"][0]
    return {"status": "supported", "citations": [{"id": first["id"], "excerpt": first["text"][:150]}],
            "retry_focus": ""}


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    source_dir = tmp_path_factory.mktemp("film_track")
    source = Path("subtitles/491781.ru.srt")
    (source_dir / source.name).write_bytes(source.read_bytes())
    db = source_dir / "scenes.db"
    build_scene_index(Path("subtitles/manifest.csv"), source_dir, db)
    return db


@pytest.fixture(scope="module")
def engine(scenes):
    session = SessionSearch(Agent(), scenes)
    yield session
    session.close()


def test_exact_catalogue_title_does_not_depend_on_the_planner(scenes):
    with _state(scenes) as state:
        client = Planner()
        state._agent_loop.client = client
        response = state.search_dialog("брат", 3, "known-title", None, None)
        assert response["status"] == "ok" and response["clarification"] is None
        assert response["hits"][0]["item"]["uid"] == "m:33531"
        assert response["trace"]["agent"]["route"] == "title" and not client.calls


def test_agent_asks_for_a_fragment_then_finds_evidence_in_the_same_conversation(scenes):
    with _state(scenes) as state:
        client = Planner(plan(operation="out_of_scope"))
        state._agent_loop.client = client
        first = state.search_dialog("тебе можно сегодня баллы", 3, "incomplete-quote", None, None)
        assert first["status"] == "needs_clarification" and not first["hits"]
        assert "идут подряд" in first["clarification"]["question"]

        context = {**first["context"], "refine": True}
        answer = state.search_dialog("92 балла", 3, "incomplete-quote", context, None)
        assert answer["status"] == "ok" and answer["clarification"] is None
        assert [hit["item"]["uid"] for hit in answer["hits"]] == ["m:491781"]
        quote = answer["hits"][0]["reasons"][0]
        assert "Сегодня тебе можно. Девяносто два балла" in quote["text"]
        assert quote["match_kind"] == "numeric" and quote["end_ms"] > quote["start_ms"]
        assert answer["context"]["turns"] == ["тебе можно сегодня баллы", "92 балла"]

        client.steps.append(plan(operation="clarification", question="Какие ещё слова вы помните?"))
        missing = state.search_dialog("93 балла", 3, "incomplete-quote", context, None)
        assert missing["selection_unchanged"] and not missing["hits"]
        assert missing["message"] == "Какие ещё слова вы помните?"


def test_loop_routes_quote_without_changing_number_and_checks_year(engine):
    focus = "можно 92 балла"
    query = "Подскажи кино по словам «можно 92 балла», только 2022 года"
    client = Planner(plan(route="quote", focus=focus), cite_first)
    turn = AgentLoop(client).run(engine, query, None)
    assert turn.response.query == query
    assert turn.response.plan.constraints.year_min == turn.response.plan.constraints.year_max == 2022
    assert [hit.item.uid for hit in turn.response.hits] == ["m:491781"]
    assert turn.response.hits[0].reasons[0].match_kind == "numeric"
    assert "Девяносто два балла" in turn.response.hits[0].reasons[0].text
    assert turn.assistant_mode == "llm"
    assert [step[0] for step in client.calls] == ["plan", "review"]

    for wrong, number in (("1997", focus), ("2022", "можно 93 балла")):
        wrong_query = f"Подскажи кино по словам «{number}», только {wrong} года"
        client = Planner(plan(route="quote", focus=number))
        wrong_turn = AgentLoop(client).run(engine, wrong_query, None)
        assert not wrong_turn.response.hits
        assert wrong_turn.response.trace["agent"]["searches"] == 1
        assert [step[0] for step in client.calls] == ["plan"]


def test_planner_cannot_rewrite_exact_words(engine):
    query = "Подскажи кино по словам «можно 93 балла»"
    client = Planner(plan(route="quote", focus="можно 92 балла"))
    turn = AgentLoop(client).run(engine, query, None)
    assert turn.assistant_mode == "fallback"
    assert turn.response.trace["agent"]["fallback"] == "unbound_span"
    assert all(not getattr(reason, "match_kind", "") == "numeric"
               for hit in turn.response.hits for reason in hit.reasons)


def test_unproductive_plot_plan_checks_quoted_words_once(engine):
    focus = "можно 92 балла"
    query = "Подскажи кино по словам «можно 92 балла»"
    client = Planner(plan(route="plot", focus=focus), cite_first)
    turn = AgentLoop(client).run(engine, query, None)
    assert turn.response.hits[0].item.uid == "m:491781"
    assert turn.response.trace["agent"]["retry_route"] == "quote"
    assert turn.response.trace["agent"]["searches"] == 2
    assert "Девяносто два балла" in turn.response.hits[0].reasons[0].text
    local = AgentLoop().run(engine, "Откуда этот диалог “Сегодня тебе можно. 92 балла”?", None)
    assert local.response.hits[0].item.uid == "m:491781"


def test_parallel_quote_queries_keep_their_own_track_rows(engine):
    phrases = ("можно 92 балла", "сегодня тебе можно", "можно 93 балла") * 12

    def hits_for(phrase):
        return engine.scene.search(phrase, limit=1, exact_only=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(hits_for, phrases))
    for phrase, hits in zip(phrases, results):
        if "93" in phrase:
            assert not hits
        else:
            assert hits[0].uid == "m:491781"
            assert hits[0].start_ms < hits[0].end_ms


def test_gentle_content_is_not_treated_as_an_age_rating(engine):
    turn = AgentLoop().run(engine, "Хочу комедию, только не жёсткую", None)
    assert turn.response.plan.constraints.age_max is None
    assert turn.response.trace["why_empty"] == "unsupported_required_condition"
    assert "не жёсткую" in turn.response.warnings[0]


def test_model_cannot_remove_strict_duration_or_substitute_another_film(engine):
    q = "Хочу французскую комедию не дольше 60 минут"
    conditions = plan(route="mood", goal="не дольше 60 минут")
    client = Planner(conditions, conditions)  # the model gets one remark and repeats the same spans
    turn = AgentLoop(client).run(engine, q, None)
    assert turn.response.trace["agent"]["fallback"] == "condition_lost"
    assert "условия каталога" in turn.response.trace["agent"]["plan_remark"]
    for hit in turn.response.hits:
        assert engine.credit.runtime(hit.item.uid)["minutes"] <= 60

    q = "Говорят ли в фильме «Несуществующий фильм» фразу «можно 92 балла»?"
    client = Planner(plan(route="quote", focus="можно 92 балла", title="Несуществующий фильм"))
    turn = AgentLoop(client).run(engine, q, None)
    assert turn.response.trace["why_empty"] == "title_not_in_catalog"
    assert not turn.response.hits

    q = "Хочу французскую комедию, только не про ограбление"
    conditions = plan(route="mood", goal="только не про ограбление")
    client = Planner(conditions, conditions)
    turn = AgentLoop(client).run(engine, q, None)
    assert turn.response.trace["agent"]["fallback"] == "condition_lost"
    assert turn.response.plan.not_terms


def test_strict_rating_comparator_survives_dialog_context(engine):
    first = engine.search("Рейтинг выше 9,4")
    assert first.response.hits and all(hit.item.rating > 9.4 for hit in first.response.hits)
    context = {**first.context, "refine": True}
    refined = engine.search("Только фильмы", context)
    assert refined.response.plan.constraints.rating_min_exclusive
    assert "Рейтинг Иви выше 9.4" in refined.interpretation["strict"]
    assert all(hit.item.rating > 9.4 for hit in refined.response.hits)

    inclusive = engine.search("Рейтинг не ниже 9,4", context)
    assert any(hit.item.rating == 9.4 for hit in inclusive.response.hits)
    assert not inclusive.response.plan.constraints.rating_min_exclusive


def test_model_interprets_desired_effect_and_open_situation(engine):
    situation = "Отстояла полдня в очередях."
    goal = "Хочется чего-нибудь, от чего можно наконец выдохнуть."
    client = Planner(plan(route="mood", situation=situation, goal=goal, tones=[
        {"tone": "cozy", "part": "whole", "excluded": False, "source": "можно наконец выдохнуть"},
    ]), cite_first)
    turn = AgentLoop(client).run(engine, f"{situation} {goal}", None)
    assert turn.response.hits
    assert not turn.response.plan.semantic_text
    assert turn.interpretation["situation"] == [situation]
    assert turn.response.trace["viewer_intent"]["preferences"][0]["tone"] == "cozy"
    assert not turn.response.trace["viewer_intent"]["open_situation"]

    client = Planner(plan(route="mood", situation=situation, goal="наконец выдохнуть"), cite_first)
    corrected = AgentLoop(client).run(engine, f"{situation} {goal}", None)
    assert corrected.response.hits and not corrected.response.plan.semantic_text
    assert corrected.response.trace["viewer_intent"]["preferences"][0]["tone"] == "cozy"

    open_query = "Наконец сдал последний экзамен, уже дома"
    client = Planner(plan(route="mood", situation=open_query, tones=[
        {"tone": "cozy", "part": "whole", "excluded": False, "source": "уже дома"},
    ]), cite_first)
    turn = AgentLoop(client).run(engine, open_query, None)
    assert turn.response.trace["strategy"] == "open_tone_selection"
    assert len(turn.response.hits) == 3 and turn.suggestions


def test_local_discussion_has_sources_without_new_search(scenes):
    with _state(scenes) as state:
        first = state.search_dialog("Брат", 3, "local-test", None, None)
        context = {**first["context"], "refine": True}
        synopsis = state.search_dialog("О чем фильм?", 3, "local-test", context, None)
        answer = state.search_dialog("А?", 3, "local-test", context, None)
        assert synopsis["discussion_kind"] == "details"
        assert synopsis["assistant_sources"][0]["url"] == first["hits"][0]["item"]["url"]
        assert answer["discussion_kind"] == "clarification" and "?" in answer["message"]
        for turn in (synopsis, answer):
            assert turn["hits"] == first["hits"] and turn["trace_id"] == first["trace_id"]
            assert turn["selection_unchanged"] is True


def test_model_discussion_reuses_snapshot_and_rejects_made_up_sources(scenes):
    with _state(scenes) as state:
        first = state.search_dialog("Французские комедии", 2, "loop-test", None, None)
        client = Planner(
            plan(operation="details", ranks=[2]), cite_first,
            plan(operation="explanation", ranks=[2]),
            {"status": "supported", "citations": [{"id": 999, "excerpt": "Выдуманная сцена с вертолётом"}]},
            plan(operation="clarification", question="Какую подробность уточнить?"),
        )
        state._agent_loop.client = client
        context = {**first["context"], "refine": True}
        synopsis = state.search_dialog("О чем второй фильм?", 2, "loop-test", context, None)
        assert synopsis["assistant_mode"] == "llm"
        assert first["hits"][1]["item"]["title"] in synopsis["message"]
        assert synopsis["assistant_sources"][0]["url"] == first["hits"][1]["item"]["url"]
        assert set(client.calls[1][1]["evidence"][0]) == {"id", "rank", "title", "kind", "text"}

        explanation = state.search_dialog("Почему именно второй?", 2, "loop-test", context, None)
        assert explanation["assistant_mode"] == "fallback" and "вертолётом" not in explanation["message"]
        assert first["hits"][1]["item"]["title"] in explanation["message"]
        clarification = state.search_dialog("А?", 2, "loop-test", context, None)
        assert clarification["message"] == "Какую подробность уточнить?"
        assert client.calls[-1][1]["dialogue"][-1][0] == "Почему именно второй?"
        for turn in (synopsis, explanation, clarification):
            assert turn["selection_unchanged"]
            for key in ("hits", "context", "trace_id", "next_cursor", "total"):
                assert turn[key] == first[key]


def test_provider_failure_has_local_answer_and_pagination_stays_cached(scenes):
    with _state(scenes) as state:
        client = Planner(ModelUnavailable("timeout"))
        state._agent_loop.client = client
        first = state.search_dialog("Французские комедии", 2, "failed-test", None, None)
        assert first["assistant_mode"] == "fallback" and first["hits"]
        assert first["trace"]["agent"]["fallback"] == "timeout"
        page = state.search_dialog("Французские комедии", 2, "failed-test", first["context"], first["next_cursor"])
        assert [hit["rank"] for hit in page["hits"]] == [3, 4]
        assert len(client.calls) == 1


def test_scene_description_keeps_the_action_outside_the_quotation(engine):
    result = engine.search("Помню сцену, где герой получает письмо «привет»")
    assert "получает письмо" in result.response.plan.semantic_text
    assert "привет" in result.response.plan.semantic_text


@pytest.mark.parametrize("unverified_candidate", [False, True])
def test_retry_changes_only_lookup_and_needs_new_evidence(engine, unverified_candidate):
    query = "Найди фильм про рубин в портфеле у инженера, только 2022 года"
    focus = "рубин в портфеле у инженера"
    shorter = "рубин в портфеле"
    fact = engine.search("Молодой человек").response.hits[0]
    original = engine.search(query, intent=SearchIntent("scene", focus))
    original.response.hits = [fact] if unverified_candidate else []
    original.response.trace["why_empty"] = "no_supported_match"
    second = replace(original, response=replace(original.response, hits=[fact]))

    class RetryProbe:
        is_exact_title = engine.is_exact_title
        preserves_conditions = engine.preserves_conditions

        def search(self, query_arg, context, *, intent, previous_intents, retry_focus=""):
            assert query_arg == query and intent.focus == focus
            if retry_focus:
                assert retry_focus == shorter
                return second
            return original

    client = Planner(plan(route="scene", focus=focus),
                     {"status": "retry", "citations": [], "retry_focus": shorter}, cite_first)
    turn = AgentLoop(client).run(RetryProbe(), query, None)
    assert turn.response.trace["agent"]["searches"] == 2
    assert len(client.calls) == 3
    assert turn.response.plan.constraints.year_min == 2022
    assert AgentLoop._retry_focus("говорит 93 балла о победе", "балла о победе") == ""


@contextmanager
def _state(scenes):
    state = State(scenes_path=scenes)
    try:
        yield state
    finally:
        state.close()


def test_local_route_hands_the_open_selection_to_the_t0040_planner(engine, monkeypatch):
    first = AgentLoop().run(engine, "французские комедии", None)
    assert first.response.hits

    class RecordingPlanner:
        def __init__(self):
            self.calls = []

        def search(self, query, context, selection):
            self.calls.append((query, selection))
            return engine.search(query, context, use_planner=False)

    planner = RecordingPlanner()
    monkeypatch.setattr(engine, "planner", planner)
    # A step chosen by the agent loop runs locally without a second model plan.
    engine.search("французские комедии", intent=SearchIntent("catalogue"))
    assert planner.calls == []

    AgentLoop().run(engine, "а подробнее о первом?", {"turns": ["французские комедии"], "refine": True}, first)
    assert planner.calls == [("а подробнее о первом?", list(first.response.hits))]


# --- Viewer situation, film theme and lists of themes (the model sets the fields, the code checks them) ---

from ivi_agent.agent_loop import PlanConflict, parse_plan


def _intent(query, **fields):
    return parse_plan(plan(**fields), query, 0).intent


def test_source_about_viewer_moves_the_plot_route_to_mood():
    query = "сидим с друзьями и пьём пиво, хочется что-то интересное посмотреть"
    intent = _intent(query, route="plot", focus="сидим с друзьями и пьём пиво", source_about="viewer",
                     goal="хочется что-то интересное посмотреть")
    assert intent.route == "mood" and not intent.focus
    assert intent.situation == "сидим с друзьями и пьём пиво"


def test_viewer_circumstances_cannot_become_a_film_plot():
    query = "жду рейс в аэропорту"
    with pytest.raises(PlanConflict):  # the model calls its own words a film, yet source repeats situation
        _intent(query, route="scene", focus=query, situation=query)
    with pytest.raises(PlanConflict):
        _intent(query, route="plot", focus=query, source_about="none")
    # After the remark the unreliable source is dropped and the viewer's own fields still drive a mood search.
    degraded = parse_plan(plan(route="plot", focus=query, situation=query), query, 0, degrade=True).intent
    assert degraded.route == "mood" and not degraded.focus and degraded.situation == query


def test_every_theme_of_an_enumeration_stays_in_the_source():
    query = "найди фильм про гонки и такси"
    intent = _intent(query, route="plot", focus="про гонки и такси", topics=["гонки", "такси"])
    assert intent.route == "plot" and "гонки" in intent.focus and "такси" in intent.focus
    with pytest.raises(PlanConflict):
        _intent(query, route="plot", focus="гонки", topics=["гонки", "такси"])
    with pytest.raises(PlanConflict):
        _intent(query, route="plot", focus="", topics=["гонки", "такси"])
    # A topic that is not in the message cannot be invented.
    with pytest.raises(ModelUnavailable):
        _intent(query, route="plot", focus="про гонки и такси", topics=["гонки", "самолёты"])
    # Degraded plan keeps all the themes the model listed.
    kept = parse_plan(plan(route="plot", focus="гонки", topics=["гонки", "такси"]), query, 0, degrade=True).intent
    assert kept.route == "plot" and "гонки" in kept.focus and "такси" in kept.focus


def test_theme_named_inside_a_wish_stays_next_to_the_situation():
    query = "еду в такси, хочу про гонки"
    intent = _intent(query, route="mood", focus="про гонки", source_about="film", topics=["гонки"],
                     situation="еду в такси", goal="хочу про гонки")
    assert intent.route == "mood" and intent.focus == "про гонки" and intent.situation == "еду в такси"
    with pytest.raises(PlanConflict):  # source copies the whole message with the situation inside
        _intent(query, route="mood", focus=query, situation="еду в такси", goal="хочу про гонки")


def test_conflicting_fields_are_returned_to_the_model_once(engine):
    query = "сидим с друзьями и пьём пиво. хочется что-то интересное посмотреть"
    situation, goal = "сидим с друзьями и пьём пиво", "хочется что-то интересное посмотреть"
    client = Planner(plan(route="plot", focus=situation, situation=situation, goal=goal),
                     plan(route="mood", situation=situation, goal=goal), cite_first)
    turn = AgentLoop(client).run(engine, query, None)
    assert [name for name, _ in client.calls[:2]] == ["plan", "plan"]
    assert "remark" in client.calls[1][1] and client.calls[1][1]["previous_plan"]["route"] == "plot"
    assert turn.response.trace["agent"]["route"] == "mood" and "plan_remark" in turn.response.trace["agent"]
    assert turn.response.hits and not turn.clarification and not turn.response.plan.semantic_text
    assert turn.response.trace["strategy"] == "open_tone_selection"


def test_viewer_situation_misrouted_to_plot_still_gives_a_mood_selection(engine):
    query = "сидим с друзьями и пьём пиво. хочется что-то интересное посмотреть"
    client = Planner(plan(route="plot", focus="сидим с друзьями и пьём пиво", source_about="viewer",
                          goal="хочется что-то интересное посмотреть"), cite_first)
    turn = AgentLoop(client).run(engine, query, None)
    assert turn.response.trace["agent"]["route"] == "mood" and [name for name, _ in client.calls].count("plan") == 1
    assert turn.response.hits and not turn.clarification
    assert turn.response.trace["strategy"] == "open_tone_selection"


def test_themes_do_not_match_common_words_in_unrelated_dialogue(engine):
    # «шпоры» and «песо» occur together in the loaded subtitles, but only as incidental lines.
    local = engine.search("найди фильм про шпоры и песо", None, use_planner=False)
    assert not any(hit.item.uid == "m:491781" for hit in local.response.hits)
    query = "найди фильм про гонки и такси"
    client = Planner(plan(route="plot", focus="про гонки и такси", topics=["гонки", "такси"]), UNKNOWN)
    turn = AgentLoop(client).run(engine, query, None)
    assert turn.response.trace["agent"]["route"] == "plot"
    assert "такси" in turn.search_intents[-1].focus and "гонки" in turn.search_intents[-1].focus
    assert not any(reason.kind == "scene" for hit in turn.response.hits for reason in hit.reasons)


def test_empty_story_search_asks_instead_of_leaving_a_dead_end(engine):
    query = "найди фильм про шпоры и песо"
    client = Planner(plan(route="plot", focus="про шпоры и песо", topics=["шпоры", "песо"]), UNKNOWN)
    turn = AgentLoop(client).run(engine, query, None)
    assert not turn.response.hits
    assert turn.clarification and turn.clarification["question"].endswith("?")
    assert turn.context["awaiting"] is True and turn.response.trace["asked_after_empty"] == "story"


def test_story_clarification_keeps_series_format_for_a_new_mood(scenes):
    query = "найди сериал про зублофакса и кварнотепа"
    followup = "хочу посмотреть что-нибудь смешное"
    funny = plan(route="mood", goal=followup,
                 tones=[{"tone": "funny", "part": "whole", "excluded": False, "source": "смешное"}])
    with _state(scenes) as state:
        state._agent_loop.client = Planner(
            plan(route="plot", focus="про зублофакса и кварнотепа", topics=["зублофакса", "кварнотепа"]),
            UNKNOWN, funny, UNKNOWN, funny, UNKNOWN, funny, UNKNOWN,
        )
        first = state.search_dialog(query, 3, "empty-story", None, None)
        assert first["status"] == "needs_clarification" and not first["hits"]
        assert first["context"]["awaiting"] is True

        context = {**first["context"], "refine": True}
        answer = state.search_dialog(followup, 3, "empty-story", context, None)
        assert answer["status"] == "ok" and answer["clarification"] is None
        assert "Сериалы" in answer["interpretation"]["strict"]
        assert {hit["item"]["kind"] for hit in answer["hits"]} == {"series"}
        assert answer["context"]["turns"] == ["сериал", followup]

        changed = state.search_dialog(f"Тогда фильм: {followup}", 3, "empty-story", context, None)
        assert changed["status"] == "ok"
        assert {hit["item"]["kind"] for hit in changed["hits"]} == {"movie"}

        fresh = state.search_dialog(followup, 3, "fresh-story", None, None)
        assert fresh["status"] == "ok"
        assert "Сериалы" not in fresh["interpretation"]["strict"]


def test_theme_with_catalogue_conditions_uses_the_plot_route():
    query = "хочу триллер про банкира и шантаж с Леонардо Ди Каприо"
    intent = _intent(query, route="catalogue", focus="про банкира и шантаж", topics=["банкира", "шантаж"])
    assert intent.route == "plot" and "банкира" in intent.focus and "шантаж" in intent.focus
