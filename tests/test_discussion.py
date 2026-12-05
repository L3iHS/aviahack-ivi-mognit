"""Discussion replies preserve the selected catalogue results and their page cursor."""

import pytest

from ivi_agent.discussion import discussion_kind
from ivi_agent.query import parse_query
from ivi_agent.server import State
from ivi_agent.session_search import InvalidContext, MAX_TURNS


@pytest.fixture(scope="module")
def state():
    state = State()
    try:
        yield state
    finally:
        state.close()


def refine(state, query, conversation, base, k=2):
    return state.search_dialog(query, k, conversation, {**base["context"], "refine": True}, None)


def test_off_topic_request_does_not_change_episode_context(state):
    episode = "В какой серии Фандорин узнаёт о самоубийстве наследника Кокорина в Александровском саду"
    first = state.search_dialog(episode, 3, "episode", None, None)
    answer = refine(state, "напиши скрипт на питоне для калькулятора", "episode", first)

    assert answer["discussion_kind"] == "out_of_scope"
    assert answer["selection_unchanged"] is True
    assert "Подборка осталась прежней" in answer["message"]
    for field in ("context", "plan", "interpretation", "hits", "next_cursor", "trace_id", "status"):
        assert answer[field] == first[field]


def test_comparison_preserves_country_candidates_and_cursor(state):
    original = "Французские комедии"
    first = state.search_dialog(original, 2, "comedy", None, None)
    assert first["next_cursor"]
    answer = refine(state, "Расскажи, чем первые два отличаются", "comedy", first, k=3)

    assert answer["discussion_kind"] == "comparison"
    assert answer["selection_unchanged"] is True
    assert answer["selection_query"] == original
    assert answer["plan"]["constraints"]["countries_any"] == ["Франция"]
    assert "По описаниям Иви" in answer["message"]
    for hit in first["hits"]:
        assert hit["item"]["title"] in answer["message"]
        assert hit["item"]["synopsis"].split()[0] in answer["message"]
    for field in ("context", "hits", "interpretation", "next_cursor", "trace_id"):
        assert answer[field] == first[field]

    state.search_dialog("Напиши мне код", 2, "comedy", {**answer["context"], "refine": True}, None)
    page = state.search_dialog(answer["selection_query"], 2, "comedy", answer["context"], answer["next_cursor"])
    assert [hit["rank"] for hit in page["hits"]] == [3, 4]
    refined = refine(state, "После 2018 года", "comedy", answer)
    assert refined["plan"]["constraints"]["countries_any"] == ["Франция"]
    assert refined["plan"]["constraints"]["year_min"] == 2019


def test_explanation_uses_the_requested_hit_reason(state):
    first = state.search_dialog("Французские комедии", 3, "explain", None, None)
    answer = refine(state, "Почему второй фильм в подборке?", "explain", first)
    second = first["hits"][1]
    assert answer["discussion_kind"] == "explanation"
    assert answer["selection_unchanged"] is True
    assert second["item"]["title"] in answer["message"]
    assert second["reasons"][0]["text"].rstrip(".") in answer["message"]


def test_comparison_supports_other_positions_and_requires_clear_titles(state):
    first = state.search_dialog("Французские комедии", 3, "named-comparison", None, None)
    selected = first["hits"][1:]
    titles = [hit["item"]["title"] for hit in selected]
    for query in ("Сравни 2 и 3", f"Сравни «{titles[0]}» и «{titles[1]}»"):
        answer = refine(state, query, "named-comparison", first)
        assert answer["selection_unchanged"] is True
        assert all(title in answer["message"] for title in titles)
        assert first["hits"][0]["item"]["title"] not in answer["message"]
    answer = refine(state, "Сравни «Фильм вне подборки» и «Фильм не из выдачи»", "named-comparison", first)
    assert answer["selection_unchanged"] is True
    assert "нет всех названных карточек" in answer["message"]


def test_discussion_context_cannot_recover_another_conversations_results(state):
    first = state.search_dialog("Французские комедии", 2, "owner", None, None)
    answer = refine(state, "Сравни первые две комедии", "other", first)
    assert answer["discussion_kind"] == "comparison"
    assert answer["context"] == first["context"]
    assert answer["selection_unchanged"] is True
    assert answer["selection_query"] is None and answer["next_cursor"] is None and answer["hits"] == []
    assert "нет карточек этой подборки" in answer["message"]


def test_discussion_does_not_consume_a_filter_turn(state):
    context = {"turns": ["Французские комедии"] * MAX_TURNS, "refine": True}
    answer = state.search_dialog("Как написать код на Python?", 2, "max-turns", context, None)
    assert answer["context"] == {"turns": context["turns"]}
    with pytest.raises(InvalidContext):
        state.search_dialog("Как написать код на Python?", 2, "max-turns", {"turns": "broken"}, None)


def test_standalone_off_topic_request_has_no_selection(state):
    answer = state.search_dialog("Покажи пример кода", 3, "fresh", None, None)
    assert answer["discussion_kind"] == "out_of_scope"
    assert answer["selection_unchanged"] is False
    assert answer["hits"] == [] and answer["next_cursor"] is None
    assert answer["context"] == {"turns": []}


@pytest.mark.parametrize("query", [
    "Можешь, пожалуйста, написать скрипт на Python?",
    "Объясни, как сделать калькулятор",
    "Как установить Python?",
    "Напиши пример на Python",
    "Реши квадратное уравнение",
    "Скажи, какая сегодня погода",
    "Write me a Python script",
])
def test_explicit_external_tasks_are_out_of_scope(query):
    assert discussion_kind(query, has_selection=True) == "out_of_scope"


@pytest.mark.parametrize("query", [
    "Фильмы про программистов",
    "Сериал, где программист пишет скрипт на Python",
    "Где герой пытается написать код для калькулятора",
    "Расскажи про фильм про программистов",
    "Почему программист попал в тюрьму?",
    "Чем герой отличается от робота?",
    "Ищу реплику «Напиши скрипт на питоне»",
    "В каком фильме звучит реплика «Чем первые два отличаются»?",
    "«Напиши скрипт на питоне»",
])
def test_programming_plot_or_dialogue_stays_in_search(query):
    assert discussion_kind(query, has_selection=True) is None


def test_programming_plot_returns_catalogue_titles(state):
    answer = state.search_dialog("Сериал про программистов", 3, "programming-plot", None, None)
    assert "discussion_kind" not in answer and answer["status"] == "ok"
    assert answer["plan"]["constraints"]["kinds"] == ["series"]
    assert any(hit["item"]["uid"] == "c:13686" for hit in answer["hits"])


def test_typo_correction_does_not_create_new_filters_or_mass_replacements(state):
    assert not parse_query("Расскажи, чем первые два отличаются").constraints.countries_any
    assert parse_query("Франсузкие камедии").constraints.countries_any == {"Франция"}
    index = state.agent()[0].index
    technical = index.analyze(parse_query("напиши скрипт на питоне для калькулятора"))
    assert technical.corrections == {}
    typo = index.analyze(parse_query("фильм про космас"))
    assert typo.corrections["космас"] == "космос"
