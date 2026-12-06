"""Агентский цикл планировщика (T-0040) на реальном каталоге и скриптовой модели.

Каждый тест задаёт ответы модели (`ScriptedClient`) и проверяет, что код исполнил план, не нарушил жёстких
условий и записал трассу. Живая модель здесь не вызывается.
"""
import json
import threading
import time

import pytest

from ivi_agent.planner.loop import AgentLoop
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.planner.testing import ScriptedClient
from ivi_agent.planner.tools import NO_SELECTION, ToolContext, ToolResult, Tools


def step(action="new_search", *calls, done=True, clarification="", note="", situation="", topics=()):
    numbered = [{"id": f"c{i}", **call} for i, call in enumerate(calls, 1)]
    return json.dumps({"action": action, "situation": situation, "topics": list(topics), "calls": numbered,
                       "done": done, "clarification": clarification, "note": note}, ensure_ascii=False)


def run(session, responses, query, context=None, selection=None, **options):
    client = ScriptedClient(responses)
    router = PlannerRouter(session, client=client, mode="on", **options)
    return router.search(query, context, selection), client


def uids(result):
    return [hit.item.uid for hit in result.response.hits]


@pytest.mark.parametrize(('query', 'expected', 'reason'), [
    ('Джон Уик', ['m:137070', 'm:184614', 'm:513744'], 'Совпадает часть названия'),
    ('Джон Уик 2', ['m:137070', 'm:184614', 'm:513744'], 'Совпадает название'),
])
def test_title_lookup_supports_substrings_and_prioritizes_exact_title(planner_session, query, expected, reason):
    result, _ = run(planner_session, [step('new_search', {
        'tool': 'title_lookup', 'source': query, 'title': query})], query)

    assert result.response.trace['planner'] == 'llm'
    assert uids(result) == expected
    assert result.response.hits[0].reasons[0].text == reason


def test_title_lookup_filters_partial_matches_by_year(planner_session):
    query = 'Джон Уик 2019 года'
    result, _ = run(planner_session, [step('new_search', {
        'tool': 'title_lookup', 'source': query, 'title': 'Джон Уик', 'year': 2019})], query)

    assert result.response.trace['planner'] == 'llm'
    assert uids(result) == ['m:184614']
    assert 'Часть названия · Джон Уик' in result.interpretation['strict']


def test_filter_only_plan_calls_model_once_and_orders_by_rating_prior(planner_session):
    query = "французские комедии до 2010 года"
    result, client = run(planner_session, [step("new_search", {
        "tool": "catalog_filter", "source": query, "genres_all": ["Комедии"], "countries_any": ["Франция"],
        "year_max": 2010})], query)
    trace = result.response.trace
    assert trace["planner"] == "llm" and trace["fallback_reason"] is None
    assert len(client.calls) == 1 and len(trace["turns"]) == 1
    hits = result.response.hits
    assert hits and all(hit.item.country == "Франция" and "Комедии" in hit.item.genres
                        and hit.item.year_from <= 2010 for hit in hits)
    # Нет текстовых инструментов: порядок задаёт только сглаженный рейтинг Иви.
    assert trace["fusion"]["lists"].keys() == {"rating_prior"}
    assert uids(result) == Tools(planner_session).by_prior(uids(result))
    assert "Жанр · Комедии" in result.interpretation["strict"]
    assert result.context == {"turns": [query]}
    assert trace["cost_rub"] is None and trace["usage"]["total_tokens"] > 0


def test_city_does_not_become_actor_or_empty_the_selection(planner_session):
    query = "комедия на вечер в Новосибирске"
    result, _ = run(planner_session, [step("new_search",
        {"tool": "catalog_filter", "source": "комедия", "genres_all": ["Комедии"]},
        {"tool": "person_search", "source": "в Новосибирске", "name": "Новосибирске"})], query)
    assert result.response.trace["planner"] == "llm"
    assert result.response.hits and all("Комедии" in hit.item.genres for hit in result.response.hits)
    assert not any(label.startswith("Актёр") for label in result.interpretation["strict"])
    dropped = result.response.trace["turns"][0]["validation"]["dropped"]
    assert any(entry["value"] == "Новосибирске" for entry in dropped)


def test_remembered_line_goes_to_exact_subtitles(planner_session):
    query = "не брат ты мне"
    result, _ = run(planner_session, [step("new_search",
        {"tool": "scene_exact", "source": query, "quote": query})], query)
    hits = result.response.hits
    assert hits and hits[0].item.uid == "m:33531"
    assert hits[0].reasons[0].kind == "scene" and hits[0].reasons[0].source.startswith("subtitles:")
    assert "Дословная реплика" in result.interpretation["strict"]
    assert result.response.message.startswith("Реплика найдена")
    assert "search_retry" not in result.response.trace


@pytest.mark.parametrize("include_scene", [False, True])
def test_empty_title_lookup_retries_quote_without_title_mask(planner_session, include_scene):
    quote = "немцы сбросили на Брестскую крепость"
    query = f"В каком фильме 2010 года звучит реплика «{quote}»?"
    calls = [
        {"tool": "title_lookup", "source": quote, "title": quote},
        {"tool": "catalog_filter", "source": "фильме 2010 года", "kinds": ["movie"],
         "year_min": 2010, "year_max": 2010},
    ]
    if include_scene:
        calls.append({"tool": "scene_exact", "source": quote, "quote": quote})

    result, client = run(planner_session, [step("new_search", *calls)], query)

    assert len(client.calls) == 1
    assert uids(result) == ["m:39492"]
    assert result.response.plan.constraints.year_min == result.response.plan.constraints.year_max == 2010
    assert result.response.plan.constraints.kinds == {"movie"}
    assert result.response.hits[0].reasons[0].match_kind == "exact"
    retry = result.response.trace["search_retry"]
    assert retry["tool"] == "scene_exact" and retry["results"] == 1
    assert {call["tool"] for call in retry["calls"]} == {"catalog_filter", "scene_exact"}


def test_quote_retry_keeps_year_from_misrouted_title_call(planner_session):
    quote = "немцы сбросили на Брестскую крепость"
    query = f"В каком фильме 2020 года звучит реплика «{quote}»?"
    result, _ = run(planner_session, [step("new_search", {
        "tool": "title_lookup", "source": quote, "title": quote, "year": 2020})], query)

    assert not result.response.hits
    assert result.response.plan.constraints.year_min == result.response.plan.constraints.year_max == 2020
    assert result.clarification and result.context["awaiting"]
    assert result.response.trace["search_retry"]["results"] == 0


def test_quote_retry_applies_format_and_year_written_outside_the_quote(planner_session):
    quote = "немцы сбросили на Брестскую крепость"
    query = f"В каком сериале 2020 года звучит реплика «{quote}»?"
    result, _ = run(planner_session, [step("new_search", {
        "tool": "title_lookup", "source": quote, "title": quote})], query)

    assert not result.response.hits
    constraints = result.response.plan.constraints
    assert constraints.kinds == {"series"} and constraints.year_min == constraints.year_max == 2020
    assert result.response.trace["search_retry"]["tool"] == "scene_exact"


def test_search_retry_can_switch_from_catalog_text_to_plot(planner_session, monkeypatch):
    plot = "лётчики преследуют угнанный Mirage"
    query = f"Помню сцену, где {plot}"
    monkeypatch.setattr(Tools, "_catalog_text", lambda self, call, ctx: ToolResult(call.tool, call.id, status="empty"))

    result, client = run(planner_session, [step("new_search", {
        "tool": "catalog_text", "source": plot, "query": plot})], query)

    assert len(client.calls) == 1
    assert "m:573916" in uids(result)
    assert result.response.trace["search_retry"]["tool"] == "plot_dense"
    assert not result.response.trace["relaxed"]


def test_search_retry_keeps_viewing_occasion(planner_session, monkeypatch):
    monkeypatch.setenv("IVI_OCCASION", "on")
    plot = "лётчики преследуют угнанный Mirage"
    query = f"Хочу с друзьями фильм, где {plot}"
    plan = json.loads(step("new_search", {"tool": "catalog_text", "source": plot, "query": plot}))
    plan["occasions"] = [{"occasion_id": "friends_group", "source": "с друзьями"}]
    monkeypatch.setattr(Tools, "_catalog_text", lambda self, call, ctx: ToolResult(call.tool, call.id, status="empty"))

    result, _ = run(planner_session, [json.dumps(plan, ensure_ascii=False)], query)

    assert "m:573916" in uids(result)
    assert result.response.trace["search_retry"]["tool"] == "plot_dense"
    assert result.response.trace["occasion"]["id"] == "friends_group"
    assert "occasion_pref" in result.response.trace["fusion"]["lists"]


def test_search_retry_labels_similar_subtitle_matches(planner_session, monkeypatch):
    quote = "немцы сбросили на Брестскую крепость"
    query = f"В каком фильме звучит реплика «{quote}»?"
    monkeypatch.setattr(Tools, "_scene_exact", lambda self, call, ctx: ToolResult(call.tool, call.id, status="empty"))

    class ActiveStills:
        status = "active"

        def query_vector(self, *args):
            pytest.fail("Запасной поиск по реплике не должен запрашивать кадры")

    monkeypatch.setattr(planner_session, "stills", ActiveStills())

    result, _ = run(planner_session, [step("new_search", {
        "tool": "scene_exact", "source": quote, "quote": quote})], query)

    assert "m:39492" in uids(result)
    assert result.response.trace["search_retry"]["tool"] == "scene_dense"
    assert result.response.message == "Найдены похожие фрагменты в субтитрах."


@pytest.mark.parametrize("cue", ["дословно", "слово в слово", "точную цитату"])
def test_verbatim_quote_disallows_approximate_recovery_and_retry(planner_session, monkeypatch, cue):
    quote = "немцы сбросили на Брестскую крепосте"
    query = f"Найдите {cue} реплику «{quote}»"
    monkeypatch.setattr(planner_session.scene, "recover_quote", lambda text: "немцы сбросили на Брестскую крепость")

    result, _ = run(planner_session, [step("new_search", {
        "tool": "scene_exact", "source": quote, "quote": quote})], query)

    assert not result.response.hits
    assert result.response.trace["planner"] == "llm"
    assert "search_retry" not in result.response.trace


def test_explicit_missing_title_can_be_clarified_after_failed_search(planner_session):
    title = "Живая сталь"
    query = f"Ищу фильм «{title}»"
    lookup = {"tool": "title_lookup", "source": title, "title": title}
    question = "Помните, кто играл главную роль?"
    result, client = run(planner_session, [step("new_search", lookup, done=False),
                                          step("clarify", clarification=question)], query)

    assert len(client.calls) == 2
    assert "search_retry" not in result.response.trace
    assert result.status == "needs_clarification" and result.clarification["question"] == question
    assert result.context == {"turns": [query], "awaiting": True}


def test_alternate_search_runs_only_once(planner_session, monkeypatch):
    query = "Помню сюжет про зублофакса и кварнотепа"
    monkeypatch.setattr(Tools, "_plot_dense", lambda self, call, ctx: ToolResult(call.tool, call.id, status="empty"))
    monkeypatch.setattr(Tools, "_catalog_text", lambda self, call, ctx: ToolResult(call.tool, call.id, status="empty"))
    first = step("new_search", {"tool": "plot_dense", "source": query, "query": "зублофакс кварнотеп"}, done=False)
    result, _ = run(planner_session, [first], query)

    assert sum("search_retry" in turn for turn in result.response.trace["turns"]) == 1
    assert result.status == "needs_clarification" and result.context["awaiting"]


def test_unresolved_single_word_from_planner_prompts_for_a_fresh_detail(planner_session):
    query = "какшки"
    result, _ = run(planner_session, [step("new_search", {
        "tool": "title_lookup", "source": query, "title": query})], query)

    assert result.status == "needs_clarification"
    assert result.clarification["question"]
    assert result.context == {"turns": [], "awaiting": True}


def test_topic_exclusion_removes_titles_about_brothers(planner_session):
    query = "не хочу фильм про братьев"
    result, _ = run(planner_session, [step("new_search",
        {"tool": "catalog_text", "source": query, "query": "", "exclude_terms": ["братья"]})], query)
    hits = result.response.hits
    assert hits and not any("брат" in hit.item.synopsis.lower() for hit in hits[:50])
    assert "Исключить из сюжета · братья" in result.interpretation["strict"]


def test_situation_is_tone_not_plot_and_year_is_hard(planner_session):
    query = "после смены хочу спокойное про врача до 2010"
    result, _ = run(planner_session, [step("new_search",
        {"tool": "tone_profile", "source": "после смены хочу спокойное", "tone": "cozy", "situation": "после смены"},
        {"tool": "plot_dense", "source": "про врача", "query": "врач"},
        {"tool": "catalog_filter", "source": "до 2010", "year_max": 2010})], query)
    interpretation = result.interpretation
    assert interpretation["situation"] == ["после смены"]
    assert "Сюжет · врач" in interpretation["preferences"]
    assert not any("смен" in label for label in interpretation["preferences"])
    assert "До 2010 года включительно" in interpretation["strict"]
    assert "смен" not in result.response.plan.semantic_text
    hits = result.response.hits
    assert hits and all(hit.item.year_from <= 2010 for hit in hits)
    assert any(reason.kind == "story" for reason in hits[0].reasons)
    lists = result.response.trace["fusion"]["lists"]
    assert {"plot_dense", "tone_profile", "rating_prior"} <= lists.keys()


def test_discussion_of_open_selection_runs_no_search(planner_session):
    query = "французские комедии"
    first, _ = run(planner_session, [step("new_search", {
        "tool": "catalog_filter", "source": query, "genres_all": ["Комедии"], "countries_any": ["Франция"]})], query)
    selection = first.response.hits[:5]
    pair = [hit.item.uid for hit in selection[:2]]
    result, client = run(planner_session, [step("discuss", {
        "tool": "discuss_selection", "source": "сравни первые два", "question": "сравни первые два", "uids": pair})],
        "а сравни первые два", first.context, selection)
    assert len(client.calls) == 1
    assert result.discussion_kind == "comparison" and not result.response.hits
    assert result.context == first.context
    message = result.response.message
    assert all(f"«{hit.item.title}»" in message for hit in selection[:2])
    assert result.response.trace["discussion_answer"] == message
    assert [call["tool"] for call in result.response.trace["turns"][0]["calls"]] == ["discuss_selection"]


def test_discussion_without_selection_uses_existing_answer(planner_session):
    result, _ = run(planner_session, [step("discuss", {
        "tool": "discuss_selection", "source": "сравни первые два", "question": "сравни первые два"})],
        "сравни первые два", {"turns": ["комедии"]})
    assert result.response.message == NO_SELECTION and result.response.trace["planner"] == "llm"


def test_out_of_scope_uses_existing_answer(planner_session):
    from ivi_agent.discussion import OUT_OF_SCOPE

    result, _ = run(planner_session, [step("out_of_scope")], "напиши код калькулятора")
    assert result.response.message == OUT_OF_SCOPE and result.discussion_kind == "out_of_scope"


def test_unknown_genre_and_foreign_uid_are_dropped_with_reason(planner_session):
    query = "комедии про ограбление"
    result, _ = run(planner_session, [step("new_search", {
        "tool": "catalog_filter", "source": "комедии", "genres_all": ["Комедии", "Ограбление"]})], query)
    dropped = result.response.trace["turns"][0]["validation"]["dropped"]
    assert {"field": "genres_all", "value": "Ограбление"}.items() <= next(
        entry for entry in dropped if entry["value"] == "Ограбление").items()
    assert result.response.hits and all("Комедии" in hit.item.genres for hit in result.response.hits)
    assert any("не удалось сопоставить" in warning for warning in result.response.warnings)

    selection = result.response.hits[:3]
    discussed, _ = run(planner_session, [step("discuss", {
        "tool": "discuss_selection", "source": "сравни", "question": "сравни",
        "uids": [selection[0].item.uid, "m:999999999"]})], "сравни", result.context, selection)
    dropped = discussed.response.trace["turns"][0]["validation"]["dropped"]
    assert any(entry["value"] == "m:999999999" and entry["reason"] == "unknown_uid" for entry in dropped)
    assert discussed.discussion_kind


def test_second_turn_relaxes_soft_condition_and_keeps_hard_one(planner_session):
    query = "комедия 2000–2005 годов про зублофакса и кварнотепа"
    years = {"tool": "catalog_filter", "source": "2000–2005 годов", "year_min": 2000, "year_max": 2005}
    first = step("new_search", years,
                 {"tool": "plot_dense", "source": "про зублофакса и кварнотепа", "query": "зублофакс кварнотеп"})
    # Второй ход модели «забывает» жёсткие годы: код переносит их сам.
    second = step("refine", {"tool": "catalog_filter", "source": "комедия", "genres_all": ["Комедии"]})
    result, client = run(planner_session, [first, second], query)
    trace = result.response.trace
    assert len(client.calls) == 2 and [turn["results"] for turn in trace["turns"]] == [0, len(result.response.hits)]
    observations = json.loads(client.calls[1][-1]["content"])["observations"]
    assert observations[0]["results"] == 0 and observations[0]["tools"]
    assert trace["turns"][1]["hard_kept"]
    hits = result.response.hits
    assert hits and all("Комедии" in hit.item.genres and hit.item.year_to >= 2000 and hit.item.year_from <= 2005
                        for hit in hits)
    assert trace["relaxed"] == ["Сюжет · зублофакс кварнотеп"]
    assert any("не учли пожелания" in warning for warning in result.response.warnings)


@pytest.mark.parametrize("call, check", [
    ({"rating_min": 8, "genres_all": ["Драмы"]}, lambda item, s: item.rating >= 8 and "Драмы" in item.genres),
    ({"age_max": 6, "kinds": ["movie"]}, lambda item, s: item.age <= 6 and item.kind == "movie"),
    ({"excluded_year_ranges": [[2000, 2020]], "countries_any": ["Франция"]},
     lambda item, s: (item.year_to < 2000 or item.year_from > 2020) and item.country == "Франция"),
    ({"max_minutes": 90, "genres_all": ["Комедии"]},
     lambda item, s: (rt := s.credit.runtime(item.uid)) and rt.get("seconds", rt["minutes"] * 60) <= 90 * 60),
])
def test_hard_conditions_hold_for_every_source(planner_session, call, check):
    query = "фильм про любовь с хорошими оценками"
    result, _ = run(planner_session, [step("new_search",
        {"tool": "catalog_filter", "source": "фильм", **call},
        {"tool": "catalog_text", "source": "про любовь", "query": "любовь"},
        {"tool": "plot_dense", "source": "про любовь", "query": "любовь"},
        {"tool": "tone_profile", "source": "с хорошими оценками", "tone": "romantic"})], query)
    assert result.response.trace["planner"] == "llm"
    assert result.response.hits
    assert all(check(hit.item, planner_session) for hit in result.response.hits)


def test_refine_merges_with_previous_plan(planner_session):
    query = "французские комедии"
    client = ScriptedClient([
        step("new_search", {"tool": "catalog_filter", "source": query, "genres_all": ["Комедии"],
                            "countries_any": ["Франция"]}),
        step("refine", {"tool": "catalog_filter", "source": "после 2015", "year_min": 2015})])
    router = PlannerRouter(planner_session, client=client, mode="on")
    first = router.search(query)
    result = router.search("а после 2015", first.context)
    hits = result.response.hits
    assert result.response.trace["planner"] == "llm"
    assert result.context == {"turns": ["французские комедии", "а после 2015"]}
    assert hits and all(hit.item.country == "Франция" and "Комедии" in hit.item.genres
                        and hit.item.year_to >= 2015 for hit in hits)
    assert {"Жанр · Комедии", "С 2015 года"} <= set(result.interpretation["strict"])


def test_refine_without_remembered_plan_asks_for_full_plan(planner_session):
    client = ScriptedClient([
        step("refine", {"tool": "catalog_filter", "source": "после 2015", "year_min": 2015}),
        step("new_search", {"tool": "catalog_filter", "source": "французские комедии", "genres_all": ["Комедии"],
                            "countries_any": ["Франция"]},
             {"tool": "catalog_filter", "source": "после 2015", "year_min": 2015})])
    router = PlannerRouter(planner_session, client=client, mode="on")
    result = router.search("а после 2015", {"turns": ["французские комедии"]})
    assert len(client.calls) == 2 and result.response.trace["turns"][0]["note"] == "previous_plan_missing"
    assert result.context == {"turns": ["французские комедии", "а после 2015"]}
    assert result.response.hits and all(hit.item.country == "Франция" and hit.item.year_to >= 2015
                                        for hit in result.response.hits)


def test_tools_run_in_parallel(planner_session):
    spans = []
    lock = threading.Lock()

    class SlowTools(Tools):
        def run(self, call, ctx):
            started = time.perf_counter()
            time.sleep(0.4)
            result = super().run(call, ctx)
            with lock:
                spans.append((call.tool, started, time.perf_counter()))
            return result

    query = "фильм про врача и про космос"
    client = ScriptedClient([step("new_search",
        {"tool": "catalog_text", "source": "про врача", "query": "врач"},
        {"tool": "plot_dense", "source": "про космос", "query": "космос"},
        {"tool": "tone_profile", "source": "фильм", "tone": "cozy"})])
    loop = AgentLoop(planner_session, client, tools=SlowTools(planner_session))
    router = PlannerRouter(planner_session, client=client, mode="on", loop=loop)
    result = router.search(query)
    assert result.response.trace["planner"] == "llm"
    (first, _, filtered), *searches = spans
    assert first == "catalog_filter" and len(searches) == 3
    assert filtered <= min(start for _, start, _ in searches)
    assert max(start for _, start, _ in searches) < min(end for _, _, end in searches)


def test_empty_search_plan_uses_local_parser_without_model_retry(planner_session):
    query = "французские комедии до 2010 года"
    result, client = run(planner_session, [step("new_search", done=False)], query)
    trace = result.response.trace
    assert trace["planner"] == "fallback" and trace["fallback_reason"] == "empty_plan"
    assert len(client.calls) == 1
    assert result.response.hits and all(hit.item.country == "Франция" and "Комедии" in hit.item.genres
                                        and hit.item.year_from < 2010 for hit in result.response.hits)


def _tones(source, *tones, situation="выходной"):
    return step("new_search", *({"tool": "tone_profile", "source": source, "tone": tone, "situation": situation}
                                for tone in tones))


def test_open_situation_shows_one_card_per_mood_with_optional_follow_up(planner_session):
    query = "наконец-то выходной, ничего не делаю"
    result, client = run(planner_session, [_tones("наконец-то выходной", "cozy", "funny", "tense")], query)
    trace = result.response.trace
    assert trace["planner"] == "llm" and len(client.calls) == 1
    hits = result.response.hits
    assert 2 <= len(hits) <= 3 and result.status != "needs_clarification"
    assert result.response.message == "Подборка с разным настроением"
    assert [s["label"] for s in result.suggestions] == ["Спокойное", "Смешное", "Напряжённое"][:len(hits)]
    assert len({hit.item.uid for hit in hits}) == len(hits) and all(hit.reasons[0].kind == "mood" for hit in hits)
    assert trace["fusion"]["strategy"] == "open_tone_selection"
    assert result.context == {"turns": [query]}


def test_distinct_tone_wishes_are_not_an_open_situation(planner_session):
    query = "после смены хочу уютное и смешное"
    calls = [step("new_search",
                  {"tool": "tone_profile", "source": "уютное", "tone": "cozy", "situation": "после смены"},
                  {"tool": "tone_profile", "source": "смешное", "tone": "funny", "situation": "после смены"})]
    result, _ = run(planner_session, calls, query)
    assert len(result.response.hits) > 3 and not result.suggestions
    assert result.response.trace["fusion"].get("strategy") != "open_tone_selection"


def test_tone_adds_a_soft_genre_list_like_the_local_parser(planner_session):
    query = "хочу смешное"
    result, _ = run(planner_session, [step("new_search", {"tool": "tone_profile", "source": "смешное", "tone": "funny"})],
                    query)
    fusion = result.response.trace["fusion"]
    assert "soft_genre:funny" in fusion["lists"] and fusion["weights"]["soft_genre:funny"] > 0
    listed = Tools(planner_session).soft_genre_list("funny", set(planner_session.items))
    assert listed and all("Комедии" in planner_session.items[uid].genres for uid in listed)
    assert Tools(planner_session).soft_genre_list("dark", set(planner_session.items)) == []


def test_plot_dense_uses_confirmed_story_facts_like_the_local_search(planner_session):
    """Внешние факты о сюжете (`story_facts`) — источник и локального поиска; без них инструмент теряет цель."""
    facts = planner_session.story_facts
    assert facts
    uid, words, reason = facts[0]
    tools = Tools(planner_session)
    from ivi_agent.planner.schema import PlotDense
    result = tools.run(PlotDense(id="c1", source="x", query=reason.text), ToolContext(reason.text, {uid}))
    assert result.uids == [uid] and result.extra["sublists"]["story_facts"] == 1
    assert result.reasons[uid][0].source == reason.source
    outside = tools.run(PlotDense(id="c1", source="x", query=reason.text), ToolContext(reason.text, set()))
    assert outside.uids == []


def test_multiword_exclusion_requires_every_word_of_the_phrase(planner_session):
    """Элемент exclude_terms — фраза: слово, общее со всей темой («война»), не исключает фильм само по себе."""
    tools = Tools(planner_session)
    word = tools._excluded_by_terms(["война"])
    phrase = tools._excluded_by_terms(["Великая Отечественная война"])
    assert word and phrase < word                                   # строго уже, чем одно общее слово
    assert tools._excluded_by_terms(["война", "Великая Отечественная война"]) == word
    assert tools._excluded_by_terms([]) == set() and tools._excluded_by_terms(["и"]) == set()


# --- обстановка зрителя и несколько тем (разметка situation и topics) ------------------------------------

def open_tones(situation, source=None):
    source = source or situation
    return [{"tool": "tone_profile", "source": source, "tone": tone, "situation": situation}
            for tone in ("cozy", "funny", "tense")]


def test_situation_leaked_into_plot_is_repaired_by_one_extra_model_call(planner_session):
    query = "стою в очереди на почте, ужасно скучно"
    leaked = step("new_search", {"tool": "plot_dense", "source": "стою в очереди на почте", "query": "очередь на почте"},
                  situation="стою в очереди на почте")
    fixed = step("new_search", *open_tones("стою в очереди на почте"), situation="стою в очереди на почте")
    result, client = run(planner_session, [leaked, fixed], query)
    trace = result.response.trace
    assert len(client.calls) == 2
    first, second = trace["turns"]
    assert first["markup_repair"] and "обстановка зрителя" in first["markup_problems"][0] and "calls" not in first
    observation = json.loads(client.calls[1][-1]["content"])["observations"][0]
    assert observation["contradictions"] and "situation" in observation["hint"]
    assert [c["tool"] for c in second["calls"]] == ["tone_profile"] * 3
    assert trace["fusion"]["strategy"] == "open_tone_selection" and result.response.hits


def test_repeated_situation_leak_is_cleaned_by_code_without_another_call(planner_session):
    query = "стою в очереди на почте, ужасно скучно"
    leaked = step("new_search", {"tool": "plot_dense", "source": "стою в очереди на почте", "query": "очередь на почте"},
                  situation="стою в очереди на почте")
    result, client = run(planner_session, [leaked], query)
    trace = result.response.trace
    assert len(client.calls) == 2           # один repair-ход, затем план очищает код
    assert [c["tool"] for c in trace["turns"][1]["calls"]] == ["tone_profile"] * 3
    assert trace["turns"][1]["validation"]["dropped"][0]["reason"] == "situation_as_plot"
    assert result.response.hits


@pytest.mark.parametrize("kept_topics", [[], ["зублофакса"]])
def test_dropping_a_topic_after_zero_results_is_sent_back_once(planner_session, kept_topics):
    query = "фильм про зублофакса и кварнотепа"
    both = step("new_search",
                {"tool": "catalog_text", "source": "зублофакса", "query": "зублофакс"},
                {"tool": "catalog_text", "source": "кварнотепа", "query": "кварнотеп"},
                {"tool": "catalog_filter", "source": "фильм", "required": True, "kinds": ["movie"]},
                topics=["зублофакса", "кварнотепа"], done=False)
    shrunk = step("refine", {"tool": "catalog_text", "source": "зублофакса", "query": "зублофакс"},
                  topics=kept_topics)
    result, client = run(planner_session, [both, shrunk, both], query)
    turns = result.response.trace["turns"]
    assert len(client.calls) == 3 and turns[1]["markup_repair"]
    assert any("кварнотепа" in problem and "мягкие условия" in problem for problem in turns[1]["markup_problems"])
    observation = json.loads(client.calls[2][-1]["content"])["observations"][-1]
    assert any("кварнотепа" in problem for problem in observation["contradictions"])


@pytest.mark.parametrize(
    ("repeated_topics", "retry_call", "max_turns"),
    [
        ([], {"tool": "tone_profile", "tone": "funny"}, 2),
        (["зублофакса", "кварнотепа"], {"tool": "catalog_filter", "required": True, "kinds": ["movie"]}, 3),
    ],
)
def test_retry_without_topic_search_preserves_empty_result(planner_session, repeated_topics, retry_call, max_turns):
    query = "фильм про зублофакса и кварнотепа"
    both = step("new_search",
                {"tool": "catalog_text", "source": "зублофакса", "query": "зублофакс"},
                {"tool": "catalog_text", "source": "кварнотепа", "query": "кварнотеп"},
                topics=["зублофакса", "кварнотепа"], done=False)
    retry = step("refine", {"source": query, **retry_call}, topics=repeated_topics)

    result, client = run(planner_session, [both, retry], query, max_turns=max_turns)

    trace = result.response.trace
    assert len(client.calls) == max_turns and trace["stopped"] == "topic_markup_unresolved"
    assert all(t["markup_problems"] and "calls" not in t for t in trace["turns"][1:])
    assert trace["relaxed"] == []
    assert not result.response.hits and result.status == "needs_clarification"


def test_topic_without_search_call_is_sent_back(planner_session):
    query = "фильм про зублофакса и кварнотепа"
    half = step("new_search", {"tool": "catalog_text", "source": "зублофакса", "query": "зублофакс"},
                topics=["зублофакса", "кварнотепа"])
    full = step("new_search", {"tool": "catalog_text", "source": "зублофакса", "query": "зублофакс"},
                {"tool": "catalog_text", "source": "кварнотепа", "query": "кварнотеп"},
                topics=["зублофакса", "кварнотепа"])
    result, client = run(planner_session, [half, full], query)
    assert len(client.calls) >= 2           # нулевая выдача по выдуманным словам даёт ещё один ход
    assert json.loads(client.calls[1][-1]["content"])["observations"][0]["contradictions"]
    assert result.response.trace["turns"][0]["markup_problems"] == [
        "тема «кварнотепа» не найдена ни одним вызовом; добавь для неё поисковые вызовы"]
    assert {c["call_id"] for c in result.response.trace["turns"][1]["calls"]} >= {"c1", "c2"}


def test_empty_theme_result_asks_a_question_instead_of_dead_end(planner_session):
    query = "про зублофакса"
    plan = step("new_search", {"tool": "catalog_text", "source": "про зублофакса", "query": "зублофакс"},
                {"tool": "plot_dense", "source": "про зублофакса", "query": "зублофакс"}, topics=["про зублофакса"])
    result, _ = run(planner_session, [plan], query)
    assert result.status == "needs_clarification" and not result.response.hits
    question = result.clarification
    assert "зублофакс" in question["question"] and question["options"] == ["Спокойное", "Смешное", "Напряжённое"]
    assert result.context["awaiting"]


def test_topic_with_no_match_is_reported_when_other_topics_found(planner_session):
    query = "фильм про зублофакса и про футбол"
    plan = step("new_search", {"tool": "catalog_text", "source": "про зублофакса", "query": "зублофакс"},
                {"tool": "catalog_text", "source": "про футбол", "query": "футбол"},
                topics=["про зублофакса", "про футбол"])
    result, _ = run(planner_session, [plan], query)
    assert result.response.hits
    assert any("зублофакс" in w and "остальным темам" in w for w in result.response.warnings)
