"""Acceptance checks through the public search endpoint and its real catalogue."""

import json
import shutil
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from ivi_agent.scene_search import build_scene_index
from ivi_agent.server import make_server
from ivi_agent.session_search import SessionSearch, split_literal_quote
from ivi_agent.types import Hit


@pytest.fixture(scope="module")
def trace_file(tmp_path_factory):
    return tmp_path_factory.mktemp("dialog-traces") / "traces.jsonl"


@pytest.fixture(scope="module")
def search(tmp_path_factory, trace_file):
    directory = tmp_path_factory.mktemp("dialog-scene")
    subtitles = Path(__file__).resolve().parents[1] / "subtitles"
    for filename in ("39492.ru.srt", "33531.ru.srt", "33560.ru.srt", "115686.ru.srt", "491781.ru.srt"):
        shutil.copyfile(subtitles / filename, directory / filename)
    index = directory / "scenes.db"
    build_scene_index(subtitles / "manifest.csv", directory, index)
    server = make_server("127.0.0.1", 0, scenes=index, trace_log=trace_file)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/api/search"

    def post(query, conversation_id, k=3, **kwargs):
        body = {"query": query, "conversation_id": conversation_id, "k": k, **kwargs}
        request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=90)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    try:
        yield post
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_genre_polarity_can_be_reversed_without_losing_other_exclusions(search):
    chat = "reverse-genre"
    _, initial = search("Французские комедии без ужасов", chat)
    _, excluded = search("Без комедий", chat, context=initial["context"])
    conditions = excluded["plan"]["constraints"]
    assert excluded["status"] == "ok" and conditions["countries_any"] == ["Франция"]
    assert conditions["genres_all"] == [] and set(conditions["genres_not"]) == {"Комедии", "Ужасы"}
    assert all(not {"Комедии", "Ужасы"}.intersection(hit["item"]["genres"]) for hit in excluded["hits"])
    _, restored = search("Только комедии", chat, context=excluded["context"])
    conditions = restored["plan"]["constraints"]
    assert restored["status"] == "ok" and conditions["countries_any"] == ["Франция"]
    assert conditions["genres_all"] == ["Комедии"] and conditions["genres_not"] == ["Ужасы"]
    assert all("Комедии" in hit["item"]["genres"] and "Ужасы" not in hit["item"]["genres"]
               for hit in restored["hits"])
    _, conflicting = search("Только драмы, но без драм", chat, context=restored["context"])
    assert conflicting["status"] == "no_results"
    assert any(reason.startswith("CONFLICT:") and "Драмы" in reason for reason in conflicting["plan"]["reasons"])


def test_pagination_preserves_results_and_isolates_conversations(search):
    query = "Топ 10 французских комедий"
    status, complete = search(query, "complete", k=10)
    assert status == 200 and len(complete["hits"]) == 10
    expected = [hit["item"]["uid"] for hit in complete["hits"]]
    assert len(set(expected)) == 10

    status, page = search(query, "paged", k=2)
    assert status == 200 and page["status"] == "ok" and page["next_cursor"]
    trace = page["trace_id"]
    assert trace
    continuation = {"cursor": page["next_cursor"], "context": page["context"]}
    status, rejected = search(query, "other", k=2, **continuation)
    assert status == 409 and rejected["code"] == "cursor_unavailable"
    assert not rejected.get("hits")

    collected = list(page["hits"])
    for offset in range(2, 10, 2):
        continuation = {"cursor": page["next_cursor"], "context": page["context"]}
        status, page = search(query, "paged", k=2, **continuation)
        assert status == 200 and page["trace_id"] == trace
        if offset == 2:
            status, replay = search(query, "paged", k=2, **continuation)
            assert status == 200 and replay["hits"] == page["hits"] and replay["trace_id"] == trace
        collected.extend(page["hits"])
    assert page["next_cursor"] is None
    assert [hit["rank"] for hit in collected] == list(range(1, 11))
    assert [hit["item"]["uid"] for hit in collected] == expected


def test_clarification_answer_updates_context_and_new_search_resets_it(search):
    status, vague = search("Что посмотреть?", "clarify")
    assert status == 200 and vague["status"] == "needs_clarification"
    assert vague["hits"] == [] and vague["next_cursor"] is None
    prompt = vague["clarification"]
    assert isinstance(prompt["question"], str) and prompt["question"].count("?") == 1
    assert "Спокойное" in prompt["options"]

    status, answer = search("Спокойное", "clarify", context=vague["context"])
    assert status == 200 and answer["status"] == "ok"
    assert answer["hits"] and answer["interpretation"]["preferences"]
    status, new = search("Французские комедии", "clarify", context=answer["context"])
    assert status == 200 and new["status"] == "ok"
    assert not new["interpretation"]["preferences"]
    assert all("Комедии" in hit["item"]["genres"] for hit in new["hits"])


@pytest.mark.parametrize("query", ["Сдал последний экзамен, наконец добрался домой",
                                   "Что посмотреть, пока складываю бельё?", "Устал после работы"])
def test_open_viewer_situation_has_diverse_cards_and_optional_refinement(search, query):
    status, result = search(query, "viewer-situation")
    assert status == 200 and result["status"] == "ok"
    assert result["clarification"] is None and result["next_cursor"] is None
    assert result["plan"]["semantic_text"] == ""
    assert result["interpretation"]["situation"]
    assert len({hit["item"]["uid"] for hit in result["hits"]}) == 3
    assert all(hit["item"]["kind"] == "movie" and "Шоу" not in hit["item"]["categories"]
               for hit in result["hits"])
    reasons = [next(reason for reason in hit["reasons"] if reason["kind"] == "mood") for hit in result["hits"]]
    assert all(reason["url"] for reason in reasons)
    assert len(result["suggestions"]) == 3
    chosen = result["suggestions"][0]["query"]
    status, refined = search(chosen, "viewer-situation", context={**result["context"], "refine": True})
    assert status == 200 and refined["status"] == "ok"
    assert refined["context"]["turns"] == [query, chosen]
    assert refined["interpretation"]["preferences"] == ["Настроение · уютное"]
    assert refined["plan"]["semantic_text"] == ""


def test_viewer_situation_does_not_override_plot_exclusion(search):
    status, result = search("После расставания хочу отвлечься, ничего о любви", "viewer-exclusion")
    assert status == 200 and result["status"] == "ok"
    assert result["plan"]["semantic_text"] == "" and "любв" in result["plan"]["not_terms"]
    assert all("Мелодрамы" not in hit["item"]["genres"] for hit in result["hits"])
    assert all(hit["item"]["uid"] not in {"m:161032", "m:614854"} for hit in result["hits"])


def test_ambiguous_credit_accepts_the_selected_person(search):
    status, prompt = search("Фильмы с участием Philippe Girard", "choose-person")
    assert status == 200 and prompt["status"] == "needs_clarification"
    choice = next(option for option in prompt["clarification"]["options"] if "Филипп Жирар" in option)
    status, result = search(choice, "choose-person", context=prompt["context"])
    assert status == 200 and result["status"] == "ok" and not result["clarification"]
    assert "m:44892" in {hit["item"]["uid"] for hit in result["hits"]}
    status, refined = search("Только до 16+", "choose-person", context=result["context"])
    assert status == 200 and refined["status"] == "no_results" and not refined["clarification"]


def test_actor_age_refinement_and_unverified_required_duration(search):
    status, initial = search("Фильмы с Пьером Нинэ", "actor")
    assert status == 200 and initial["status"] == "ok"
    status, refined = search("Только до 16+", "actor", context=initial["context"])
    assert status == 200 and refined["status"] == "ok"
    assert "m:543790" in {hit["item"]["uid"] for hit in refined["hits"]}
    for hit in refined["hits"]:
        assert hit["item"]["age"] <= 16
        assert any(reason["kind"] == "actor" and reason["url"] for reason in hit["reasons"])

    status, empty = search("Не дольше часа", "actor", context=refined["context"])
    assert status == 200 and empty["status"] == "no_results"
    assert empty["hits"] == [] and empty["next_cursor"] is None
    assert empty["message"] == "В текущей подборке ничего не нашли"


def test_tone_with_catalogue_constraints_returns_supported_matches(search):
    query = "После работы хочу напряжённый французский боевик, не выше 16+"
    status, result = search(query, "mixed")
    assert status == 200 and result["status"] == "ok"
    assert result["hits"] and result["interpretation"]["preferences"]
    for hit in result["hits"]:
        item = hit["item"]
        assert "Франция" in item["country"] and "Боевики" in item["genres"]
        assert item["age"] <= 16
        assert any(reason["kind"] == "mood" and reason["url"] for reason in hit["reasons"])


def test_story_followup_preserves_the_country_and_actor(search):
    status, original = search("Французские фильмы с Омаром Си", "story")
    assert status == 200 and original["status"] == "ok"
    status, followup = search("А там герой получает письмо", "story", context=original["context"])
    assert status == 200 and followup["status"] in {"ok", "no_results"}
    assert original["interpretation"]["strict"]
    assert set(original["interpretation"]["strict"]) <= set(followup["interpretation"]["strict"])
    for hit in followup["hits"]:
        assert "Франция" in hit["item"]["country"]
        assert any(reason["kind"] == "actor" and "Омар Си" in reason["text"] for reason in hit["reasons"])


def test_preferred_tone_keeps_films_with_verified_actor(search):
    status, result = search("Фильмы с Омаром Си, желательно спокойные", "preferred")
    assert status == 200 and result["status"] == "ok" and result["hits"]
    assert result["interpretation"]["preferences"]
    for hit in result["hits"]:
        assert any(reason["kind"] == "actor" and "Омар Си" in reason["text"] for reason in hit["reasons"])


@pytest.mark.parametrize("negative", ["без Омара Си", "не с Омаром Си"])
def test_actor_exclusion_never_returns_a_verified_positive_credit(search, negative):
    status, with_actor = search("Французские фильмы с Омаром Си", "cast-included", k=50)
    assert status == 200 and with_actor["hits"]
    credited = {hit["item"]["uid"] for hit in with_actor["hits"]}
    status, without_actor = search("Французские фильмы " + negative, "cast-excluded", k=50)
    assert status == 200
    assert credited.isdisjoint(hit["item"]["uid"] for hit in without_actor["hits"])


def test_recall_phrase_finds_the_source_track_and_timestamp(search):
    status, result = search("Помню сцену, где немцы сбросили на Брестскую крепость", "recall")
    assert status == 200 and result["status"] == "ok"
    best = result["hits"][0]
    assert best["item"]["uid"] == "m:39492"
    evidence = next(reason for reason in best["reasons"] if reason["kind"] == "scene")
    assert "OpenSubtitles" in evidence["source"]
    assert 0 < evidence["start_ms"] < evidence["end_ms"]
    assert evidence["time_label"] == "время в дорожке"


def test_mirage_recall_uses_the_distributors_plot(search):
    status, result = search("Помню сцену, где лётчики преследуют угнанный Mirage", "mirage")
    assert status == 200 and result["status"] == "ok"
    best = result["hits"][0]
    assert best["item"]["uid"] == "m:573916"
    evidence = next(reason for reason in best["reasons"] if reason["source"] == "pathe:plot")
    assert evidence["kind"] == "story" and "Mirage 2000" in evidence["text"]
    assert evidence["url"] == "https://www.pathehome.com/fr/fr/film/phf-4BBFLSBMGB/les-chevaliers-du-ciel"
    assert not any(reason["kind"] == "scene" for reason in best["reasons"])


def test_story_detail_does_not_limit_country_of_production(search):
    status, result = search("Помню сцену. Рассказывают о немецкой атаке на крепость в Бресте", "scene-country")
    assert status == 200 and result["plan"]["constraints"]["countries_any"] == []
    assert "немецкой атаке" in result["plan"]["semantic_text"]


def test_confirmed_year_suggestion_keeps_the_other_filters(search):
    query = "Французские фильмы-комедии 2022 года не выше 12+"
    status, empty = search(query, "year")
    assert status == 200 and empty["status"] == "no_results"
    suggestion = next(option for option in empty["suggestions"] if option["label"] == "С 2022 года")
    status, changed = search(suggestion["query"], "year", context=empty["context"])
    assert status == 200 and changed["status"] == "ok" and changed["hits"]
    strict = changed["plan"]["constraints"]
    assert strict["year_min"] == 2022 and strict["year_max"] is None
    assert strict["countries_any"] == ["Франция"] and strict["genres_all"] == ["Комедии"] and strict["age_max"] == 12


def test_actor_credit_alias_has_same_source_and_verified_duration(search):
    status, result = search("Боевики с Бенуа Мажимелем до 100 минут", "magimel")
    assert status == 200 and result["status"] == "ok"
    hit = next(hit for hit in result["hits"] if hit["item"]["uid"] == "m:573916")
    evidence = {reason["source"]: reason for reason in hit["reasons"]}
    assert evidence["ivi:cast"]["url"].endswith("/ryitsari-neba/person")
    assert "96" in evidence["ivi:duration"]["text"]


def test_invalid_context_and_engine_failure_are_distinct(search, monkeypatch):
    status, malformed = search("комедии", "fail", context={"turns": [False]})
    assert status == 400 and malformed["status"] == "error"

    def fail(*args, **kwargs):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(SessionSearch, "search", fail)
    status, broken = search("комедии", "fail")
    assert status == 500 and broken == {"status": "error", "error": "Не удалось выполнить поиск."}


def test_plot_paraphrase_and_trace(search, trace_file):
    query = "Аристократ колясочник"
    status, result = search(query, "paraphrase")
    assert status == 200 and result["status"] == "ok"
    film = next(hit for hit in result["hits"] if hit["item"]["uid"] == "m:109726")
    assert any(reason["source"] == "catalog:synopsis" for reason in film["reasons"])
    records = [json.loads(line) for line in trace_file.read_text().splitlines()]
    row = next(record for record in records if record["trace_id"] == result["trace_id"])
    assert "m:109726" in row["trace"]["retrieval"]["synopses"]["candidate_uids"]
    assert "query" not in row

    status, french = search("Инвалид колясочник из Франции", "paraphrase-france")
    assert status == 200 and french["status"] == "ok"
    assert any(hit["item"]["uid"] == "m:109726" for hit in french["hits"])
    assert all("Франция" in hit["item"]["country"] for hit in french["hits"])


@pytest.mark.parametrize("frame", ["В каком фильме звучит реплика «{}»?", "Ищу фильм с репликой «{}»"])
def test_quote_inside_a_question_uses_the_track(search, frame):
    query = frame.format("немцы сбросили на Брестскую крепость")
    status, result = search(query, "quoted-scene")
    assert status == 200 and result["hits"][0]["item"]["uid"] == "m:39492"
    for hit in result["hits"]:
        reason = next(reason for reason in hit["reasons"] if reason["kind"] == "scene")
        assert reason["match_kind"] == "exact" and 0 < reason["start_ms"] < reason["end_ms"]


@pytest.mark.parametrize("frame", [
    "{}", "«{}»", "В каком фильме звучит «{}»?", "В каком фильме звучит {}?", "Найди цитату «{}»",
    "Ищу фильм с фразой «{}»",
])
def test_negation_inside_a_quote_is_searched_as_dialogue(search, frame):
    phrase = "не брат ты мне"
    status, result = search(frame.format(phrase), "negated-quote")
    assert status == 200 and result["status"] == "ok"
    assert result["plan"]["not_terms"] == []
    assert result["plan"]["constraints"]["countries_any"] == []
    assert [hit["item"]["uid"] for hit in result["hits"]] == ["m:33531", "m:115686"]
    for hit in result["hits"]:
        reason = hit["reasons"][0]
        assert reason["kind"] == "scene" and reason["match_kind"] == "exact"
        assert phrase in reason["text"].lower()


@pytest.mark.parametrize("query", [
    "Ищу французский фильм, где дословно говорят «не брат ты мне»",
    "В каком французском фильме звучит не брат ты мне?",
    "«не брат ты мне», только французские фильмы",
])
def test_catalogue_country_outside_a_quote_remains_required(search, query):
    status, result = search(query, "quote-country")
    assert status == 200 and result["status"] == "no_results"
    assert result["plan"]["constraints"]["countries_any"] == ["Франция"]
    assert result["plan"]["not_terms"] == []


def test_plot_exclusion_outside_a_quote_remains_required(search):
    status, result = search("Найди реплику «не брат ты мне», не про войну", "quote-with-exclusion")
    assert status == 200 and result["status"] in {"ok", "no_results"}
    assert result["plan"]["not_terms"] == ["войн"]

    status, result = search("Не про войну", "negative-plot")
    assert status == 200 and result["status"] == "ok"
    assert result["plan"]["not_terms"]
    assert "Дословная реплика" not in result["interpretation"]["strict"]


@pytest.mark.parametrize("query", ["ты мне не брат", "В каком фильме звучит «ты мне не брат»?"])
def test_reordered_dialogue_does_not_count_as_a_literal_quote(search, query):
    status, result = search(query, "reordered-quote")
    assert status == 200 and result["status"] == "no_results"
    assert "Дословная реплика" in result["interpretation"]["strict"]
    assert result["hits"] == []


def test_unmarked_dialogue_without_negation_uses_exact_evidence(search):
    status, result = search("Ты что, пацан, рехнулся?!", "bare-quote")
    assert status == 200 and result["status"] == "ok"
    assert result["hits"][0]["item"]["uid"] == "m:39492"
    assert result["hits"][0]["reasons"][0]["match_kind"] == "exact"


def test_viewing_request_with_personal_pronoun_keeps_catalogue_intent(search):
    status, result = search("Я хочу французскую комедию", "viewer-request")
    assert status == 200 and result["status"] == "ok"
    assert result["plan"]["constraints"]["countries_any"] == ["Франция"]
    assert all("Комедии" in hit["item"]["genres"] for hit in result["hits"])
    assert "Дословная реплика" not in result["interpretation"]["strict"]


@pytest.mark.parametrize("query", [
    "Ты можешь посоветовать что-нибудь на вечер?",
    "Что ты посоветуешь на вечер?",
])
def test_direct_address_to_the_agent_is_not_a_literal_quote(search, query):
    status, result = search(query, "agent-request")
    assert status == 200
    assert "Дословная реплика" not in result["interpretation"]["strict"]
    assert result["trace"]["retrieval"]["synopses"]["status"] == "used"


@pytest.mark.parametrize("query", ["брат", "«Брат»"])
def test_standalone_title_does_not_require_a_quote(search, query):
    status, result = search(query, "fresh-title")
    assert status == 200 and result["status"] == "ok"
    assert result["interpretation"]["strict"] == ["Название или другая часть · Брат"]
    assert [(hit["item"]["uid"], hit["reasons"][0]["kind"]) for hit in result["hits"]] == [
        ("m:33531", "title"), ("m:33560", "franchise"),
    ]
    evidence = result["hits"][1]["reasons"][0]
    assert evidence["source"] == "wikidata:P161" and evidence["url"].endswith("Q1528731#P161")
    assert "Другая часть" in evidence["text"] and "Бодров" in evidence["text"]


def test_title_selection_replaces_the_anchor_and_pages_the_collection(search):
    _, first = search("Брат", "pick-part")
    _, selected = search("Брат 2", "pick-part", k=1, context={**first["context"], "refine": True})
    _, standalone = search("Брат 2", "independent")
    assert selected["hits"] == standalone["hits"][:1]
    assert selected["hits"][0]["item"]["uid"] == "m:33560"
    assert selected["interpretation"]["strict"] == ["Название или другая часть · Брат 2"]
    _, next_page = search("Брат 2", "pick-part", k=1, context=selected["context"], cursor=selected["next_cursor"])
    assert next_page["hits"] == standalone["hits"][1:] and next_page["next_cursor"] is None
    assert next_page["hits"][0]["item"]["uid"] == "m:33531"


@pytest.mark.parametrize(("query", "expected"), [
    ("Найди только фильм «Брат 2»", ["m:33560"]),
    ("Брат, 1997", ["m:33531"]),
    ("Брат, 2000", []),
    ("Брат, без «Брат 2»", ["m:33531"]),
])
def test_exact_title_and_exclusion_scopes(search, query, expected):
    _, result = search(query, "scoped-title")
    assert [hit["item"]["uid"] for hit in result["hits"]] == expected


def test_refined_title_keeps_other_hard_constraints(search):
    _, first = search("Французские фильмы", "country-title")
    _, taxi = search("Такси 2", "country-title", k=10, context={**first["context"], "refine": True})
    assert [hit["item"]["uid"] for hit in taxi["hits"]] == [
        "m:114984", "m:100104", "m:112168", "m:105724", "m:209293",
    ]
    assert all(hit["item"]["country"] == "Франция" for hit in taxi["hits"])
    _, excluded = search("Брат", "country-title", context={**taxi["context"], "refine": True})
    assert excluded["status"] == "no_results"


def test_sequel_needs_its_own_track_when_refining_a_literal_quote(search):
    _, quote = search("не брат ты мне", "quote-second")
    _, first = search("Брат", "quote-second", context={**quote["context"], "refine": True})
    _, second = search("Брат 2", "quote-second", context={**first["context"], "refine": True})
    assert second["hits"] == []
    assert second["interpretation"]["strict"] == ["Название · Брат 2", "Дословная реплика"]


@pytest.mark.parametrize(("title", "uid"), [("брат", "m:33531"), ("горько! 2", "m:115686")])
def test_title_refinement_scopes_existing_dialogue_evidence(search, title, uid):
    session = "refine-quote"
    quote = "не брат ты мне"
    _, initial = search(quote, session)
    status, refined = search(title, session, context={**initial["context"], "refine": True})
    assert status == 200 and refined["status"] == "ok"
    assert refined["context"] == {"turns": [quote, title]}
    assert [hit["item"]["uid"] for hit in refined["hits"]] == [uid]
    assert refined["hits"][0]["reasons"][0]["match_kind"] == "exact"


def test_catalogue_year_and_rating_stay_structured(search):
    status, future = search("Французские комедии после 2099 года", "future-release")
    assert status == 200 and future["status"] == "no_results"
    assert future["plan"]["constraints"]["year_min"] == 2100
    status, rated = search("Французские комедии, рейтинг Иви от 7", "catalogue-rating")
    assert status == 200 and rated["status"] == "ok"
    assert rated["plan"]["semantic_text"] == ""
    assert all(hit["item"]["rating"] >= 7 for hit in rated["hits"])


@pytest.mark.parametrize("with_mood", [False, True])
def test_colloquial_plot_after_optional_mood(search, with_mood):
    session = "colloquial-plot"
    context = {**search("Хочу поплакать", session)[1]["context"], "refine": True} if with_mood else None
    status, result = search("негр с инвалидом", session, context=context)
    assert status == 200 and result["status"] == "ok"
    assert result["hits"][0]["item"]["uid"] == "m:109726"
    reasons = result["hits"][0]["reasons"]
    assert any(reason["source"] == "catalog:synopsis" and "темнокож" in reason["text"] for reason in reasons)
    if with_mood:
        assert result["context"] == {"turns": ["Хочу поплакать", "негр с инвалидом"]}
        assert "Настроение · трогательное" in result["interpretation"]["preferences"]


def test_mood_selection_does_not_claim_higher_rating_is_the_only_basis(search):
    status, result = search("Хочу поплакать", "mood-reason")
    assert status == 200 and result["status"] == "ok"
    assert any(reason["kind"] == "mood" for reason in result["hits"][0]["reasons"])
    assert all("Запрос без условий" not in warning for warning in result["warnings"])


@pytest.mark.parametrize("query", ["Ищу фильм после 2018 года", "После 2018 года"])
def test_standalone_year_bound_is_not_a_title(search, query):
    status, filtered = search(query, "after-year")
    assert status == 200 and filtered["status"] == "ok"
    assert filtered["plan"]["constraints"]["year_min"] == 2019
    assert all(not label.startswith("Название ·") for label in filtered["interpretation"]["strict"])
    assert all(hit["item"]["year_to"] >= 2019 for hit in filtered["hits"])
    status, named = search("Ищу фильм «После» 2019 года", "named-after")
    assert status == 200 and named["hits"][0]["item"]["title"] == "После"
    assert named["hits"][0]["item"]["year_from"] == 2019


def test_strict_duration_uses_verified_seconds(search):
    status, short = search("Такси 2", "runtime-seconds")
    assert status == 200 and short["hits"][0]["item"]["uid"] == "m:114984"
    status, accepted = search("меньше 85 минут", "runtime-seconds", context=short["context"])
    assert status == 200 and accepted["hits"][0]["item"]["uid"] == "m:114984"
    assert any(reason["text"] == "Длительность — 84 мин 48 с" for reason in accepted["hits"][0]["reasons"])
    status, excluded = search("до 84 минут", "runtime-seconds", context=short["context"])
    assert status == 200 and excluded["status"] == "no_results"


@pytest.mark.parametrize(("word", "uid"), [("фильм", "m:543790"), ("сериал", "c:19881")])
def test_homonyms_preserve_explicit_format(search, word, uid):
    status, result = search(f"Ищу {word} «Граф Монте-Кристо» 2024 года", "homonym")
    assert status == 200 and [hit["item"]["uid"] for hit in result["hits"]] == [uid]


def test_low_rating_ceiling_does_not_become_a_story(search):
    _, low = search("Фильмы с рейтингом не выше 3", "low")
    assert low["plan"]["constraints"]["rating_max"] == 3
    assert low["plan"]["semantic_text"] == ""
    assert low["status"] == "no_results"
    _, matches = search("Фильмы с рейтингом не выше 7", "low")
    assert matches["hits"] and all(h["item"]["rating"] <= 7 for h in matches["hits"])


def test_correcting_an_exact_year_in_dialogue(search):
    _, first = search("Французские фильмы 2024 года", "correct-year")
    _, result = search("Не 2024 года", "correct-year", context=first["context"])
    assert result["plan"]["constraints"]["year_ranges_not"] == [[2024, 2024]]
    assert result["hits"] and all(h["item"]["year_from"] != 2024 and h["item"]["country"] == "Франция"
                                  for h in result["hits"])


@pytest.mark.parametrize(("limits", "matches"), [
    ("до 95 минут, желательно до 100 минут", False),
    ("желательно до 100 минут, до 95 минут", False),
    ("до 95 минут, до 100 минут", False),
    ("желательно до 95 минут, до 100 минут", True),
])
def test_duration_intersection(search, limits, matches):
    _, result = search(f"Рыцари неба {limits}", "strict-and-preferred")
    assert [h["item"]["uid"] for h in result["hits"]] == (["m:573916"] if matches else [])
    assert result["plan"]["semantic_text"] == ""
    assert ("До 100 минут" if matches else "До 95 минут") in result["interpretation"]["strict"]


def test_soft_year_is_a_preference_even_with_no_matching_titles(search):
    _, result = search("Комедии, желательно после 2099 года", "soft-year")
    assert result["hits"] and all("Комедии" in h["item"]["genres"] for h in result["hits"])
    assert result["interpretation"]["strict"] == ["Жанр · Комедии"]
    assert result["interpretation"]["preferences"] == ["после 2099 года"]
    assert result["plan"]["semantic_text"] == ""
    assert result["trace"]["retrieval"]["subtitles_fts"]["status"] == "no_story"


def test_mood_negation_after_genre(search):
    _, result = search("Французские комедии, без мрачного", "negative-mood")
    assert result["hits"] and result["interpretation"]["preferences"] == ["Настроение · избегать: мрачное"]
    assert result["plan"]["semantic_text"] == ""


def test_optional_catalogue_clause_keeps_nonmatching_title_in_dialogue(search):
    _, initial = search("Рыцари неба", "option-country")
    _, result = search("Предпочтительно японские", "option-country", context={**initial["context"], "refine": True})
    assert result["interpretation"]["preferences"] == ["японские"]
    assert result["plan"]["constraints"]["countries_any"] == []
    assert result["hits"][0]["item"]["uid"] == "m:573916"


@pytest.mark.parametrize("frame", ["Ищу фильм с репликой", "Помню сцену"])
def test_year_and_duration_in_quoted_speech_do_not_filter_titles(search, frame):
    quote = "Мы снимали не в 2024 году и ждали до 95 минут"
    _, result = search(f"{frame} «{quote}»", "quote-with-constraints")
    assert result["plan"]["semantic_text"] == quote
    assert result["plan"]["constraints"]["year_ranges_not"] == []
    assert not any("минут" in rule for rule in result["interpretation"]["strict"])


def test_merged_streams_cannot_reintroduce_an_ineligible_hit(search, monkeypatch):
    combine = SessionSearch._combine

    def inject_out_of_scope_hit(self, *args, **kwargs):
        hits, sources = combine(self, *args, **kwargs)
        # An ineligible title at the head of a retriever list must not survive fusion.
        sources = {name: ["c:19881", *uids] for name, uids in sources.items()}
        return [Hit(self.items["c:19881"], 1000, 1), *hits], sources

    monkeypatch.setattr(SessionSearch, "_combine", inject_out_of_scope_hit)
    _, result = search("Фильмы не 2024 года", "gate")
    assert result["hits"] and all(hit["item"]["kind"] == "movie" and hit["item"]["year_from"] != 2024
                                  for hit in result["hits"])


@pytest.mark.parametrize(("question", "expected"), [
    ("«Хьюстон, у нас проблемы» — это из какого фильма?", ("фильм", "Хьюстон, у нас проблемы")),
    ("Из какого сериала «Я вернусь»?", ("сериал", "Я вернусь")),
])
def test_quote_source_question(question, expected):
    assert split_literal_quote(question) == expected


def test_misspelled_bare_quote_uses_verbatim_track_evidence(search):
    for query in ("гнида чернохопая", "мне гнида чернохопая"):
        status, result = search(query, "misspelled-quote")
        assert status == 200 and result["hits"][0]["item"]["uid"] == "m:33531"
        reason = result["hits"][0]["reasons"][0]
        assert reason["match_kind"] == "lexical" and "гнида черножопая" in reason["text"]
        assert "доступных субтитрах" in result["message"]
        assert not any("гида" in warning for warning in result["warnings"])


def test_unconfirmed_spelling_in_plot_recall_is_not_reported(search):
    status, result = search("Смотрел фильм от тех, кто снял «1+1»: двое мужиков возятся "
                            "с аутистами и трудными подростками. Забыл название.", "recall-spelling")
    assert status == 200 and not any("артистами" in warning for warning in result["warnings"])


@pytest.mark.parametrize(("query", "kind"), [
    ("гнида черножопая", "exact"),
    ("«гнида черножопая»", "exact"),
    ("«гнида чернохопая»", "lexical"),
    ("Цитата «гнида чернохопая»", "lexical"),
])
def test_short_spoken_pair_and_quoted_spelling(search, query, kind):
    status, result = search(query, "spoken-pair")
    assert status == 200 and result["hits"][0]["item"]["uid"] == "m:33531"
    assert result["hits"][0]["reasons"][0]["match_kind"] == kind
    assert ("Дословная реплика" in result["interpretation"]["strict"]) == (kind == "exact")


def test_explicit_verbatim_request_preserves_spelling(search):
    _, result = search("Ищу фильм, где дословно говорят «гнида чернохопая»", "verbatim-spelling")
    assert not result["hits"]


def test_empty_short_phrase_offers_verified_track_action_and_keeps_scope(search):
    # The source line ends in a period: «Мне их музыка очень нравится.»
    _, plain = search("музыка очень нравится", "period-phrase")
    assert plain["hits"] == [] and plain["suggestions"][0]["label"] == "Искать как реплику"
    _, result = search(plain["suggestions"][0]["query"], "period-phrase",
                       context={**plain["context"], "refine": True})
    assert result["hits"][0]["item"]["uid"] == "m:33531"
    assert result["hits"][0]["reasons"][0]["match_kind"] == "exact"

    _, scoped = search("музыку включу, только 1997 года", "scoped-phrase")
    assert scoped["hits"] == [] and scoped["suggestions"][0]["label"] == "Искать как реплику"
    _, result = search(scoped["suggestions"][0]["query"], "scoped-phrase",
                       context={**scoped["context"], "refine": True})
    assert [hit["item"]["uid"] for hit in result["hits"]] == ["m:33531"]
    assert "Год · 1997" in result["interpretation"]["strict"]
    assert "доступных субтитрах" in result["message"]


@pytest.mark.parametrize("query", ["космический бензовоз", "музыку включу, только 1950 года"])
def test_empty_short_phrase_without_scoped_track_has_no_quote_action(search, query):
    _, result = search(query, "no-quote-option")
    assert not any(option["label"] == "Искать как реплику" for option in result.get("suggestions", ()))


def test_standalone_approximate_duration_returns_verified_close_movies(search):
    status, result = search("часа полтора", "standalone-approximate-runtime")
    assert status == 200 and result["hits"]
    assert result["interpretation"]["preferences"] == ["Около 90 минут"]
    assert not result["warnings"]
    for hit in result["hits"]:
        assert hit["score_parts"]["runtime_distance_seconds"] < 60
        assert any(reason["source"] == "ivi:duration" and reason["url"] for reason in hit["reasons"])


@pytest.mark.parametrize(("query", "kind"), [
    ("сегодня тебе можно", "exact"),
    ("можно 92 балла", "numeric"),
    ("Сегодня тебе можно. 92 балла", "numeric"),
    ("92 балла", "numeric"),
    ("можно девяносто два балла", "exact"),
    ("В каком фильме звучит реплика «можно 92 балла»?", "numeric"),
])
def test_numeric_quote_returns_track_in_its_original_spelling(search, query, kind):
    status, result = search(query, "numeric-quote")
    assert status == 200 and result["hits"][0]["item"]["uid"] == "m:491781"
    reason = result["hits"][0]["reasons"][0]
    assert reason["match_kind"] == kind and reason["track_file"] == "491781.ru.srt"
    if kind == "numeric":
        assert "Число совпадает, запись отличается" in result["message"]
        assert "Девяносто два балла." in reason["text"]
        assert reason["start_ms"] <= 186210 and reason["end_ms"] >= 187830
        assert "Дословная реплика" not in result["interpretation"]["strict"]


@pytest.mark.parametrize("query", ["можно 93 балла", "можно 2 балла", "голосование 92 балла", "фильм про 93 балла"])
def test_plot_word_without_requested_number_is_not_evidence(search, query):
    status, result = search(query, "numeric-negative")
    assert status == 200 and not result["hits"]


def test_numeric_quote_remains_bound_to_year_and_named_title_wins(search):
    _, inside = search("можно 92 балла, только 2022 года", "numeric-with-year")
    assert [hit["item"]["uid"] for hit in inside["hits"]] == ["m:491781"]
    assert "Год · 2022" in inside["interpretation"]["strict"]
    _, outside = search("можно 92 балла, только 1997 года", "numeric-other-year")
    assert not outside["hits"]
    _, absent = search("фильм по названию можно 92 балла", "numeric-title")
    assert not absent["hits"] and absent["trace"]["why_empty"] == "title_not_in_catalog"
