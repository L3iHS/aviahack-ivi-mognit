"""Public search behaviour with deterministic passage rankings and real catalogue IDs."""
import shutil

import pytest

from ivi_agent.agent import Agent
from ivi_agent.bge_retrieval import GROUPS
from ivi_agent.scene_search import SceneIndex, build_scene_index
from ivi_agent.session_search import DATA_DIR, SessionSearch
from ivi_agent.types import SearchIntent


class PassageIndex:
    metadata = {"corpus_sha256": "test-corpus"}
    canonical_urls = {}

    def __init__(self):
        self.calls = []
        self.rows = {}

    def search_groups(self, query, *, groups, allowed_uids, top_k):
        self.calls.append((query, groups, allowed_uids))
        return {key: self.rows.get(key, []) for key in groups}


def passage(uid, layer, text, file, score=.80, **source):
    return dict(uid=uid, layer=layer, text=text, score=score,
                source=dict(file=file, **source))


@pytest.fixture(scope="module")
def session():
    agent = SessionSearch(Agent(), None, bge_index=PassageIndex())
    yield agent
    agent.close()


@pytest.mark.parametrize("count", ["три", "3"])
def test_semantic_episode_enters_ordinary_search_with_source_and_without_time(session, count):
    index = session.bge_index
    uid = "c:10035"
    index.rows = {"episodes": [passage(uid, "episode", "Подруги находят незнакомца в санатории.",
                                      "data/ivi_scrape/episodes/series/10035.md",
                                      url="https://www.ivi.ru/watch/10035", season="Сезон 1",
                                      episode="Серия 1", episode_id=150050)]}
    result = session.search(f"Хочу сериал, где {count} приятельницы вместе распутывают загадочное преступление").response
    reason = next(r for h in result.hits for r in h.reasons if r.kind == "episode")
    assert (reason.uid, reason.match_kind, reason.episode_id) == (uid, "semantic", 150050)
    assert not hasattr(reason, "start_ms")
    assert f"{count} приятельницы" in index.calls[-1][0]
    assert index.calls[-1][1] == GROUPS and all(v.startswith("c:") for v in index.calls[-1][2])
    assert uid in result.trace["retrieval"]["bge_m3"]["selected_uids"]
    assert result.trace["indexes"]["bge_m3"] == "test-corpus"


def test_scene_binding_scope_and_semantic_wording(session):
    index = session.bge_index
    uid = "m:39492"
    scene = passage(uid, "subtitle", "Немцы сбросили двухтонную бомбу.", "subtitles/39492.ru.srt",
                    start_ms=100, end_ms=250, release="test-release", sha256="d" * 64,
                    manifest="subtitles/manifest.csv#L68", source="OpenSubtitles")
    index.rows = {"subtitles": [dict(scene, uid="c:10035"), dict(scene, uid="m:33531"), scene]}
    result = session.search("Хочу фильм, где защитников крепости бомбят с самолёта").response
    reasons = [r for h in result.hits for r in h.reasons if getattr(r, "retrieval", "") == "bge-m3"]
    assert len(reasons) == 1
    r = reasons[0]
    assert (r.uid, r.start_ms, r.end_ms, r.track_file, r.source, r.match_kind) == (
        uid, 100, 250, "subtitles/39492.ru.srt", "subtitles:OpenSubtitles", "semantic")


def test_dense_neighbours_do_not_replace_title_literal_quote_or_tone(session):
    index = session.bge_index
    index.calls.clear()
    assert session.search("Брат").response.hits[0].item.uid == "m:33531"
    for query in ("Ищу фильм с репликой «крокодил решает уравнения»", "найди цитату крокодил решает уравнения"):
        result = session.search(query)
        assert not result.response.hits and "Дословная реплика" in result.interpretation["strict"]
    session.search("Устал после работы")
    assert not index.calls


def test_weak_nearest_neighbour_cannot_enter_empty_search(session):
    index = session.bge_index
    index.rows = {"synopses": [passage("m:33531", "description", "Случайная строка.",
                                       "data/ivi_scrape/description/movie/33531.md", score=.44,
                                       url="https://www.ivi.ru/watch/33531")]}
    result = session.search("Хочу фильм, где шушпанды облучают прясники").response
    assert not result.trace["retrieval"]["bge_m3"]["groups"]["synopses"]["accepted_uids"]


@pytest.mark.parametrize("planned", [False, True])
def test_episode_question_uses_character_names_as_story_and_requires_episode(session, planned):
    index = session.bge_index
    uid = "c:11077"
    index.rows = {"episodes": [passage(uid, "episode", "В саду погибает студент.",
                                      "data/ivi_scrape/episodes/series/11077.md",
                                      url="https://www.ivi.ru/watch/11077", season="Сезон 1",
                                      episode="Серия 2", episode_id=197561)]}
    focus = "Фандорин узнаёт о самоубийстве наследника Кокорина"
    intent = SearchIntent("episode", focus) if planned else None
    query = f"Ищу сериал, эпизод где {focus}" if planned else f"В какой серии {focus}?"
    result = session.search(query, intent=intent).response
    query, groups, allowed = index.calls[-1]
    assert query.startswith("Фандорин") and groups == {"episodes": ("episode",)}
    assert all(value.startswith("c:") for value in allowed)
    assert [(h.item.uid, h.reasons[0].episode_id) for h in result.hits] == [(uid, 197561)]


def test_plot_followup_preserves_catalog_country_and_year(session):
    index = session.bge_index
    index.rows = {}
    result = session.search("А про похищение японского министра обороны в Париже?",
                            {"turns": ["Французские фильмы 2000 года"]}).response
    query, _, allowed = index.calls[-1]
    assert "японского министра" in query
    assert result.plan.constraints.countries_any == {"Франция"}
    assert result.plan.constraints.year_min == result.plan.constraints.year_max == 2000
    assert all(session.items[uid].country == "Франция" and session.items[uid].year_from == 2000 for uid in allowed)


def test_colliding_series_id_uses_its_bound_meta_slug(session, monkeypatch):
    uid = "c:19761"
    url = "https://www.ivi.ru/watch/odnoklassniki-byivshih-ne-byivaet"
    index = session.bge_index
    monkeypatch.setattr(index, "canonical_urls", {uid: url, "m:19761": "https://www.ivi.ru/watch/19761"})
    index.rows = {"episodes": [passage(uid, "episode", "На встрече выпускников он признаётся в любви.",
                                      "data/ivi_scrape/episodes/series/19761.md",
                                      url="https://www.ivi.ru/watch/19761", season="Сезон 1",
                                      episode="Серия 2", episode_id=595830)]}
    result = session.search("В какой серии Владимир Дудников на встрече выпускников признаётся Ольге?").response
    assert [(h.item.uid, h.item.url) for h in result.hits] == [(uid, url)]
    assert result.hits[0].reasons[0].url == url


def test_encoder_failure_preserves_lexical_plot_and_reports_degradation(session, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(session.bge_index, "search_groups", fail)
    result = session.search("Хочу фильм, где аристократ нанимает помощника").response
    assert "m:109726" in [h.item.uid for h in result.hits]
    assert result.trace["retrieval"]["bge_m3"]["status"] == "unavailable"
    assert any("Поиск по смыслу" in text for text in result.warnings)


def test_bare_title_mention_and_literal_quote_take_different_routes(session, tmp_path):
    subtitles = DATA_DIR.parent / "subtitles"
    shutil.copyfile(subtitles / "103329.ru.srt", tmp_path / "103329.ru.srt")
    path = tmp_path / "scenes.db"
    build_scene_index(subtitles / "manifest.csv", tmp_path, path)
    session.bge_index.rows = {}
    session.scene = SceneIndex(path)
    try:
        assert not session.search("Властелин колец").response.hits
        exact = session.search("Найди реплику «Властелин колец»").response.hits
        assert exact and all(h.item.uid == "m:103329" and h.reasons[0].match_kind == "exact" for h in exact)
        assert not session.search("В какой серии говорят «Властелин колец»?").response.hits
    finally:
        session.scene.close()
        session.scene = None


@pytest.mark.parametrize(("query", "topic", "country"), [
    ("Хочу милую корейскую дораму про врачей, только без мрачняка и чернухи.", "Врачи и медицина", "Южная Корея"),
    ("Российские сериалы про учителей", "Учителя и педагоги", "Россия"),
])
def test_short_profession_searches_whole_title_descriptions(session, query, topic, country):
    session.bge_index.rows = {}
    session.bge_index.calls.clear()
    response = session.search(query).response
    words, groups, eligible = session.bge_index.calls[-1]
    assert words == topic and groups == {"synopses": GROUPS["synopses"]}
    assert response.hits and all(hit.item.uid in eligible and country in hit.item.country
                                 and hit.item.kind == "series" for hit in response.hits)
    if country == "Южная Корея":
        uids = [hit.item.uid for hit in response.hits]
        assert "c:14910" in uids[:3] and "c:13707" in uids[:3]
        assert "c:22751" not in uids


def test_short_topic_can_use_corroborating_description_below_cosine_cutoff(session):
    session.bge_index.rows = {"synopses": [
        passage("c:14910", "description", "Врачи встретились в больнице.", "data/ivi_scrape/description/series/14910.md",
                url="https://www.ivi.ru/watch/vrachi-neotlozhki", score=.43),
        passage("c:22751", "description", "Он обратился к врачу.", "data/ivi_scrape/description/series/22751.md",
                url="https://www.ivi.ru/watch/u-moego-bossa-opredelennyie-vkusyi", score=.45),
    ]}
    result = session.search("Корейские сериалы про врачей").response
    accepted = result.trace["retrieval"]["bge_m3"]["groups"]["synopses"]["accepted"]
    assert [(row["uid"], row["rule"]) for row in accepted] == [("c:14910", "topic_text_support")]
    assert "c:22751" not in {hit.item.uid for hit in result.hits}
