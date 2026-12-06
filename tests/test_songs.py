"""Поиск фильма по цитате из песни (T-0048).

Все песни здесь синтетические: тексты выдуманы для тестов (tests/fixtures/song_lyrics), хэши построены тем же
`songs_hash`, что и настоящий индекс. Реальных текстов песен в тестах нет.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ivi_agent import songs as songs_module
from ivi_agent import songs_hash
from ivi_agent.agent_loop import AgentLoop
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.planner.schema import SongLyric
from ivi_agent.planner.testing import ScriptedClient
from ivi_agent.planner.tools import ToolContext, Tools
from ivi_agent.songs import SongIndex, SongVectors, song_reason, split_song_query

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SAMPLE = FIXTURES / "film_songs.sample.jsonl"
META = FIXTURES / "film_songs.sample.meta.jsonl"
LYRICS = FIXTURES / "song_lyrics"
NO_LYRICS = FIXTURES / "no-such-lyrics-dir"
BRAT, BRAT2, ZHMURKI = "m:33531", "m:33560", "m:33509"

# Разные формулировки зрителя: (запрос, песня, фильм)
POSITIVE = [
    ("Ветер над Невой качает старые мосты", "syn-brat-veter", BRAT),
    ("ветер над невой качает старые мосты я иду домой", "syn-brat-veter", BRAT),
    ("не помню фильм, но там пелось «я иду домой и не боюсь своей судьбы»", "syn-brat-veter", BRAT),
    ("не помню фильм, но там пелось я иду домой и не боюсь своей судьбы", "syn-brat-veter", BRAT),
    ("в каком фильме играла песня серые дворы хранят чужие голоса", "syn-brat-veter", BRAT),
    ("что за фильм, где в конце поют самолёт уносит нас над облаками", "syn-brat2-proshchai", BRAT2),
    ("фильм про Данилу — песня про ветер над невой", "syn-brat-veter", BRAT),
    ("Прощай далекий берег мне туда не плыть", "syn-brat2-proshchai", BRAT2),
    ("прощай далёкий берег, о-о, мне туда не плыть — что за фильм?", "syn-brat2-proshchai", BRAT2),
    ("чужие небоскребы не умеют говорить", "syn-brat2-proshchai", BRAT2),
    ("песня «Рыжий кот»", "syn-zhmurki-kot", ZHMURKI),
    ("лунный свет рисует на стене узоры, из какого фильма песня", "syn-zhmurki-kot", ZHMURKI),
    ("ВЕТЕР НАД НЕВОЙ КАЧАЕТ СТАРЫЕ МОСТЫ!!!", "syn-brat-veter", BRAT),
    ("серые дворы хранят чужие голоса где то за рекой горит последняя звезда", "syn-brat-veter", BRAT),
    ("где по старой крыше барабанит дождик", "syn-brat2-proshchai", BRAT2),
    ("никому не скажет кот о чем хохочет", "syn-zhmurki-kot", ZHMURKI),
    ("там пели что-то типа утром снова спит и видит сны о море", "syn-zhmurki-kot", ZHMURKI),
    ("песня из фильма: ветер над рекой качает старые мосты", "syn-brat-veter", BRAT),
    ("самолет уносит нас над облаками в дом", "syn-brat2-proshchai", BRAT2),
    ("в каком фильме поют рыжий кот", "syn-zhmurki-kot", ZHMURKI),
    ("рыжий кот гуляет по корнизу ночью", "syn-zhmurki-kot", ZHMURKI),
]

# Без кавычек, пунктуации, с другим регистром, ё/е и лишними словами вокруг цитаты.
PLAIN = [
    ("ветер над невой качает старые мосты я иду домой", "syn-brat-veter"),
    ("не помню фильм но там пелось я иду домой и не боюсь своей судьбы", "syn-brat-veter"),
    ("в каком фильме пели серые дворы хранят чужие голоса", "syn-brat-veter"),
    ("что за фильм где в конце поют самолет уносит нас над облаками", "syn-brat2-proshchai"),
    ("фильм про данилу песня про ветер над невой", "syn-brat-veter"),
    ("прощай далекий берег о о мне туда не плыть что за фильм", "syn-brat2-proshchai"),
    ("рыжий кот гуляет по корнизу ночью", "syn-zhmurki-kot"),
    ("лунный свет рисует на стене узоры из какого фильма песня", "syn-zhmurki-kot"),
    ("серые дворы хранят чужие голоса где то за рекой горит последняя звезда", "syn-brat-veter"),
    ("там пели что то типа утром снова спит и видит сны о море", "syn-zhmurki-kot"),
    ("ветер над рекой качает старые мосты", "syn-brat-veter"),
    ("чужие небоскрёбы не умеют говорить", "syn-brat2-proshchai"),
    ("НИКОМУ НЕ СКАЖЕТ КОТ О ЧЕМ ХОХОЧЕТ", "syn-zhmurki-kot"),
    ("кажется там была песня где по старой крыше барабанит дождь", "syn-brat2-proshchai"),
    ("помню только слова горит последняя звезда где то за рекой", "syn-brat-veter"),
    ("мне туда не плыть чужие небоскребы", "syn-brat2-proshchai"),
    ("вроде так пели самолет уносит нас над облаками в дом а что за кино", "syn-brat2-proshchai"),
    ("утром снова спит и видит сны про море", "syn-zhmurki-kot"),
    ("песня лунный свет рисует узоры на стене", "syn-zhmurki-kot"),
    ("ветер над невой", "syn-brat-veter"),
    ("а помнишь там играло серые дворы хранят чужие голоса", "syn-brat-veter"),
    ("какой то фильм девяностых и там поют прощай далекий берег", "syn-brat2-proshchai"),
]

# Обычные запросы каталога и реплики из диалогов: песенный поиск не должен их перехватывать.
NEGATIVE = [
    "хочу комедию про любовь",
    "фильм про рыжего кота",
    "что посмотреть вечером с семьёй",
    "Брат",
    "фильмы про войну после 2000 года",
    "триллер про ограбление банка",
    "сериал про врачей",
    "не брат ты мне",
    "в каком фильме говорят я иду домой",
    "фильм где герой летит на самолёте домой",
    "что-нибудь уютное на вечер",
    "мультфильм про кота и луну",
    "драмы про море и старый дом",
    "боевик с Сергеем Бодровым",
    "фильм про Данилу",
    "кино про мосты Петербурга",
    "комедия про собаку",
    "фильмы 90-х про бандитов",
    "песни Цоя",
    "фильм про музыкантов",
    "ночью в городе идёт дождь",
    "советские комедии",
    "фильмы с рейтингом выше 8",
    "что-то лёгкое на вечер после работы",
    "сериал про любовь и предательство",
    "детектив в старом доме",
    "кот в сапогах",
    "фильм про море и рыбаков",
    "кино про звёзды и космос",
    "история о мальчике и его собаке",
    "хочу посмотреть про бандитов в Петербурге",
    "я иду домой",
]


@pytest.fixture(scope="module")
def catalogue():
    from ivi_agent.data import load_catalog

    return load_catalog()


@pytest.fixture(scope="module")
def hashed(catalogue):
    return SongIndex.load(SAMPLE, catalogue, lyrics_dir=NO_LYRICS, vectors_path=FIXTURES / "absent.npz")


@pytest.fixture(scope="module")
def full_text(catalogue):
    return SongIndex.load(SAMPLE, catalogue, lyrics_dir=LYRICS, vectors_path=FIXTURES / "absent.npz")


@pytest.fixture
def session(planner_session, hashed, monkeypatch):
    monkeypatch.setattr(planner_session, "songs", hashed)
    return planner_session


def test_fixture_hashes_match_the_shared_hash_module():
    """Фикстура собрана из синтетических текстов тем же алгоритмом, что и настоящий индекс."""
    rows = {row["id"]: row for row in map(json.loads, SAMPLE.read_text(encoding="utf-8").splitlines())}
    assert {row["id"] for row in map(json.loads, META.read_text(encoding="utf-8").splitlines())} == set(rows)
    for path in LYRICS.glob("*.txt"):
        tokens = songs_hash.normalize(path.read_text(encoding="utf-8"))
        bigrams, trigrams = songs_hash.shingles(tokens)
        row = rows[path.stem]
        assert (row["bigrams"], row["trigrams"], row["n_tokens"]) == (bigrams, trigrams, len(tokens))
        assert row["hash_algo"] == songs_hash.HASH_ALGO
        assert "текст выдуман" in row["note"]


def test_index_loads_catalogue_songs_and_explains_skipped_rows(hashed):
    assert hashed.status == "ok" and len(hashed.songs) == 3
    assert ("syn-missing-film", "uid_not_in_catalog") in hashed.skipped
    health = hashed.health()
    assert health["with_lyrics_index"] == 3 and health["with_full_text"] == 0 and health["vectors"] == 0


def test_missing_index_is_a_normal_state(tmp_path, catalogue):
    index = SongIndex.load(tmp_path / "absent.jsonl", catalogue)
    assert index.status == "missing" and not index
    assert index.search("я иду домой и не боюсь своей судьбы").status == "none"


def test_rows_with_other_hash_algorithm_keep_only_titles(tmp_path, catalogue):
    row = json.loads(SAMPLE.read_text(encoding="utf-8").splitlines()[0])
    row["hash_algo"] = "md5:other"
    path = tmp_path / "songs.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n" + "{битая строка\n", encoding="utf-8")
    index = SongIndex.load(path, catalogue, lyrics_dir=NO_LYRICS)
    assert ("syn-brat-veter", "hash_algo_mismatch") in index.skipped and ("line:2", "invalid_row") in index.skipped
    assert index.search("я иду домой и не боюсь своей судьбы").status == "none"
    assert index.search("песня «Ветер над Невой»").matches[0].kind == "title"


def test_without_hash_module_only_titles_are_searched(monkeypatch, catalogue):
    monkeypatch.setattr(songs_module, "songs_hash", None)
    index = SongIndex.load(SAMPLE, catalogue, lyrics_dir=NO_LYRICS)
    assert index.search("я иду домой и не боюсь своей судьбы").status == "none"
    assert index.search("песня «Рыжий кот»").matches[0].song.uid == ZHMURKI


def test_empty_hashes_of_the_real_index_are_skipped(tmp_path, catalogue):
    row = json.loads(SAMPLE.read_text(encoding="utf-8").splitlines()[0])
    row.update(bigrams=[], trigrams=[], n_tokens=0)
    path = tmp_path / "songs.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    index = SongIndex.load(path, catalogue, lyrics_dir=NO_LYRICS)
    assert not index.songs[0].searchable
    assert index.search("я иду домой и не боюсь своей судьбы").status == "none"


@pytest.mark.parametrize(("query", "fragment", "cue"), [
    ("не помню фильм, но там пелось «серые дворы хранят»", "серые дворы хранят", True),
    ("не помню фильм, но там пелось серые дворы хранят", "серые дворы хранят", True),
    ("в каком фильме играла песня серые дворы хранят", "серые дворы хранят", True),
    ("что за фильм, где в конце поют серые дворы хранят", "серые дворы хранят", True),
    ("фильм про Данилу — песня про серые дворы", "серые дворы", True),
    ("серые дворы хранят — что за фильм?", "серые дворы хранят", False),
    ("серые дворы хранят, но не старше 2000 года", "серые дворы хранят", False),
    ("там пели что-то типа серые дворы хранят", "серые дворы хранят", True),
])
def test_quote_is_separated_from_the_conversational_frame(query, fragment, cue):
    parsed = split_song_query(query)
    assert (parsed.fragment, parsed.cue) == (fragment, cue)


def test_filter_tail_stays_outside_the_quote():
    parsed = split_song_query("серые дворы хранят, но не старше 2000 года")
    assert "2000" in parsed.rest and "2000" not in parsed.fragment


@pytest.mark.parametrize(("query", "song_id", "uid"), POSITIVE)
def test_song_quotes_in_hash_mode(hashed, query, song_id, uid):
    result = hashed.search(query)
    assert result.status == "match", result.trace()
    assert (result.matches[0].song.id, result.matches[0].song.uid) == (song_id, uid)
    assert not result.matches[0].line  # читаемого текста в хэш-индексе нет


@pytest.mark.parametrize(("query", "song_id", "uid"), POSITIVE)
def test_song_quotes_in_full_text_mode(full_text, query, song_id, uid):
    result = full_text.search(query)
    assert result.status == "match", result.trace()
    assert result.matches[0].song.id == song_id


@pytest.mark.parametrize("query", NEGATIVE)
@pytest.mark.parametrize("mode", ["hashed", "full_text"])
def test_catalogue_requests_and_dialogue_are_not_songs(query, mode, request):
    index = request.getfixturevalue(mode)
    assert index.search(query).status == "none", index.search(query).trace()


def test_full_text_tolerates_misheard_words_and_shows_the_line(full_text, hashed):
    query = "рыжий кот гуляет по корнизу ночью"
    full = full_text.search(query).matches[0]
    assert full.method == "lyrics" and full.covered == 6
    assert full.line == "Рыжий кот гуляет по карнизу ночью"
    assert hashed.search(query).matches[0].covered < full.covered


def test_short_or_partial_quotes_are_weak_and_do_not_take_over(hashed):
    assert hashed.search("песня там пели: кот гуляет").status == "none"
    assert hashed.search("кот гуляет").status == "none"
    weak = hashed.search("иду домой и не боюсь судьбы")
    assert weak.status == "weak" and weak.matches[0].song.id == "syn-brat-veter"


@pytest.mark.parametrize("mode", ["hashed", "full_text"])
def test_precision_and_recall_on_plain_quotes_and_catalogue_requests(mode, request, capsys):
    """Отчёт качества на синтетических песнях: перехват запроса (status=match)."""
    index = request.getfixturevalue(mode)
    found = [index.search(query) for query, _ in PLAIN]
    true_positive = sum(result.status == "match" and result.matches[0].song.id == song
                        for result, (_, song) in zip(found, PLAIN))
    false_positive = sum(index.search(query).status == "match" for query in NEGATIVE)
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / len(PLAIN)
    with capsys.disabled():
        print(f"\n[{mode}] positives={len(PLAIN)} negatives={len(NEGATIVE)} "
              f"tp={true_positive} fp={false_positive} precision={precision:.3f} recall={recall:.3f}")
    assert len(PLAIN) >= 20 and len(NEGATIVE) >= 30
    assert precision == 1.0 and recall == 1.0


def test_rest_of_a_plain_query_keeps_only_the_frame(hashed):
    result = hashed.search("а помнишь там играло серые дворы хранят чужие голоса снят до 2000 года")
    assert result.status == "match" and "2000" in result.rest and "дворы" not in result.rest


def test_reason_names_song_artist_quote_scene_and_source(hashed, full_text):
    match = hashed.search("не помню фильм, но там пелось я иду домой и не боюсь своей судьбы").matches[0]
    reason = song_reason(match)
    assert reason.kind == "song" and reason.source == "song:syn-brat-veter"
    assert reason.url == "https://example.org/synthetic/veter"
    assert reason.text == ("Песня «Ветер над Невой» (Вымышленный ансамбль) — совпала ваша цитата "
                           "«я иду домой и не боюсь своей судьбы»; звучит в фильме: Данила идёт по набережной.")
    line = song_reason(full_text.search("я иду домой и не боюсь своей судьбы").matches[0])
    assert line.matched_line == "Я иду домой и не боюсь своей судьбы" and "совпала строка" in line.text


def test_unverified_song_carries_a_caveat(hashed):
    reason = song_reason(hashed.search("никому не скажет кот о чем хохочет").matches[0])
    assert reason.verified is False and "не подтверждена" in reason.text and reason.url is None


# ------------------------------------------------------------------ сквозной поиск
def test_session_returns_the_film_card_with_a_song_reason(session):
    result = session.search("не помню фильм, но там пелось «я иду домой и не боюсь своей судьбы»")
    hits = result.response.hits
    assert result.status == "ok" and [hit.item.uid for hit in hits] == [BRAT]
    assert hits[0].reasons[0].kind == "song" and hits[0].reasons[0].source == "song:syn-brat-veter"
    assert result.response.message == "Песня «Ветер над Невой» звучит в фильме «Брат»."
    assert result.response.trace["strategy"] == "song"
    assert "Песня · я иду домой и не боюсь своей судьбы" in result.interpretation["preferences"]


def test_session_applies_catalogue_conditions_and_reports_an_honest_empty_result(session):
    result = session.search("ветер над невой качает старые мосты, только после 2000 года")
    assert result.status == "no_results" and not result.response.hits
    assert result.response.message == ("Песня «Ветер над Невой» звучит в фильме «Брат» (1997), "
                                       "но этот фильм не подходит под условия запроса.")
    assert result.response.trace["why_empty"] == "song_filtered_out"
    kept = session.search("чужие небоскребы не умеют говорить, но не старше 2000 года")
    assert [hit.item.uid for hit in kept.response.hits] == [BRAT2]


def test_follow_up_condition_keeps_the_song_turn(session):
    first = session.search("самолет уносит нас над облаками в дом")
    assert [hit.item.uid for hit in first.response.hits] == [BRAT2]
    refined = session.search("только до 1999 года", {**first.context, "refine": True})
    assert refined.response.trace["strategy"] == "song" and not refined.response.hits
    assert refined.response.trace["why_empty"] == "song_filtered_out"


def test_weak_song_is_one_source_of_the_regular_selection(session):
    result = session.search("иду домой и не боюсь судьбы")
    assert result.response.trace.get("strategy") != "song"
    assert result.response.trace["song"]["mode"] == "weak_source"
    brat = next(hit for hit in result.response.hits if hit.item.uid == BRAT)
    assert brat.reasons[0].kind == "song" and "fusion.song_weak" in brat.score_parts


def test_weak_song_already_returned_by_the_planner_is_not_counted_twice(session):
    found = session.songs.search("иду домой и не боюсь судьбы")
    assert found.status == "weak"
    first = session.search("иду домой и не боюсь судьбы")
    before = [(hit.item.uid, len(hit.reasons), dict(hit.score_parts)) for hit in first.response.hits]
    session._add_weak_song(first, found)
    assert [(hit.item.uid, len(hit.reasons), dict(hit.score_parts)) for hit in first.response.hits] == before


@pytest.mark.parametrize("query", ["Брат", "не брат ты мне", "хочу комедию про любовь", "фильм про рыжего кота"])
def test_session_keeps_catalogue_and_subtitle_routes(session, query):
    result = session.search(query)
    assert result.response.trace.get("strategy") != "song"
    assert not any(reason.kind == "song" for hit in result.response.hits for reason in hit.reasons)


def test_session_without_songs_behaves_as_before(planner_session, monkeypatch):
    monkeypatch.setattr(planner_session, "songs", SongIndex(status="missing"))
    assert planner_session.song_search("ветер над невой качает старые мосты") is None


def test_agent_loop_routes_a_song_without_calling_the_model(session):
    class Unused:
        model, provider = "unused", "test"

        def complete(self, *args, **kwargs):
            raise AssertionError("модель не нужна для узнанной песни")

    result = AgentLoop(Unused()).run(session, "в каком фильме играла песня серые дворы хранят чужие голоса", None)
    assert result.response.trace["agent"]["route"] == "song"
    assert [hit.item.uid for hit in result.response.hits] == [BRAT]
    local = AgentLoop().run(session, "прощай далёкий берег, о-о, мне туда не плыть — что за фильм?", None)
    assert [hit.item.uid for hit in local.response.hits] == [BRAT2]


# ------------------------------------------------------------------ планировщик
def _step(*calls):
    numbered = [{"id": f"c{i}", **call} for i, call in enumerate(calls, 1)]
    return json.dumps({"action": "new_search", "calls": numbered, "done": True, "clarification": "", "note": ""},
                      ensure_ascii=False)


def test_planner_song_tool_finds_the_film(session):
    query = "не помню фильм, но там пели серые дворы хранят чужие голоса"
    client = ScriptedClient([_step({"tool": "song_lyric", "source": "серые дворы хранят чужие голоса",
                                    "quote": "серые дворы хранят чужие голоса"})])
    result = PlannerRouter(session, client=client, mode="on").search(query, None, None)
    hits = result.response.hits
    assert hits and hits[0].item.uid == BRAT and hits[0].reasons[0].kind == "song"
    assert result.response.message == "Песня «Ветер над Невой» звучит в фильме «Брат»."
    assert "Песня · серые дворы хранят чужие голоса" in result.interpretation["preferences"]


def test_planner_song_tool_respects_hard_filters_and_rejects_invented_quotes(session):
    query = "в каком фильме пели серые дворы хранят чужие голоса, только после 2000 года"
    client = ScriptedClient([_step(
        {"tool": "song_lyric", "source": "серые дворы хранят чужие голоса", "quote": "серые дворы хранят чужие голоса"},
        {"tool": "catalog_filter", "source": "после 2000 года", "required": True, "kinds": [], "age_max": None,
         "max_minutes": None, "year_min": 2001},
    )])
    result = PlannerRouter(session, client=client, mode="on").search(query, None, None)
    assert not result.response.hits
    tools = Tools(session)
    missing = tools.run(SongLyric(id="c1", source="x", quote="совсем другие слова без песни"), ToolContext("q"))
    assert missing.status == "not_found" and not missing.uids


def test_planner_song_tool_reports_an_unavailable_index(planner_session, monkeypatch):
    monkeypatch.setattr(planner_session, "songs", SongIndex(status="missing"))
    result = Tools(planner_session).run(SongLyric(id="c1", source="x", quote="серые дворы"), ToolContext("q"))
    assert result.status == "unavailable"


# ------------------------------------------------------------------ векторы
class FakeEncoder:
    """Кодировщик без модели: заранее заданные векторы для текстов."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def encode_query(self, text):
        self.calls.append(text)
        return self.table.get(text, _unit(99))


def _unit(seed, noise=0.0, base=None):
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=songs_module.VECTOR_DIM) if base is None else base + noise * rng.normal(size=base.size)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


@pytest.fixture
def with_vectors(tmp_path, catalogue):
    lines = {"syn-brat-veter": _unit(1), "syn-brat2-proshchai": _unit(2), "syn-zhmurki-kot": _unit(3)}
    path = tmp_path / "songs.vectors.npz"
    np.savez_compressed(path, song_ids=np.array(list(lines)), kinds=np.array(["line"] * 3),
                        vectors=np.stack(list(lines.values())).astype(np.float16), model=np.array("synthetic"),
                        hash_algo=np.array(songs_hash.HASH_ALGO))
    index = SongIndex.load(SAMPLE, catalogue, lyrics_dir=NO_LYRICS, vectors_path=path)
    return index, lines


def test_vectors_find_a_paraphrased_song_only_with_a_song_cue(with_vectors):
    index, lines = with_vectors
    paraphrase = "песня про то как над рекой ветер раскачивает мосты"
    close = _unit(7, 0.012, lines["syn-brat-veter"])
    encoder = FakeEncoder({"то как над рекой ветер раскачивает мосты": close})
    assert index.search(paraphrase).status == "none"
    result = index.search(paraphrase, encoder=encoder)
    assert result.status == "match" and result.matches[0].method == "vector"
    assert result.matches[0].song.id == "syn-brat-veter"
    # Обычный запрос каталога без признака песни и без хэш-совпадений модель не вызывает.
    assert index.search("кино про мосты Петербурга и ветер", encoder=encoder).status == "none"
    assert encoder.calls == ["то как над рекой ветер раскачивает мосты"]


def test_vectors_reject_low_similarity_and_close_competitors(with_vectors):
    index, lines = with_vectors
    far = FakeEncoder({})
    assert index.search("песня про то как над рекой ветер раскачивает мосты", encoder=far).status == "none"
    mixed = lines["syn-brat-veter"] + lines["syn-brat2-proshchai"]
    tie = FakeEncoder({"то как над рекой ветер раскачивает мосты": mixed / np.linalg.norm(mixed)})
    assert index.search("песня про то как над рекой ветер раскачивает мосты", encoder=tie).status == "none"


def test_vectors_with_a_wrong_shape_are_ignored(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, song_ids=np.array(["syn-brat-veter"]), vectors=np.zeros((1, 3), dtype=np.float16))
    assert SongVectors.load(path, {"syn-brat-veter"}) is None


def test_markdown_lyrics_skip_the_header_and_keep_the_source(tmp_path, catalogue):
    directory = tmp_path / "song_lyrics"
    directory.mkdir()
    body = (LYRICS / "syn-zhmurki-kot.txt").read_text(encoding="utf-8")
    (directory / "syn-zhmurki-kot.md").write_text(
        "# Рыжий кот\nИсполнитель: Придуманный исполнитель\nФильм: Жмурки\n"
        "Источник: https://example.org/synthetic/kot\n---\n" + body, encoding="utf-8")
    index = SongIndex.load(SAMPLE, catalogue, lyrics_dir=directory, vectors_path=FIXTURES / "absent.npz")
    song = next(song for song in index.songs if song.id == "syn-zhmurki-kot")
    assert song.lyrics[0] == "Рыжий кот гуляет по карнизу ночью" and "Исполнитель" not in " ".join(song.lyrics)
    reason = song_reason(index.search("лунный свет рисует на стене узоры").matches[0])
    assert reason.matched_line == "Лунный свет рисует на стене узоры"
    assert reason.lyrics_source == "https://example.org/synthetic/kot"
    # Служебная шапка не участвует в поиске.
    assert index.search("исполнитель придуманный исполнитель фильм жмурки").status == "none"
