import sqlite3
from pathlib import Path

import pytest

from ivi_agent import lexicon as L
from ivi_agent.text import stems

DB = Path(__file__).resolve().parent.parent / "data" / "ivi.db"


def ids(q):
    return L.concept_ids_in_query(q)


def test_size():
    assert 120 <= len(L.CONCEPTS) <= 220


def test_it_query():
    assert "it" in ids("комедия про айтишников")
    assert "comedy_mood" in ids("комедия про айтишников")
    assert "it" in ids("хочу фильм про хакеров и программистов")


def test_aviation_query():
    assert "aviation" in ids("бои на истребителях")
    assert "aviation" in ids("про лётчиков")
    assert "aviation" in ids("воздушные бои")


def test_misc_queries():
    assert "war" in ids("про войну")
    assert "horror_mood" in ids("что-нибудь страшное и жуткое")
    assert "family_viewing" in ids("семейный просмотр с детьми")
    assert "nineties" in ids("бандиты в 90-е")
    assert "submarine" in ids("фильм про подводную лодку")
    assert "zombies" in ids("зомби апокалипсис")
    assert "reincarnation" in ids("попаданцы в другой мир")
    assert "comedy_mood" in ids("хочу поржать под настроение")


def test_negation():
    assert "war" not in ids("мелодрама без войны")
    assert "war" in L.negated_concept_ids_in_query("мелодрама без войны")
    assert "love" in ids("мелодрама без войны, про любовь")


def test_find_concepts_synopsis():
    t = "Молодой программист и хакер взламывает систему крупной корпорации."
    found = dict(L.find_concepts(t))
    assert "it" in found
    t2 = "Лётчик-истребитель сбивает вражеские самолеты в воздушных боях."
    assert "aviation" in dict(L.find_concepts(t2))
    ev = dict(L.find_concepts("Они плывут на подводной лодке."))["submarine"]
    assert "лодк" in ev


def test_no_false_positives():
    assert "hockey" not in dict(L.find_concepts("Леди отправляется в путешествие"))
    assert "horses" not in dict(L.find_concepts("Коннор приезжает в город"))
    assert "dogs" not in dict(L.find_concepts("Они поют песни"))


@pytest.mark.parametrize("synopsis", [
    "Он нанял помощника.",
    "Он нанял темнокожего помощника.",
    "Темноволосая девушка в тёмных очках зашла в комнату.",
    "В тёмной комнате включили свет.",
    "Стену красят в тёмные тона.",
    "С наступлением темноты фонари зажигаются.",
])
def test_appearance_color_and_lighting_do_not_imply_dark_mood(synopsis):
    assert "dark_mood" not in dict(L.find_concepts(synopsis))


@pytest.mark.parametrize("synopsis,evidence", [
    ("У истории мрачная атмосфера.", "мрачная"),
    ("История с тёмной атмосферой.", "темной атмосферой"),
    ("Эта история в жанре тёмного фэнтези.", "темного фэнтези"),
    ("Темнокожий герой попадает в мир с тёмной атмосферой.", "темной атмосферой"),
])
def test_dark_mood_keeps_explicit_tonal_evidence(synopsis, evidence):
    assert dict(L.find_concepts(synopsis))["dark_mood"] == evidence


def test_expand_query():
    e = L.expand_query(stems("комедия про айтишников"))
    assert e["айтишник"] == 1.0
    assert e.get("программист", 0) > 0
    assert e["программист"] < 1.0
    assert L.expand_query([]) == {}


def test_concept_integrity():
    for cid, c in L.CONCEPTS.items():
        assert c.id == cid and c.name
        assert c.triggers, cid
        assert c.syn, cid
        assert 0 < c.weight <= 1.0
        assert L.concept_stems(cid) is not None


@pytest.mark.skipif(not DB.exists(), reason="нет data/ivi.db")
def test_corpus_coverage():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = [r[0] or "" for r in con.execute("SELECT synopsis FROM movie UNION ALL SELECT synopsis FROM compilation")]
    cnt = L.coverage(rows)
    empty = [c for c, n in cnt.items() if n == 0]
    assert not empty, f"понятия без попаданий: {empty}"
    weak = [c for c, n in cnt.items() if n < 3]
    assert len(weak) <= 5, weak
    assert sum(1 for n in cnt.values() if n >= 10) >= 100


# ---------------------------------------------------------------- EN -> RU
def test_translate_genres_and_stopwords():
    words, notes = L.translate_en("horror movies from the 90s".split())
    assert words == ["ужасы", "фильмы", "из", "90-х"] and notes
    words, _ = L.translate_en("romantic comedy set in paris".split())
    assert words == ["романтическая", "комедия", "париж"]
    words, _ = L.translate_en("something about time travel".split())
    assert words[-3:] == ["путешествия", "во", "времени"]
    assert "something" not in words


def test_translate_keeps_unknown_latin_and_russian():
    words, _ = L.translate_en(["tom", "cruise", "комедии", "marvel"])
    assert words == ["tom", "cruise", "комедии", "marvel"]


def test_translate_phrases_and_decades():
    assert L.translate_en("science fiction".split())[0] == ["фантастика"]
    assert L.translate_en(["2000s"])[0] == ["2000-х"]
    assert L.translate_en(["1980s"])[0] == ["1980-х"]
    assert L.translate_en("new year".split())[0] == ["новый", "год"]
    assert L.translate_en("true crime".split())[0] == ["тру-крайм"]
    assert L.is_en_word("horror") and not L.is_en_word("ужасы") and not L.is_en_word("90s")


def test_en_time_travel_hits_concept():
    words, _ = L.translate_en("time travel".split())
    assert "time_travel" in ids(" ".join(words))
