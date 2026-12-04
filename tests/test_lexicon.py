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
