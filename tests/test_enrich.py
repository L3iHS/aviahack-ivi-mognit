import json
import shutil
from pathlib import Path

import pytest

from ivi_agent import enrich as E
from ivi_agent import enrich_external as X
from ivi_agent.data import load_catalog
from ivi_agent.text import normalize
from ivi_agent.types import Item

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def items():
    return load_catalog(str(ROOT / "data" / "ivi.db"))


@pytest.fixture(scope="module")
def enr(items):
    return E.build_enrichment(items)


def mk(**kw):
    d = dict(uid="m:1", id=1, kind="movie", title="Тестовый фильм", synopsis="Описание.", year_from=2001,
             year_to=2001, genres=(), tags=(), categories=(), age=16, country=None, rating=None,
             poster=None, url="https://www.ivi.ru/watch/1")
    d.update(kw)
    return Item(**d)


def test_covers_all_and_deterministic(items, enr):
    assert set(enr) == {i.uid for i in items}
    again = E.build_enrichment(items)
    assert all(E._to_json(enr[u]) == E._to_json(again[u]) for u in enr)


def test_committed_cache_matches_rebuild(enr):
    loaded = E.load_enrichment(str(ROOT / "data" / "enriched.jsonl"))
    assert set(loaded) == set(enr)
    for u in enr:
        assert loaded[u].concepts == enr[u].concepts and loaded[u].extras == enr[u].extras
        assert [s["source_id"] for s in loaded[u].sources] == [s["source_id"] for s in enr[u].sources]
    assert all(s["how"] for s in loaded["m:60551"].sources)


def test_sources_have_item_url(items, enr):
    for it in items[:300]:
        e = enr[it.uid]
        assert e.sources[0]["source_id"] == "catalog:card" and e.sources[0]["url"] == it.url
        assert all(s["url"] == it.url for s in e.sources)


def test_concept_evidence_is_quote_from_synopsis(items, enr):
    n = 0
    for it in items:
        for cid, frag in enr[it.uid].concepts.items():
            body = frag.strip("…")
            assert normalize(body) in normalize(it.synopsis), (it.uid, cid, frag)
            n += 1
    assert n > 10000


def test_concept_found_without_genre_example(enr):
    # Чкалов: жанры Драмы/Исторические, но сюжет про лётчика
    assert "aviation" in enr["c:13078"].concepts
    assert "лётчик" in enr["c:13078"].concepts["aviation"]


def test_franchise_and_same_title(enr):
    rel = enr["m:137070"].extras["related"]
    assert any(r.startswith("franchise|m:184614") for r in rel)
    assert enr["m:137070"].extras["sequel_number"] == "2"
    assert enr["m:60551"].extras["related"] == ["same_title_other_kind|c:10114|Сердце ангела (2015, сериал)"]
    assert enr["c:10114"].extras["related"][0].startswith("same_title_other_kind|m:60551")


def test_parse_title():
    assert E.parse_title("Джон Уик 2")[:2] == ("джон уик", 2)
    assert E.parse_title("Ещё 17")[1] is None
    assert E.parse_title("Школа 2017")[1] is None
    assert E.parse_title("Рэмбо IV")[:2] == ("рэмбо", 4)
    assert E.parse_title("Белка и Стрелка: Тайны")[2] == "белка и стрелка"


def test_decade_era():
    assert E.decade_era(1995)[0] == "1990-е"
    assert E.decade_era(None) == ("", "")
    assert "новинка" in E.decade_era(2026)[1]


def test_format_does_not_invent_episodes(enr):
    for e in enr.values():
        f = e.extras["format"]
        assert "серий" not in f.replace("короткие серии", "")
    assert enr["m:137070"].extras["format"] == "полнометражный фильм"


def test_quality_flags():
    assert E.quality_flags(mk(synopsis="")) == ["no_synopsis"]
    assert "synopsis_truncated" in E.quality_flags(mk(synopsis="Он идёт домой и по дороге встречает" * 3 + "…"))
    assert "synopsis_truncated" in E.quality_flags(mk(synopsis="Он идёт домой и по дороге встречает" * 3))
    assert E.quality_flags(mk(synopsis="Он идёт домой и по дороге встречает друга и всё. " * 3,
                              country="Россия", genres=("Драмы",))) == []


def test_missing_fields_constant():
    assert {"actors", "director", "duration", "episodes"} <= set(E.MISSING_FIELDS)


def test_moods_rules():
    cozy = mk(genres=("Семейные", "Комедии"), age=6)
    m, r = E.moods(cozy, {})
    assert "уютное" in m and "mood.cozy" in r
    crime = mk(genres=("Мелодрамы", "Криминал"))
    assert "уютное" not in E.moods(crime, {})[0]
    assert "напряжённое" in E.moods(crime, {})[0]
    assert "уютное" not in E.moods(mk(genres=("Комедии",)), {"murder": "x"})[0]


def test_audience():
    a, r = E.audience(mk(genres=("Сказки",), tags=("Для детей",), age=0), {})
    assert "детям" in a and "audience.kids" in r
    a, _ = E.audience(mk(age=18, genres=("Драмы",)), {})
    assert "только взрослым (18+)" in a


def test_coverage_stats(enr):
    st = E.coverage_stats(enr)
    assert st["n"] == 5000 and st["flags"]["no_synopsis"] == 2


# ------------------------------------------------------------- внешний коннектор
def _cache_with_fixture(tmp_path, source_id="wikidata"):
    rec = json.loads((FIX / "external_cache_synthetic.json").read_text(encoding="utf-8"))
    rec["source_id"] = source_id
    p = tmp_path / f"{source_id}__{X.cache_key('Тестовый фильм', 2001)}.json"
    p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return str(tmp_path)


def test_match_confidence():
    assert X.match_confidence("Тестовый фильм", 2001, "Тестовый фильм", 2001) > 0.9
    assert X.match_confidence("Тестовый фильм", 2001, "Тестовый фильм", 1950) < X.MIN_CONFIDENCE
    assert X.match_confidence("Тестовый фильм", 2001, "Совсем другое", 2001) == 0.25 or \
        X.match_confidence("Тестовый фильм", 2001, "Совсем другое", 2001) < X.MIN_CONFIDENCE
    assert X.match_confidence("Брат", 1997, "Брат (фильм)", 1997) >= 0.9


def test_offline_reads_only_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(X.ENV_FLAG, "1")
    src = X.WikidataSource(cache_dir=str(tmp_path), offline=True)
    called = []
    monkeypatch.setattr(X.WikidataSource, "_fetch_remote", lambda s, t, y: called.append(1) or [])
    assert src.lookup("Нет в кэше", 1999) is None and not called


def test_network_disabled_without_env(tmp_path, monkeypatch):
    monkeypatch.delenv(X.ENV_FLAG, raising=False)
    src = X.WikidataSource(cache_dir=str(tmp_path), offline=False)
    monkeypatch.setattr(X.WikidataSource, "_fetch_remote", lambda s, t, y: pytest.fail("network"))
    assert src.lookup("Тест", 2000) is None


def test_fetch_writes_cache_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv(X.ENV_FLAG, "1")
    monkeypatch.setattr(X.WikidataSource, "_fetch_remote", lambda s, t, y: [
        {"title": t, "year": y, "url": "https://example.invalid/s", "description": "", "genres": ["g"],
         "directors": [], "cast": [], "keywords": []}])
    src = X.WikidataSource(cache_dir=str(tmp_path), offline=False)
    rec = src.lookup("Тестовый фильм", 2001)
    assert rec["status"] == "ok" and src.cache_path("Тестовый фильм", 2001).exists()
    monkeypatch.setattr(X.WikidataSource, "_fetch_remote", lambda s, t, y: pytest.fail("second call must hit cache"))
    assert src.lookup("Тестовый фильм", 2001)["candidates"][0]["genres"] == ["g"]


def test_apply_external_from_fixture(tmp_path):
    d = _cache_with_fixture(tmp_path)
    it = mk()
    base = E.ItemEnrichment(it.uid)
    base.sources.append({"source_id": "catalog:card", "url": it.url, "confidence": "high"})
    out = X.apply_external(base, it, [X.WikidataSource(cache_dir=d, offline=True)])
    assert out.extras["ext_directors"] == ["Вымышленный Режиссёр"]
    assert out.extras["ext_cast"][0].startswith("Вымышленный")
    ext = out.sources[-1]
    assert ext["source_id"] == "external:wikidata" and ext["url"].startswith("https://example.invalid/")
    assert ext["confidence"] > 0.9


def test_apply_external_rejects_low_confidence(tmp_path):
    d = _cache_with_fixture(tmp_path)
    it = mk(year_from=1950, year_to=1950)   # кэш под другой ключ -> промах
    out = X.apply_external(E.ItemEnrichment(it.uid), it, [X.WikidataSource(cache_dir=d, offline=True)])
    assert not out.extras and not out.sources


def test_baseline_has_no_external(enr):
    assert not any(k.startswith("ext_") for e in enr.values() for k in e.extras)
    assert not any(s["source_id"].startswith("external:") for e in enr.values() for s in e.sources)


def test_enriched_path_is_absolute():
    import os
    from ivi_agent import enrich
    assert os.path.isabs(enrich.ENRICHED_PATH) and os.path.exists(enrich.ENRICHED_PATH)
