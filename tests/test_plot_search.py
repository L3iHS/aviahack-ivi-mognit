from dataclasses import replace
import json

import numpy as np
import pytest

from ivi_agent import plot_search
from ivi_agent.data import load_catalog
from ivi_agent.plot_search import PlotSearch


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def lexical(catalog):
    return PlotSearch(catalog)


@pytest.mark.parametrize(("query", "uid"), [
    ("аристократ колясочник", "m:109726"),
    ("парализованный богач берет на работу парня который только вышел из тюрьмы", "m:109726"),
    ("псы атаковали людей после ДТП на мосту в тумане", "m:543789"),
    ("субмарина спасает похищенного президента", "m:60806"),
    ("человеку внедрили фальшивую память про путешествие на Марс", "m:132444"),
])
def test_recall_from_colloquial_synopsis(lexical, catalog, query, uid):
    match = lexical.search(query)[0]
    assert match.uid == uid
    assert match.match_kind == "lexical"
    assert match.excerpt == next(doc.synopsis for doc in catalog if doc.uid == uid)


def test_country_is_only_a_contextual_cue(lexical):
    hits = lexical.search("инвалид колясочник из Франции")
    assert hits[0].uid == "m:109726"
    assert len(hits) >= 2
    assert not lexical.search("трямпампам из Франции", {"m:109726"})


def test_uid_mask_applied_before_top_k(lexical, catalog):
    item = next(doc for doc in catalog if doc.title == "Взаперти" and "креслу" in doc.synopsis)
    hits = lexical.search("колясочник", {item.uid}, 1)
    assert [hit.uid for hit in hits] == [item.uid]
    assert not lexical.search("аристократ колясочник", set())
    assert not lexical.search("аристократ колясочник", limit=0)


@pytest.mark.parametrize("query", [
    "ограбление межгалактической прачечной стоматологами",
    "пингвины печатают биткоины на воздушном шаре",
    "жаботаж фролдопшель вудужма",
])
def test_lexical_abstains_on_unrelated_details(lexical, query):
    assert not lexical.search(query)


def test_dense_retrieval_binds_content_and_keeps_real_excerpt(tmp_path, monkeypatch, catalog):
    # Synthetic normalized embeddings make this test independent of model weights.
    doc = next(doc for doc in catalog if doc.uid == "m:109726")
    other = replace(doc, uid="c:109726", title="Другой тайтл", synopsis="Сыщик расследует кражу в банке.")
    docs = [doc, other]
    vector = np.eye(1, plot_search.DIMENSION, dtype=np.float32)[0]

    class Encoder:
        def encode(self, texts, **kwargs):
            return np.array([-vector if text.startswith("passage: Другой") else vector for text in texts])

    monkeypatch.setattr(plot_search, "_encoder", lambda *args: Encoder())
    path = tmp_path / "plot.npz"
    plot_search.build_index(docs, path, tmp_path)
    index = PlotSearch(reversed(docs), index_path=path, model_path=tmp_path)
    hit, = index.search("редкий пересказ")
    assert (hit.uid, hit.match_kind, hit.excerpt) == (doc.uid, "semantic", doc.synopsis)
    assert index.search("редкий пересказ", {other.uid}) == []
    with pytest.raises(ValueError, match="catalog"):
        PlotSearch([doc, replace(other, synopsis="Изменённый текст")], index_path=path, model_path=tmp_path)

    with np.load(path, allow_pickle=False) as archive:
        # Valid UIDs in reversed order would silently assign another title's vectors.
        swapped = archive["uids"][::-1]
        metadata = json.loads(archive["metadata"].item())
        vectors = archive["embeddings"]
    np.savez(path, uids=swapped, metadata=json.dumps(metadata), embeddings=vectors)
    with pytest.raises(ValueError, match="catalog"):
        PlotSearch(docs, index_path=path, model_path=tmp_path)
