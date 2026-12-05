from types import SimpleNamespace
import sqlite3

import numpy as np
import pytest

from eval import bge_index as bge


def test_nested_srt_preserves_both_intervals():
    raw = b"1\n00:00:01,000 --> 00:00:02,000\nfirst\n2\n00:00:05,000 --> 00:00:06,000\nsecond"
    cues, invalid = bge.track_cues(raw)
    assert invalid == 0
    assert cues == [("1", 1000, 2000, "first"), ("2", 5000, 6000, "second")]


def test_unversioned_srt_snapshot_keeps_legacy_cue_positions():
    raw = (b"1\n00:00:01,000 --> 00:00:02,000\nfirst\n"
           b"2\n00:00:03,000 --> 00:00:04,000\n\nsecond\n"
           b"3\n00:00:05,000 --> 00:00:06,000\nthird")
    cues, invalid = bge.track_cues(raw, parser=None)
    assert cues == [("1", 1000, 2000, "first"), ("3", 5000, 6000, "third")]
    assert invalid == 2
    assert bge.track_cues(raw) == ([("1", 1000, 2000, "first"), ("2", 3000, 4000, "second"),
                                   ("3", 5000, 6000, "third")], 0)


def test_cast_preserves_nested_role():
    body = "## Прочее\n\n### Оператор\n\n| Имя | Английское имя |\n| Иван | Ivan | 123 |\n"
    (doc,) = bge.scrape_documents(SimpleNamespace(title="Кино", uid="m:1"), "cast", {}, {}, body)
    assert doc.source["role"] == "Оператор"
    assert "Оператор: Иван / Ivan" in doc.text
    assert "123" not in doc.text


def test_descriptions_skip_empty_placeholders_but_preserve_episodes():
    item = SimpleNamespace(title="Сериал", uid="c:1", synopsis="Краткое описание")
    descriptions = """## synopsis
(empty)
## description
Персонаж видит слово (empty) на экране.
## seasons_description
### Сезон 1
(empty)
### Сезон 2
Второй сезон описан.
"""
    episodes = """## Сезон 1
(empty)
### Эпизод 1
- id эпизода на Иви: 42, Это описание эпизода.
"""
    docs = [*bge.scrape_documents(item, "description", {}, {}, descriptions),
            *bge.scrape_documents(item, "episodes", {}, {}, episodes)]
    assert [(doc.layer, doc.text) for doc in docs] == [
        ("description", "Сериал. Персонаж видит слово (empty) на экране."),
        ("season_description", "Сериал. Сезон 2. Второй сезон описан."),
        ("episode", "Сериал. Сезон 1. Эпизод 1. Это описание эпизода."),
    ]
    assert docs[-1].source["episode_id"] == 42


def test_interrupted_build_resumes_only_missing_rows(monkeypatch, tmp_path):
    db = sqlite3.connect(tmp_path / "vectors.sqlite")
    db.execute("CREATE TABLE docs (id PRIMARY KEY, n, tokens, vector)")
    db.executemany(
        "INSERT INTO docs VALUES (?,1,?,NULL)",
        [(str(i), np.array([i], dtype="<i4").tobytes()) for i in range(5)],
    )
    db.commit()
    calls = []

    def interrupted(model, rows):
        calls.append([int(r[0]) for r in rows])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return np.full((len(rows), bge.DIM), 1.0, dtype="<f2")

    monkeypatch.setattr(bge, "embed", interrupted)
    args = SimpleNamespace(batch_size=2)
    with pytest.raises(RuntimeError, match="interrupted"):
        bge.encode(db, None, args)
    assert db.execute("SELECT COUNT(vector) FROM docs").fetchone()[0] == 2
    assert bge.encode(db, None, args)["new_vectors"] == 3
    assert bge.encode(db, None, args)["new_vectors"] == 0
    assert calls == [[0, 1], [2, 3], [2, 3], [4]]
    db.close()


def test_snapshot_splits_without_truncating_and_preserves_bindings(monkeypatch, tmp_path):
    class CharTokenizer:
        cls_token_id, sep_token_id = 0, 2

        def __call__(self, texts, **kwargs):
            return {
                "input_ids": [[ord(c) for c in text] for text in texts],
                "offset_mapping": [[(i, i + 1) for i in range(len(text))] for text in texts],
            }

    docs = [
        bge.Document("m:7", "subtitle", "ABCDE", {"file": "7.ru.srt", "start_ms": t, "end_ms": t + 50})
        for t in (100, 200)
    ] + [bge.Document("c:7", "episode", "ABCDE", {"season": 1, "episode_id": 7})]
    monkeypatch.setattr(bge, "tokenizer_at", lambda _: CharTokenizer())
    monkeypatch.setattr(bge, "documents", lambda root, counts: docs)
    monkeypatch.setattr(bge, "store_ratings", lambda db, root: db.execute("CREATE TABLE ratings(provider)"))
    args = SimpleNamespace(db=tmp_path / "a.sqlite", root=tmp_path, max_tokens=5, model=tmp_path)
    bge.prepare(args)
    with sqlite3.connect(args.db) as db:
        rows = db.execute("SELECT id,uid,text,tokens FROM docs ORDER BY rowid").fetchall()
    assert len({key for key, *_ in rows}) == 6
    assert [uid for _, uid, _, _ in rows] == ["m:7"] * 4 + ["c:7"] * 2
    assert "".join(text for _, _, text, _ in rows) == "ABCDE" * 3
    for _, _, text, tokens in rows:
        assert np.frombuffer(tokens, dtype="<i4").tolist() == [0, *map(ord, text), 2]
    args.db = tmp_path / "b.sqlite"
    bge.prepare(args)
    with sqlite3.connect(args.db) as db:
        assert rows == db.execute("SELECT id,uid,text,tokens FROM docs ORDER BY rowid").fetchall()


def test_ratings_stay_structured_and_missing_score_is_null(tmp_path, monkeypatch):
    item = SimpleNamespace(uid="m:1", title="Кино")
    (doc,) = bge.scrape_documents(
        item, "meta", {}, {"year": 2000, "imdb_rating": "5.5", "ivi_rating_10_count": 123}, ""
    )
    assert "2000" in doc.text
    assert "5.5" not in doc.text and "123" not in doc.text
    monkeypatch.setattr(bge, "load_catalog", lambda _: [item])
    data = tmp_path / "data"
    (data / "rotten_tomatoes").mkdir(parents=True)
    (data / "ivi_rating_votes.csv").write_text(
        "uid,title,ivi_rating_10,ivi_rating_10_count,source_url\nm:1,Кино,8.5,123,https://www.ivi.ru/watch/1\n"
    )
    (data / "rotten_tomatoes/ratings.csv").write_text(
        "uid,title,tomatometer,popcornmeter,rt_url\nm:1,Кино,,88,https://www.rottentomatoes.com/m/film\n"
    )
    with sqlite3.connect(":memory:") as db:
        bge.store_ratings(db, tmp_path)
        assert db.execute("SELECT rating,votes FROM ratings WHERE provider='ivi'").fetchone() == (8.5, 123)
        assert db.execute("SELECT tomatometer,popcornmeter FROM ratings WHERE provider='rt'").fetchone() == (
            None,
            88,
        )


def test_search_loads_complete_snapshot_and_filters_before_topk(tmp_path, monkeypatch):
    path = tmp_path / "vectors.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE meta(name, value)")
        db.executemany(
            "INSERT INTO meta VALUES (?,?)",
            [
                (k, bge.compact(v))
                for k, v in {
                    "revision": bge.REVISION,
                    "tokenizer": bge.TOKENIZER_SHA,
                    "schema": bge.SCHEMA,
                    "max_tokens": 256,
                }.items()
            ],
        )
        db.execute("CREATE TABLE docs(id, uid, layer, text, source, vector)")
        best = np.zeros(bge.DIM, dtype="<f2")
        best[0] = 1
        db.executemany(
            "INSERT INTO docs VALUES (?,?,?,?,?,?)",
            [
                ("a", "m:1", "subtitle", "first", '{"start_ms":42}', best.tobytes()),
                ("b", "c:1", "episode", "second", "{}", best.tobytes()),
                ("c", "c:2", "card", "third", "{}", None),
                ("d", "c:1", "card", "Сериал. Тип: series. Полная карточка", "{}", best.tobytes()),
                ("e", "c:1", "season_description", "Сериал. Сезон 1. (empty)",
                 '{"season":"Сезон 1"}', best.tobytes()),
                ("f", "c:1", "description", "Сериал. (empty)", "{}", best.tobytes()),
                ("g", "c:1", "season_description", "Сериал. Сезон 1. Текст содержит слово (empty)",
                 '{"season":"Сезон 1"}', best.tobytes()),
                ("h", "c:1", "description", "Сериал. Героиня читает (empty) на экране.", "{}", best.tobytes()),
            ],
        )
    monkeypatch.setattr(bge, "tokenizer_at", lambda _: lambda text, **kwargs: {"input_ids": [0, 5, 2]})
    monkeypatch.setattr(bge, "load_model", lambda path, device, threads: object())
    monkeypatch.setattr(bge, "embed", lambda model, sequences: best.reshape(1, -1))
    with pytest.raises(ValueError, match="Incomplete BGE index"):
        bge.BgeIndex(path, tmp_path)
    index = bge.BgeIndex(path, tmp_path, allow_partial=True)
    try:
        seen = []
        def count_embeddings(model, sequences):
            seen.extend(sequences)
            return best.reshape(1, -1)
        monkeypatch.setattr(bge, "embed", count_embeddings)
        grouped = index.search_groups("test", groups={"plot": ["episode"], "scenes": ["subtitle"], "missing": ["people"]})
        assert len(seen) == 1
        assert [x["id"] for x in grouped["plot"]] == ["b"]
        assert [x["id"] for x in grouped["scenes"]] == ["a"]
        assert grouped["missing"] == []
        assert index.search("test", allowed_uids=set()) == []
        assert index.search("test", allowed_uids={"c:1"}, layers={"subtitle"}) == []
        assert [x["id"] for x in index.search("test", top_k=2)] == ["a", "b"]
        assert index.search("test", allowed_uids={"c:1"}, top_k=1)[0]["id"] == "b"
        assert index.search("test", layers={"subtitle"})[0]["source"] == {"start_ms": 42}
        assert (index.rows, index.encoded) == (8, 7)
        grouped = index.search_groups(
            "test", allowed_uids={"c:1"}, top_k=1,
            groups={"seasons": ["season_description"], "descriptions": ["description"]},
        )
        assert [x["id"] for x in grouped["seasons"]] == ["g"]
        assert [x["id"] for x in grouped["descriptions"]] == ["h"]
        assert [x["id"] for x in index.search("test", allowed_uids={"c:1"}, top_k=7)] == ["b", "d", "g", "h"]
    finally:
        index.close()
