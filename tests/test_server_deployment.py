from dataclasses import replace
import hashlib
import json
import shutil
import sqlite3
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from ivi_agent import deployment, server
from ivi_agent.data import load_catalog
from ivi_agent.scene_search import build_scene_index


def tiny_index(tmp_path):
    manifest = server.ROOT / "subtitles/manifest.csv"
    first = "39492.ru.srt"
    shutil.copyfile(manifest.parent / first, tmp_path / first)
    scenes = tmp_path / "scenes.db"
    build_scene_index(manifest, tmp_path, scenes)
    return scenes, deployment.file_record(manifest)


def test_checks_real_index_schema_integrity_and_source(tmp_path):
    scenes, manifest = tiny_index(tmp_path)
    valid = deployment.scene_record(scenes, manifest)
    assert valid["status"] == "active" and valid["version"] == "scene-fts5-v1"
    assert valid["sha256"] == hashlib.sha256(scenes.read_bytes()).hexdigest()
    assert deployment.scene_record(scenes, {"sha256": "0"*64})["status"] == "stale"
    assert deployment.scene_record(tmp_path / "absent", manifest) == {"status": "missing"}
    with sqlite3.connect(scenes) as db:
        db.execute("update scenes set cue_ids='malformed' where rowid=1")
    assert deployment.scene_record(scenes, manifest)["status"] == "invalid"
    with sqlite3.connect(scenes) as db:
        db.execute("drop table scene_fts")
    assert deployment.scene_record(scenes, manifest)["status"] == "invalid"
    scenes.write_bytes(b"not sqlite")
    assert deployment.scene_record(scenes, manifest)["status"] == "invalid"


def test_mutating_one_input_changes_only_its_hash_and_the_snapshot(tmp_path):
    root, web = tmp_path, tmp_path / "web"
    (root / "data").mkdir()
    web.mkdir()
    (root / "data/ivi.db").write_bytes(b"same catalog")
    evidence = root / "data/story_facts.jsonl"
    evidence.write_bytes(b'{"uid":"m:1","fact":"before"}')
    def fingerprint():
        return deployment.deployment_inputs(root, web, root / "scenes.db", None, None, None)
    a = fingerprint()
    evidence.write_bytes(b'{"uid":"m:1","fact":"after"}')
    b = fingerprint()
    assert deployment.digest(a) != deployment.digest(b)
    assert a["code_sha256"] == b["code_sha256"]
    assert a["artifacts"]["catalog"] == b["artifacts"]["catalog"]
    assert {k for k in a["artifacts"] if a["artifacts"][k] != b["artifacts"][k]} == {"story_facts"}


def test_server_id_changes_with_bytes_even_when_modes_and_code_are_identical(tmp_path):
    path = tmp_path / "scenes.db"
    ids = []
    code = []
    for content in (b"foreign data A", b"foreign data B", b"foreign data A"):
        path.write_bytes(content)
        with server.make_server(port=0, force_stub=True, scenes=path) as srv:
            state = srv.RequestHandlerClass.state
            assert state.modes()["scene_fts"] == "invalid"
            ids.append(state.health("legacy")["snapshot_id"])
            code.append(srv.RequestHandlerClass.build)
    assert ids[0] == ids[2] != ids[1] and len(set(code)) == 1


def test_incomplete_index_keeps_catalogue_search_and_snapshot_protocol(tmp_path, monkeypatch):
    scenes = tmp_path / "scenes.db"
    with sqlite3.connect(scenes) as db:
        db.execute("create table foreign_catalog(uid)")
    srv = server.make_server(port=0, scenes=scenes, require_scenes=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    def http(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(base + path, data=data, headers={"Content-Type":"application/json"})
        try:
            response = urlopen(req, timeout=30)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)
    try:
        # A request or health poll must never rehash the corpus.
        monkeypatch.setattr(deployment, "file_record", lambda path: pytest.fail("unexpected rehash"))
        assert http("/api/live") == (200, {"status":"ok"})
        status, health = http("/api/health")
        assert status == 200 and health["modes"]["scene_fts"] == "invalid" and not health["scene_index"]
        assert http("/api/ready") == (503, {"ready":False,"catalog_loaded":True,"issues":["scene_fts_invalid"]})
        snapshot = health["snapshot_id"]
        manifest = health["deployment"].copy()
        assert manifest.pop("snapshot_id") == snapshot == deployment.digest(manifest)
        assert health["build"] == manifest["code_sha256"][:12]
        query = {"query":"французские комедии","k":1,"conversation_id":"release","snapshot_id":snapshot}
        status, page = http("/api/search",query)
        assert status == 200 and page["hits"] and page["snapshot_id"] == snapshot
        assert http("/api/search",{**query,"cursor":page["next_cursor"]})[1]["snapshot_id"] == snapshot
        status, mismatch = http("/api/search",{**query,"snapshot_id":"0"*64})
        assert status == 409 and mismatch["code"] == "snapshot_mismatch" and mismatch["snapshot_id"] == snapshot
        assert http("/api/search",{**query,"snapshot_id":None})[0] == 400
        assert http("/api/search",{**query,"query":"найди дословно «не брат ты мне»"})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join()


def test_data_rotation_while_loading_cannot_publish_search_with_mismatched_hash(monkeypatch, tmp_path):
    stamps = iter([{"catalog": "before"}, {"catalog": "after"}])
    monkeypatch.setattr(server, "startup_stamps", lambda *args: next(stamps))
    with server.make_server(port=0, force_stub=True, scenes=tmp_path / "missing") as srv:
        state = srv.RequestHandlerClass.state
        assert state.readiness()["issues"] == ["inputs_changed_during_startup"]
        with pytest.raises(server.SearchUnavailable):
            state.search("комедия", 1)


def test_sqlite_wal_changes_runtime_identity_before_checkpoint(tmp_path):
    path = tmp_path / "catalog.db"
    with sqlite3.connect(path) as db:
        db.execute("pragma journal_mode=WAL")
        db.execute("pragma wal_autocheckpoint=0")
        db.execute("create table catalog(uid text, evidence text)")
        db.commit()
        db.execute("pragma wal_checkpoint(truncate)")
        base = deployment.sqlite_record(path)
        db.execute("insert into catalog values ('m:1','new source')")
        db.commit()
        updated = deployment.sqlite_record(path)
        assert base["sha256"] == updated["sha256"] and base != updated and updated["wal_sha256"]


def test_bge_preflight_detects_partial_mismatched_corpus_and_catalogue(tmp_path):
    from eval import bge_index as bge

    (item,) = load_catalog()[:1]
    card = bge.card_document(item)
    path = tmp_path / "vectors.sqlite"
    key = "a" * 64
    tokens = bytes(12)
    vector = bytes(bge.DIM * 2)
    corpus = hashlib.sha256(bytes.fromhex(key) + tokens).hexdigest()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE meta(name, value)")
        db.executemany("INSERT INTO meta VALUES (?, ?)", [
            (name, bge.compact(value)) for name, value in {
                "model": bge.MODEL, "revision": bge.REVISION, "tokenizer": bge.TOKENIZER_SHA, "schema": bge.SCHEMA,
                "max_tokens": 256, "corpus_sha256": corpus,
            }.items()
        ])
        db.execute("CREATE TABLE docs(id, uid, layer, n, tokens, vector, text, source)")
        db.execute("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (key, card.uid, card.layer, 3, tokens, None, card.text, bge.compact(card.source)))

    partial = deployment.bge_index_details(path, [item])
    assert partial["status"] == "partial" and (partial["rows"], partial["encoded"]) == (1, 0)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE docs SET vector = ?", (vector,))
    complete = deployment.bge_index_details(path, [item])
    assert complete["status"] == "present" and (complete["rows"], complete["encoded"]) == (1, 1)
    assert complete["layers"] == {"card": 1}
    stale = deployment.bge_index_details(path, [replace(item, title="Другое название")])
    assert stale["status"] == "stale" and stale["issue"] == "catalog_binding"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE docs SET tokens = ?", (b"b" * 12,))
    invalid = deployment.bge_index_details(path, [item])
    assert invalid["status"] == "invalid" and invalid["issue"] == "corpus_fingerprint"


@pytest.fixture
def bge_artifacts(tmp_path, monkeypatch):
    from eval import bge_index as bge

    index = tmp_path / "index.sqlite"
    index.write_bytes(b"index")
    model = tmp_path / "model"
    model.mkdir()
    for name in deployment.BGE_MODEL_FILES:
        (model / name).write_text(name, encoding="utf-8")
    monkeypatch.setattr(bge, "WEIGHTS_SHA", deployment.file_record(model / "pytorch_model.bin")["sha256"])
    details = {"status": "present", "rows": 153329, "encoded": 153329, "corpus_sha256": "1" * 64}
    monkeypatch.setattr(server, "bge_index_details", lambda path, items: dict(details))
    return bge, index, model, details


def test_bge_flows_through_all_search_entrypoints_and_closes_once(tmp_path, monkeypatch, bge_artifacts):
    bge, index, model, details = bge_artifacts
    instances = []
    episode = {
        "uid": "c:10035", "layer": "episode", "text": "Подруги находят незнакомца в санатории.", "score": .80,
        "source": {"file": "data/ivi_scrape/episodes/series/10035.md", "url": "https://www.ivi.ru/watch/10035",
                   "season": "Сезон 1", "episode": "Серия 1", "episode_id": 150050},
    }

    class Index:
        rows = encoded = 153329
        metadata = {"corpus_sha256": details["corpus_sha256"]}
        canonical_urls = {}

        def __init__(self, path, model_path, *, device):
            assert (path, model_path, device) == (index, model, "cuda")
            self.closed = 0
            self.calls = []
            instances.append(self)

        def search_groups(self, query, *, groups, allowed_uids, top_k):
            assert not self.closed
            if query == "проверка индекса":
                assert (groups, allowed_uids, top_k) == ({"card": ("card",)}, None, 1)
                return {"card": [{"score": .5}]}
            self.calls.append(query)
            return {key: [episode] if key == "episodes" else [] for key in groups}

        def close(self):
            self.closed += 1

    monkeypatch.setattr(bge, "BgeIndex", Index)
    srv = server.make_server(port=0, scenes=tmp_path / "no-scenes", bge_index=index, bge_model=model, bge_device="cuda")
    thread = threading.Thread(target=srv.serve_forever)
    thread.start()

    def http(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{srv.server_port}{path}", data=data)
        try:
            response = urlopen(req, timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    try:
        monkeypatch.setattr(deployment, "file_record", lambda path: pytest.fail("unexpected rehash"))
        status, ready = http("/api/ready")
        assert status == 200 and ready["ready"]
        _, health = http("/api/health")
        manifest = health["deployment"].copy()
        snapshot = manifest.pop("snapshot_id")
        assert health["modes"]["bge_m3"] == "active" and snapshot == deployment.digest(manifest)
        assert manifest["artifacts"]["bge_m3"]["encoded"] == 153329
        assert manifest["configuration"]["bge_device"] == "cuda"
        body = {"query": "Хочу сериал, где три приятельницы вместе распутывают загадочное преступление", "k": 1}
        responses = [
            http("/api/search?" + urlencode(body)),
            http("/api/search", body),
            http("/api/search", {**body, "conversation_id": "bge-test", "snapshot_id": snapshot}),
        ]
        for status, response in responses:
            assert status == 200 and response["snapshot_id"] == snapshot and not response["stub"]
            assert len(response["hits"]) == 1 and response["hits"][0]["item"]["uid"] == episode["uid"]
            assert response["trace"]["retrieval"]["bge_m3"]["status"] == "used"
            assert response["trace"]["indexes"]["bge_m3"] == details["corpus_sha256"]
        assert "context" not in responses[0][1] and "context" not in responses[1][1]
        assert responses[2][1]["conversation_id"] == "bge-test" and responses[2][1]["context"]["turns"] == [body["query"]]
        assert http("/api/search", {**body, "context": {"snapshot_id": "0" * 64}})[0] == 409
        filtered = {**body, "query": "французские комедии", "conversation_id": "bge-pages", "snapshot_id": snapshot}
        status, first = http("/api/search", filtered)
        assert status == 200 and first["next_cursor"]
        status, second = http("/api/search", {**filtered, "cursor": first["next_cursor"]})
        assert status == 200 and second["trace_id"] == first["trace_id"] and second["snapshot_id"] == snapshot
        assert second["hits"][0]["rank"] == 2 and second["context"] == first["context"]
        assert len(instances) == 1 and len(instances[0].calls) == 3
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join()
    srv.server_close()
    assert instances[0].closed == 1


@pytest.mark.parametrize("problem", ("partial", "wrong_weights", "probe_failure"))
def test_failed_bge_is_visible_and_search_stays_available(tmp_path, monkeypatch, bge_artifacts, problem):
    bge, index, model, details = bge_artifacts
    closed = []

    class Index:
        def __init__(self, *args, **kwargs):
            assert problem == "probe_failure"

        def search_groups(self, *args, **kwargs):
            raise RuntimeError("Device unavailable")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(bge, "BgeIndex", Index)
    if problem == "partial":
        details.update(status="partial", encoded=1)
    if problem == "wrong_weights":
        (model / "pytorch_model.bin").write_bytes(b"wrong weights")
    mode = {"partial": "partial", "wrong_weights": "model_invalid", "probe_failure": "load_failed"}[problem]
    with server.make_server(port=0, scenes=tmp_path / "no-scenes", bge_index=index, bge_model=model) as srv:
        state = srv.RequestHandlerClass.state
        assert state.readiness() == {"ready": False, "catalog_loaded": True, "issues": ["bge_m3_" + mode]}
        health = state.health("legacy")
        assert health["modes"]["bge_m3"] == health["deployment"]["artifacts"]["bge_m3"]["status"] == mode
        assert state.search("французские комедии", 1)["hits"]
        assert state.search_dialog("французские комедии", 1, None, None, None)["hits"]
    assert closed == ([True] if problem == "probe_failure" else [])


def test_closing_state_waits_for_in_flight_search(tmp_path, monkeypatch):
    state = server.State(scenes_path=tmp_path / "no-scenes")
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    waiting_for_search = threading.Event()
    state._bge_index = SimpleNamespace(close=closed.set)
    original_wait = state._requests.wait_for

    def wait_for_active_search(finished):
        waiting_for_search.set()
        return original_wait(finished)

    monkeypatch.setattr(state._requests, "wait_for", wait_for_active_search)

    def search():
        with state._search_scope():
            started.set()
            release.wait(timeout=5)

    worker = threading.Thread(target=search)
    worker.start()
    assert started.wait(timeout=2)
    shutdown = threading.Thread(target=state.close)
    shutdown.start()
    try:
        assert waiting_for_search.wait(timeout=2)
        assert not closed.is_set()
        with pytest.raises(server.SearchUnavailable), state._search_scope():
            pytest.fail("A new query used the closing index")
    finally:
        release.set()
        worker.join(timeout=2)
        shutdown.join(timeout=2)
    assert closed.is_set()
