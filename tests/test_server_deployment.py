import hashlib
import json
import shutil
import sqlite3
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from ivi_agent import deployment, server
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
