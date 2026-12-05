import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivi_agent import server
from ivi_agent.types import (Constraints, Hit, Item, QueryPlan, Reason, Response)

WEB = Path(server.WEB_DIR)


def _item(uid="m:1", **kw):
    base = dict(uid=uid, id=1, kind="movie", title="Т <b>", synopsis="Про зомби", year_from=2000,
                year_to=2000, genres=("Ужасы",), tags=("Дорамы",), categories=("Фильмы",), age=16,
                country="Корея", rating=7.5, poster=None, url="https://www.ivi.ru/watch/1")
    base.update(kw)
    return Item(**base)


def _response():
    plan = QueryPlan(raw="q", constraints=Constraints(kinds={"movie"}, genres_all={"Ужасы", "Боевики"}),
                     semantic_text="зомби", strategy="hybrid", reasons=["r1"])
    hit = Hit(item=_item(), score=0.5, rank=1, matched_terms=["зомб"], score_parts={"sem": 0.4},
              reasons=[Reason("theme", "t", "enrich:themes", "https://example.org/x")])
    return Response(query="q", plan=plan, hits=[hit], empty=False, message="ok", warnings=["w"],
                    trace={"timings_ms": {"filter": 1.0}, "n_after_filters": 3, "semantic_used": True,
                           "tags": {"a", "b"}})


def test_serialize_response():
    d = server.serialize_response(_response(), stub=True, took_ms=12.345)
    json.dumps(d)  # полностью JSON-совместимо
    assert d["stub"] is True and d["took_ms"] == 12.3
    assert d["plan"]["constraints"]["kinds"] == ["movie"]
    assert d["plan"]["constraints"]["genres_all"] == ["Боевики", "Ужасы"]  # множество -> отсортированный список
    assert d["plan"]["strategy"] == "hybrid" and d["plan"]["reasons"] == ["r1"]
    h = d["hits"][0]
    assert h["item"]["genres"] == ["Ужасы"] and h["item"]["url"].startswith("https://")
    assert h["reasons"][0] == {"kind": "theme", "text": "t", "source": "enrich:themes",
                               "url": "https://example.org/x"}
    assert h["score_parts"] == {"sem": 0.4} and h["matched_terms"] == ["зомб"]
    assert d["trace"]["tags"] == ["a", "b"] and d["warnings"] == ["w"]


class _FakeAgent:
    def search(self, query, k=10):
        return _response()


@pytest.fixture(scope="module")
def base_url():
    srv = server.make_server("127.0.0.1", 0, force_stub=True)
    srv.RequestHandlerClass.state._agent = _FakeAgent()
    srv.RequestHandlerClass.state._stub = False
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers, r.read()


def _post(url, payload):
    req = urllib.request.Request(url, data=payload if isinstance(payload, bytes) else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health_and_static(base_url):
    st, _, body = _get(base_url + "/api/health")
    health = json.loads(body)
    assert st == 200 and health["status"] == "ok"
    assert health["service"] == "ivi-foundation" and health["ui"] == "legacy"
    assert len(bytes.fromhex(health["build"])) == 6
    assert health["modes"]["scene_e5"] == health["modes"]["plot_e5"] == "off"
    assert health["modes"]["bge_m3"] == "off"
    st, hdr, body = _get(base_url + "/")
    assert st == 200 and "text/html" in hdr["Content-Type"] and "<html" in body.decode()
    assert _get(base_url + "/app.js")[0] == 200
    with pytest.raises(urllib.error.HTTPError) as ei:
        _get(base_url + "/..%2f..%2fetc/passwd")
    assert ei.value.code == 404


def test_optional_modes_before_and_after_loading(tmp_path):
    scene_db = tmp_path / "scenes.db"
    state = server.State(scenes_path=scene_db, scene_vectors=tmp_path / "scene",
                         plot_vectors=tmp_path / "plot", scene_model=tmp_path / "model")
    assert state.modes() == {"scene_fts": "missing", "scene_e5": "pending", "plot_e5": "pending", "bge_m3": "off"}
    scene_db.touch()
    state._dialog = SimpleNamespace(vectors=None, plot=SimpleNamespace(vector_version="v1"))
    # The running snapshot keeps its original inputs until a restart.
    assert state.modes() == {"scene_fts": "missing", "scene_e5": "off", "plot_e5": "active", "bge_m3": "off"}
    assert server.State(scenes_path=scene_db).modes()["scene_fts"] == "invalid"


def test_bge_cli_uses_environment_and_allows_overrides(tmp_path, monkeypatch):
    env_index, cli_index = tmp_path / "env.sqlite", tmp_path / "cli.sqlite"
    model = tmp_path / "model"
    (tmp_path / "index.html").touch()
    monkeypatch.setattr(server, "SEANS_WEB_DIR", tmp_path)
    monkeypatch.setenv("IVI_BGE_INDEX", str(env_index))
    monkeypatch.setenv("IVI_BGE_MODEL", str(model))
    monkeypatch.setenv("IVI_BGE_DEVICE", "mps")
    calls = []

    class Server:
        def __enter__(self):
            return SimpleNamespace(server_address=("127.0.0.1", 0), serve_forever=lambda: None)

        def __exit__(self, *exc):
            pass

    def make_server(*args, **kwargs):
        calls.append((kwargs["bge_index"], kwargs["bge_model"], kwargs["bge_device"]))
        return Server()

    monkeypatch.setattr(server, "make_server", make_server)
    monkeypatch.setattr(sys, "argv", ["server"])
    server.main()
    monkeypatch.setattr(sys, "argv", ["server", "--bge-index", str(cli_index), "--bge-device", "cpu"])
    server.main()
    assert calls == [(env_index, model, "mps"), (cli_index, model, "cpu")]


def test_examples(base_url):
    ex = json.loads(_get(base_url + "/api/examples")[2])["examples"]
    assert len(ex) >= 10 and all(e["query"] for e in ex)
    cases = [json.loads(line) for line in server.QUERIES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    held_out = {case["query"].casefold() for case in cases if case["split"] == "test"}
    assert held_out.isdisjoint(row["query"].casefold() for row in [*ex, *server.BUILTIN_EXAMPLES])


def test_search_post_and_get(base_url):
    st, d = _post(base_url + "/api/search", {"query": "зомби", "k": 3})
    assert st == 200 and d["stub"] is False and d["hits"][0]["rank"] == 1
    d2 = json.loads(_get(base_url + "/api/search?query=%D0%B7%D0%BE%D0%BC%D0%B1%D0%B8")[2])
    assert d2["plan"]["strategy"] == "hybrid"


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "   "}, {"k": 3}, {"query": 5}, b"not json", b"[1]"])
def test_search_bad_input(base_url, payload):
    st, d = _post(base_url + "/api/search", payload)
    assert st == 400 and d["error"]


def test_dummy_agent_contract():
    a = server.DummyAgent()
    r = a.search("зомби", k=5)
    assert isinstance(r, Response) and not r.empty and len(r.hits) <= 5
    assert all(h.reasons and h.reasons[0].url for h in r.hits)
    e = a.search("qqqzzzxxx", k=5)
    assert e.empty and e.hits == [] and e.message
    json.dumps(server.serialize_response(e, stub=True))


def test_default_state_works_with_or_without_real_agent():
    st = server.State()
    agent, stub = st.agent()
    assert stub == isinstance(agent, server.DummyAgent)


# ------------------------------------------------------------ XSS: статическая проверка JS-слоя
JS = (WEB / "app.js").read_text(encoding="utf-8")
SAFE_PLACEHOLDER = re.compile(
    r"^(esc\(|safeUrl\(|\w+Html\b|\w+Html\(|highlightHtml\(|sourceHtml\(|reasonHtml\(|posterHtml\(|cardHtml|"
    r"constraintChipsHtml\(|yearsText\(|kindText\(|ratingText\(|ageText\(|fmtMs\(|list\.join|\[|\w+\.map\(.*Html)")


def test_esc_defined_and_escapes():
    assert re.search(r"function esc\(", JS)
    for ch in ["&amp;", "&lt;", "&gt;", "&quot;", "&#39;"]:
        assert ch in JS


def _placeholders():
    """Все ${...} внутри шаблонных строк app.js (с учётом вложенности скобок)."""
    out, i = [], 0
    while True:
        i = JS.find("${", i)
        if i < 0:
            return out
        depth, j = 1, i + 2
        while j < len(JS) and depth:
            depth += {"{": 1, "}": -1}.get(JS[j], 0)
            j += 1
        out.append(JS[i + 2:j - 1].strip())
        i = j


def test_no_unescaped_interpolation_into_html():
    bad = []
    for expr in _placeholders():
        if SAFE_PLACEHOLDER.match(expr):
            continue
        # допускаются только тернарники/выражения, где все динамические данные снова обёрнуты в esc()/*Html
        stripped = re.sub(r"esc\([^`]*?\)|\w*Html\w*(\([^)]*\))?", "", expr)
        if re.search(r"\b(it|h|r|d|e|plan|trace|c)\.(title|synopsis|text|message|source|country|url|query|name)\b", stripped):
            bad.append(expr)
    assert not bad, bad


def test_js_never_uses_unsafe_sinks():
    assert "document.write" not in JS and "eval(" not in JS and "insertAdjacentHTML" not in JS
    # innerHTML допустим только с заранее собранным *Html / parts / литералом
    for m in re.finditer(r"innerHTML\s*=\s*([^;]+);", JS):
        rhs = m.group(1)
        assert re.search(r"Html|parts\.join|`|esc\(|\"\"", rhs), rhs
    # посторонние ресурсы запрещены: всё локально
    index = (WEB / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'(src|href)="https?://', index)
    assert "onerror=" not in JS.replace("onerror=alert", "")  # нет inline-обработчиков в шаблонах


def test_js_validates_urls():
    assert "safeUrl" in JS and "target=\"_blank\" rel=\"noopener noreferrer\"" in JS
