import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from ivi_agent import langfuse_local, server
from ivi_agent.session_search import ConversationResult
from ivi_agent.types import Item


@pytest.fixture
def local_env(monkeypatch):
    monkeypatch.setenv("IVI_LANGFUSE_ENABLED", "1")
    monkeypatch.setenv("IVI_LANGFUSE_HOST", "http://localhost:3000")
    monkeypatch.setenv("IVI_LANGFUSE_PUBLIC_KEY", "synthetic-public")
    monkeypatch.setenv("IVI_LANGFUSE_SECRET_KEY", "synthetic-secret")


@pytest.fixture
def catalogue(monkeypatch):
    from ivi_agent import data

    item = Item(uid="m:987654321", id=987654321, kind="movie", title="synthetic-query-marker",
                synopsis="synthetic-synopsis-marker", year_from=2020, year_to=2020, genres=(),
                tags=(), categories=(), age=None, country=None, rating=None, poster=None, url="")
    monkeypatch.setattr(data, "load_catalog", lambda: [item])


def test_disabled_requires_explicit_opt_in(local_env, monkeypatch):
    monkeypatch.delenv("IVI_LANGFUSE_ENABLED")
    assert langfuse_local.LocalLangfuse.from_env() is None


@pytest.mark.parametrize("address", ["http://example.test:3000", "http://127.0.0.1.example.test:3000",
                                     "http://host.docker.internal:3000", "http://127.0.0.1:3000/route",
                                     "http://user@localhost:3000", "http://localhost:123456"])
def test_rejects_non_local_or_invalid_destinations(local_env, monkeypatch, address):
    monkeypatch.setenv("IVI_LANGFUSE_HOST", address)
    assert langfuse_local.LocalLangfuse.from_env() is None


def test_site_search_exports_only_fixed_metrics(local_env, catalogue):
    sent = Queue()
    with patch.object(langfuse_local.http.client, "HTTPConnection") as connection:
        connection.return_value.request.side_effect = lambda *args, **kwargs: sent.put((args, kwargs))
        connection.return_value.getresponse.return_value.__enter__.return_value.status = 200
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            data = site.RequestHandlerClass.state.search("synthetic-query-marker", 1)
            args, kwargs = sent.get(timeout=2)
        connection.assert_called_once_with("127.0.0.1", 3000, timeout=0.25)
    assert args == ("POST", "/api/public/otel/v1/traces")
    assert kwargs["headers"]["x-langfuse-ingestion-version"] == "4"
    payload = json.loads(kwargs["body"])
    span = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert set(span) == {"name", "traceId", "spanId", "startTimeUnixNano", "endTimeUnixNano", "attributes"}
    assert span["name"] == "search"
    assert int(span["endTimeUnixNano"]) >= int(span["startTimeUnixNano"])
    assert len(bytes.fromhex(span["traceId"])) == 16
    assert len(bytes.fromhex(span["spanId"])) == 8
    assert span["attributes"] == [
        {"key": "langfuse.observation.metadata.channel", "value": {"stringValue": "stub"}},
        {"key": "langfuse.observation.metadata.result_count", "value": {"intValue": str(len(data["hits"]))}},
    ]
    assert b"synthetic-query-marker" not in kwargs["body"]
    assert b"987654321" not in kwargs["body"]


def test_dialog_exports_only_allowlisted_retrieval_fields(local_env, catalogue, monkeypatch):
    sent = Queue()
    marker = "unexpected-internal-text"
    query = "synthetic-query-marker"
    with patch.object(langfuse_local.http.client, "HTTPConnection") as connection:
        connection.return_value.request.side_effect = lambda *args, **kwargs: sent.put(kwargs["body"])
        connection.return_value.getresponse.return_value.__enter__.return_value.status = 200
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            state = site.RequestHandlerClass.state
            response = state.agent()[0].search(query)
            response.trace = {
                "error": marker,
                "agent": {"mode": "llm", "operation": "search", "route": "quote", "searches": 1,
                          "calls": [{"operation": "plan", "ms": 12.5,
                                     "usage": {"prompt_tokens": 30, "cost": 0.0004}}],
                          "model": marker, "provider": marker, "prompt": query},
                "retrieval": {
                    "catalogue": {"status": "used", "count": 1, "ms": 0.25, "candidate_uids": ["m:987654321"]},
                    "synopses": {"status": "no_story", "count": marker, "ms": False},
                    "subtitles_fts": {"status": marker, "count": -1, "ms": marker},
                    "subtitles_e5": {"status": "short_query", "count": True, "ms": -0.5},
                    "bge_m3": {"status": "disabled", "count": 0, "groups": {"synopses": {"error": marker}}},
                    marker: {"status": "used", "count": 1_234, "ms": 456},
                },
            }
            response.hits *= 2
            dialog = ConversationResult(response, {"turns": [query]}, {})
            monkeypatch.setattr(state, "_dialog_agent", lambda: SimpleNamespace(
                search=lambda *args: dialog, is_exact_title=lambda query: False))
            first = state.search_dialog(query, 1, "synthetic-session", None, None)
            state.search_dialog(query, 1, "synthetic-session", None, first["next_cursor"])
            body, page_body = (sent.get(timeout=2) for _ in range(2))
    span = json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["name"] == "search_dialog"
    attributes = {attr["key"].removeprefix("langfuse.observation.metadata."): attr["value"]
                  for attr in span["attributes"]}
    assert attributes == {
        "channel": {"stringValue": "session"},
        "result_count": {"intValue": "1"},
        "retrieval_catalogue_status": {"stringValue": "used"},
        "retrieval_catalogue_count": {"intValue": "1"},
        "retrieval_catalogue_duration_ms": {"doubleValue": 0.25},
        "retrieval_synopses_status": {"stringValue": "no_story"},
        "retrieval_subtitles_e5_status": {"stringValue": "short_query"},
        "retrieval_bge_m3_status": {"stringValue": "disabled"},
        "retrieval_bge_m3_count": {"intValue": "0"},
        "agent_mode": {"stringValue": "llm"},
        "agent_operation": {"stringValue": "search"},
        "agent_route": {"stringValue": "quote"},
        "agent_searches": {"intValue": "1"},
        "agent_plan_calls": {"intValue": "1"},
        "agent_plan_outcome": {"stringValue": "success"},
        "agent_plan_duration_ms": {"doubleValue": 12.5},
        "agent_plan_prompt_tokens_reported": {"intValue": "30"},
        "agent_plan_prompt_tokens_reported_calls": {"intValue": "1"},
        "agent_plan_cost_reported": {"doubleValue": 0.0004},
        "agent_plan_cost_reported_calls": {"intValue": "1"},
    }
    assert all(value.encode() not in body for value in (marker, query, "synthetic-session", "m:987654321"))
    page_span = json.loads(page_body)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert page_span["name"] == "search_page"
    assert len(page_span["attributes"]) == 2


def test_agent_retry_usage_distinguishes_missing_cost_and_preserves_privacy():
    marker = "secret-prompt-and-provider-error"
    agent = {"mode": "fallback", "operation": "search", "route": "scene", "searches": 2,
             "fallback": "timeout", "trace_id": marker, "answer": marker,
             "calls": [
                 {"operation": "plan", "ms": 20, "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                                            "total_tokens": 15, "cost": 0}},
                 {"operation": "review", "ms": 30, "usage": {"prompt_tokens": 20, "cost": 0.01},
                  "facts": marker},
                 {"operation": "review", "ms": 40, "failure": marker},
             ]}
    attributes = {a["key"].removeprefix("langfuse.observation.metadata.agent_"): a["value"]
                  for a in langfuse_local._agent_attributes(agent)}
    assert attributes["mode"] == {"stringValue": "fallback"}
    assert attributes["fallback"] == {"stringValue": "timeout"}
    assert attributes["searches"] == {"intValue": "2"}
    assert attributes["plan_cost_reported"] == {"doubleValue": 0}
    assert attributes["plan_total_tokens_reported"] == {"intValue": "15"}
    assert attributes["review_calls"] == {"intValue": "2"}
    assert attributes["review_outcome"] == {"stringValue": "mixed"}
    assert attributes["review_duration_ms"] == {"doubleValue": 70}
    assert attributes["review_cost_reported"] == {"doubleValue": 0.01}
    assert attributes["review_cost_reported_calls"] == {"intValue": "1"}
    assert attributes["review_prompt_tokens_reported"] == {"intValue": "20"}
    assert "review_total_tokens_reported" not in attributes
    assert marker not in json.dumps(attributes)


def test_discussion_exports_current_call_instead_of_cached_selection(local_env, catalogue, monkeypatch):
    sent = Queue()
    query = "synthetic-query-marker"
    with patch.object(langfuse_local.http.client, "HTTPConnection") as connection:
        connection.return_value.request.side_effect = lambda *args, **kwargs: sent.put(kwargs["body"])
        connection.return_value.getresponse.return_value.__enter__.return_value.status = 200
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            state = site.RequestHandlerClass.state
            response = state.agent()[0].search(query)
            response.trace = {"agent": {"mode": "llm", "operation": "search", "calls": [
                {"operation": "plan", "ms": 12, "usage": {"cost": 0.02}}]}}
            selection = ConversationResult(response, {"turns": [query]}, {})
            discussion_response = replace(response, query="explain the first", hits=[], trace={"agent": {
                "mode": "llm", "operation": "details", "calls": [
                    {"operation": "review", "ms": 25, "usage": {"cost": 0.03}}]}})
            discussion = replace(selection, response=discussion_response, discussion_kind="details")
            results = iter((selection, discussion))
            monkeypatch.setattr(state, "_agent_loop", SimpleNamespace(run=lambda *args: next(results)))
            monkeypatch.setattr(state, "_dialog_agent", lambda: None)
            first = state.search_dialog(query, 1, "synthetic-session", None, None)
            current = state.search_dialog("explain the first", 1, "synthetic-session", first["context"], None)
            sent.get(timeout=2)
            body = sent.get(timeout=2)
    assert current["hits"] == first["hits"]
    span = json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attributes = {a["key"].removeprefix("langfuse.observation.metadata."): a["value"]
                  for a in span["attributes"]}
    assert attributes["agent_operation"] == {"stringValue": "details"}
    assert attributes["agent_review_cost_reported"] == {"doubleValue": 0.03}
    assert not any(key.startswith("agent_plan_") for key in attributes)


@pytest.mark.parametrize("agent", [None, "private-text", [],
    {"mode": [], "operation": {}, "route": True, "searches": True, "calls": "private-text"},
    {"calls": [{"operation": "plan", "ms": float("nan"),
                "usage": {"prompt_tokens": True, "completion_tokens": -1,
                          "total_tokens": 3.5, "cost": float("inf")}},
               {"operation": "review", "ms": float("inf"), "usage": []},
               {"operation": "private-text", "ms": 10}]},
])
def test_agent_metrics_reject_untrusted_fields_and_invalid_numbers(agent):
    attributes = langfuse_local._agent_attributes(agent)
    serialized = json.dumps(attributes, allow_nan=False)
    assert "private-text" not in serialized
    assert not any("tokens" in a["key"] or "cost" in a["key"] or "duration" in a["key"]
                   for a in attributes)


@pytest.mark.parametrize(("reason", "expected"), [("http_429", "http_error"),
    ("private upstream text", "unavailable"), ([], "unavailable"), ("timeout", "timeout")])
def test_agent_fallback_reason_is_a_fixed_code(reason, expected):
    assert langfuse_local._agent_attributes({"fallback": reason}) == [
        {"key": "langfuse.observation.metadata.agent_fallback", "value": {"stringValue": expected}}]


def test_unavailable_receiver_preserves_site_search(local_env, catalogue, caplog):
    failures = Queue()

    def fail(*args, **kwargs):
        failures.put(True)
        raise ConnectionRefusedError("synthetic receiver failure")

    with patch.object(langfuse_local.http.client, "HTTPConnection") as connection:
        connection.return_value.request.side_effect = fail
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            state = site.RequestHandlerClass.state
            for _ in range(2):
                assert state.search("synthetic-query-marker", 1)["stub"] is True
                assert failures.get(timeout=2)
    assert caplog.text.count("Local Langfuse did not accept search metrics") == 1
    assert "synthetic receiver failure" not in caplog.text


def test_http_site_to_loopback_collector(local_env, catalogue, monkeypatch):
    sent = Queue()

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent.put((self.path, body))
            self.send_response(200)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as collector:
        monkeypatch.setenv("IVI_LANGFUSE_HOST", f"http://127.0.0.1:{collector.server_port}")
        with server.make_server("127.0.0.1", 0, force_stub=True, web=server.SEANS_WEB_DIR) as site:
            threads = [threading.Thread(target=httpd.serve_forever, daemon=True) for httpd in (collector, site)]
            for thread in threads:
                thread.start()
            try:
                client = build_opener(ProxyHandler({}))
                site_url = f"http://127.0.0.1:{site.server_port}"
                with client.open(site_url + "/api/health", timeout=2) as response:
                    health = response.read()
                assert json.loads(health)["status"] == "ok"
                assert b"synthetic-public" not in health and b"synthetic-secret" not in health
                assert b"IVI_LANGFUSE" not in health
                request = Request(site_url + "/api/search",
                                  data=json.dumps({"query": "synthetic-query-marker", "k": 1}).encode(),
                                  headers={"Content-Type": "application/json"})
                with client.open(request, timeout=2) as response:
                    assert len(json.load(response)["hits"]) == 1
                path, body = sent.get(timeout=2)
                assert path == "/api/public/otel/v1/traces"
                span = body["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
                assert span["name"] == "search"
                assert span["attributes"][-1]["value"] == {"intValue": "1"}
            finally:
                site.shutdown()
                collector.shutdown()
                for thread in threads:
                    thread.join(timeout=2)


def test_dialog_http_reports_actual_planner_calls_without_content(local_env, planner_session, monkeypatch):
    from ivi_agent.planner.llm import LLMError
    from ivi_agent.planner.router import PlannerRouter
    from ivi_agent.planner.testing import ScriptedClient

    def step(action, source, tool="catalog_filter", done=True, **args):
        return json.dumps({"action": action, "done": done, "calls": [{"id": "private-call-id", "tool": tool,
                                                                      "source": source, **args}]})

    query = "французские комедии"
    refinement = "после 2015"
    question = "сравни первые два"
    replies = [step("new_search", query, genres_all=["Комедии"], countries_any=["Франция"]),
               step("refine", refinement, done=False, year_min=2015), step("refine", refinement, year_min=2015),
               step("discuss", question, tool="discuss_selection", question=question), LLMError("timeout")]

    class Client(ScriptedClient):
        def complete(self, *args, **kwargs):
            call = len(self.calls)
            response = super().complete(*args, **kwargs)
            if call == 1:
                response.cost_rub = 0.125
            if call == 2:
                response.usage.pop("total_tokens")
            return response

    client = Client(replies, repeat_last=False, model="private-provider-model")
    monkeypatch.setattr(planner_session, "planner", PlannerRouter(planner_session, client=client))
    sent = Queue()

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            sent.put(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as collector:
        monkeypatch.setenv("IVI_LANGFUSE_HOST", f"http://127.0.0.1:{collector.server_port}")
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            monkeypatch.setattr(site.RequestHandlerClass.state, "_dialog_agent", lambda: planner_session)
            threads = [threading.Thread(target=httpd.serve_forever, daemon=True) for httpd in (collector, site)]
            for thread in threads:
                thread.start()
            try:
                opener = build_opener(ProxyHandler({}))

                def search(text, **options):
                    request = Request(f"http://127.0.0.1:{site.server_port}/api/search", data=json.dumps({
                        "query": text, "k": 2, "conversation_id": "private-conversation", **options}).encode(),
                                      headers={"Content-Type": "application/json"})
                    with opener.open(request, timeout=5) as response:
                        result = json.load(response)
                    body = sent.get(timeout=2)
                    for marker in (query, refinement, question, "private-conversation", "private-call-id",
                                   "private-provider-model", "synthetic-secret", "raw_plan", "generation_id",
                                   result["trace_id"], *(hit["item"]["uid"] for hit in result["hits"])):
                        assert marker.encode() not in body
                    span = json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
                    fields = {a["key"].rsplit(".", 1)[1]: next(iter(a["value"].values())) for a in span["attributes"]}
                    assert fields["result_count"] == str(len(result["hits"]))
                    return result, fields

                first, metrics = search(query)
                assert metrics["agent_plan_calls"] == "1" and metrics["agent_plan_outcome"] == "success"
                assert int(metrics["agent_plan_total_tokens_reported"]) == first["trace"]["usage"]["total_tokens"]
                assert "agent_plan_cost_rub_reported" not in metrics
                page, page_metrics = search(query, cursor=first["next_cursor"])
                assert page_metrics == {"channel": "cache", "result_count": "2"}
                assert page["trace_id"] == first["trace_id"] and page["hits"] != first["hits"]
                assert len(client.calls) == 1
                refined, metrics = search(refinement, context=first["context"])
                turns = refined["trace"]["turns"]
                assert len(turns) == 2 and metrics["agent_plan_retries"] == "1"
                assert metrics["agent_plan_calls"] == metrics["planner_validation_count"] == "2"
                assert metrics["agent_plan_duration_ms"] == pytest.approx(sum(t["llm_call_ms"] for t in turns))
                assert metrics["planner_validation_duration_ms"] == pytest.approx(sum(t["validation_ms"] for t in turns))
                assert metrics["agent_plan_total_tokens_reported_calls"] == metrics["agent_plan_cost_rub_reported_calls"] == "1"
                assert metrics["agent_plan_cost_rub_reported"] == 0.125 and refined["trace"]["cost_rub"] is None
                discussion, metrics = search(question, context=refined["context"])
                assert discussion["discussion_kind"] == "comparison" and discussion["hits"] == refined["hits"]
                assert metrics["agent_plan_calls"] == "1"
                fallback, metrics = search(query)
                assert fallback["trace"]["fallback_reason"] == metrics["planner_fallback_reason"] == "llm_timeout"
                assert metrics["agent_plan_calls"] == "1" and metrics["agent_plan_outcome"] == "failed"
                assert metrics["agent_plan_duration_ms"] == fallback["trace"]["planner_turns"][0]["llm_call_ms"]
                assert "agent_plan_total_tokens_reported" not in metrics
                assert "planner_validation_count" not in metrics
                assert len(client.calls) == 5
            finally:
                site.shutdown()
                collector.shutdown()
                for thread in threads:
                    thread.join(timeout=2)
