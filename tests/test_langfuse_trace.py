import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivi_agent import langfuse_local, server
from ivi_agent.langfuse_trace import DialogTrace
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.planner.testing import ScriptedClient


def test_debug_dialog_masks_protected_fields_and_keeps_plan_tree(planner_session, monkeypatch):
    monkeypatch.setenv("IVI_LANGFUSE_CONTENT", "1")
    monkeypatch.delenv("IVI_LANGFUSE_ENABLED", raising=False)
    assert langfuse_local.LocalLangfuse.from_env() is None
    monkeypatch.setenv("IVI_LANGFUSE_ENABLED", "1")
    monkeypatch.setenv("IVI_LANGFUSE_HOST", "http://127.0.0.1:3210")
    monkeypatch.setenv("IVI_LANGFUSE_PUBLIC_KEY", "test-public-key")
    monkeypatch.setenv("IVI_LANGFUSE_SECRET_KEY", "test-private-key")
    monkeypatch.setenv("ROUTERAI_API_KEY", "private-provider-credential")
    text = "французские комедии"
    plan = {"action": "new_search", "calls": [{"id": "f", "tool": "catalog_filter",
             "source": text, "genres_all": ["Комедии"], "countries_any": ["Франция"]}]}
    invalid = {**plan, "reasoningContent": "hidden-reasoning", "headers": {"Cookie": "hidden-cookie"},
               "api_key": "hidden-credential", "subtitles": ["hidden-subtitle"]}
    client = ScriptedClient([json.dumps(plan), json.dumps(invalid)])
    monkeypatch.setattr(planner_session, "planner", PlannerRouter(planner_session, client=client))
    sent = Queue()

    def spans():
        path, body = sent.get(timeout=2)
        assert path == "/api/public/otel/v1/traces"
        assert all(marker not in body for marker in (b"hidden-reasoning", b"hidden-cookie", b"hidden-credential",
                                                    b"hidden-subtitle", b"test-private-key", b"private-provider-credential"))
        return json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"]

    def fields(span):
        return {entry["key"]: next(iter(entry["value"].values())) for entry in span["attributes"]}

    with patch.object(langfuse_local.http.client, "HTTPConnection") as connection:
        connection.return_value.request.side_effect = lambda method, path, *, body, headers: sent.put((path, body))
        connection.return_value.getresponse.return_value.__enter__.return_value.status = 200
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            state = site.RequestHandlerClass.state
            monkeypatch.setattr(state, "_dialog_agent", lambda: planner_session)
            result = state.search_dialog(text, 2, "private-conversation", None, None)
            root, turn, generation, validation, tool, fusion = spans()
            assert [item["name"] for item in (root, turn, generation, validation, tool, fusion)] == [
                "search_dialog", "planner_turn", "agent_step", "validate_plan", "catalog_filter", "fuse_sources"]
            assert "parentSpanId" not in root and turn["parentSpanId"] == root["spanId"]
            assert all(child["parentSpanId"] == turn["spanId"] for child in (generation, validation, tool, fusion))
            assert all(int(root["startTimeUnixNano"]) <= int(child["startTimeUnixNano"])
                       <= int(child["endTimeUnixNano"]) <= int(root["endTimeUnixNano"])
                       for child in (turn, generation, validation, tool, fusion))
            gen = fields(generation)
            assert gen["langfuse.session.id"] == "private-conversation"
            assert json.loads(gen["langfuse.observation.output"]) == plan
            assert json.loads(gen["langfuse.observation.usage_details"])["total"] == result["trace"]["usage"]["total_tokens"]
            assert fields(tool)["langfuse.observation.type"] == "tool"
            assert json.loads(fields(tool)["langfuse.observation.input"])["genres_all"] == ["Комедии"]
            path, data = sent.get(timeout=2)
            assert path == "/api/public/scores"
            assert json.loads(data)[0]["value"] == "ok"

            fallback = state.search_dialog(text, 2, "private-conversation", None, None)
            failed = {item["name"]: item for item in spans()}
            assert fallback["trace"]["fallback_reason"] == "plan_rejected"
            assert "local_search" in failed
            assert fields(failed["validate_plan"])["langfuse.observation.level"] == "ERROR"
            assert json.loads(fields(failed["agent_step"])["langfuse.observation.output"]) == plan
            path, data = sent.get(timeout=2)
            assert path == "/api/public/scores"
            assert json.loads(data)[0]["value"] == "fallback"


@pytest.mark.parametrize("raw", [
    'reasoning_content: PRIVATE_MODEL_TEXT',
    '{reasoning_content: "PRIVATE_MODEL_TEXT"',
    '```json\n{"reasoning_content": "PRIVATE_MODEL_TEXT"\n```',
    '"reasoning_content: PRIVATE_MODEL_TEXT"',
    '["PRIVATE_MODEL_TEXT"]',
    'PRIVATE_MODEL_TEXT' * 12_000,
])
def test_malformed_model_output_is_bounded_at_loopback_receiver(raw):
    sent = Queue()

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            sent.put((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as collector:
        worker = threading.Thread(target=collector.serve_forever, daemon=True)
        worker.start()
        exporter = langfuse_local.LocalLangfuse("127.0.0.1", collector.server_port, "synthetic", content=True)
        try:
            debug = exporter.debug_dialog("synthetic query", "synthetic session", "synthetic snapshot")
            debug.generation(SimpleNamespace(), [], {}, 20, 30, {"raw_plan": raw, "llm_call_ms": 1})
            debug.finish({"planner": "fallback", "fallback_reason": "plan_rejected"}, "ok")
            exporter.record(langfuse_local.Operation.DIALOG, langfuse_local.Channel.SESSION, 10, 40, 0, debug=debug)
            path, body = sent.get(timeout=2)
            assert path == "/api/public/otel/v1/traces"
            assert b"PRIVATE_MODEL_TEXT" not in body and len(body) < 10_000
            spans = json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"]
            generation = next(span for span in spans if span["name"] == "agent_step")
            output = next(attr["value"]["stringValue"] for attr in generation["attributes"]
                          if attr["key"] == "langfuse.observation.output")
            assert json.loads(output) == {"redacted": "unstructured_or_oversized_model_output", "characters": len(raw)}
            assert json.loads(sent.get(timeout=2)[1])[0]["value"] == "fallback"
        finally:
            exporter.close()
            collector.shutdown()
            worker.join(timeout=2)


def test_structured_generation_preserves_plan_and_masks_nested_bare_labels():
    debug = DialogTrace("query", "session", "snapshot", ())
    plan = {"action": "new_search", "calls": [], "headers": {"Cookie": "PRIVATE_COOKIE"},
            "note": "reasoning_content = PRIVATE_MODEL_TEXT"}
    output = debug._generation_output("```json\n" + json.dumps(plan) + "\n```")
    assert output["action"] == "new_search" and output["calls"] == []
    assert "PRIVATE" not in json.dumps(output) and "headers" not in output


def test_dialog_root_keeps_actual_start_and_off_score(planner_session, monkeypatch):
    monkeypatch.setenv("IVI_PLANNER", "off")
    monkeypatch.setenv("IVI_LANGFUSE_ENABLED", "1")
    monkeypatch.setenv("IVI_LANGFUSE_CONTENT", "1")
    monkeypatch.setenv("IVI_LANGFUSE_PUBLIC_KEY", "synthetic-public")
    monkeypatch.setenv("IVI_LANGFUSE_SECRET_KEY", "synthetic-private")
    monkeypatch.setattr(planner_session, "planner", None)
    sent = Queue()
    original_serialize = server.serialize_response
    original_time = server.time.time_ns
    request_start = original_time()

    def serialize(*args, **kwargs):
        # Simulate serialization/logging completing long after the measured search.
        monkeypatch.setattr(server.time, "time_ns", lambda: request_start + 10_000_000_000)
        return original_serialize(*args, **kwargs)

    monkeypatch.setattr(server, "serialize_response", serialize)
    with patch.object(langfuse_local.http.client, "HTTPConnection") as connection:
        connection.return_value.request.side_effect = lambda method, path, *, body, headers: sent.put((path, body))
        connection.return_value.getresponse.return_value.__enter__.return_value.status = 200
        with server.make_server("127.0.0.1", 0, force_stub=True) as site:
            state = site.RequestHandlerClass.state
            monkeypatch.setattr(state, "_dialog_agent", lambda: planner_session)
            state.search_dialog("французские комедии", 2, "session", None, None)
            path, body = sent.get(timeout=2)
            assert path == "/api/public/otel/v1/traces"
            root = json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            assert request_start <= int(root["startTimeUnixNano"]) <= original_time()
            path, body = sent.get(timeout=2)
            assert path == "/api/public/scores"
            assert json.loads(body)[0]["value"] == "off"
