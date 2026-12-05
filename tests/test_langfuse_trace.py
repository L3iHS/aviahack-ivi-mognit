import json
from queue import Queue
from unittest.mock import patch

from ivi_agent import langfuse_local, server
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
