"""Маршрутизатор планировщика (T-0040): любой отказ модели даёт прежний локальный разбор с причиной в трассе."""
import json
import time

import pytest

from ivi_agent.planner.llm import LLMError
from ivi_agent.planner.loop import AgentLoop
from ivi_agent.planner.router import PlannerRouter, planner_status, router_from_env
from ivi_agent.planner.testing import ScriptedClient
from ivi_agent.planner.tools import Tools
from ivi_agent.session_search import InvalidContext

QUERY = "французские комедии до 2010 года"
FILTER = json.dumps({"action": "new_search", "done": True, "calls": [{
    "id": "c1", "tool": "catalog_filter", "source": QUERY, "genres_all": ["Комедии"], "countries_any": ["Франция"],
    "year_max": 2010}]}, ensure_ascii=False)


def local(session, query, context=None):
    return [hit.item.uid for hit in session.search(query, context, use_planner=False).response.hits]


@pytest.mark.parametrize("response, reason", [
    (LLMError("timeout", "более 8 с"), "llm_timeout"),
    (LLMError("http", "HTTP 500"), "llm_http"),
    (TimeoutError(), "llm_timeout"),
    ("это не JSON", "plan_rejected"),
    ('{"action": "new_search", "calls": [{"id": "c1", "tool": "magic", "source": "x"}]}', "plan_rejected"),
    ('{"action": "new_search", "calls": []}', "empty_plan"),
    # Единственный вызов отброшен проверкой (источника нет в реплике) — пригодного плана нет.
    ('{"action": "new_search", "calls": [{"id": "c1", "tool": "plot_dense", "source": "про пиратов", '
     '"query": "пираты"}]}', "empty_plan"),
])
def test_any_planner_failure_falls_back_to_local_parser(planner_session, response, reason):
    router = PlannerRouter(planner_session, client=ScriptedClient([response]), mode="on")
    result = router.search(QUERY)
    trace = result.response.trace
    assert trace["planner"] == "fallback" and trace["fallback_reason"] == reason
    assert [hit.item.uid for hit in result.response.hits] == local(planner_session, QUERY)


def test_tool_exception_falls_back(planner_session, monkeypatch):
    def broken(self, call, ctx):
        raise RuntimeError("index exploded")

    monkeypatch.setattr(Tools, "_catalog_filter", broken)
    result = PlannerRouter(planner_session, client=ScriptedClient([FILTER]), mode="on").search(QUERY)
    assert result.response.trace["fallback_reason"] == "tool_error:catalog_filter"
    assert result.response.hits


@pytest.mark.parametrize("stage", ["validate_step", "_fuse", "_answer"])
def test_internal_failure_preserves_planner_call_metrics(planner_session, monkeypatch, stage):
    from ivi_agent.langfuse_local import _planner_attributes

    def broken(*args, **kwargs):
        raise RuntimeError("internal failure")

    client = ScriptedClient([FILTER])
    loop = AgentLoop(planner_session, client)
    monkeypatch.setattr(loop.api if stage == "validate_step" else loop, stage, broken)
    result = PlannerRouter(planner_session, client=client, loop=loop).search(QUERY)
    trace = result.response.trace
    expected = local(planner_session, QUERY)
    assert expected and [hit.item.uid for hit in result.response.hits] == expected
    assert trace["fallback_reason"] == "internal_error:RuntimeError"
    metrics = {a["key"].rsplit(".", 1)[1]: next(iter(a["value"].values())) for a in _planner_attributes(trace)}
    assert metrics["planner"] == "fallback" and metrics["planner_fallback_reason"] == "internal_error"
    assert metrics["agent_plan_calls"] == str(len(client.calls)) == "1"
    assert metrics["agent_plan_outcome"] == "success"


def test_budget_exceeded_falls_back_and_bounds_call_timeout(planner_session):
    class SlowClient(ScriptedClient):
        def complete(self, messages, schema, **kwargs):
            time.sleep(0.3)
            return super().complete(messages, schema, **kwargs)

    client = SlowClient([FILTER])
    loop = AgentLoop(planner_session, client, budget_s=0.2, timeout_s=8)
    result = PlannerRouter(planner_session, client=client, mode="on", loop=loop).search(QUERY)
    assert result.response.trace["fallback_reason"] == "budget_exceeded"
    assert client.timeouts[0] <= 0.2


def test_missing_key_or_off_mode(planner_session):
    on = PlannerRouter(planner_session, client=None, mode="on")
    assert on.status == "fallback"
    result = on.search(QUERY)
    assert result.response.trace["fallback_reason"] == "no_api_key"
    off = PlannerRouter(planner_session, client=ScriptedClient([FILTER]), mode="off")
    assert off.status == "off" and "planner" not in off.search(QUERY).response.trace
    assert off.client.calls == []


def test_invalid_context_is_a_client_error(planner_session):
    router = PlannerRouter(planner_session, client=ScriptedClient([FILTER]), mode="on")
    with pytest.raises(InvalidContext):
        router.search(QUERY, {"turns": "not a list"})


def test_environment_selects_the_route(planner_session, monkeypatch):
    from ivi_agent.planner.contract import version_fields

    for name in ("DEEPSEEK_API_KEY", "ROUTERAI_API_KEY", "IVI_PLANNER_KEY_PROXY", "IVI_PLANNER_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IVI_PLANNER", "auto")
    assert router_from_env(planner_session) is None                     # без ключа — прежний разбор 1:1
    assert planner_status(None) == {"planner": "fallback", "planner_model": None, "intent": "off", **version_fields()}
    monkeypatch.setenv("IVI_PLANNER", "off")
    assert planner_status(None) == {"planner": "off", "planner_model": None, "intent": "off", **version_fields()}
    monkeypatch.setenv("IVI_PLANNER", "on")
    router = router_from_env(planner_session)
    assert router is not None and router.status == "fallback"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key-not-real")
    router = router_from_env(planner_session)
    assert router.status == "llm" and router.model and "test-key" not in json.dumps(planner_status(router))


def test_session_search_hook_routes_dialog_through_planner(planner_session):
    router = PlannerRouter(planner_session, client=ScriptedClient([FILTER]), mode="on")
    planner_session.planner = router
    try:
        result = planner_session.search(QUERY)
    finally:
        planner_session.planner = None
    assert result.response.trace["planner"] == "llm"


def test_server_dialog_records_planner_trace_and_health(planner_session, tmp_path):
    from ivi_agent import server

    trace_log = tmp_path / "trace.jsonl"
    state = server.State(scenes_path=tmp_path / "absent.db", trace_log=trace_log)
    state._agent, state._stub, state._dialog = planner_session.base, False, planner_session
    selection_step = json.dumps({"action": "discuss", "done": True, "calls": [{
        "id": "c1", "tool": "discuss_selection", "source": "сравни первые два", "question": "сравни первые два"}]},
        ensure_ascii=False)
    client = ScriptedClient([FILTER, selection_step])
    planner_session.planner = PlannerRouter(planner_session, client=client, mode="on")
    try:
        first = state.search_dialog(QUERY, 3, "planner-conversation", None, None)
        assert first["status"] == "ok" and first["trace"]["planner"] == "llm"
        assert state.health("legacy")["planner"] == "llm"
        assert state.health("legacy")["planner_model"] == "scripted/test"
        record = json.loads(trace_log.read_text().splitlines()[-1])
        assert record["planner"] == "llm" and record["trace"]["turns"][0]["raw_plan"] == FILTER
        second = state.search_dialog("а сравни первые два", 3, "planner-conversation", first["context"], None)
        # Модель получила открытую подборку и ответила по ней без нового поиска.
        sent = json.loads(client.calls[1][-1]["content"])
        assert [row["uid"] for row in sent["selection"][:3]] == [hit["item"]["uid"] for hit in first["hits"]]
        assert second["discussion_kind"] == "comparison" and second["selection_unchanged"]
        assert [hit["item"]["uid"] for hit in second["hits"]] == [hit["item"]["uid"] for hit in first["hits"]]
        assert first["hits"][0]["item"]["title"] in second["message"]
    finally:
        planner_session.planner = None


def test_langfuse_exports_only_planner_mode_and_reason_code():
    from ivi_agent.langfuse_local import _planner_attributes

    values = {a["key"].rsplit(".", 1)[1]: next(iter(a["value"].values())) for a in _planner_attributes(
        {"planner": "fallback", "fallback_reason": "tool_error:private_key", "stopped": "private_marker"})}
    assert values == {"planner": "fallback", "planner_fallback_reason": "tool_error", "agent_plan_calls": "0"}
