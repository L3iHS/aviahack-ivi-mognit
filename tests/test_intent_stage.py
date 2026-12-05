import json

import pytest

from ivi_agent.planner.llm import LLMError
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.planner.testing import ScriptedClient


@pytest.mark.parametrize("planner_fails", [False, True])
def test_intent_timeout_leaves_one_planner_attempt(planner_session, monkeypatch, planner_fails):
    monkeypatch.setenv("IVI_INTENT", "on")
    monkeypatch.setenv("IVI_INTENT_TIMEOUT_S", "5")
    query = "французские комедии"
    successful = json.dumps({"action": "new_search", "calls": [{"id": "f", "tool": "catalog_filter",
        "source": query, "genres_all": ["Комедии"], "countries_any": ["Франция"]}]})
    planner_reply = LLMError("timeout") if planner_fails else successful
    client = ScriptedClient([LLMError("timeout"), planner_reply], repeat_last=False)
    result = PlannerRouter(planner_session, client, budget_s=2).search(query)
    trace = result.response.trace
    assert trace["intent"]["mode"] == "skipped" and trace["intent"]["reason"] == "llm_timeout"
    assert trace["planner"] == ("fallback" if planner_fails else "llm")
    assert len(client.calls) == 2 and 0 < client.timeouts[0] <= 1
    assert client.timeouts[1] <= 2
    assert "intents" not in result.interpretation
    assert "intent_ids" not in json.dumps(client.schemas[1])


def test_intent_b3_repairs_uncovered_must_once_before_search(planner_session, monkeypatch):
    monkeypatch.setenv("IVI_INTENT", "on")
    query = "французские комедии"
    intents = [{"id": "i1", "kind": "country", "value": "французские", "source": "французские"},
               {"id": "i2", "kind": "genre", "value": "комедии", "source": "комедии"}]
    frame = json.dumps({"dialog_act": "new_search", "intents": intents}, ensure_ascii=False)

    def plan(ids):
        return json.dumps({"action": "new_search", "calls": [{"id": "a", "tool": "catalog_filter", "intent_ids": ids,
                            "countries_any": ["Франция"], "genres_all": ["Комедии"]}]}, ensure_ascii=False)

    client = ScriptedClient([frame, plan(["i2"]), plan(["i1", "i2"])], repeat_last=False)
    result = PlannerRouter(planner_session, client).search(query)
    trace = result.response.trace
    assert trace["planner"] == "llm" and trace["intent"]["plan_repair"] is True
    first, second = trace["turns"]
    assert first["intent_missing"] == ["i1"] and "calls" not in first
    assert set(second["calls"][0]["intent_ids"]) == {"i1", "i2"}
    assert all(hit.item.country == "Франция" for hit in result.response.hits)
