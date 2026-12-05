import json

import pytest

from eval import planner_langfuse


def test_eval_publication_links_run_and_only_sends_selected_fields(monkeypatch):
    calls = []

    class Receiver:
        def request(self, method, endpoint, body=None, **options):
            calls.append((method, endpoint, body))
            if endpoint == "v2/datasets":
                return {"id": "dataset-id"}
            return {}

        def close(self):
            pass

    monkeypatch.setattr(planner_langfuse, "LangfuseClient", Receiver)
    monkeypatch.setattr(planner_langfuse, "graded_gold", lambda *_: {"m:1": 2})
    case = {"id": "F01", "query": "комедии", "expected_constraints": {}, "split": "dev", "suite": "bench"}
    overall = {"p@3": 0.5, "ndcg@10": None, "viol_hits": 0}
    report = {"meta": {"timestamp": "2026-12-05T19:00:00+00:00", "split": "dev", "corpus": {"sha": "test"},
                       "planner_contract_version": "contract", "planner_prompt_version": "prompt"},
              "planner": {"summary": {"overall": overall}},
              "per_query": {"planner": [{"id": "F01", "query": "комедии", "shown": ["m:1"],
                                         "raw_plan": "internal-debug-content", **overall}]}}

    result = planner_langfuse.publish_run("seans-dev", "first", [case], {}, report)
    saved_item = next(body for _, endpoint, body in calls if endpoint == "dataset-items")
    exported = next(body for _, endpoint, body in calls if endpoint == "otel/v1/traces")
    span = exported["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attributes = {attr["key"]: attr["value"]["stringValue"] for attr in span["attributes"]}
    assert attributes["langfuse.experiment.dataset.id"] == result["dataset_id"] == "dataset-id"
    assert attributes["langfuse.experiment.id"] == result["experiment_id"]
    assert attributes["langfuse.experiment.item.id"] == saved_item["id"]
    assert attributes["langfuse.experiment.item.root_observation_id"] == span["spanId"]
    assert attributes["langfuse.experiment.metadata.prompt_version"] == "prompt"
    assert attributes["langfuse.experiment.metadata.contract_version"] == "contract"
    assert "internal-debug-content" not in json.dumps(calls)
    scores = next(body for _, endpoint, body in calls if endpoint == "scores")
    assert {s["name"] for s in scores} == {"p@3", "viol_hits"}
    assert len(scores) == result["scores"] == 4

    calls.clear()
    report["per_query"]["planner"][0]["query"] = "запрос вне набора"
    with pytest.raises(ValueError, match="неизвестный или повторный запрос"):
        planner_langfuse.publish_run("seans-dev", "first", [case], {}, report)
    assert not calls
