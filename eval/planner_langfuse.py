"""Публикация результатов оценки планировщика на локальном Langfuse v4."""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urlsplit

from eval.gold import graded_gold

METRICS = ("p@3", "ndcg@10", "viol_hits")
ENVIRONMENT = "planner-eval"
BATCH_SIZE = 25
LOOPBACK = {"localhost": "127.0.0.1", "127.0.0.1": "127.0.0.1", "::1": "::1"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _id(*parts: Any) -> str:
    return hashlib.sha256(_json(parts).encode()).hexdigest()


def _batches(items: list[dict]) -> Iterator[list[dict]]:
    for offset in range(0, len(items), BATCH_SIZE):
        yield items[offset:offset + BATCH_SIZE]


class LangfuseClient:
    def __init__(self) -> None:
        host = urlsplit(os.getenv("IVI_LANGFUSE_HOST", "http://127.0.0.1:3000"))
        public = os.getenv("IVI_LANGFUSE_PUBLIC_KEY", "")
        secret = os.getenv("IVI_LANGFUSE_SECRET_KEY", "")
        if (host.scheme != "http" or host.hostname not in LOOPBACK or not host.port or host.username is not None
                or host.path not in ("", "/") or host.query or host.fragment):
            raise ValueError("IVI_LANGFUSE_HOST должен указывать на HTTP-порт loopback")
        if not public or not secret:
            raise ValueError("нужны ключи локального проекта IVI_LANGFUSE_PUBLIC_KEY и IVI_LANGFUSE_SECRET_KEY")
        credentials = base64.b64encode(f"{public}:{secret}".encode()).decode("ascii")
        self.connection = http.client.HTTPConnection(LOOPBACK[host.hostname], host.port, timeout=10)
        self.headers = {"Authorization": f"Basic {credentials}", "Content-Type": "application/json",
                        "x-langfuse-ingestion-version": "4"}

    def close(self) -> None:
        self.connection.close()

    def request(self, method: str, endpoint: str, body: Any = None, *, absent_ok: bool = False) -> dict:
        try:
            self.connection.request(method, f"/api/public/{endpoint}",
                                    body=_json(body).encode() if body is not None else None, headers=self.headers)
            with self.connection.getresponse() as response:
                raw, status = response.read(), response.status
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"приёмник не ответил на {method} {endpoint} ({type(exc).__name__})") from None
        if status == 404 and absent_ok:
            return {}
        if status not in (200, 201, 202, 204):
            raise RuntimeError(f"{method} {endpoint} вернул HTTP {status}")
        return json.loads(raw) if raw else {}


def _item_data(cases: list[dict], catalog: dict, rows: list[dict]) -> list[dict]:
    by_id = {case["id"]: case for case in cases}
    items = []
    seen = set()
    for row in rows:
        case_id = row["id"]
        case = by_id.get(case_id)
        if case is None or case["query"] != row.get("query") or case_id in seen:
            raise ValueError("отчёт содержит неизвестный или повторный запрос из eval")
        seen.add(case_id)
        items.append({"input": {"query": case["query"]},
                      "expectedOutput": {"grades": graded_gold(case, catalog),
                                         "constraints": case["expected_constraints"]},
                      "metadata": {"case_id": case_id, "suite": case["suite"], "split": case["split"]}})
    return items


def _run_metadata(meta: dict, dataset_version: str) -> dict[str, str]:
    replay = meta.get("replay") or {}
    values = {"corpus_version": _id(meta["corpus"]), "dataset_version": dataset_version,
              "contract_version": meta.get("planner_contract_version"),
              "prompt_version": replay.get("prompt_version") or meta.get("planner_prompt_version") or meta.get("prompts_sha256"),
              "configured_prompt_version": meta.get("planner_prompt_version") if replay else None,
              "provider": meta.get("provider"), "provider_route": meta.get("route"), "model": meta.get("model"),
              "revision": meta.get("revision"), "mode": "replay" if replay else "recorded", "split": meta["split"]}
    return {key: value for key, value in values.items() if isinstance(value, str)}


def _span(experiment: dict, item_id: str, item: dict, row: dict, start_ns: int) -> dict:
    trace_id = _id(experiment["langfuse.experiment.id"], item_id)[:32]
    span_id = _id(trace_id, "planner-eval")[:16]
    output = {key: row.get(key) for key in ("shown", "planner", "fallback_reason", *METRICS)}
    attrs = {**experiment, "langfuse.experiment.item.id": item_id,
             "langfuse.experiment.item.root_observation_id": span_id,
             "langfuse.experiment.item.expected_output": _json(item["expectedOutput"]),
             "langfuse.experiment.item.metadata.case_id": item["metadata"]["case_id"],
             "langfuse.observation.input": _json(item["input"]), "langfuse.observation.output": _json(output),
             "langfuse.environment": ENVIRONMENT}
    elapsed = row.get("latency_ms") or 0
    return {"traceId": trace_id, "spanId": span_id, "name": "planner-eval",
            "startTimeUnixNano": str(start_ns), "endTimeUnixNano": str(start_ns + max(0, round(elapsed * 1_000_000))),
            "attributes": [{"key": key, "value": {"stringValue": value}} for key, value in attrs.items()]}


def _scores(target: dict, statistics: dict, timestamp: str, names: tuple[str, ...] = METRICS) -> list[dict]:
    records = []
    for name in names:
        value = statistics.get(name)
        if type(value) in (float, int) and math.isfinite(value):
            records.append({**target, "id": _id(target, name)[:32], "timestamp": timestamp,
                            "name": name, "value": value, "dataType": "NUMERIC", "environment": ENVIRONMENT})
    return records


def publish_run(dataset_name: str, run_name: str, cases: list[dict], catalog: dict, report: dict) -> dict:
    rows = report["per_query"]["planner"]
    if not rows:
        raise ValueError("отчёт не содержит оценённых запросов")
    meta = report["meta"]
    items = _item_data(cases, catalog, rows)
    dataset_version = _id(meta["corpus"], sorted(items, key=lambda item: item["metadata"]["case_id"]))
    try:
        record_time = datetime.fromisoformat(meta.get("timestamp") or meta.get("date") or "")
    except (TypeError, ValueError):
        raise ValueError("в отчёте отсутствует корректная дата прогона") from None
    if record_time.tzinfo is None:
        record_time = record_time.replace(tzinfo=timezone.utc)
    timestamp = record_time.isoformat()
    start_ns = int(record_time.timestamp() * 1_000_000_000)
    run_metadata = _run_metadata(meta, dataset_version)

    with closing(LangfuseClient()) as client:
        dataset = client.request("GET", "v2/datasets/" + quote(dataset_name, safe=""), absent_ok=True)
        if dataset and (dataset.get("metadata") or {}).get("dataset_version") != dataset_version:
            raise ValueError("под этим именем уже опубликован другой набор или снимок корпуса")
        if not dataset:
            dataset = client.request("POST", "v2/datasets", {
                "name": dataset_name, "description": "Запросы из eval/ для сравнения планировщика.",
                "metadata": {"dataset_version": dataset_version, "corpus": meta["corpus"]},
            })
        dataset_id = dataset["id"]
        experiment_id = _id(dataset_id, run_name, timestamp, run_metadata)[:32]
        experiment = {"langfuse.experiment.id": experiment_id, "langfuse.experiment.name": run_name,
                      "langfuse.experiment.dataset.id": dataset_id,
                      "langfuse.experiment.description": "Оценки из локального JSON-отчёта planner_eval.",
                      **{f"langfuse.experiment.metadata.{key}": value for key, value in run_metadata.items()}}
        spans, scores = [], []
        for item, row in zip(items, rows, strict=True):
            item_id = _id(dataset_id, item["metadata"]["case_id"])
            client.request("POST", "dataset-items", {**item, "id": item_id, "datasetName": dataset_name})
            span = _span(experiment, item_id, item, row, start_ns)
            spans.append(span)
            scores.extend(_scores({"traceId": span["traceId"], "observationId": span["spanId"]}, row, timestamp))
        for batch in _batches(spans):
            response = client.request("POST", "otel/v1/traces", {
                "resourceSpans": [{"scopeSpans": [{"spans": batch}]}],
            })
            if int((response.get("partialSuccess") or {}).get("rejectedSpans", 0)):
                raise RuntimeError("Langfuse отклонил часть наблюдений эксперимента")
        scores.extend(_scores({"datasetRunId": experiment_id}, report["planner"]["summary"]["overall"], timestamp))
        for batch in _batches(scores):
            client.request("POST", "scores", batch)
    return {"dataset_id": dataset_id, "experiment_id": experiment_id, "items": len(items), "scores": len(scores)}
