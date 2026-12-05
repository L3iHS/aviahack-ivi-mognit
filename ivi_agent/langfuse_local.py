"""Send allowlisted search metrics to a local Langfuse OTLP endpoint."""
from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import secrets
import threading
from enum import Enum
from queue import Empty, Full, Queue
from urllib.parse import urlsplit

from .langfuse_trace import DialogTrace

LOG = logging.getLogger(__name__)
_ENDPOINT = "/api/public/otel/v1/traces"
_SCORES_ENDPOINT = "/api/public/scores"
_LOOPBACK = {"localhost": "127.0.0.1", "127.0.0.1": "127.0.0.1", "::1": "::1"}
_TIMEOUT = 0.25
_STAGE_STATUSES = {
    "catalogue": {"used"},
    "synopses": {"used", "no_story", "exact_quote_only"},
    "subtitles_fts": {"used", "no_story", "no_index", "whole_title_topic"},
    "subtitles_e5": {"used", "disabled", "no_story", "exact_quote_only", "exact_lexical_match",
                     "plot_intent", "short_query", "unavailable"},
    "bge_m3": {"used", "disabled", "no_story", "exact_quote_only", "short_query", "unavailable"},
}
_INT64_MAX = (1 << 63) - 1
_AGENT_VALUES = {
    "mode": {"local", "llm", "fallback"},
    "operation": {"search", "details", "comparison", "explanation", "clarification", "out_of_scope"},
    "route": {"catalogue", "title", "plot", "scene", "quote", "episode", "mood"},
    "retry_route": {"quote"},
}
_FAILURES = {"busy", "timeout", "network", "invalid_response", "unbound_span", "invalid_plan",
             "missing_selection", "invalid_question", "missing_focus", "invalid_tone", "unbound_tone",
             "partial_quote", "overlapping_quote", "condition_lost"}
_PLANNER_MODES = {"llm", "fallback"}
_PLANNER_REASONS = {
    "no_api_key", "llm_no_key", "llm_timeout", "llm_http", "llm_provider", "llm_empty", "llm_bad_json",
    "llm_error", "plan_rejected", "empty_plan", "budget_exceeded", "budget_exhausted", "unusable_followup",
    "tool_error", "planner_modules_missing", "internal_error",
}
_PLANNER_USAGE = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")


class Operation(str, Enum):
    SEARCH = "search"
    DIALOG = "search_dialog"
    PAGE = "search_page"


class Channel(str, Enum):
    CATALOGUE = "catalogue"
    STUB = "stub"
    BGE = "bge"
    SESSION = "session"
    CACHE = "cache"


def _retrieval_attributes(retrieval: object) -> list[dict]:
    attributes = []
    if not isinstance(retrieval, dict):
        return attributes
    for name, statuses in _STAGE_STATUSES.items():
        stage = retrieval.get(name)
        if not isinstance(stage, dict):
            continue
        prefix = f"langfuse.observation.metadata.retrieval_{name}"
        status = stage.get("status")
        if type(status) is str and status in statuses:
            attributes.append({"key": prefix + "_status", "value": {"stringValue": status}})
        count = stage.get("count")
        if type(count) is int and 0 <= count <= _INT64_MAX:
            attributes.append({"key": prefix + "_count", "value": {"intValue": str(count)}})
        duration = stage.get("ms")
        if type(duration) in (float, int) and 0 <= duration <= _INT64_MAX:
            attributes.append({"key": prefix + "_duration_ms", "value": {"doubleValue": duration}})
    attributes.extend(_occasion_attributes(retrieval.get("occasion")))
    attributes.extend(_rerank_attributes(retrieval.get("rerank")))
    return attributes


def _agent_attributes(agent: object) -> list[dict]:
    """Export bounded stage metrics, never model inputs, outputs or arbitrary strings."""
    if not isinstance(agent, dict):
        return []
    attributes = []

    def add(name, value, kind="stringValue"):
        attributes.append({"key": "langfuse.observation.metadata.agent_" + name,
                           "value": {kind: str(value) if kind == "intValue" else value}})

    for field, values in _AGENT_VALUES.items():
        value = agent.get(field)
        if type(value) is str and value in values:
            add(field, value)
    searches = agent.get("searches")
    if type(searches) is int and 0 <= searches <= 2:
        add("searches", searches, "intValue")
    if "fallback" in agent:
        reason = agent["fallback"]
        if type(reason) is str and reason in _FAILURES:
            add("fallback", reason)
        elif (type(reason) is str and len(reason) == 8 and reason.startswith("http_")
              and reason[5:].isdigit() and 100 <= int(reason[5:]) <= 599):
            add("fallback", "http_error")
        else:
            add("fallback", "unavailable")

    calls = agent.get("calls")
    if not isinstance(calls, list):
        return attributes
    # Current loop permits one plan and at most two reviews. Bound input even
    # when telemetry receives a malformed trace instead of an AgentLoop result.
    calls = calls[:3]
    for stage in ("plan", "review"):
        selected = [call for call in calls if isinstance(call, dict) and call.get("operation") == stage]
        if not selected:
            continue
        add(stage + "_calls", len(selected), "intValue")
        failed = sum("failure" in call for call in selected)
        add(stage + "_outcome", "success" if not failed else "failed" if failed == len(selected) else "mixed")
        durations = [call["ms"] for call in selected if type(call.get("ms")) in (int, float)
                     and 0 <= call["ms"] < 10**9]
        if durations:
            add(stage + "_duration_ms", sum(durations), "doubleValue")
        for field in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
            values = [call["usage"][field] for call in selected if isinstance(call.get("usage"), dict)
                      and type(call["usage"].get(field)) in (int, float)
                      and 0 <= call["usage"][field] < 10**9
                      and (field == "cost" or type(call["usage"][field]) is int)]
            if values:
                # Missing usage is unknown, never a zero-cost call. The number
                # of reporting calls makes partial provider accounting visible.
                add(stage + "_" + field + "_reported", sum(values), "doubleValue" if field == "cost" else "intValue")
                add(stage + "_" + field + "_reported_calls", len(values), "intValue")
    return attributes


def _planner_attributes(planner: object) -> list[dict]:
    """Экспортирует только фиксированные коды, счётчики и измеренные значения."""
    if not isinstance(planner, dict):
        return []
    mode = planner.get("planner")
    if type(mode) is not str or mode not in _PLANNER_MODES:
        return []
    attributes = []

    def add(name, value, kind="stringValue"):
        attributes.append({"key": "langfuse.observation.metadata." + name,
                           "value": {kind: str(value) if kind == "intValue" else value}})

    def outcome(failed, count):
        return "success" if not failed else "failed" if failed == count else "mixed"

    add("planner", mode)
    for field in ("fallback_reason", "stopped"):
        reason = planner.get(field)
        code = reason.partition(":")[0] if type(reason) is str else None
        if code in _PLANNER_REASONS:
            add("planner_" + field, code)
    turns = planner.get("turns" if mode == "llm" else "planner_turns")
    turns = turns[:3] if isinstance(turns, list) else []
    calls = [turn for turn in turns if isinstance(turn, dict) and _valid_measurement(turn.get("llm_call_ms"))
             and turn.get("llm_outcome") in ("success", "failed")]
    add("agent_plan_calls", len(calls), "intValue")
    if not calls:
        return attributes
    add("agent_plan_retries", len(calls) - 1, "intValue")
    add("agent_plan_duration_ms", round(sum(turn["llm_call_ms"] for turn in calls), 3), "doubleValue")
    add("agent_plan_outcome", outcome(sum(turn["llm_outcome"] == "failed" for turn in calls), len(calls)))
    validated = [turn for turn in calls if turn.get("validation_outcome") in ("accepted", "rejected")
                 and _valid_measurement(turn.get("validation_ms"))]
    if validated:
        add("planner_validation_count", len(validated), "intValue")
        add("planner_validation_duration_ms", round(sum(turn["validation_ms"] for turn in validated), 3), "doubleValue")
        add("planner_validation_outcome", outcome(sum(turn["validation_outcome"] == "rejected" for turn in validated),
                                                  len(validated)))
    returned = [turn["llm"] for turn in calls if isinstance(turn.get("llm"), dict)]
    for field in _PLANNER_USAGE:
        reported = [llm["usage"][field] for llm in returned if isinstance(llm.get("usage"), dict)
                    and type(llm["usage"].get(field)) is int and _valid_measurement(llm["usage"][field])]
        if reported:
            add("agent_plan_" + field + "_reported", sum(reported), "intValue")
            add("agent_plan_" + field + "_reported_calls", len(reported), "intValue")
    costs = [llm["cost_rub"] for llm in returned if _valid_measurement(llm.get("cost_rub"))]
    if costs:
        add("agent_plan_cost_rub_reported", round(sum(costs), 6), "doubleValue")
        add("agent_plan_cost_rub_reported_calls", len(costs), "intValue")
    return attributes


def _valid_measurement(value: object) -> bool:
    return type(value) in (float, int) and 0 <= value < 10**9


class LocalLangfuse:
    def __init__(self, host: str, port: int, credentials: str, *, content: bool = False,
                 redactions: tuple[str, ...] = ()) -> None:
        self._host = _LOOPBACK[host]
        self._port = port
        self._headers = {
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/json",
            "x-langfuse-ingestion-version": "4",
        }
        self._content = content
        self._redactions = (credentials, *redactions)
        self._pending: Queue[tuple[dict, DialogTrace | None]] = Queue(maxsize=32)
        self._closed = threading.Event()
        self._worker = threading.Thread(target=self._send_pending, name="langfuse-local", daemon=True)
        self._worker.start()

    @classmethod
    def from_env(cls) -> LocalLangfuse | None:
        if os.getenv("IVI_LANGFUSE_ENABLED") != "1":
            return None
        raw_host = os.getenv("IVI_LANGFUSE_HOST", "http://127.0.0.1:3000")
        public_key = os.getenv("IVI_LANGFUSE_PUBLIC_KEY", "")
        secret_key = os.getenv("IVI_LANGFUSE_SECRET_KEY", "")
        try:
            endpoint = urlsplit(raw_host)
            port = endpoint.port
            host = endpoint.hostname
            if (endpoint.scheme != "http" or host not in _LOOPBACK or not port
                    or endpoint.path not in {"", "/"} or endpoint.query or endpoint.fragment
                    or endpoint.username is not None or not public_key or not secret_key):
                raise ValueError
            credentials = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
            return cls(host, port, credentials, content=os.getenv("IVI_LANGFUSE_CONTENT") == "1",
                       redactions=(public_key, secret_key, os.getenv("DEEPSEEK_API_KEY", ""),
                                   os.getenv("ROUTERAI_API_KEY", "")))
        except (ValueError, RuntimeError):
            LOG.warning("Local Langfuse disabled because its configuration is invalid")
            return None

    def debug_dialog(self, query: str, conversation_id: str, snapshot_id: str) -> DialogTrace | None:
        if self._content:
            return DialogTrace(query, conversation_id, snapshot_id, self._redactions)
        return None

    def record(self, operation: Operation, channel: Channel, start_ns: int, elapsed_ns: int,
               result_count: int, retrieval: object = None, agent: object = None, *, planner: object = None,
               debug: DialogTrace | None = None) -> None:
        attributes = [
            {"key": "langfuse.observation.metadata.channel", "value": {"stringValue": channel.value}},
            {"key": "langfuse.observation.metadata.result_count", "value": {"intValue": str(result_count)}},
            *_retrieval_attributes(retrieval),
            *_agent_attributes(agent),
        ]
        # With both LLM paths enabled, the agent loop may fall back to the T-0040 planner.
        # Both export agent_plan_*; keep the outer agent loop value for a shared key.
        exported = {attribute["key"] for attribute in attributes}
        attributes.extend(attribute for attribute in _planner_attributes(planner) if attribute["key"] not in exported)
        span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": operation.value,
                "startTimeUnixNano": str(start_ns), "endTimeUnixNano": str(start_ns + elapsed_ns),
                "attributes": attributes}
        try:
            self._pending.put_nowait((span, debug if self._content else None))
        except Full:
            pass

    def _post(self, path: str, payload: object) -> bool:
        connection = http.client.HTTPConnection(self._host, self._port, timeout=_TIMEOUT)
        try:
            connection.request("POST", path, body=json.dumps(payload).encode(), headers=self._headers)
            with connection.getresponse() as response:
                return 200 <= response.status < 300 and response.status != 207
        except (OSError, http.client.HTTPException, ValueError, TypeError, RecursionError):
            return False
        finally:
            connection.close()

    def _send_pending(self) -> None:
        failed_previously = False
        while not self._closed.is_set():
            try:
                root, debug = self._pending.get(timeout=_TIMEOUT)
            except Empty:
                continue
            if self._closed.is_set():
                return
            try:
                spans, scores = debug.attach(root) if debug is not None else ([root], [])
                payload = {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
                failed = not self._post(_ENDPOINT, payload)
                if not failed and scores:
                    failed = not self._post(_SCORES_ENDPOINT, scores)
            except Exception:
                failed = True
            if failed and not failed_previously:
                LOG.warning("Local Langfuse did not accept search metrics")
            failed_previously = failed

    def close(self) -> None:
        self._closed.set()
        self._worker.join(timeout=2 * _TIMEOUT)


def _occasion_attributes(record: object) -> list[dict]:
    if not isinstance(record, dict):
        return []
    from .occasions import OCCASIONS, VERSION

    marker = record.get("id")
    if type(marker) is not str or (marker not in OCCASIONS and marker != "custom") or record.get("version") != VERSION:
        return []
    prefix = "langfuse.observation.metadata.occasion_"
    return [
        {"key": prefix + "id", "value": {"stringValue": marker}},
        {"key": prefix + "custom", "value": {"boolValue": marker == "custom"}},
        {"key": prefix + "version", "value": {"stringValue": VERSION}},
    ]


_RERANK_STATUSES = {"used", "timeout", "busy", "error", "skipped:no_text", "skipped:pure_filter",
                    "skipped:explicit_sort", "skipped:exact_match", "skipped:small_pool",
                    "unavailable:no_model", "unavailable:load_failed"}


def _rerank_attributes(rerank: object) -> list[dict]:
    if not isinstance(rerank, dict):
        return []
    prefix = "langfuse.observation.metadata.rerank_"
    attributes = []
    status = rerank.get("status")
    if type(status) is str:
        status = "error" if status.startswith("error:") else status
        if status in _RERANK_STATUSES:
            attributes.append({"key": prefix + "status", "value": {"stringValue": status}})
    pool = rerank.get("pool")
    if type(pool) is int and 0 <= pool <= 100:
        attributes.append({"key": prefix + "pool", "value": {"intValue": str(pool)}})
    elapsed = rerank.get("ms")
    if type(elapsed) in (float, int) and 0 <= elapsed <= 120_000:
        attributes.append({"key": prefix + "duration_ms", "value": {"doubleValue": elapsed}})
    return attributes
