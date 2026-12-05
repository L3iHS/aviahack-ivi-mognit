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

LOG = logging.getLogger(__name__)
_ENDPOINT = "/api/public/otel/v1/traces"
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


class LocalLangfuse:
    def __init__(self, host: str, port: int, credentials: str) -> None:
        self._host = _LOOPBACK[host]
        self._port = port
        self._headers = {
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/json",
            "x-langfuse-ingestion-version": "4",
        }
        self._pending: Queue[bytes] = Queue(maxsize=32)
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
            return cls(host, port, credentials)
        except (ValueError, RuntimeError):
            LOG.warning("Local Langfuse disabled because its configuration is invalid")
            return None

    def record(self, operation: Operation, channel: Channel, start_ns: int, elapsed_ns: int,
               result_count: int, retrieval: object = None, agent: object = None) -> None:
        attributes = [
            {"key": "langfuse.observation.metadata.channel", "value": {"stringValue": channel.value}},
            {"key": "langfuse.observation.metadata.result_count", "value": {"intValue": str(result_count)}},
            *_retrieval_attributes(retrieval),
            *_agent_attributes(agent),
        ]
        span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": operation.value,
                "startTimeUnixNano": str(start_ns), "endTimeUnixNano": str(start_ns + elapsed_ns),
                "attributes": attributes}
        payload = {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}
        try:
            self._pending.put_nowait(json.dumps(payload).encode())
        except Full:
            pass

    def _send_pending(self) -> None:
        failed_previously = False
        while not self._closed.is_set():
            try:
                payload = self._pending.get(timeout=_TIMEOUT)
            except Empty:
                continue
            if self._closed.is_set():
                return
            connection = http.client.HTTPConnection(self._host, self._port, timeout=_TIMEOUT)
            try:
                connection.request("POST", _ENDPOINT, body=payload, headers=self._headers)
                with connection.getresponse() as response:
                    failed = not 200 <= response.status < 300
            except (OSError, http.client.HTTPException):
                failed = True
            finally:
                connection.close()
            if failed and not failed_previously:
                LOG.warning("Local Langfuse did not accept search metrics")
            failed_previously = failed

    def close(self) -> None:
        self._closed.set()
        self._worker.join(timeout=2 * _TIMEOUT)
