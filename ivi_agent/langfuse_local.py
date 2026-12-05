"""Send allowlisted search metrics to a local Langfuse OTLP endpoint."""
from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import re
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
_PLANNER_MODES = {"llm", "fallback"}
_FALLBACK_REASON = re.compile(r"[a-z_]{1,32}(?::[A-Za-z_]{1,40})?")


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
    attributes.extend(_rerank_attributes(retrieval.get("rerank")))
    return attributes


def _planner_attributes(planner: object) -> list[dict]:
    """Метод разбора (T-0040): llm | fallback и короткий код причины отказа. Текст запроса не отправляется."""
    attributes = []
    if not isinstance(planner, dict):
        return attributes
    if planner.get("planner") in _PLANNER_MODES:
        attributes.append({"key": "langfuse.observation.metadata.planner",
                           "value": {"stringValue": planner["planner"]}})
    reason = planner.get("fallback_reason")
    if type(reason) is str and _FALLBACK_REASON.fullmatch(reason):
        attributes.append({"key": "langfuse.observation.metadata.planner_fallback_reason",
                           "value": {"stringValue": reason}})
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
               result_count: int, retrieval: object = None, *, planner: object = None) -> None:
        attributes = [
            {"key": "langfuse.observation.metadata.channel", "value": {"stringValue": channel.value}},
            {"key": "langfuse.observation.metadata.result_count", "value": {"intValue": str(result_count)}},
            *_retrieval_attributes(retrieval),
            *_planner_attributes(planner),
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
