"""Содержательная трасса локального стенда. Сбор включается явно на один HTTP-запрос."""
from __future__ import annotations

import json
import re
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from time import time_ns

ACTIVE_TRACE: ContextVar[DialogTrace | None] = ContextVar("langfuse_dialog", default=None)
ENVIRONMENT = "seans-local-debug"
_PREFIX = "langfuse.observation."
_HIDDEN_FIELDS = {"apikey", "authorization", "cookie", "headers", "password", "reasoningcontent", "secretkey",
                  "subtitletext", "subtitles", "xapikey", "providertoken"}
_KEY_PATTERN = re.compile(r"(?i)\b(?:bearer\s+|(?:sk|pk)-lf-|sk-|ghp_)[a-z0-9._-]{8,}")
_FIELD_LABEL = re.compile(r'(?<![\w-])["\x27]?([a-zA-Z_-]+)["\x27]?\s*[:=]')
_MAX_CHILDREN = 96
_MAX_STRING = 160_000


def attribute(key: str, value: str) -> dict:
    return {"key": key, "value": {"stringValue": value}}


def _hidden_field(key: object) -> bool:
    return re.sub(r"[^a-z]", "", str(key).lower()) in _HIDDEN_FIELDS


@dataclass
class Observation:
    name: str
    kind: str
    turn: int
    start_ns: int
    end_ns: int
    input: object = None
    output: object = None
    metadata: dict | None = None
    error: str | None = None


class DialogTrace:
    def __init__(self, query: str, session_id: str, snapshot_id: str, redactions: tuple[str, ...]):
        self.query = query
        self.session_id = session_id
        self.snapshot_id = snapshot_id
        self.turn = 0
        self._redactions = set(redactions)
        self._lock = Lock()
        self._children: list[Observation] = []
        self._complete = False
        self._metadata: dict = {}
        self._status = "ok"

    @contextmanager
    def activate(self):
        token = ACTIVE_TRACE.set(self)
        try:
            yield
        finally:
            ACTIVE_TRACE.reset(token)

    def add(self, name, kind, start_ns, *, end_ns=None, turn=None, input=None, output=None, metadata=None, error=None):
        child = Observation(name, kind, self.turn if turn is None else turn, start_ns, end_ns or time_ns(),
                            input, output, metadata, error)
        with self._lock:
            if not self._complete and len(self._children) < _MAX_CHILDREN:
                self._children.append(child)

    def generation(self, client, messages, schema, start_ns, end_ns, record, *, name="agent_step") -> None:
        payload = getattr(client, "payload", None)
        request = {"messages": messages, "schema": schema}
        try:
            if callable(payload) and isinstance(body := payload(messages, schema, name), dict):
                request = body
        except Exception:
            pass
        input = {key: request[key] for key in ("messages", "response_format", "schema") if key in request}
        key = getattr(client, "_key", None)
        if isinstance(key, str) and key:
            self._redactions.add(key)
        llm = record.get("llm", {})
        metadata = {"model": llm.get("model") or getattr(client, "model", None),
                    "provider": llm.get("provider") or getattr(client, "provider_name", None),
                    "usage": llm.get("usage", {}), "cost_rub": llm.get("cost_rub"),
                    "duration_ms": record["llm_call_ms"]}
        self.add(name, "generation", start_ns, end_ns=end_ns, input=input, output=record.get("raw_plan"),
                 metadata=metadata, error=record.get("error"))

    def run_tool(self, execute, call, ctx, turn):
        started = time_ns()
        try:
            result = execute(call, ctx)
        except Exception:
            self.add(call.tool, "tool", started, turn=turn, input=call.model_dump(mode="json"), error="tool_error")
            raise
        ended = time_ns()
        output = {key: value for key, value in result.to_trace().items() if key != "recovered_quote"}
        if ctx.allowed is not None:
            output.setdefault("mask_size", len(ctx.allowed))
        if call.tool == "discuss_selection":
            output["discussion_kind"] = result.extra.get("kind")
        scene_refs = [{"uid": uid, "start_ms": reason.start_ms, "end_ms": reason.end_ms,
                       "manifest_ref": reason.manifest_ref}
                      for uid in result.uids[:12] for reason in result.reasons.get(uid, ())
                      if hasattr(reason, "manifest_ref")]
        if scene_refs:
            output["scene_refs"] = scene_refs
        self.add(call.tool, "tool", started, end_ns=ended, turn=turn, input=call.model_dump(mode="json"), output=output,
                 error="unavailable" if result.status == "unavailable" else None)
        return result

    def finish(self, trace: dict, status: str) -> None:
        self._metadata = {name: trace.get(name) for name in (
            "planner_contract_version", "planner_prompt_version", "planner", "fallback_reason", "stopped")}
        if isinstance(intent := trace.get("intent"), dict):
            self._metadata.update({name: intent.get(name) for name in (
                "intent_schema_version", "intent_prompt_version", "intent_contract_version",
                "intent_plan_schema_version", "intent_plan_prompt_version")})
            self._metadata.update(intent_mode=intent.get("mode"), intent_reason=intent.get("reason"),
                                  intent_variant=intent.get("variant"))
        self._metadata["snapshot_id"] = self.snapshot_id
        self._status = status
        with self._lock:
            self._complete = True

    def _redact_text(self, text: str) -> str:
        for secret in self._redactions:
            if secret:
                text = text.replace(secret, "[скрыто]")
        return _KEY_PATTERN.sub("[скрыто]", text)[:_MAX_STRING]

    def _clean(self, value, depth=0):
        if depth >= 18:
            return None
        if isinstance(value, dict):
            return {self._redact_text(str(key)): self._clean(item, depth + 1) for key, item in value.items()
                    if not _hidden_field(key)}
        if isinstance(value, (list, tuple)):
            return [self._clean(item, depth + 1) for item in value[:256]]
        if isinstance(value, str):
            text = value.strip()
            fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
            if fence:
                text = fence.group(1)
            if text.startswith(("{", "[")):
                try:
                    parsed = json.loads(text)
                except (ValueError, RecursionError):
                    pass
                else:
                    return json.dumps(self._clean(parsed, depth + 1), ensure_ascii=False)[:_MAX_STRING]
            if any(_hidden_field(label) for label in _FIELD_LABEL.findall(value)):
                return "[закрытые поля в неструктурированном тексте]"
            return self._redact_text(value)
        return value

    def _json_attr(self, field: str, value) -> dict:
        return attribute(_PREFIX + field, json.dumps(self._clean(value), ensure_ascii=False, default=str))

    def _generation_output(self, value):
        # Only structured objects can be safely stripped of protected fields.
        # Never export arbitrary model prose, truncated JSON or JSON scalars.
        if isinstance(value, str) and len(value) <= _MAX_STRING:
            text = value.strip()
            fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
            if fence:
                text = fence.group(1)
            try:
                parsed = json.loads(text)
            except (ValueError, RecursionError):
                pass
            else:
                if isinstance(parsed, dict):
                    return self._clean(parsed)
        return {"redacted": "unstructured_or_oversized_model_output",
                "characters": len(value) if isinstance(value, str) else None}

    def _shared(self) -> list[dict]:
        attributes = [attribute("langfuse.session.id", self._redact_text(self.session_id)),
                      attribute("langfuse.trace.name", "search_dialog"), attribute("langfuse.environment", ENVIRONMENT)]
        if contract := self._metadata.get("planner_contract_version"):
            attributes.append(attribute("langfuse.version", contract))
        attributes.extend(attribute(_PREFIX + "metadata." + name, self._redact_text(str(value)))
                          for name, value in self._metadata.items() if value is not None)
        return attributes

    def _child_span(self, child: Observation, root: dict, common: list[dict]) -> dict:
        attributes = [*common, attribute(_PREFIX + "type", child.kind),
                      attribute(_PREFIX + "metadata.planner_turn", str(child.turn))]
        for field in ("input", "output"):
            if (value := getattr(child, field)) is not None:
                if field == "output" and child.kind == "generation":
                    value = self._generation_output(value)
                attributes.append(self._json_attr(field, value))
        metadata = child.metadata or {}
        if child.kind == "generation":
            if model := metadata.get("model"):
                attributes.append(attribute(_PREFIX + "model.name", self._redact_text(str(model))))
            usage = {target: metadata["usage"][source] for source, target in (
                ("prompt_tokens", "input"), ("completion_tokens", "output"), ("total_tokens", "total"),
                ("reasoning_tokens", "reasoning_tokens")) if source in metadata["usage"]}
            if usage:
                attributes.append(self._json_attr("usage_details", usage))
            metadata = {key: value for key, value in metadata.items() if key not in ("usage", "model")}
        attributes.extend(attribute(_PREFIX + "metadata." + name, self._redact_text(str(value)))
                          for name, value in metadata.items() if value is not None)
        if child.error:
            attributes.extend((attribute(_PREFIX + "level", "ERROR"),
                               attribute(_PREFIX + "status_message", self._redact_text(child.error))))
        return {"traceId": root["traceId"], "spanId": secrets.token_hex(8), "parentSpanId": root["spanId"],
                "name": child.name, "startTimeUnixNano": str(child.start_ns),
                "endTimeUnixNano": str(max(child.start_ns, child.end_ns)), "attributes": attributes}

    def attach(self, root: dict) -> tuple[list[dict], list[dict]]:
        common = self._shared()
        root["attributes"].extend([*common, attribute(_PREFIX + "type", "span"),
                                   self._json_attr("input", {"query": self.query}),
                                   self._json_attr("output", {"status": self._status})])
        spans = [root]
        turns: dict[int, list[Observation]] = {}
        for child in sorted(self._children, key=lambda span: span.start_ns):
            turns.setdefault(child.turn, []).append(child)
        for turn, children in turns.items():
            parent = root
            if turn:
                parent = self._child_span(Observation("planner_turn", "agent", turn, children[0].start_ns,
                                                      max(child.end_ns for child in children)), root, common)
                spans.append(parent)
            spans.extend(self._child_span(child, parent, common) for child in children)
        reason = self._metadata.get("fallback_reason") or self._metadata.get("stopped")
        outcome = {"empty_plan": "empty_plan", "unusable_followup": "empty_plan", "budget_exceeded": "budget_exceeded",
                   "budget_exhausted": "budget_exceeded"}.get(reason)
        if outcome is None:
            mode = self._metadata.get("planner")
            outcome = mode if mode in {"fallback", "off"} else "ok"
        return spans, [{"name": "planner_outcome", "dataType": "CATEGORICAL", "value": outcome,
                        "traceId": root["traceId"], "environment": ENVIRONMENT}]
