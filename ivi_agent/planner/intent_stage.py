"""Отдельный вызов для намерений и ограниченный по времени переход на прежний путь."""
from __future__ import annotations

import copy
import logging
import math
import os
from dataclasses import dataclass
from time import perf_counter, time_ns
from typing import TYPE_CHECKING

from ..langfuse_trace import ACTIVE_TRACE
from .llm import LLMError, _ChatClient

if TYPE_CHECKING:
    from .intents import Intent, ValidatedFrame

LOG = logging.getLogger(__name__)
INTENT_MODES = ("off", "auto", "on")
INTENT_VARIANTS = ("B1", "B2", "B3", "E", "F")
INTENT_TIMEOUT = 5.0
INTENT_MAX_TOKENS = 600
INTENT_CALL_NAME = "intent_frame"


def intent_mode() -> str:
    raw = os.getenv("IVI_INTENT", "off").strip().lower()
    return raw if raw in INTENT_MODES else "off"


@dataclass(frozen=True)
class IntentAnalysis:
    frame: ValidatedFrame | None
    trace: dict


@dataclass(frozen=True)
class IntentStage:
    client: object
    variant: str
    timeout_s: float

    @classmethod
    def from_env(cls, planner_client, intent_client=None) -> IntentStage | None:
        client = intent_client if intent_client is not None else planner_client
        if intent_mode() == "off" or client is None:
            return None
        try:
            timeout = float(os.getenv("IVI_INTENT_TIMEOUT_S") or INTENT_TIMEOUT)
            max_tokens = int(os.getenv("IVI_INTENT_MAX_TOKENS") or INTENT_MAX_TOKENS)
            variant = os.getenv("IVI_INTENT_VARIANT", "B3").strip().upper()
            if not math.isfinite(timeout) or timeout <= 0 or max_tokens <= 0 or variant not in INTENT_VARIANTS:
                raise ValueError
        except ValueError:
            LOG.warning("Invalid IVI_INTENT settings; using the one-stage planner")
            return None
        if isinstance(client, _ChatClient):
            client = copy.copy(client)
            client.model = os.getenv("IVI_INTENT_MODEL", "").strip() or client.model
            client.max_tokens = max_tokens
            client.timeout = timeout
        return cls(client, variant, timeout)

    @property
    def binds_plan(self) -> bool:
        return self.variant != "B1"

    @property
    def checks_coverage(self) -> bool:
        return self.variant in ("B3", "E", "F")

    def run(self, query: str, history: list[str], selection: list[dict], active: tuple[Intent, ...] | None,
            deadline: float, dictionary_hint: dict) -> IntentAnalysis:
        from .intent_prompts import build_intent_messages, intent_version_fields
        from .intents import IntentRejected, intent_schema, parse_frame, validate_frame

        started = perf_counter()
        # У второго этапа остаётся время того же запроса, даже если первый вызов затянулся.
        stage_deadline = min(started + self.timeout_s, started + (deadline - started) / 2)
        trace = {"mode": "llm", "variant": self.variant, "calls": [], "repair": False, **intent_version_fields()}
        schema = intent_schema()
        uncovered = ()
        frame = None
        debug = ACTIVE_TRACE.get()
        for attempt in range(2):
            messages = build_intent_messages(query, history, selection, active or (), uncovered=uncovered,
                                             restore=bool(history and active is None),
                                             dictionary_hint=dictionary_hint if self.variant == "F" else None)
            remaining = stage_deadline - perf_counter()
            if remaining <= 0:
                if frame is None:
                    trace.update(mode="skipped", reason="llm_timeout")
                break
            trace["repair"] = attempt > 0
            call_started = perf_counter()
            started_ns = time_ns() if debug is not None else 0
            record: dict = {}
            trace["calls"].append(record)
            try:
                result = self.client.complete(messages, schema, name=INTENT_CALL_NAME, timeout=remaining)
            except Exception as exc:
                reason = f"llm_{exc.kind}" if isinstance(exc, LLMError) else (
                    "llm_timeout" if isinstance(exc, TimeoutError) else "llm_error")
                record["error"] = reason
                if isinstance(exc, LLMError) and (exc.usage or exc.cost_rub is not None):
                    record["llm"] = {"usage": exc.usage, "cost_rub": exc.cost_rub}
                if frame is None:
                    trace.update(mode="skipped", reason=reason)
                else:
                    trace["repair_error"] = reason
                break
            else:
                record["raw_plan"] = result.content
                record["llm"] = {"seconds": result.seconds, "usage": result.usage, "cost_rub": result.cost_rub,
                                 "model": result.model, "provider": result.provider, "generation_id": result.generation_id}
            finally:
                record["llm_call_ms"] = round((perf_counter() - call_started) * 1000, 3)
                if debug is not None:
                    debug.generation(self.client, messages, schema, started_ns, time_ns(), record, name=INTENT_CALL_NAME)
            trace["raw_frame"] = result.content
            check_started_ns = time_ns() if debug is not None else 0
            try:
                candidate = validate_frame(parse_frame(result.content), query, history, active or (),
                                           selection_size=len(selection))
            except IntentRejected as exc:
                trace["validation_error"] = exc.reason
                if debug is not None:
                    debug.add("validate_intents", "guardrail", check_started_ns, error="intent_rejected:" + exc.reason)
                if frame is None:
                    trace.update(mode="skipped", reason="rejected")
                break
            if debug is not None:
                debug.add("validate_intents", "guardrail", check_started_ns, output=candidate.to_trace())
            terminal = candidate.dialog_act == "out_of_scope" or (candidate.dialog_act == "discuss" and not selection)
            if not candidate.intents and not candidate.clarify and not terminal and not candidate.removed:
                trace["validation"] = candidate.to_trace()
                if frame is None:
                    trace.update(mode="skipped", reason="no_intents")
                break
            if frame is None or len(candidate.uncovered) <= len(frame.uncovered):
                frame = candidate
            uncovered = frame.uncovered
            if not uncovered or frame.clarify:
                break
        trace["ms"] = round((perf_counter() - started) * 1000, 3)
        reports = [call.get("llm", {}) for call in trace["calls"]]
        usage: dict[str, int] = {}
        for report in reports:
            for name, count in report.get("usage", {}).items():
                if type(count) is int:
                    usage[name] = usage.get(name, 0) + count
        costs = [report.get("cost_rub") for report in reports]
        trace["llm"] = {"duration_ms": round(sum(call["llm_call_ms"] for call in trace["calls"]), 3), "usage": usage,
                        "cost_rub": round(sum(costs), 6) if costs and all(x is not None for x in costs) else None}
        if reports:
            trace["llm"].update({name: reports[-1][name] for name in ("model", "provider", "generation_id")
                                 if name in reports[-1]})
        if frame is not None:
            trace["validation"] = frame.to_trace()
            trace["frame"] = [intent.model_dump(mode="json") for intent in frame.intents]
            trace["uncovered"] = list(frame.uncovered)
            trace["public"] = frame.public()
            trace["removed"] = [intent.model_dump(include={"kind", "value", "source"}) for intent in frame.removed]
        return IntentAnalysis(frame, trace)


def add_intent_interpretation(result, trace: dict) -> None:
    analysis = trace.get("intent")
    if not isinstance(analysis, dict) or analysis.get("mode") != "llm":
        return
    public = analysis.get("public", [])
    result.interpretation = {**result.interpretation, "intents": public, "intents_removed": analysis.get("removed", []),
                             "uncovered": analysis.get("uncovered", [])}
    for intent in public:
        if intent["kind"] == "other_requirement":
            warning = f"«{intent['source']}». {intent.get('reason') or 'Условие требует дополнительной проверки.'}"
            if warning not in result.response.warnings:
                result.response.warnings.append(warning)
