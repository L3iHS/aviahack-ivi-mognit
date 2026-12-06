"""Маршрутизатор запроса диалога: агентский цикл LLM или резервный локальный разбор (T-0040).

`PlannerRouter.search(query, context, selection)` всегда возвращает `ConversationResult`:
- планировщик включён и ответил — результат `AgentLoop` (`trace["planner"] = "llm"`);
- любой отказ (нет ключа, таймаут, ошибка провайдера, ответ вне схемы, пустой пригодный план, исключение
  в инструменте, превышение бюджета) — прежний `SessionSearch.search` без планировщика,
  `trace["planner"] = "fallback"` и `trace["fallback_reason"]`.
Наружу выходит только `InvalidContext` — это ошибка клиента API (HTTP 400), как и в локальном разборе.

Режим задаёт `IVI_PLANNER` (`off | auto | on`, см. `llm.py`): `off` и `auto` без ключа сохраняют прежнее
поведение 1:1 (роутер не создаётся), `on` без ключа отвечает локальным разбором с причиной `no_api_key`.
"""
from __future__ import annotations

import logging
from time import perf_counter, time_ns
from typing import Any

from ..langfuse_trace import ACTIVE_TRACE
from ..occasions import occasion_mode
from ..session_search import ConversationResult, InvalidContext, _context_turns
from .contract import version_fields
from .intent_stage import add_intent_interpretation, intent_mode
from .loop import AgentLoop, PlannerFailure

LOG = logging.getLogger(__name__)


def planner_settings() -> tuple[str, Any, str | None]:
    """(mode, client, причина отсутствия клиента). Ошибки конфигурации не роняют сервер."""
    try:
        from .llm import client_from_env, planner_mode_from_env
    except ImportError:
        return "off", None, "planner_modules_missing"
    try:
        mode = planner_mode_from_env()
    except ValueError:
        LOG.warning("Invalid IVI_PLANNER; the planner is off")
        return "off", None, "invalid_config"
    if mode == "off":
        return mode, None, None
    try:
        client = client_from_env()
    except Exception as exc:  # noqa: BLE001 — LLMError(no_key) в режиме on, неверные числа в env
        return mode, None, "no_api_key" if getattr(exc, "kind", None) == "no_key" else "invalid_config"
    return mode, client, None if client is not None else "no_api_key"


def router_from_env(session) -> "PlannerRouter | None":
    """Роутер для SessionSearch по окружению; None — прежний локальный разбор без изменений."""
    mode, client, _ = planner_settings()
    if mode == "off" or (mode == "auto" and client is None):
        return None
    return PlannerRouter(session, client=client, mode=mode)


def planner_status(router: "PlannerRouter | None") -> dict:
    """Для /api/health: planner = llm | fallback | off и модель (без ключа)."""
    versions = version_fields(occasion_mode())
    if router is not None:
        status = {"planner": router.status, "planner_model": router.model, **versions}
    else:
        mode, client, _ = planner_settings()
        status = {"planner": "off" if mode == "off" else ("llm" if client is not None else "fallback"),
                  "planner_model": getattr(client, "model", None), **versions}
    if intent_mode() == "off" or status["planner"] == "off":
        return {**status, "intent": "off"}
    from .intent_prompts import intent_version_fields

    stage = router.loop.intent_stage if router is not None and router.status == "llm" else None
    return {**status, **intent_version_fields(), "intent": "llm" if stage is not None else "skipped",
            "intent_model": getattr(stage.client, "model", None) if stage is not None else None}


class PlannerRouter:
    def __init__(self, session_search=None, client=None, mode: str = "on", *, loop: AgentLoop | None = None,
                 **loop_options):
        self.session = session_search
        self.client = client
        self.mode = mode
        self._loop = loop
        self._loop_options = loop_options

    @property
    def status(self) -> str:
        if self.mode == "off":
            return "off"
        return "llm" if self.client is not None else "fallback"

    @property
    def model(self) -> str | None:
        return getattr(self.client, "model", None)

    @property
    def loop(self) -> AgentLoop:
        if self._loop is None:
            self._loop = AgentLoop(self.session, self.client, **self._loop_options)
        return self._loop

    def search(self, query: str, context: dict | None = None, selection=None) -> ConversationResult:
        started = perf_counter()
        _context_turns(context)          # некорректный контекст — ошибка клиента, как в локальном разборе
        partial: dict = {}
        if self.mode == "off":
            return self.session.search(query, context, use_planner=False)
        if self.client is None:
            reason = "no_api_key"
        else:
            try:
                return self.loop.run(query, context, selection).result
            except InvalidContext:
                raise
            except PlannerFailure as exc:
                reason, partial = exc.reason, exc.trace
                if reason.startswith("internal_error:"):
                    LOG.exception("Planner failed; using the local parser")
            except Exception as exc:  # noqa: BLE001 — сбой планировщика не должен ронять поиск
                LOG.exception("Planner failed; using the local parser")
                reason = f"internal_error:{type(exc).__name__}"
        debug = ACTIVE_TRACE.get()
        local_started_ns = time_ns() if debug is not None else 0
        result = self.session.search(query, context, use_planner=False)
        if debug is not None:
            debug.add("local_search", "span", local_started_ns, turn=0, metadata={"reason": reason},
                      output={"status": result.status, "results": len(result.response.hits)})
        planner_trace = {"planner": "fallback", "fallback_reason": reason, "planner_model": self.model,
                         "router_ms": round((perf_counter() - started) * 1000, 1), **version_fields(occasion_mode())}
        if partial.get("turns"):
            planner_trace["planner_turns"] = partial["turns"]
        if "intent" in partial:
            planner_trace["intent"] = partial["intent"]
            add_intent_interpretation(result, planner_trace)
        result.response.trace = {**result.response.trace, **planner_trace}
        return result
