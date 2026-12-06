"""Агентский цикл планировщика (T-0040): план LLM → проверка кодом → исполнение → наблюдения → RRF → ответ.

Ход цикла:
1. Модель получает реплику, историю диалога, текущую подборку и наблюдения прошлых ходов и отвечает
   одним `AgentStep` (`schema.py`).
2. Код разбирает и проверяет план (`validate.py`): значения сверяются со справочниками каталога,
   основание (`source`) — с репликой. Отброшенные поля попадают в трассу.
3. Вызовы исполняются параллельно (`tools.py`) в две фазы: сначала жёсткие условия (маска допустимых UID),
   затем поисковые и мягкие инструменты внутри маски.
4. При пустой выдаче код один раз пробует подходящий альтернативный инструмент в рамках того же бюджета.
   Затем формирует наблюдения: по каждому вызову число кандидатов, первые три названия, статус и сколько
   прошло маску. Если модель попросила ещё ход (`done=false`) или результатов 0 при мягких условиях, наблюдения
   возвращаются модели. Ходов не больше трёх, общий бюджет времени — `IVI_PLANNER_BUDGET_S` (20 с).
   Жёсткие условия прошлых ходов переносятся в следующий ход и никогда не ослабляются; мягкие ослабляет
   только модель, и это видно в предупреждениях.
5. Кандидаты объединяются взвешенным RRF (`fusion.rrf_fuse`): каждый поисковый и мягкий инструмент —
   отдельный список со своим весом, плюс слабый список по сглаженному рейтингу Иви. Потом — дедупликация
   одинаковых названий и явная сортировка пользователя.
6. Причины — шаблонные, из найденных оснований (`Reason` с источником). Текст LLM в ответ не попадает.

Любой отказ поднимает `PlannerFailure(reason)`; `router.py` переключается на локальный разбор.
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from time import perf_counter, time_ns
from typing import Any, Callable

from .. import bge_retrieval
from ..arc_search import ARC_OPPOSITE_WEIGHT, ARC_WARNING, ARC_WEIGHT, arc_labels, arc_votes, requested_arcs
from ..discussion import OUT_OF_SCOPE, discussion_kind
from ..film_tone import VERSION as FILM_TONE_VERSION
from ..index import title_key
from ..langfuse_trace import ACTIVE_TRACE
from ..mood import VERSION as MOOD_VERSION
from ..occasions import (OCCASIONS, OCCASION_WEIGHT, clean_occasion_query, detect_occasions, occasion_mode,
                         occasion_presentation)
from ..query import parse_query
from ..rank import _filter_reasons, _rating_reason
from ..session_search import (EMPTY, FOLLOW_UP, MAX_TURNS, OPEN_TONES, SHORT_QUERY_QUESTION, ConversationResult,
                              Duration, InvalidContext, _context_turns, _interpretation, requires_verbatim_quote,
                              split_literal_quote)
from ..text import normalize as norm, stems, tokens
from ..types import Constraints, Hit, QueryPlan, Reason, Response
from ..viewer_intent import TonePreference
from .contract import version_fields
from .fusion import RRF_K, Fused, rrf_fuse
from .intent_stage import IntentStage, add_intent_interpretation
from .llm import LLMError
from .occasion_plan import OCCASION_CALL_ID, add_prompt, make_vote, merge_occasions
from .rerank import planner_texts, scene_document
from .schema import (LOOP_TURNS, AgentStep, CatalogFilter, CatalogText, DiscussSelection, ExternalRating, PersonSearch, PlotDense,
                     SceneDense, SceneExact, TitleLookup, ToneProfile, ToolCall, json_schema)
from .tools import NO_SELECTION, RETRIEVAL_TOOLS, SCENES_UNAVAILABLE, ToolContext, ToolResult, Tools, constraints_of

MARKUP_HINT = ("План противоречит разметке situation и topics. Верни полный исправленный план: обстановка зрителя — "
               "в tone_profile, темы фильма — в catalog_text и plot_dense, у каждой темы свой вызов.")
DEFAULT_BUDGET_S = 20.0
DEFAULT_TIMEOUT_S = 8.0
PLAN_CACHE = 256
# Базовые веса источников в RRF. `RankConfig.rrf_weights` переопределяет их по имени инструмента.
DEFAULT_WEIGHTS = {
    "title_lookup": 3.0, "song_lyric": 3.0, "scene_exact": 2.5, "plot_dense": 1.2, "catalog_text": 1.0, "scene_dense": 0.8,
    "person_search": 0.6, "tone_profile": 0.8, "catalog_filter": 0.6, "external_rating": 0.8, "rating_prior": 0.3,
    "soft_genre": 0.5,
}
# Порядок оснований в карточке: сначала то, что прямо отвечает на запрос.
REASON_ORDER = ("title_lookup", "song_lyric", "scene_exact", "scene_dense", "plot_dense", "catalog_text", "person_search",
                "tone_profile", "external_rating", "catalog_filter")
TONE_LABELS = {"cozy": "спокойное", "funny": "смешное", "tense": "напряжённое", "dark": "мрачное",
               "heavy": "эмоционально тяжёлое", "romantic": "романтичное"}
SORT_LABELS = {"rating": "по рейтингу Иви", "year_desc": "сначала новые", "year_asc": "сначала старые",
               "rt_critic": "по оценке критиков Rotten Tomatoes", "rt_audience": "по оценке зрителей Rotten Tomatoes"}


class PlannerFailure(Exception):
    """Планировщик не смог дать пригодный ответ; `reason` — короткий код для трассы."""

    def __init__(self, reason: str, trace: dict | None = None):
        super().__init__(reason)
        self.reason = reason
        self.trace = trace or {}


def env_seconds(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass
class PlannerAPI:
    """Проверка и промпты планировщика (`prompts.py`, `validate.py`); в тестах можно подменить."""
    build_messages: Callable
    parse_step: Callable
    validate_step: Callable
    dictionary: Any
    hint: Any

    @classmethod
    def load(cls, items, credit_index) -> "PlannerAPI":
        from .prompts import build_messages
        from .validate import CatalogDictionary, parse_step, validate_step

        dictionary = CatalogDictionary.from_items(items, credit_index)
        return cls(build_messages, parse_step, validate_step, dictionary, dictionary.hint())


@dataclass
class Execution:
    pairs: list[tuple[Any, ToolResult]]
    mask: set[str] | None          # пересечение жёстких масок; None — жёстких масок нет
    excluded: set[str]
    allowed: set[str]              # маска минус исключения
    occasions: tuple = ()
    occasion_view: Any = None


@dataclass
class Outcome:
    hits: list[Hit]
    fusion: dict
    pool: int
    suggestions: tuple[dict, ...] = ()   # необязательное уточнение при открытой ситуации
    open_selection: bool = False
    arc: dict | None = None
    fused: list[Fused] = field(default_factory=list)
    arc_reasons: dict[str, list[Reason]] = field(default_factory=dict)


@dataclass
class LoopResult:
    result: ConversationResult
    trace: dict = field(default_factory=dict)


def is_hard(call) -> bool:
    return (call.tool in ("person_search", "title_lookup")
            or (call.tool == "catalog_filter" and call.required)
            or (call.tool == "external_rating" and call.min_percent is not None)
            or (call.tool == "tone_profile" and call.excluded))


def call_key(call) -> str:
    return json.dumps(call.model_dump(mode="json", exclude={"id", "source"}), sort_keys=True, ensure_ascii=False)


def merge_calls(base: list, new: list) -> list:
    """Уточнение (`refine`) поверх плана прошлой реплики: новые значения заменяют старые того же вида."""
    merged = list(base)

    def replace_where(predicate, call) -> None:
        for index, old in enumerate(merged):
            if predicate(old):
                merged[index] = call
                return
        merged.append(call)

    for call in new:
        if call.tool == "catalog_filter":
            old = next((c for c in merged if c.tool == "catalog_filter" and c.required == call.required), None)
            if old is None:
                merged.append(call)
                continue
            defaults = CatalogFilter(id="x", source="")
            update = {name: value for name, value in call.model_dump().items()
                      if name not in {"id", "source", "tool"} and value != getattr(defaults, name)}
            if call.excluded_year_ranges:
                update["excluded_year_ranges"] = list(dict.fromkeys([*old.excluded_year_ranges, *call.excluded_year_ranges]))
            merged[merged.index(old)] = old.model_copy(update=update)
        elif call.tool == "tone_profile":
            replace_where(lambda c: c.tool == "tone_profile" and c.part == call.part and c.excluded == call.excluded
                          and (c.tone == call.tone or not call.excluded), call)
        elif call.tool == "person_search":
            name = norm(call.name)
            replace_where(lambda c: c.tool == "person_search" and (norm(c.name) in name or name in norm(c.name)), call)
        elif call.tool == "title_lookup" and call.exclude:
            if call_key(call) not in {call_key(c) for c in merged}:
                merged.append(call)
        elif call.tool == "title_lookup":
            replace_where(lambda c: c.tool == "title_lookup" and not c.exclude, call)
        else:
            replace_where(lambda c: c.tool == call.tool, call)
    return merged


def merge_constraints(items: list[Constraints]) -> Constraints:
    merged = Constraints()
    for c in items:
        for name in ("kinds", "genres_all", "genres_any", "genres_not", "tags_all", "tags_not", "countries_any",
                     "countries_not", "categories_any", "year_ranges_not"):
            getattr(merged, name).update(getattr(c, name))
        for name, pick in (("year_min", max), ("year_max", min), ("age_max", min), ("rating_min", max),
                           ("rating_max", min)):
            values = [v for v in (getattr(merged, name), getattr(c, name)) if v is not None]
            setattr(merged, name, pick(values) if values else None)
        merged.sort = merged.sort or c.sort
    return merged


def soft_label(call) -> str:
    if call.tool == "tone_profile":
        return f"Настроение · {TONE_LABELS.get(call.tone, call.tone)}" if call.tone else call.source
    if call.tool in ("plot_dense", "catalog_text"):
        return f"Сюжет · {call.query}"
    if call.tool == "scene_dense":
        return f"Сцена · {call.description}"
    if call.tool == "scene_exact":
        return f"Реплика · {call.quote}"
    if call.tool == "song_lyric":
        return f"Песня · {call.quote}"
    if call.tool == "external_rating":
        return "Оценки Rotten Tomatoes"
    if call.tool == "catalog_filter":
        return f"Желательно · {call.source}" if call.source else "Мягкие условия каталога"
    return call.tool


def llm_reason(exc: BaseException) -> str:
    kind = getattr(exc, "kind", None)
    if type(exc).__name__ == "LLMError" and kind:
        return f"llm_{kind}"
    if isinstance(exc, TimeoutError):
        return "llm_timeout"
    return f"llm_error:{type(exc).__name__}"


class AgentLoop:
    def __init__(self, session, client, *, api: PlannerAPI | None = None, budget_s: float | None = None,
                 timeout_s: float | None = None, max_turns: int = LOOP_TURNS, tools: Tools | None = None,
                 intent_client=None):
        self.session = session
        self.client = client
        self._api = api
        self.budget_s = budget_s if budget_s is not None else env_seconds("IVI_PLANNER_BUDGET_S", DEFAULT_BUDGET_S)
        self.timeout_s = timeout_s if timeout_s is not None else (
            getattr(client, "timeout", None) or env_seconds("IVI_PLANNER_TIMEOUT_S", DEFAULT_TIMEOUT_S))
        self.max_turns = max_turns
        self.tools = tools or Tools(session)
        self.occasion_mode = occasion_mode()
        structured_occasions = self.occasion_mode == "on"
        self.schema = json_schema(occasions=structured_occasions)
        self.intent_stage = IntentStage.from_env(client, intent_client)
        self._intent_plan_schema = (json_schema(include_intents=True, occasions=structured_occasions)
                                    if self.intent_stage and self.intent_stage.binds_plan else self.schema)
        self._plans: OrderedDict[tuple[str, ...], tuple[list, tuple]] = OrderedDict()
        self._intents: OrderedDict[tuple[str, ...], tuple] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def api(self) -> PlannerAPI:
        if self._api is None:
            try:
                self._api = PlannerAPI.load(self.session.base.items, self.session.credit)
            except ImportError as exc:
                raise PlannerFailure("planner_modules_missing") from exc
        return self._api

    # ------------------------------------------------------------------ память плана по диалогу
    def _remember(self, turns: list[str], calls: list, occasions: tuple = ()) -> None:
        with self._lock:
            self._plans[tuple(turns)] = (list(calls), occasions)
            self._plans.move_to_end(tuple(turns))
            while len(self._plans) > PLAN_CACHE:
                self._plans.popitem(last=False)

    def _recall(self, turns: list[str]) -> list | None:
        with self._lock:
            entry = self._plans.get(tuple(turns))
        return entry[0] if entry is not None else None

    def _recall_occasions(self, turns: list[str]) -> tuple:
        with self._lock:
            entry = self._plans.get(tuple(turns))
        if entry is not None:
            return entry[1]
        matches: tuple = ()
        for turn in turns:
            matches = merge_occasions(matches, detect_occasions(turn))
        return matches

    def _remember_intents(self, turns: list[str], intents: tuple) -> None:
        with self._lock:
            key = tuple(turns)
            self._intents[key] = intents
            self._intents.move_to_end(key)
            while len(self._intents) > PLAN_CACHE:
                self._intents.popitem(last=False)

    def _recall_intents(self, turns: list[str]) -> tuple | None:
        with self._lock:
            return self._intents.get(tuple(turns))

    # ------------------------------------------------------------------ основной цикл
    def run(self, query: str, context: dict | None = None, selection: list[Hit] | None = None) -> LoopResult:
        trace: dict[str, Any] = {}
        try:
            return self._run(query, context, selection, trace)
        except (InvalidContext, PlannerFailure):
            raise
        except Exception as exc:  # noqa: BLE001 — сохраняем накопленную трассу при внутреннем сбое
            raise PlannerFailure(f"internal_error:{type(exc).__name__}", trace) from exc

    def _run(self, query: str, context: dict | None, selection: list[Hit] | None, trace: dict[str, Any]) -> LoopResult:
        started = perf_counter()
        debug = ACTIVE_TRACE.get()
        deadline = started + self.budget_s
        previous = _context_turns(context)
        selection = list(selection or [])
        api = self.api
        selection_view = [{"rank": rank, "uid": hit.item.uid, "title": hit.item.title, "year": hit.item.year_from}
                          for rank, hit in enumerate(selection[:10], 1)]
        trace.update(planner="llm", fallback_reason=None, query=query, history=previous,
                     model=getattr(self.client, "model", None), turns=[], **version_fields(self.occasion_mode))
        observations: list[dict] | None = None
        frame = None
        asked_full_plan = False
        turn_limit = self.max_turns
        occasion_enabled = self.occasion_mode == "on"
        named_occasions = detect_occasions(query) if occasion_enabled else ()
        remembered_occasions = self._recall_occasions(previous) if occasion_enabled and previous else ()
        active_occasions: tuple = ()
        intent_query = clean_occasion_query(query, named_occasions)
        stage = None if named_occasions and not intent_query else self.intent_stage
        if stage is not None:
            from .intent_plan_prompts import intent_plan_version_fields

            analysis = stage.run(intent_query, previous, selection_view, self._recall_intents(previous), deadline, api.hint)
            frame = analysis.frame
            trace["intent"] = analysis.trace
            trace["intent"].update(intent_plan_version_fields(stage.variant, self.occasion_mode))
            if frame is None:
                turn_limit = 1
                if previous and self._recall(previous) is None:
                    asked_full_plan = True
                    observations = [{"hint": "Верни полный план с учётом истории и последней реплики."}]
            elif frame.clarify and stage.checks_coverage and not named_occasions:
                result = self._special(AgentStep(action="clarify", clarification=frame.clarify.question),
                                       query, context, previous, selection, trace)
                return self._finish(trace, started, result)
            elif stage.checks_coverage and frame.dialog_act == "out_of_scope" and not named_occasions:
                return self._finish(trace, started, self._discussion(query, context, previous, OUT_OF_SCOPE, "out_of_scope"))
            elif stage.checks_coverage and frame.dialog_act == "discuss" and not selection:
                return self._finish(trace, started, self._discussion(query, context, previous, NO_SELECTION, None))
        bound_plan = stage is not None and frame is not None and stage.binds_plan
        schema = self._intent_plan_schema if bound_plan else self.schema
        direct_step = None
        if bound_plan and stage.variant == "E" and frame.dialog_act in ("new_search", "refine"):
            from .intent_plan import plan_catalog_only

            direct_step = plan_catalog_only(frame.intents, api.dictionary)
        plan_repaired = False
        markup_repaired = False
        first_topics: list[str] = []
        carried_hard: list = []
        first: tuple | None = None       # (calls, execution, outcome) первого исполненного хода
        best: tuple | None = None
        turns_out = [query]
        followup_question = ""
        for turn in range(1, turn_limit + 1):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                if best:
                    trace["stopped"] = "budget_exhausted"
                    break
                raise PlannerFailure("budget_exceeded", trace)
            record: dict[str, Any] = {"turn": turn}
            trace["turns"].append(record)
            if debug is not None:
                debug.turn = turn
            turn_started = perf_counter()
            if direct_step is not None and turn == 1:
                record["plan_method"] = "catalogue"
                record["raw_plan"] = direct_step.model_dump_json()
            else:
                if frame is None:
                    messages = api.build_messages(query, previous, selection_view, observations, api.hint)
                else:
                    from .intent_plan_prompts import build_intent_plan_messages

                    messages = build_intent_plan_messages(query, previous, selection_view, observations, api.hint,
                                                          frame, stage.variant)
                if self.occasion_mode != "off":
                    messages = add_prompt(messages, self.occasion_mode)
                call_started = perf_counter()
                call_started_ns = time_ns() if debug is not None else 0
                try:
                    llm = self.client.complete(messages, schema, name="agent_step",
                                               timeout=min(self.timeout_s, remaining))
                except Exception as exc:  # noqa: BLE001 — любой сбой провайдера ведёт в локальный разбор
                    record["error"] = llm_reason(exc)
                    record["llm_outcome"] = "failed"
                    if isinstance(exc, LLMError) and (exc.usage or exc.cost_rub is not None):
                        record["llm"] = {"usage": exc.usage, "cost_rub": exc.cost_rub}
                    if best:
                        trace["stopped"] = record["error"]
                        break
                    raise PlannerFailure(record["error"], trace) from exc
                else:
                    record["llm_outcome"] = "success"
                    record["llm"] = {"seconds": llm.seconds, "usage": llm.usage, "cost_rub": llm.cost_rub, "model": llm.model,
                                     "provider": llm.provider, "generation_id": llm.generation_id}
                    record["raw_plan"] = llm.content
                finally:
                    record["llm_call_ms"] = round((perf_counter() - call_started) * 1000, 3)
                    if debug is not None:
                        debug.generation(self.client, messages, schema, call_started_ns, time_ns(), record)
            validation_started = perf_counter()
            validation_started_ns = time_ns() if debug is not None else 0
            check_options = {"occasions": True} if occasion_enabled else {}
            parse_options = {**check_options, **({"include_intents": True} if bound_plan else {})}
            try:
                step = api.parse_step(record["raw_plan"], **parse_options)
            except Exception as exc:  # noqa: BLE001 — PlanRejected и любой мусор в ответе
                record["error"] = "plan_rejected:" + str(getattr(exc, "reason", type(exc).__name__))
                record["validation_outcome"] = "rejected"
                record["validation_ms"] = round((perf_counter() - validation_started) * 1000, 3)
                if debug is not None:
                    debug.add("validate_plan", "guardrail", validation_started_ns,
                              metadata={"duration_ms": record["validation_ms"]}, error=record["error"])
                if best:
                    trace["stopped"] = record["error"]
                    break
                raise PlannerFailure("plan_rejected", trace) from exc
            selection_uids = [hit.item.uid for hit in selection]
            if bound_plan:
                from .intent_plan import bind_intent_sources, check_intent_plan

                step = bind_intent_sources(step, frame.intents)
                if stage.checks_coverage:
                    step = step.model_copy(update={"action": frame.dialog_act})
                validated = api.validate_step(step, query, api.dictionary, selection_uids=selection_uids,
                                              history=previous, restore_fields=False, **check_options)
                if stage.checks_coverage:
                    coverage = check_intent_plan(validated, frame.intents, api.dictionary, refers_to=frame.refers_to,
                                                 selection_uids=selection_uids)
                    checked = coverage.step
                    usable = (bool(checked.calls or validated.occasions)
                              if checked.action in ("new_search", "refine") else
                              bool(checked.calls) if checked.action == "discuss" else validated.usable)
                    validated = replace(validated, step=checked, usable=usable, notes=[*validated.notes, *coverage.notes])
                    record["intents_covered"] = coverage.covered
                    record["intent_missing"] = list(coverage.missing)
            else:
                validated = api.validate_step(step, query, api.dictionary, selection_uids=selection_uids, history=previous,
                                              **check_options)
            record["validation"] = validated.to_trace()
            record["validation_outcome"] = "accepted" if validated.usable else "rejected"
            record["validation_ms"] = round((perf_counter() - validation_started) * 1000, 3)
            if debug is not None:
                debug.add("validate_plan", "guardrail", validation_started_ns, output=record["validation"],
                          metadata={"duration_ms": record["validation_ms"]},
                          error=None if validated.usable else "empty_plan")
            record["llm_ms"] = round((perf_counter() - turn_started) * 1000, 1)
            step = validated.step
            if step.action in ("new_search", "refine"):
                problems = list(validated.contradictions)
                kept_topics = {norm(t) for t in step.topics}
                problems += [f"тема «{t}» из прошлого хода пропала из topics: после нулевой выдачи ослабляют "
                             "мягкие условия, а не темы зрителя" for t in first_topics if norm(t) not in kept_topics]
                if problems:
                    record["markup_problems"] = problems
                    if not markup_repaired and turn < turn_limit and perf_counter() < deadline:
                        markup_repaired = True
                        record["markup_repair"] = True
                        observations = [*(observations or []), {"contradictions": problems, "hint": MARKUP_HINT}]
                        continue
                    if first_topics:
                        trace["stopped"] = "topic_markup_unresolved"
                        break
            if occasion_enabled:
                if remembered_occasions and selection and step.action == "new_search":
                    suggestions = {text for match in remembered_occasions if match.id in OCCASIONS
                                   for _, text in OCCASIONS[match.id].refine}
                    continuing = bool(FOLLOW_UP.match(query)) or query in suggestions
                    if validated.occasions and all(match.id == "friends_group" for match in validated.occasions):
                        continuing |= not clean_occasion_query(query, validated.occasions).strip(" .,!?:")
                    if continuing:
                        step = step.model_copy(update={"action": "refine"})
                        record["validation"]["action"] = step.action
                if validated.occasions:
                    inherited = remembered_occasions if step.action == "refine" else active_occasions
                    active_occasions = merge_occasions(inherited, validated.occasions)
                elif first is None and step.action == "refine":
                    active_occasions = remembered_occasions
            if perf_counter() > deadline:
                if best:
                    trace["stopped"] = "budget_exhausted"
                    break
                raise PlannerFailure("budget_exceeded", trace)
            if missing := record.get("intent_missing"):
                trace["intent"]["plan_uncovered"] = missing
                if not plan_repaired and turn < turn_limit:
                    plan_repaired = True
                    trace["intent"]["plan_repair"] = True
                    observations = [*(observations or ()), {"missing_intents": missing,
                                    "hint": "Верни полный план и покрой перечисленные обязательные намерения."}]
                    continue
                if best:
                    trace["stopped"] = "intent_uncovered"
                    break
                raise PlannerFailure("intent_uncovered", trace)
            if bound_plan and stage.checks_coverage:
                trace["intent"].pop("plan_uncovered", None)
            if step.action in ("discuss", "out_of_scope", "clarify") and not best:
                if step.action == "discuss" and not selection:
                    return self._finish(trace, started, self._discussion(query, context, previous, NO_SELECTION, None))
                if not validated.usable:
                    raise PlannerFailure("empty_plan", trace)
                result = self._special(step, query, context, previous, selection, trace)
                return self._finish(trace, started, result)
            if step.action == "clarify" and validated.usable and not best[2].hits:
                followup_question = step.clarification.strip()
                break
            if step.action not in ("new_search", "refine") or not validated.usable:
                if best:
                    trace["stopped"] = "unusable_followup"
                    break
                raise PlannerFailure("empty_plan", trace)
            calls = list(step.calls)
            if bound_plan and previous and step.action == "refine":
                if len(previous) >= MAX_TURNS:
                    raise InvalidContext("Для новой подборки начните новый поиск.")
                turns_out = [*previous, query]
            elif not bound_plan and first is None and previous and (step.action == "refine" or asked_full_plan):
                base = self._recall(previous)
                if base is None and not asked_full_plan:
                    # Условия прошлых реплик не сохранились (например, после перезапуска): просим полный план.
                    record["note"] = "previous_plan_missing"
                    asked_full_plan = True
                    observations = [{"hint": "Условия прошлых реплик недоступны коду. Верни полный план "
                                             "(action=new_search) с учётом истории и последней реплики."}]
                    continue
                if len(previous) >= MAX_TURNS:
                    raise InvalidContext("Для новой подборки начните новый поиск.")
                calls = merge_calls(base or [], calls) if step.action == "refine" else calls
                turns_out = [*previous, query]
            kept = [] if bound_plan else [c for c in carried_hard if call_key(c) not in {call_key(n) for n in calls}]
            if kept:
                record["hard_kept"] = [c.model_dump(mode="json") for c in kept]
                calls = [*calls, *kept]
            tools_started = perf_counter()
            try:
                execution = self._execute(calls, query, selection, deadline, occasions=active_occasions)
            except PlannerFailure as exc:
                raise PlannerFailure(exc.reason, trace) from exc
            fusion_started_ns = time_ns() if debug is not None else 0
            outcome = self._fuse(execution, calls)
            if debug is not None:
                debug.add("fuse_sources", "span", fusion_started_ns, output=outcome.fusion)
            record.update(calls=[{**result.to_trace(), **({"intent_ids": call.intent_ids} if call.intent_ids else {})}
                                 for call, result in execution.pairs],
                          tools_ms=round((perf_counter() - tools_started) * 1000, 1),
                          after_hard_filters=len(execution.allowed), pool=outcome.pool, results=len(outcome.hits))
            current = (calls, execution, outcome)
            has_soft = any(not is_hard(c) for c in calls)
            retried = False
            if (not outcome.hits and "search_retry" not in trace and perf_counter() < deadline
                    and not any("clarification" in result.extra for _, result in execution.pairs)):
                retry = self._alternate_search(query, calls, execution)
                if retry is not None:
                    alternate_calls, alternate = retry
                    details = {"tool": alternate.tool, "call_id": alternate.id, "results": 0}
                    record["search_retry"] = trace["search_retry"] = details
                    retried = True
                    try:
                        rerun = self._execute(
                            alternate_calls, query, selection, deadline, occasions=active_occasions,
                            subtitles_only_for=alternate.id if alternate.tool == "scene_dense" else None,
                        )
                    except PlannerFailure as exc:
                        details.update(status="error", error=exc.reason)
                    else:
                        # Every returned candidate must have evidence from the alternate tool.
                        evidence = next(result for call, result in rerun.pairs if call.id == alternate.id)
                        alternate_scope = replace(rerun, allowed=rerun.allowed.intersection(evidence.uids))
                        calls, execution = alternate_calls, rerun
                        outcome = self._fuse(alternate_scope, calls)
                        details.update(status=evidence.status, results=len(outcome.hits),
                                       calls=[result.to_trace() for _, result in rerun.pairs])
                        current = (calls, execution, outcome)
            first = first or current
            first_topics = first_topics or list(step.topics)
            if best is None or outcome.hits or not best[2].hits:
                best = current
            carried_hard = [c for c in calls if is_hard(c)]
            clarification = next((r.extra["clarification"] for _, r in execution.pairs if "clarification" in r.extra), None)
            if clarification or (retried and outcome.hits) or (step.done and (outcome.hits or not has_soft)):
                break
            observations = [*(observations or []), self._observe(turn, execution, outcome)]
        if best is None:
            raise PlannerFailure("empty_plan", trace)
        calls, execution, outcome = best
        outcome = self._rerank(outcome, execution, calls, deadline, trace, query)
        relaxed = []
        if first is not best:
            final = {call_key(c) for c in calls}
            relaxed = [soft_label(c) for c in first[0] if not is_hard(c) and call_key(c) not in final]
        trace["relaxed"] = relaxed
        trace["fusion"] = outcome.fusion
        if frame is not None:
            self._remember_intents(turns_out, frame.intents)
        elif occasion_enabled and len(turns_out) > 1 and (previous_intents := self._recall_intents(previous)):
            self._remember_intents(turns_out, previous_intents)
        if not bound_plan or occasion_enabled:
            self._remember(turns_out, calls, execution.occasions)
        result = self._answer(query, turns_out, calls, execution, outcome, relaxed, trace, followup_question)
        return self._finish(trace, started, result)

    # ------------------------------------------------------------------ служебные ответы
    def _discussion(self, query, context, previous, message, kind) -> ConversationResult:
        kept = {"turns": previous}
        if context and context.get("awaiting") is True:
            kept["awaiting"] = True
        kind = kind or discussion_kind(query, has_selection=True) or "explanation"
        response = Response(query, QueryPlan(query, Constraints(), ""), [], True, message,
                            trace={"discussion_kind": kind, "discussion_answer": message})
        return ConversationResult(response, kept, {}, discussion_kind=kind)

    def _special(self, step, query, context, previous, selection, trace) -> ConversationResult:
        if step.action == "out_of_scope":
            return self._discussion(query, context, previous, OUT_OF_SCOPE, "out_of_scope")
        if step.action == "discuss":
            call = next(c for c in step.calls if c.tool == "discuss_selection")
            ctx = ToolContext(query, None, selection)
            debug = ACTIVE_TRACE.get()
            result = (debug.run_tool(self.tools.run, call, ctx, debug.turn) if debug is not None
                      else self.tools.run(call, ctx))
            trace["turns"][-1]["calls"] = [result.to_trace()]
            return self._discussion(query, context, previous, result.extra["answer"], result.extra.get("kind"))
        turns = [*previous, query] if previous and len(previous) < MAX_TURNS else [query]
        if previous and (base := self._recall(previous)) is not None:
            self._remember(turns, base, self._recall_occasions(previous) if self.occasion_mode == "on" else ())
        question = step.clarification.strip()
        response = Response(query, QueryPlan(query, Constraints(), ""), [], True, question, trace={})
        return ConversationResult(response, {"turns": turns, "awaiting": True}, {"strict": [], "preferences": []},
                                  {"question": question, "options": []})

    def _finish(self, trace: dict, started: float, result: ConversationResult) -> LoopResult:
        usage: dict[str, int] = {}
        costs = []
        for record in trace["turns"]:
            llm = record.get("llm")
            if not llm:
                continue
            for key, value in (llm.get("usage") or {}).items():
                if isinstance(value, int):
                    usage[key] = usage.get(key, 0) + value
            costs.append(llm.get("cost_rub"))
        trace["usage"] = usage
        trace["cost_rub"] = None if (not costs or any(c is None for c in costs)) else round(sum(costs), 6)
        trace["latency_ms"] = {"total": round((perf_counter() - started) * 1000, 1),
                               "turns": [{"llm": r.get("llm_ms"), "tools": r.get("tools_ms")} for r in trace["turns"]]}
        if intent := trace.get("intent"):
            trace["latency_ms"]["intent"] = intent["ms"]
            add_intent_interpretation(result, trace)
        result.response.trace = {**result.response.trace, **trace}
        return LoopResult(result, trace)

    # ------------------------------------------------------------------ исполнение
    def _parallel(self, calls: list, ctx: ToolContext, deadline: float) -> list[ToolResult]:
        if not calls:
            return []
        pool = ThreadPoolExecutor(max_workers=min(8, len(calls)), thread_name_prefix="planner-tool")
        try:
            debug = ACTIVE_TRACE.get()
            if debug is None:
                futures = [pool.submit(self.tools.run, call, ctx) for call in calls]
            else:
                futures = [pool.submit(debug.run_tool, self.tools.run, call, ctx, debug.turn) for call in calls]
            _, pending = wait(futures, timeout=max(0.0, deadline - perf_counter()))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if pending:
            raise PlannerFailure("budget_exceeded")
        results = []
        for call, future in zip(calls, futures):
            if (error := future.exception()) is not None:
                raise PlannerFailure(f"tool_error:{call.tool}") from error
            results.append(future.result())
        return results

    def _execute(self, calls: list, query: str, selection: list[Hit], deadline: float, *, occasions: tuple = (),
                 subtitles_only_for: str | None = None) -> Execution:
        hard = [c for c in calls if is_hard(c)]
        soft = [c for c in calls if not is_hard(c)]
        pairs = list(zip(hard, self._parallel(hard, ToolContext(query, None, selection), deadline)))
        mask: set[str] | None = None
        excluded: set[str] = set()
        for call, result in pairs:
            if result.status == "unavailable" and result.mask is None and not result.exclude:
                result.mask = set()     # жёсткое условие нельзя проверить — оно не снимается молча
            if result.mask is not None:
                mask = set(result.mask) if mask is None else mask & result.mask
            excluded |= result.exclude
        allowed = (set(self.session.items) if mask is None else mask) - excluded
        scoped = ToolContext(query, allowed, selection, subtitles_only_for=subtitles_only_for)
        pairs += list(zip(soft, self._parallel(soft, scoped, deadline)))
        for _, result in pairs[len(hard):]:
            excluded |= result.exclude
        exact_scene = any(call.tool == "scene_exact" and result.uids
                          and not result.extra.get("recovered_quote") for call, result in pairs)
        if exact_scene:
            for _, result in pairs:
                if "stills_bge" in result.extra:
                    result.uids = result.extra["scene_uids"]
                    result.reasons = {uid: [reason for reason in reasons if reason.kind != "still"]
                                      for uid, reasons in result.reasons.items() if uid in result.uids}
                    result.extra["sublists"]["stills_bge"] = 0
                    result.extra["stills_bge"].update(status="no_match", selected_uids=[], reason="confirmed_scene_exact")
                    result.status = "ok" if result.uids else "empty"
        allowed = allowed - excluded
        execution = Execution(pairs, mask, excluded, allowed, occasions)
        if occasions:
            vote, preference_result, preferences = make_vote(self.session, self.tools, calls, allowed, occasions)
            execution.pairs.append((vote, preference_result))
            execution.occasion_view = occasion_presentation(occasions, preferences, path="llm")
        return execution

    def _alternate_search(self, query: str, calls: list, execution: Execution) -> tuple[list, ToolCall] | None:
        searches = [(call, result) for call, result in execution.pairs
                    if call.tool in RETRIEVAL_TOOLS and not (call.tool == "title_lookup" and call.exclude)]
        if not searches:
            return None
        used_ids = {call.id for call in calls}
        retry_ids = (f"retry-{number}" for number in range(1, len(calls) + 3)
                     if f"retry-{number}" not in used_ids)
        used_tools = {call.tool for call in calls}
        scope, quote = split_literal_quote(query)
        if not quote and not self.session._title(query)[0] and self.session._bare_quote(query):
            quote = query.strip()
        scope_filters = []
        if len(tokens(quote, drop_stop=False)) >= 2 and not self.session._title_intent(query):
            quote_key = norm(quote)
            titles = [call for call, _ in searches if call.tool == "title_lookup" and norm(call.title) == quote_key]
            if scope:
                stated = parse_query(scope).constraints
                if (stated.kinds or stated.categories_any or stated.year_min is not None
                        or stated.year_max is not None):
                    scope_filters.append(CatalogFilter(id=next(retry_ids), source=query,
                                                       kinds=sorted(stated.kinds), categories_any=sorted(stated.categories_any),
                                                       year_min=stated.year_min, year_max=stated.year_max))
            if titles or (execution.allowed and "scene_exact" not in used_tools):
                # The same words can be the quote or a title. Keep all other title constraints and filters.
                retained = [call for call in calls if call not in titles]
                retained.extend(CatalogFilter(id=call.id, source=call.source,
                                              year_min=call.year, year_max=call.year)
                                for call in titles if call.year is not None)
                alternate = next((call for call in retained if call.tool == "scene_exact"
                                  and norm(call.quote) == quote_key), None)
                if alternate is None:
                    alternate = SceneExact(id=next(retry_ids), source=quote, quote=quote)
                    retained.append(alternate)
                return [*retained, *scope_filters], alternate
        if not execution.allowed:
            return None
        for call, result in searches:
            if result.status not in {"empty", "unavailable"}:
                continue
            alternate = None
            if call.tool == "scene_exact" and not requires_verbatim_quote(query, call.quote):
                alternate = SceneDense(id=call.id, source=call.source, description=call.quote)
            elif call.tool == "scene_dense":
                alternate = PlotDense(id=call.id, source=call.source, query=call.description)
            elif call.tool == "catalog_text" and call.query.strip():
                alternate = PlotDense(id=call.id, source=call.source, query=call.query, exclude_terms=call.exclude_terms)
            elif call.tool == "plot_dense":
                alternate = CatalogText(id=call.id, source=call.source, query=call.query, exclude_terms=call.exclude_terms)
            if alternate is not None and alternate.tool not in used_tools:
                retained = [alternate if old is call else old for old in calls]
                return [*retained, *scope_filters], alternate
        return None

    def _fuse(self, execution: Execution, calls: list) -> Outcome:
        allowed = execution.allowed
        cfg = self.session.base.cfg
        weights_cfg = getattr(cfg, "rrf_weights", {}) or {}
        retrieval = [(c, r) for c, r in execution.pairs if c.tool in RETRIEVAL_TOOLS
                     and not (c.tool == "title_lookup" and c.exclude)
                     and not (c.tool == "catalog_text" and not c.query.strip())]
        tones = [(c, r) for c, r in execution.pairs if c.tool == "tone_profile" and c.tone and not c.excluded]
        if retrieval:
            pool = {uid for _, r in retrieval for uid in r.uids if uid in allowed}
        elif tones and execution.mask is None and not execution.occasions:
            pool = {uid for _, r in tones for uid in r.uids if uid in allowed}
        else:
            pool = set(allowed)
        hard_filters = [constraints_of(c) for c in calls if c.tool == "catalog_filter" and c.required]
        if (tones and any(c.situation for c, _ in tones) and not retrieval and not execution.occasions
                and not any(f.kinds or f.categories_any for f in hard_filters)):
            # Ситуация зрителя без формата: по умолчанию фильм, а не шоу (как в локальном разборе).
            movies = {uid for uid in pool if self.session.items[uid].kind == "movie"
                      and "Шоу" not in self.session.items[uid].categories}
            pool = movies or pool
        if (open_tones := self._open_tones(execution)) is not None:
            return self._open_selection(open_tones, pool, execution, weights_cfg, cfg)
        lists: dict[str, list[str]] = {}
        weights: dict[str, float] = {}
        names: dict[str, str] = {}
        for call, result in execution.pairs:
            if call.id == OCCASION_CALL_ID and result.extra.get("derived_from"):
                lists["occasion_pref"] = [uid for uid in result.uids if uid in pool]
                weights["occasion_pref"] = float(weights_cfg.get("occasion_pref", OCCASION_WEIGHT))
                continue
            ranked = call.tool in RETRIEVAL_TOOLS or result.soft or call.tool == "person_search"
            if not ranked or (call.tool == "title_lookup" and call.exclude):
                continue
            name = call.tool if call.tool not in lists else f"{call.tool}#{call.id}"
            ordinary = result.extra.get("scene_uids", result.uids)
            lists[name] = [uid for uid in ordinary if uid in pool]
            weights[name] = float(weights_cfg.get(call.tool, DEFAULT_WEIGHTS[call.tool]))
            names[name] = call.tool
            if selected := result.extra.get("stills_bge", {}).get("selected_uids", []):
                lists.setdefault("stills_bge", []).extend(uid for uid in selected if uid in pool)
                weights["stills_bge"] = float(weights_cfg.get("stills_bge", 1.4))
        for call, _ in tones:
            # Мягкий жанр настроения, как `soft_genres` у локального разбора: «смешное» ≈ комедии.
            name = f"soft_genre:{call.tone}"
            if name not in lists and (genre_list := self.tools.soft_genre_list(call.tone, pool)):
                lists[name] = genre_list
                weights[name] = float(weights_cfg.get("soft_genre", DEFAULT_WEIGHTS["soft_genre"]))
        requests = requested_arcs(calls)
        votes = None
        if requests:
            votes = arc_votes(self.session.emotion_arcs, pool, requests)
            if votes.positive:
                lists["arc"] = votes.positive
                weights["arc"] = float(weights_cfg.get("arc", ARC_WEIGHT))
            if votes.opposite:
                lists["arc_against"] = votes.opposite
                weights["arc_against"] = float(weights_cfg.get("arc_against", ARC_OPPOSITE_WEIGHT))
        prior = self.tools.by_prior(pool)
        lists["rating_prior"] = prior
        weights["rating_prior"] = float(weights_cfg.get("rating_prior", weights_cfg.get("quality",
                                                                                       DEFAULT_WEIGHTS["rating_prior"])))
        fused = rrf_fuse(lists, weights, k=int(getattr(cfg, "rrf_k", RRF_K)))
        fused, removed = self._dedup(fused, getattr(cfg, "dedup_text_jaccard", 0.5))
        first_stage = fused
        sort = next((c.sort for c in calls if c.tool == "catalog_filter" and c.sort), None)
        if sort:
            fused = self._sorted(fused, sort)
        top_n = next((c.top_n for c in calls if c.tool == "catalog_filter" and c.top_n), None)
        if top_n:
            fused = fused[:top_n]
        arc_reasons = votes.reasons if votes is not None else {}
        hits = self._hits(fused, execution, arc_reasons=arc_reasons)
        fusion = {"k": int(getattr(cfg, "rrf_k", RRF_K)), "weights": weights, "sort": sort, "top_n": top_n,
                  "lists": {name: len(uids) for name, uids in lists.items()}, "dedup_removed": removed,
                  "top": [{"uid": f.uid, "score": round(f.score, 6), "parts": {k: round(v, 6) for k, v in f.parts.items()},
                           "ranks": f.ranks} for f in fused[:20]]}
        return Outcome(hits, fusion, len(pool), fused=first_stage,
                       arc=votes.trace(requests) if votes is not None else None, arc_reasons=arc_reasons)

    def _rerank(self, outcome: Outcome, execution: Execution, calls: list, deadline: float, trace: dict,
                query: str) -> Outcome:
        layer = getattr(self.session, "reranker", None)
        if layer is None or not layer.active:
            return outcome
        queries = planner_texts(calls, query)
        exact = set()
        skip = None
        if outcome.fusion["sort"]:
            skip = "skipped:explicit_sort"
        elif outcome.open_selection:
            skip = "skipped:no_text"
        else:
            for call, result in execution.pairs:
                if ((call.tool == "title_lookup" and not call.exclude)
                        or call.tool == "scene_exact"):
                    exact.update(uid for uid in result.uids if uid in execution.allowed)
            if exact and not queries:
                skip = "skipped:exact_match"
            elif not queries and (execution.mask is not None or execution.excluded):
                skip = "skipped:pure_filter"

        def document(uid, kind):
            if kind == "plot":
                return self.session._rerank_plot_document(uid)
            reasons = (reason for call, result in execution.pairs if call.tool == "scene_dense"
                       for reason in result.reasons.get(uid, ()))
            return scene_document(uid, reasons)

        result = layer.rank(outcome.fused, query_texts=queries, documents=document, rank_cfg=self.session.base.cfg,
                            deadline=deadline, skip=skip, protected=exact)
        trace["rerank"] = result.trace
        if result.status != "used":
            return outcome
        shown = result.order
        if limit := outcome.fusion["top_n"]:
            shown = shown[:limit]
        fusion = {**outcome.fusion,
                  "second_stage": {"method": "weighted_rrf", "lists": result.trace["lists"],
                                   "weights": result.trace["weights"], "partial": result.trace["partial"]},
                  "top": [{"uid": f.uid, "score": round(f.score, 6),
                           "parts": {key: round(value, 6) for key, value in f.parts.items()}, "ranks": f.ranks}
                          for f in shown[:20]]}
        return replace(outcome, hits=self._hits(shown, execution, arc_reasons=outcome.arc_reasons), fusion=fusion)

    @staticmethod
    def _open_tones(execution: Execution) -> list | None:
        """Открытая ситуация без пожелания: только тоны одной ситуации (минимум два разных), без текста, фильтров и
        исключений. Тогда показывается по одной карточке на каждое настроение (как `SessionSearch._open_selection`)."""
        if any(c.tool != "tone_profile" or not c.tone or c.excluded or c.part != "whole" or not c.situation
               for c, _ in execution.pairs) or execution.mask is not None or requested_arcs(c for c, _ in execution.pairs):
            return None
        if len({(c.source.strip().casefold(), c.situation.strip().casefold()) for c, _ in execution.pairs}) != 1:
            return None         # разные основания — это пожелания зрителя («уютное и смешное»), а не открытая ситуация
        tones = sorted(execution.pairs, key=lambda pair: next(
            (i for i, (tone, _) in enumerate(OPEN_TONES) if tone == pair[0].tone), len(OPEN_TONES)))
        return tones if len({c.tone for c, _ in tones}) >= 2 else None

    def _open_selection(self, tones: list, pool: set[str], execution: Execution, weights_cfg: dict, cfg) -> Outcome:
        labels = dict(OPEN_TONES)
        prior = self.tools.by_prior(pool)
        k = int(getattr(cfg, "rrf_k", RRF_K))
        fused, used, suggestions, lists, weights, seen = [], set(), [], {}, {}, set()
        for call, result in tones:
            have = set(result.uids)
            uid = next((u for u in prior if u in have and u not in used), None)
            if uid is None or call.tone in seen:
                continue
            seen.add(call.tone)
            used.add(uid)
            name = f"tone_profile#{call.id}"
            weight = float(weights_cfg.get("tone_profile", DEFAULT_WEIGHTS["tone_profile"]))
            lists[name], weights[name] = [uid], weight
            fused.append(Fused(uid, weight / (k + 1), {name: weight / (k + 1)}, {name: 1}))
            label = labels.get(call.tone, call.tone)
            suggestions.append({"label": label, "query": label})
        hits = self._hits(fused, execution)
        fusion = {"k": k, "weights": weights, "sort": None, "top_n": None, "strategy": "open_tone_selection",
                  "lists": {name: len(uids) for name, uids in lists.items()}, "dedup_removed": 0,
                  "top": [{"uid": f.uid, "score": round(f.score, 6), "parts": {n: round(v, 6) for n, v in f.parts.items()},
                           "ranks": f.ranks} for f in fused]}
        return Outcome(hits, fusion, len(pool), tuple(suggestions), True)

    def _dedup(self, fused: list, jaccard: float) -> tuple[list, int]:
        """Почти-дубли: одно нормализованное название и похожее описание (как `rank._dedup`). Части серий
        и одноимённые разные работы остаются."""
        kept, seen, removed = [], {}, 0
        words: dict[str, set[str]] = {}

        def synopsis(uid: str) -> set[str]:
            if uid not in words:
                words[uid] = set(stems(self.session.items[uid].synopsis))
            return words[uid]

        for entry in fused:
            key = title_key(self.session.items[entry.uid].title)
            mine = synopsis(entry.uid) if key in seen else set()
            duplicate = any((not mine and not (other := synopsis(uid))) or
                            (mine and (other := synopsis(uid)) and len(mine & other) / len(mine | other) >= jaccard)
                            for uid in seen.get(key, ()))
            if duplicate:
                removed += 1
                continue
            seen.setdefault(key, []).append(entry.uid)
            kept.append(entry)
        return kept, removed

    def _sorted(self, fused: list, sort: str) -> list:
        items, ratings = self.session.items, self.session.rt_ratings

        def key(entry):
            item = items[entry.uid]
            if sort == "rating":
                return -(item.rating or 0)
            if sort == "year_desc":
                return -(item.year_from or 0)
            if sort == "year_asc":
                return item.year_from or 9999
            rating = ratings.get(entry.uid)
            value = (rating.critic if sort == "rt_critic" else rating.audience) if rating else -1
            return -value
        return sorted(fused, key=key)       # устойчиво: равные сохраняют порядок RRF

    def _hits(self, fused: list, execution: Execution, *, arc_reasons: dict[str, list[Reason]] | None = None) -> list[Hit]:
        session = self.session
        arc_reasons = arc_reasons or {}
        by_tool: dict[str, list[tuple[Any, ToolResult]]] = {}
        for call, result in execution.pairs:
            by_tool.setdefault(call.tool, []).append((call, result))
        hard = merge_constraints([constraints_of(c) for c, _ in by_tool.get("catalog_filter", ()) if c.required])
        soft_filters = [(constraints_of(c), r) for c, r in by_tool.get("catalog_filter", ()) if not c.required]
        hits = []
        for position, entry in enumerate(fused, 1):
            item = session.items[entry.uid]
            reasons: list[Reason] = []
            for tool in REASON_ORDER:
                for _, result in by_tool.get(tool, ()):
                    reasons.extend(result.reasons.get(entry.uid, ()))
            for call, result in by_tool.get("catalog_filter", ()):
                if call.id == OCCASION_CALL_ID:
                    reasons[:0] = result.reasons.get(entry.uid, ())
            if not hard.is_empty():
                reasons.extend(_filter_reasons(item, hard))
            for constraints, result in soft_filters:
                if entry.uid in result.uids:
                    reasons.extend(_filter_reasons(item, constraints))
            unique, seen = [], set()
            for reason in reasons:
                if (reason.text, reason.source) not in seen:
                    seen.add((reason.text, reason.source))
                    unique.append(reason)
            hit = Hit(item, round(entry.score, 6), position, unique or _rating_reason(item),
                      {name: round(value, 6) for name, value in entry.parts.items()})
            if item.kind == "series" and item.id in session.movie_ids:
                # Совпадение числовых ID фильма и сериала: ссылка только на проверенную страницу сериала.
                bound_url = bge_retrieval.canonical_series_url(session.bge_index, item.uid)
                hit.item = replace(item, url=bound_url or "")
                hit.reasons = [replace(r, url=bound_url) if r.url == item.url else r for r in hit.reasons]
            hit.reasons[:0] = arc_reasons.get(entry.uid, ())
            hits.append(hit)
        return hits

    # ------------------------------------------------------------------ наблюдения для модели
    def _observe(self, turn: int, execution: Execution, outcome: Outcome) -> dict:
        items = self.session.items
        tools = []
        for call, result in execution.pairs:
            passed = [uid for uid in result.uids if uid in execution.allowed]
            entry = {"call_id": call.id, "tool": call.tool, "status": result.status, "hard": is_hard(call),
                     "count": len(result.uids), "passed_hard_filters": len(passed),
                     "top": [f"{items[uid].title} ({items[uid].year_from})" for uid in passed[:3]]}
            if result.mask is not None:
                entry["mask_size"] = len(result.mask)
            if result.error or result.extra.get("note"):
                entry["note"] = result.error or result.extra["note"]
            tools.append(entry)
        observation = {"turn": turn, "tools": tools, "after_hard_filters": len(execution.allowed),
                       "results": len(outcome.hits)}
        if not outcome.hits:
            observation["hint"] = ("Результатов 0. Жёсткие условия сохраняются кодом. Сохрани темы зрителя: "
                                   "можно переформулировать сюжетные запросы или ослабить мягкие условия "
                                   "(tone_profile, required=false).")
        return observation

    # ------------------------------------------------------------------ ответ
    def _answer(self, query, turns, calls, execution: Execution, outcome: Outcome, relaxed, trace,
                followup_question: str = "") -> ConversationResult:
        pairs = execution.pairs
        hits = outcome.hits
        interpretation = self._interpretation(query, pairs)
        warnings: list[str] = []
        for call, result in pairs:
            if result.status == "unavailable" and result.error and result.error not in warnings:
                warnings.append(result.error)
            if call.tool == "person_search" and result.status == "not_found":
                warnings.append(f"Не нашли «{call.name}» среди актёров в доступных данных: условие не проверено.")
            if result.extra.get("note") == "missing_duration":
                warnings.append("У подходящих позиций пока нет подтверждённой длительности.")
        if hits:
            # Тема без единого совпадения при найденных остальных: не молчим, что условие не выполнено.
            found = any(c.tool in ("catalog_text", "plot_dense") and r.uids for c, r in pairs)
            missing = [c.query.strip() for c, r in pairs if found and c.tool == "catalog_text" and c.query.strip()
                       and r.status == "empty"]
            if missing:
                warnings.append("В каталоге ничего не нашли по теме: " + "; ".join(dict.fromkeys(missing))
                                + ". Показаны фильмы по остальным темам.")
        if relaxed:
            warnings.append("Чтобы найти варианты, не учли пожелания: " + "; ".join(relaxed) + ".")
        if any(r.get("validation", {}).get("dropped") for r in trace["turns"]):
            warnings.append("Часть условий не удалось сопоставить с каталогом, они не применялись.")
        if hits and any(c.tool == "tone_profile" and c.excluded for c, _ in pairs):
            warnings.append("Исключили фильмы с подтверждёнными текстовыми признаками нежелательного тона. "
                            "Для оставшихся фильмов данных может быть недостаточно.")
        clarification = next((r.extra["clarification"] for _, r in pairs if "clarification" in r.extra), None)
        retry = trace.get("search_retry")
        unresolved_word = (not hits and clarification is None and not followup_question and len(turns) == 1
                           and len(tokens(query, drop_stop=False)) == 1
                           and any(c.tool in RETRIEVAL_TOOLS and not (c.tool == "title_lookup" and c.exclude)
                                   for c, _ in pairs)
                           and not any(is_hard(c) and (c.tool != "title_lookup" or c.exclude or c.year is not None)
                                       for c, _ in pairs))
        if not hits and clarification is None:
            question = SHORT_QUERY_QUESTION if unresolved_word else followup_question
            if not question and retry and execution.allowed:
                if retry["tool"] in ("scene_exact", "scene_dense"):
                    question = ("Помните кого-нибудь из актёров?" if retry["status"] in ("unavailable", "error")
                                else "Помните ещё несколько слов реплики?")
                else:
                    question = "Какую ещё деталь сюжета вы помните?"
            if not question and execution.allowed:
                question, options = self._dead_end_question(pairs)
                if question:
                    clarification = {"question": question, "options": options}
            elif question:
                clarification = {"question": question, "options": []}
        message, why_empty = self._message(hits, pairs, execution, clarification)
        if hits and retry and retry["tool"] == "scene_dense" and retry["results"]:
            message = "Найдены похожие фрагменты в субтитрах."
        if outcome.open_selection and hits:
            message = "Подборка с разным настроением" if len(hits) > 1 else "Вариант для просмотра"
        context = {"turns": [] if unresolved_word else turns}
        if clarification:
            context["awaiting"] = True
            hits = []
        constraints = merge_constraints([constraints_of(c) for c, _ in pairs
                                         if c.tool == "catalog_filter" and c.required])
        texts = {"plot_dense": "query", "catalog_text": "query", "scene_dense": "description", "scene_exact": "quote",
                 "song_lyric": "quote"}
        story = next((text for c, _ in pairs if c.tool in texts and (text := getattr(c, texts[c.tool]).strip())), "")
        has_retrieval = any(c.tool in RETRIEVAL_TOOLS for c, _ in pairs)
        strategy = ("hybrid" if has_retrieval and not constraints.is_empty() else
                    "semantic" if has_retrieval else "filter")
        not_terms = [s for c, _ in pairs if c.tool in ("catalog_text", "plot_dense") for t in c.exclude_terms
                     for s in stems(t)]
        top_n = next((c.top_n for c, _ in pairs if c.tool == "catalog_filter" and c.top_n), None)
        plan = QueryPlan(query, constraints, story, not_terms=not_terms, strategy=strategy,
                         reasons=[f"Планировщик LLM: {', '.join(dict.fromkeys(c.tool for c, _ in pairs))}"], top_n=top_n)
        response_trace = {
            "strategy": "planner", "indexes": self._versions(), "n_after_filters": len(execution.allowed),
            "selected_uids": [hit.item.uid for hit in hits[:10]],
            "retrieval": {f"{c.tool}:{c.id}": {"status": r.status, "count": len(r.uids),
                                                "candidate_uids": r.uids[:12], "ms": round(r.ms, 2)}
                          for c, r in pairs},
        }
        suggestions = outcome.suggestions
        if view := execution.occasion_view:
            response_trace["occasion"] = view.trace
            interpretation["occasion"] = list(view.labels)
            interpretation["preferences"] = list(dict.fromkeys([*interpretation.get("preferences", []), *view.preferences]))
            warnings.extend(warning for warning in view.warnings if warning not in warnings)
            if hits:
                message = view.message(len(hits))
                suggestions = view.suggestions
        if why_empty:
            response_trace["why_empty"] = why_empty
        for _, result in pairs:
            if "stills_bge" in result.extra:
                frame_trace = result.extra["stills_bge"]
                if "stills_bge" not in response_trace["retrieval"] or frame_trace["status"] == "used":
                    response_trace["retrieval"]["stills_bge"] = frame_trace
        if outcome.arc is not None:
            response_trace["arc"] = outcome.arc
            interpretation["preferences"].extend(arc_labels(outcome.arc["requested"]))
            if hits and not outcome.arc["checked"]:
                warnings.append(ARC_WARNING)
        response = Response(query, plan, hits, not hits, message, warnings, response_trace)
        if outcome.open_selection:
            response_trace["strategy_detail"] = "open_tone_selection"
        return ConversationResult(response, context, interpretation, clarification, suggestions)

    @staticmethod
    def _dead_end_question(pairs) -> tuple[str, list[str]]:
        """Пустая выдача по теме, которую каталог не подтвердил, не должна быть тупиком: спрашиваем, что важнее."""
        topics = []
        for call, _ in pairs:
            text = call.query if call.tool in ("catalog_text", "plot_dense") else ""
            if text.strip() and not (call.tool == "catalog_text" and call.exclude_terms and not call.query.strip()):
                topics.append(text.strip())
        if not topics:
            return "", []
        topic = " · ".join(dict.fromkeys(topics))[:80]
        return (f"По запросу «{topic}» в каталоге ничего не нашли. Опишите сюжет другими словами или выберите "
                "настроение — подберу по нему.", [label for _, label in OPEN_TONES])

    def _message(self, hits, pairs, execution, clarification) -> tuple[str, str | None]:
        if clarification:
            return clarification["question"], None
        if not hits:
            missing = next((c.title for c, r in pairs if c.tool == "title_lookup" and not c.exclude
                            and r.status == "not_found"), None)
            if missing:
                return f"Название «{missing}» не найдено в доступном каталоге", "title_not_in_catalog"
            if any(c.tool in ("scene_exact", "scene_dense") and r.status == "unavailable" for c, r in pairs):
                return "Не удалось проверить совпадения в субтитрах", "subtitles_unavailable"
            if any(is_hard(c) and r.status in ("unavailable", "not_found") for c, r in pairs):
                return EMPTY, "unsupported_required_condition"
            return EMPTY, ("no_catalogue_candidates" if not execution.allowed else "no_supported_match")
        message = f"В подборке: {len(hits)}"
        if len(hits) < 5:
            count = "одно совпадение" if len(hits) == 1 else f"{len(hits)} совпадения"
            message = f"В текущей подборке нашлось только {count}."
        song = next((r for c, r in pairs if c.tool == "song_lyric" and r.uids), None)
        if song is not None and hits and hits[0].item.uid in song.uids:
            return song.extra.get("message") or message, None
        quote = next((r for c, r in pairs if c.tool == "scene_exact" and r.uids), None)
        if quote is not None and any(hit.item.uid in quote.uids for hit in hits):
            if quote.extra.get("numeric"):
                message = "Реплика найдена в доступных субтитрах. Число совпадает, запись отличается."
            else:
                message = ("Похожая реплика найдена в доступных субтитрах." if quote.extra.get("recovered_quote")
                           else "Реплика найдена в доступных субтитрах.")
        return message, None

    def _interpretation(self, query: str, pairs) -> dict:
        calls = [c for c, _ in pairs]
        hard = [c for c in calls if c.tool == "catalog_filter" and c.required]
        soft = [c for c in calls if c.tool == "catalog_filter" and not c.required]
        constraints = merge_constraints([constraints_of(c) for c in hard])
        actors = [a for c, r in pairs if c.tool == "person_search" for a in r.extra.get("actors", ())]
        strict_max = min((c.max_minutes for c in hard if c.max_minutes), default=None)
        soft_max = min((c.max_minutes for c in soft if c.max_minutes), default=None)
        tones = tuple(TonePreference(c.tone, c.part, c.excluded, c.source) for c in calls if c.tool == "tone_profile" and c.tone)
        result = _interpretation(QueryPlan(query, constraints, ""), actors,
                                 Duration(strict_max, False) if strict_max else None,
                                 Duration(soft_max, True) if soft_max else None, tones)
        strict, preferences = result["strict"], result["preferences"]
        for minimum in sorted({c.min_minutes for c in hard if c.min_minutes}):
            strict.append(f"От {minimum} минут")
        for call, res in pairs:
            if call.id == OCCASION_CALL_ID:
                continue
            if call.tool == "title_lookup" and not call.exclude:
                if fragment := res.extra.get("title_fragment"):
                    strict.insert(0, f"Часть названия · {fragment}")
                else:
                    scope = "Название или другая часть" if res.extra.get("parts") else "Название"
                    strict.insert(0, f"{scope} · {(res.extra.get('titles') or [call.title])[0]}")
            elif call.tool == "title_lookup":
                strict.extend(f"Исключить название · {title}" for title in dict.fromkeys(res.extra.get("titles") or [call.title]))
            elif call.tool in ("catalog_text", "plot_dense"):
                strict.extend(f"Исключить из сюжета · {term}" for term in call.exclude_terms)
                if call.query.strip():
                    preferences.append(f"Сюжет · {call.query}")
            elif call.tool == "scene_dense":
                preferences.append(f"Сцена · {call.description}")
            elif call.tool == "song_lyric":
                preferences.append(f"Песня · {call.quote}")
            elif call.tool == "scene_exact":
                preferences.append(f"Реплика · {call.quote}")
                strict.append("Близкая по написанию реплика" if res.extra.get("recovered_quote") else "Дословная реплика")
            elif call.tool == "external_rating":
                if call.min_percent is None:
                    preferences.append("Оценки Rotten Tomatoes")
                else:
                    groups = {"critic": f"критики от {call.min_percent}%", "audience": f"зрители от {call.min_percent}%",
                              "both": f"критики от {call.min_percent}%, зрители от {call.min_percent}%"}[call.which]
                    strict.append(f"Rotten Tomatoes · {groups}")
            elif call.tool == "person_search" and res.status != "ok":
                strict.append(f"Актёр · {call.name}")
        for call in soft:
            soft_only = replace(constraints_of(call), sort=None)
            if not soft_only.is_empty():
                labels = _interpretation(QueryPlan(query, soft_only, ""), [], None, None, ())["strict"]
                preferences.append(call.source or ", ".join(labels))
        sort = next((c.sort for c in hard + soft if c.sort), None)
        if sort:
            preferences.append(f"Порядок · {SORT_LABELS[sort]}")
        situations = list(dict.fromkeys(c.situation for c in calls if c.tool == "tone_profile" and c.situation))
        if situations:
            result["situation"] = situations
        return result

    def _versions(self) -> dict:
        session = self.session
        return {"mood": MOOD_VERSION, "scenes": session.scene.metadata["version"] if session.scene else None,
                "scene_vectors": session.vectors.metadata["version"] if session.vectors else None,
                "plot_vectors": session.plot.vector_version,
                "bge_m3": session.bge_index.metadata["corpus_sha256"] if session.bge_index is not None else None,
                "film_tone": FILM_TONE_VERSION if session.film_tone else None}
