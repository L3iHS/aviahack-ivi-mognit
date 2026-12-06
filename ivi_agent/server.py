"""HTTP-сервер демо-интерфейса (только stdlib).

Командный запуск: docker compose up --build
"""
from __future__ import annotations

import argparse
import dataclasses
import hmac
import json
import logging
import math
import mimetypes
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse, urlsplit

from .agent_loop import AgentLoop
from .discussion import answer_selected_discussion
from .planner.rerank import Reranker, RerankSettings
from .planner.tools import duration_reason
from .deployment import DATA_FILES, bge_index_details, deployment_inputs, digest, startup_stamps
from .langfuse_local import Channel, LocalLangfuse, Operation
from .langfuse_trace import DialogTrace
from .router_client import RouterAI
from .types import Constraints, Hit, QueryPlan, Response

if TYPE_CHECKING:
    from eval.bge_index import BgeIndex

    from .session_search import ConversationResult, SessionSearch

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
SEANS_WEB_DIR = ROOT / "frontend" / "dist"
SCENES_PATH = ROOT / "data" / "scenes.db"
QUERIES_PATH = ROOT / "eval" / "queries.jsonl"
MAX_BODY = 64 * 1024
MAX_K = 50
PAGE_CACHE_SIZE = 24
CONVERSATION_ID = re.compile(r"[a-zA-Z0-9._-]{1,128}")
ITEM_UID = re.compile(r"[mc]:[1-9][0-9]{0,18}")
CURSOR = re.compile(r"([0-9a-f]{24})\.([1-9][0-9]{0,5})\.([0-9a-f]{64})")
STILL_IMAGE_PATH = re.compile(r"/api/stills/([a-z0-9_]+_[0-9]{2})\.jpg")
BGE_DEVICES = ("cpu", "mps", "cuda")
LOG = logging.getLogger(__name__)

BUILTIN_EXAMPLES = [
    {"query": "французские комедии", "type": "filter"},
    {"query": "турецкие сериалы", "type": "filter"},
    {"query": "советские фильмы про войну", "type": "hybrid"},
    {"query": "сериалы 90-х", "type": "filter"},
    {"query": "фильмы про вампиров", "type": "semantic"},
    {"query": "фильмы про бои на истребителях", "type": "semantic"},
    {"query": "корейские фильмы про зомби", "type": "hybrid"},
    {"query": "драмы про бокс", "type": "hybrid"},
    {"query": "сериалы, только не российские", "type": "negation"},
    {"query": "фильмы без ужасов", "type": "negation"},
    {"query": "что-то уютное на вечер", "type": "mood"},
    {"query": "фильмы 2030 года", "type": "empty"},
]


# ---------------------------------------------------------------- сериализация
def to_jsonable(obj: Any) -> Any:
    """dataclass/set/tuple -> JSON-совместимые структуры (множества сортируются)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted((to_jsonable(v) for v in obj), key=lambda x: str(x))
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def serialize_response(resp: Response, *, stub: bool = False, took_ms: float | None = None) -> dict:
    data = to_jsonable(resp)
    data["stub"] = stub
    if took_ms is not None:
        data["took_ms"] = round(took_ms, 1)
    return data


# ---------------------------------------------------------------- заглушка
class DummyAgent:
    """Заглушка на данных каталога: поиск по подстроке. Нужна только для проверки UI."""

    def __init__(self) -> None:
        from .data import load_catalog
        self.items = load_catalog()

    @staticmethod
    def _terms(query: str) -> list[str]:
        import re
        words = re.findall(r"[\w-]+", query.lower())
        return [w[:5] if len(w) > 5 else w for w in words if len(w) > 2]

    def search(self, query: str, k: int = 10) -> Response:
        t0 = time.perf_counter()
        terms = self._terms(query)
        plan = QueryPlan(raw=query, constraints=Constraints(), semantic_text="", strategy="filter",
                         reasons=["ЗАГЛУШКА: настоящий агент не подключён, поиск по подстроке"],
                         unparsed=list(terms))
        scored: list[tuple[int, Any, list[str]]] = []
        if terms:
            for it in self.items:
                hay = " ".join([it.title, it.synopsis, " ".join(it.genres), it.country or ""]).lower()
                matched = [t for t in terms if t in hay]
                if len(matched) == len(terms):
                    title_bonus = sum(t in it.title.lower() for t in matched)
                    scored.append((title_bonus * 10 + len(matched), it, matched))
        scored.sort(key=lambda x: (-x[0], -(x[1].rating or 0), x[1].uid))
        hits = []
        for rank, (sc, it, matched) in enumerate(scored[:k], 1):
            hits.append(Hit(
                item=it, score=float(sc), rank=rank, matched_terms=matched,
                score_parts={"substring": float(sc)},
                reasons=[Reason_("text", f"В названии/описании найдено: {', '.join(matched)}",
                                 "catalog:synopsis", it.url)]))
        empty = not hits
        msg = ("Заглушка не нашла совпадений по подстроке." if empty
               else f"Заглушка: найдено {len(scored)} совпадений по подстроке, показано {len(hits)}.")
        trace = {"timings_ms": {"substring": round((time.perf_counter() - t0) * 1000, 2)},
                 "n_catalog": len(self.items), "n_after_filters": len(scored), "semantic_used": False}
        return Response(query=query, plan=plan, hits=hits, empty=empty, message=msg,
                        warnings=["Работает заглушка DummyAgent: ранжирование и причины не настоящие."],
                        trace=trace)


def Reason_(kind: str, text: str, source: str, url: str | None):
    from .types import Reason
    return Reason(kind=kind, text=text, source=source, url=url)


# ---------------------------------------------------------------- состояние
class SearchUnavailable(RuntimeError):
    pass


class CursorUnavailable(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class SearchSnapshot:
    conversation_id: str
    result: ConversationResult
    page_size: int
    exchanges: tuple[tuple[str, str], ...] = ()


class State:
    def __init__(self, force_stub: bool = False, scenes_path: Path = SCENES_PATH, *,
                 scene_vectors: Path | None = None, scene_model: Path | None = None,
                 plot_vectors: Path | None = None, trace_log: Path | None = None,
                 bge_index: Path | None = None, bge_model: Path | None = None, bge_device: str = "cpu",
                 web: Path = WEB_DIR, require_scenes: bool = False) -> None:
        self._agent: Any = None
        self._stub = False
        self._lock = threading.Lock()
        self._dialog: SessionSearch | None = None
        self._scenes_path = scenes_path
        self._scene_vectors = scene_vectors
        self._scene_model = scene_model
        self._plot_vectors = plot_vectors
        self._trace_log = trace_log
        self._bge_path = bge_index if not force_stub else None
        self._bge_model = bge_model if not force_stub else None
        self._bge_device = bge_device
        self._bge_index: BgeIndex | None = None
        self._bge_mode = "pending" if self._bge_path or self._bge_model else "off"
        self._agent_loop = AgentLoop(None if force_stub else RouterAI.from_env())
        self._pages: OrderedDict[str, SearchSnapshot] = OrderedDict()
        self._selections: OrderedDict[tuple[str, tuple[str, ...], bool], tuple[str, SearchSnapshot]] = OrderedDict()
        # Reading history updates the LRU order without changing the latest completed search.
        self._latest_selection: dict[str, str] = {}
        self._cursor_key = secrets.token_bytes(32)
        self.force_stub = force_stub
        self.require_scenes = require_scenes
        rerank_settings = RerankSettings(mode="off") if force_stub else RerankSettings.from_env()
        if rerank_settings.warning:
            LOG.warning("Invalid reranker configuration, disabling reranker")
        self._input_paths = (ROOT, scenes_path, scene_vectors, plot_vectors, scene_model,
                             self._bge_path, self._bge_model, rerank_settings.path)
        self._initial_stamps = startup_stamps(*self._input_paths)
        self.deployment = deployment_inputs(ROOT, web, scenes_path, scene_vectors, plot_vectors, scene_model,
                                            bge_index=self._bge_path, bge_model=self._bge_model,
                                            rerank_model=rerank_settings.path)
        self._reranker = Reranker(rerank_settings, artifact=self.deployment["artifacts"]["rerank_model"])
        self._scene_status = self.deployment["artifacts"]["scene_fts"]["status"]
        self._startup_error = None
        self._prepare_lock = threading.Lock()
        self._requests = threading.Condition(self._lock)
        self._active_searches = 0
        self._closed = False
        self._langfuse = LocalLangfuse.from_env()

    def prepare(self) -> None:
        with self._prepare_lock:
            if self._closed:
                raise SearchUnavailable
            if "snapshot_id" not in self.deployment:
                self._prepare()

    def _set_bge_mode(self, mode: str) -> None:
        self._bge_mode = mode
        self.deployment["artifacts"]["bge_m3"]["status"] = mode

    def _prepare_bge(self, base: Any) -> None:
        if self._bge_mode == "off":
            return
        if self._bge_path is None or self._bge_model is None or self._bge_device not in BGE_DEVICES:
            self._set_bge_mode("misconfigured")
            return
        artifacts = self.deployment["artifacts"]
        index_status = artifacts["bge_m3"]["status"]
        if index_status != "present":
            self._set_bge_mode(index_status)
            return
        try:
            from eval.bge_index import BgeIndex, WEIGHTS_SHA

            index_details = bge_index_details(self._bge_path, base.items)
            index_status = index_details.pop("status")
            artifacts["bge_m3"].update(index_details)
            if index_status != "present":
                self._set_bge_mode(index_status)
                return
            model_record = artifacts["bge_model"]
            if model_record["status"] != "present":
                self._set_bge_mode("model_" + model_record["status"])
                return
            if model_record["weights_sha256"] != WEIGHTS_SHA:
                model_record.update(status="invalid", issue="weights_fingerprint")
                self._set_bge_mode("model_invalid")
                return

            index = BgeIndex(self._bge_path, self._bge_model, device=self._bge_device)
            try:
                probe = index.search_groups("проверка индекса", groups={"card": ("card",)},
                                            allowed_uids=None, top_k=1)["card"]
                if (index.rows != index_details["rows"] or index.encoded != index_details["encoded"] or
                        index.metadata["corpus_sha256"] != index_details["corpus_sha256"] or
                        not probe or not math.isfinite(probe[0]["score"])):
                    raise ValueError("BGE boot probe did not match the deployment")
            except BaseException:
                index.close()
                raise
            self._bge_index = index
        except Exception:
            self._set_bge_mode("load_failed")
            LOG.exception("BGE index or encoder could not run")

    def _prepare(self) -> None:
        try:
            if self.deployment["artifacts"]["catalog"]["status"] != "present":
                raise ValueError("Missing or unreadable catalogue")
            base, stub = self.agent()
            if not stub:
                self._prepare_bge(base)
                dialog = self._dialog_agent()
                if dialog.vectors is not None:
                    try:
                        dialog.vectors.search("проверка индекса", limit=1)
                    except (ImportError, OSError, RuntimeError, ValueError):
                        LOG.warning("Scene encoder could not run", exc_info=True)
                        dialog.vectors.close()
                        dialog.vectors = None
                if dialog.plot.vector_version is not None:
                    dialog.plot.search("проверка индекса", limit=1)
        except Exception:
            self._startup_error = "catalog_unavailable" if self._agent is None else "dialog_unavailable"
            LOG.exception("Search startup failed")
        if startup_stamps(*self._input_paths) != self._initial_stamps:
            self._startup_error = "inputs_changed_during_startup"
        if self._startup_error:
            self._close_search_indexes()
        if self._bge_mode == "pending":
            self._set_bge_mode("active" if self._bge_index is not None else "unavailable")
        self.deployment["configuration"] = {"stub": self._stub or self.force_stub,
                                            "require_scenes": self.require_scenes, "modes": self.modes(),
                                            "stills": self._prepare_demo()}
        if self._bge_mode != "off":
            self.deployment["configuration"]["bge_device"] = self._bge_device
        if client := self._agent_loop.client:
            self.deployment["configuration"]["llm"] = {"model": client.model, "provider": client.provider}
        from .occasions import VERSION as OCCASION_VERSION, occasion_mode

        self.deployment["configuration"]["occasion"] = {"mode": occasion_mode(), "version": OCCASION_VERSION}
        self.deployment["configuration"]["rerank"] = self._reranker.settings.manifest(getattr(self._agent, "cfg", None))
        self.deployment["snapshot_id"] = digest(self.deployment)
        if not self._startup_error:
            self._reranker.prepare()

    def _prepare_demo(self) -> dict:
        dialog = self._dialog
        stills = getattr(dialog, "stills", None)
        arcs = getattr(dialog, "emotion_arcs", None)
        still_health = (stills.health(self._bge_index) if stills is not None else
                        {"stills": "off", "stills_version": None, "stills_warning": None})
        arc_health = (arcs.health() if arcs is not None else
                      {"status": "off" if self.force_stub or self._stub else "unavailable",
                       "version": None, "records": 0, "sha256": None, "issues": {}})
        self._demo_still_index = stills.index if stills is not None else None
        self._demo_arc_index = arcs
        artifacts = self.deployment["artifacts"]
        if still_health["stills_version"] is None:
            still_health["stills_version"] = artifacts["stills_bge"].get("version")
        self._demo_health = {**still_health, "emotion_arcs": arc_health}
        artifacts["stills_bge"].update(mode=still_health["stills"], version=still_health["stills_version"],
                                       warning=still_health["stills_warning"])
        if self._demo_still_index is not None:
            artifacts["stills_bge"].update({key: self._demo_still_index.metadata[key] for key in
                                           ("dataset_version", "corpus_sha256", "caption_version")})
        artifacts["emotion_arcs"].update(mode=arc_health["status"], version=arc_health["version"],
                                         records=arc_health["records"], issues=arc_health["issues"])
        return {"mode": still_health["stills"], "min_sim": stills.min_sim if stills is not None else None,
                "margin": stills.margin if stills is not None else None}

    def readiness(self) -> dict:
        modes = self.modes()
        issues = [self._startup_error] if self._startup_error else []
        if not self.force_stub:
            if self._stub:
                issues.append("unexpected_stub")
            for name in DATA_FILES:
                issue = name + "_unavailable"
                if self.deployment["artifacts"][name]["status"] != "present" and issue not in issues:
                    issues.append(issue)
            if self._scene_status in {"invalid", "stale"} or (self.require_scenes and self._scene_status != "active"):
                issues.append("scene_fts_" + self._scene_status)
            for name, path in (("scene_e5", self._scene_vectors), ("plot_e5", self._plot_vectors)):
                if path is not None and modes[name] != "active":
                    issues.append(name + "_unavailable")
            if modes["bge_m3"] not in {"active", "off"}:
                issues.append("bge_m3_" + modes["bge_m3"])
        return {"ready": self._agent is not None and not issues, "catalog_loaded": self._agent is not None,
                "issues": issues}

    def health(self, ui: str) -> dict:
        llm = self.deployment.get("configuration", {}).get("llm")
        return {"status": "ok", "agent_loaded": self._agent is not None, "service": "ivi-foundation",
                "build": self.deployment["code_sha256"][:12], "snapshot_id": self.deployment["snapshot_id"],
                "assistant": {"mode": "llm", **llm} if llm else {"mode": "local"},
                "deployment": self.deployment, "readiness": self.readiness(), "ui": ui, "modes": self.modes(),
                "stub": self._stub if self._agent is not None else None, "dialog_loaded": self._dialog is not None,
                "scene_index": self.modes()["scene_fts"] == "active", **self.planner(), **self._reranker.health(), **self._demo_health}

    def still_image(self, image_id: str) -> bytes | None:
        return self._demo_still_index.image_bytes(image_id) if self._demo_still_index is not None else None

    def _add_public_arcs(self, data: dict, response: Response) -> None:
        arcs = self._demo_arc_index
        if arcs is None:
            return
        for item, hit in zip(data.get("hits", ()), response.hits):
            if arc := arcs.public(hit.item.uid):
                item["arc"] = to_jsonable(arc)

    def planner(self) -> dict:
        """Метод разбора диалога: llm | fallback | off и модель планировщика (ключ не раскрывается)."""
        from .planner.router import planner_status

        dialog = self._dialog
        return planner_status(dialog.planner if dialog is not None else None)

    def modes(self) -> dict[str, str]:
        dialog = self._dialog

        def vector_mode(path: Path | None, loaded: bool) -> str:
            if dialog is None and path is not None:
                return "pending"
            return "active" if loaded else "off"

        scene_mode = self._scene_status
        if scene_mode == "active" and dialog is None:
            scene_mode = "off" if self.force_stub or self._stub or self._startup_error else "pending"
        return {
            "scene_fts": scene_mode,
            "scene_e5": vector_mode(self._scene_vectors, bool(dialog and dialog.vectors)),
            "plot_e5": vector_mode(self._plot_vectors, bool(dialog and dialog.plot.vector_version)),
            "bge_m3": self._bge_mode,
        }

    @contextmanager
    def _search_scope(self):
        with self._requests:
            if self._closed:
                raise SearchUnavailable
            self._active_searches += 1
        try:
            yield
        finally:
            with self._requests:
                self._active_searches -= 1
                if not self._active_searches:
                    self._requests.notify_all()

    def close(self) -> None:
        with self._prepare_lock:
            with self._requests:
                if self._closed:
                    return
                self._closed = True
                self._requests.wait_for(lambda: not self._active_searches)
            try:
                self._close_search_indexes()
            finally:
                if self._langfuse is not None:
                    self._langfuse.close()

    def _close_search_indexes(self) -> None:
        dialog, self._dialog = self._dialog, None
        bge_index, self._bge_index = self._bge_index, None
        try:
            if dialog is not None:
                dialog.close()
        finally:
            if bge_index is not None:
                bge_index.close()

    def agent(self) -> tuple[Any, bool]:
        with self._lock:
            if self._agent is None:
                self._agent, self._stub = self._create()
            return self._agent, self._stub

    def _create(self) -> tuple[Any, bool]:
        if not self.force_stub:
            try:
                from . import agent as agent_mod  # noqa: WPS433 (ленивый импорт)
                return agent_mod.Agent(), False
            except ImportError as e:
                # нет модуля агента -> заглушка; любая другая ошибка импорта — настоящая
                if "agent" not in str(e) or getattr(e, "name", None) not in (None, "ivi_agent.agent", "ivi_agent"):
                    raise
        return DummyAgent(), True

    def search(self, query: str, k: int) -> dict:
        self.prepare()
        if self._startup_error in {"catalog_unavailable", "inputs_changed_during_startup"}:
            raise SearchUnavailable
        start_ns = time.time_ns()
        t0 = time.perf_counter()
        with self._search_scope():
            agent, stub = self.agent()
            channel = Channel.STUB if stub else Channel.CATALOGUE
            if self._bge_mode == "active" or self._agent_loop.client:
                response = self._agent_loop.run(self._dialog_agent(), query, None).response
                resp = dataclasses.replace(response, hits=response.hits[:k])
                channel = Channel.BGE if self._bge_mode == "active" else Channel.SESSION
            else:
                resp = agent.search(query, k=k)
        elapsed = time.perf_counter() - t0
        data = serialize_response(resp, stub=stub, took_ms=elapsed * 1000)
        self._add_public_arcs(data, resp)
        self._record_local_metrics(Operation.SEARCH, channel, elapsed, len(resp.hits), resp.trace, start_ns=start_ns)
        return {**data, "snapshot_id": self.deployment["snapshot_id"]}

    def _record_local_metrics(self, operation: Operation, channel: Channel, elapsed: float, count: int,
                              trace: dict | None = None, debug: DialogTrace | None = None,
                              *, start_ns: int) -> None:
        if self._langfuse is not None:
            extensions = {key: trace[key] for key in ("rerank", "occasion") if trace is not None and key in trace}
            if extensions:
                retrieval = trace.get("retrieval")
                retrieval = {**(retrieval if isinstance(retrieval, dict) else {}), **extensions}
                trace = {**trace, "retrieval": retrieval}
            elapsed_ns = round(elapsed * 1_000_000_000)
            retrieval = trace.get("retrieval") if trace is not None else None
            self._langfuse.record(operation, channel, start_ns, elapsed_ns, count, retrieval,
                                  trace.get("agent") if trace is not None else None, planner=trace, debug=debug)

    def _dialog_agent(self) -> SessionSearch:
        from .session_search import SessionSearch

        base, stub = self.agent()
        if stub:
            raise RuntimeError("The dialog requires the catalogue search agent")
        with self._lock:
            if self._dialog is None:
                scenes = self._scenes_path if self._scene_status == "active" else None
                kwargs = {"bge_index": self._bge_index} if self._bge_index is not None else {}
                self._dialog = SessionSearch(base, scenes,
                                             scene_vectors=self._scene_vectors, scene_model=self._scene_model,
                                             plot_vectors=self._plot_vectors, reranker=self._reranker, **kwargs)
            return self._dialog

    def _record_trace(self, trace_id: str, result: ConversationResult, took_ms: float) -> None:
        if self._trace_log is None:
            return
        plan = result.response.plan
        data = {"trace_id": trace_id, "snapshot_id": self.deployment["snapshot_id"],
                "status": result.status, "strategy": plan.strategy,
                "constraints": to_jsonable(plan.constraints), "took_ms": round(took_ms, 1),
                "planner": result.response.trace.get("planner", "off"),
                "fallback_reason": result.response.trace.get("fallback_reason"),
                "trace": to_jsonable(result.response.trace)}
        try:
            with self._lock, self._trace_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(data, ensure_ascii=False) + "\n")
        except OSError:
            LOG.warning("Could not append local search trace", exc_info=True)

    def _cursor(self, trace_id: str, offset: int) -> str:
        value = f"{trace_id}.{offset}"
        signature = hmac.digest(self._cursor_key, value.encode("ascii"), "sha256").hex()
        return f"{value}.{signature}"

    def _get_page(self, cursor: str, conversation_id: str, query: str) -> tuple[str, int, SearchSnapshot]:
        match = CURSOR.fullmatch(cursor)
        if match is None:
            raise CursorUnavailable
        trace_id, offset = match[1], int(match[2])
        if not hmac.compare_digest(cursor, self._cursor(trace_id, offset)):
            raise CursorUnavailable
        with self._lock:
            snapshot = self._pages.get(trace_id)
            if (snapshot is None or snapshot.conversation_id != conversation_id
                    or snapshot.result.response.query != query):
                raise CursorUnavailable
            self._pages.move_to_end(trace_id)
        return trace_id, offset, snapshot

    @staticmethod
    def _selection_key(conversation_id: str, context: dict) -> tuple[str, tuple[str, ...], bool]:
        return conversation_id, tuple(context["turns"]), context.get("awaiting") is True

    def _known_selection(self, conversation_id: str, context: dict | None, *, latest_only: bool = False):
        if not context:
            return None, None
        from .session_search import _context_turns

        key = self._selection_key(conversation_id, {**context, "turns": _context_turns(context)})
        with self._lock:
            previous = self._selections.get(key)
            if latest_only and previous and previous[0] != self._latest_selection.get(conversation_id):
                return key, None
            if previous is not None:
                self._selections.move_to_end(key)
        return key, previous

    def _discuss_selection(self, key, previous, result):
        trace_id, snapshot = previous
        query = result.response.query
        message = result.response.message
        with self._lock:
            has_cursor = trace_id in self._pages
            if has_cursor:
                self._pages.move_to_end(trace_id)
            current = self._selections.get(key)
            if current is not None and current[0] == trace_id:
                recent = (*current[1].exchanges[-1:], (query, message[:450]))
                self._selections[key] = (trace_id, dataclasses.replace(current[1], exchanges=recent))
        original = snapshot.result
        response = dataclasses.replace(original.response, query=query, message=message, trace=result.response.trace)
        discussion = dataclasses.replace(original, response=response, discussion_kind=result.discussion_kind,
                                         assistant_sources=result.assistant_sources, assistant_mode=result.assistant_mode)
        return trace_id, dataclasses.replace(snapshot, result=discussion), original.response.query, has_cursor

    def _selected_discussion(self, query: str, context: dict, previous, selected_uid: str) -> ConversationResult:
        from .session_search import ConversationResult, _context_turns

        kind, sources = "clarification", ()
        if previous is None:
            message = "Подборка для этой карточки устарела. Повторите поиск и выберите карточку снова."
        elif hit := next((hit for hit in previous[1].result.response.hits if hit.item.uid == selected_uid), None):
            runtime = self._dialog_agent().credit.runtime(hit.item.uid)
            kind, message, sources = answer_selected_discussion(query, hit, duration_reason(runtime) if runtime else None)
        else:
            message = "Выбранной карточки нет в этой подборке. Выберите карточку из текущих результатов."
        kept_context = {"turns": _context_turns(context)}
        kept_context.update({key: True for key in ("awaiting", "occasion_empty") if context.get(key) is True})
        response = Response(query, QueryPlan(query, Constraints(), ""), [], True, message)
        return ConversationResult(response, kept_context, {}, discussion_kind=kind, assistant_sources=sources)

    def search_dialog(self, query: str, k: int, conversation_id: str | None,
                      context: dict | None, cursor: str | None) -> dict:
        if context is not None and "selected_uid" in context:
            from .session_search import InvalidContext

            selected_uid = context["selected_uid"]
            if not isinstance(selected_uid, str) or not ITEM_UID.fullmatch(selected_uid):
                raise InvalidContext("Некорректный идентификатор карточки.")
            if not conversation_id or cursor is not None:
                raise InvalidContext("Для вопроса о карточке укажите диалог и отправьте запрос без курсора.")
        else:
            selected_uid = None
        self.prepare()
        if self._startup_error:
            raise SearchUnavailable
        start_ns = time.time_ns()
        t0 = time.perf_counter()
        conversation_id = conversation_id or secrets.token_hex(16)
        selection_query, has_cursor = None, True
        if cursor is None:
            trace_id, offset = secrets.token_hex(12), 0
            selection_key, previous = self._known_selection(conversation_id, context, latest_only=selected_uid is not None)
            debug = (self._langfuse.debug_dialog(query, conversation_id, self.deployment["snapshot_id"])
                     if self._langfuse is not None else None)
            with self._search_scope(), (debug.activate() if debug is not None else nullcontext()):
                if selected_uid is not None:
                    result = self._selected_discussion(query, context, previous, selected_uid)
                else:
                    # The agent loop passes the open selection to the T-0040 planner on its local route.
                    result = self._agent_loop.run(self._dialog_agent(), query, context,
                                                  previous[1].result if previous else None,
                                                  previous[1].exchanges if previous else ())
            self._record_trace(trace_id, result, (time.perf_counter() - t0) * 1000)
            snapshot = SearchSnapshot(conversation_id, result, k)
            if result.discussion_kind:
                if previous:
                    trace_id, snapshot, selection_query, has_cursor = self._discuss_selection(selection_key, previous, result)
                    k = snapshot.page_size
            else:
                with self._lock:
                    key = self._selection_key(conversation_id, result.context)
                    self._selections[key] = (trace_id, snapshot)
                    self._selections.move_to_end(key)
                    self._latest_selection[conversation_id] = trace_id
                    if len(self._selections) > PAGE_CACHE_SIZE:
                        old_key, (old_trace_id, _) = self._selections.popitem(last=False)
                        if self._latest_selection.get(old_key[0]) == old_trace_id:
                            del self._latest_selection[old_key[0]]
                    if len(result.response.hits) > k:
                        self._pages[trace_id] = snapshot
                        if len(self._pages) > PAGE_CACHE_SIZE:
                            self._pages.popitem(last=False)
        else:
            trace_id, offset, snapshot = self._get_page(cursor, conversation_id, query)

        result = snapshot.result
        end = offset + k
        hits = result.response.hits
        page = dataclasses.replace(result.response, hits=hits[offset:end])
        elapsed = time.perf_counter() - t0
        data = serialize_response(page, took_ms=elapsed * 1000)
        self._add_public_arcs(data, page)
        snapshot_id = self.deployment["snapshot_id"]
        data.update(status=result.status, snapshot_id=snapshot_id, conversation_id=conversation_id,
                    context=result.context,
                    interpretation=result.interpretation, clarification=result.clarification,
                    suggestions=list(result.suggestions), total=len(hits),
                    trace_id=trace_id, next_cursor=self._cursor(trace_id, end) if has_cursor and end < len(hits) else None)
        data.update(assistant_mode=result.assistant_mode, assistant_sources=list(result.assistant_sources))
        if result.discussion_kind:
            data.update(discussion_kind=result.discussion_kind, selection_query=selection_query,
                        selection_unchanged=selected_uid is not None or bool(result.context["turns"]))
        if cursor is None:
            if debug is not None:
                debug_trace = result.response.trace
                if "planner" not in debug_trace:
                    debug_trace = {**self.planner(), **debug_trace}
                debug.finish(debug_trace, result.status)
            self._record_local_metrics(Operation.DIALOG, Channel.SESSION, elapsed, len(page.hits),
                                       result.response.trace, debug, start_ns=start_ns)
        else:
            self._record_local_metrics(Operation.PAGE, Channel.CACHE, elapsed, len(page.hits), start_ns=start_ns)
        return data


def load_examples() -> list[dict]:
    out: list[dict] = []
    if QUERIES_PATH.exists():
        seen = set()
        per_type: dict[str, int] = {}
        try:
            for line in QUERIES_PATH.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                q, t = d.get("query"), d.get("type", "")
                if d.get("split") != "dev" or not q or q in seen or per_type.get(t, 0) >= 2:
                    continue
                seen.add(q)
                per_type[t] = per_type.get(t, 0) + 1
                out.append({"query": q, "type": t, "answerable": d.get("answerable", True)})
        except (OSError, ValueError):
            out = []
    return out or list(BUILTIN_EXAMPLES)


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    state: State
    web_dir = WEB_DIR
    build: str
    server_version = "IviFoundation/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # тише в консоли
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    # -- helpers
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, data: Any) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _static(self, rel: str) -> None:
        rel = rel.lstrip("/") or "index.html"
        path = (self.web_dir / rel).resolve()
        if self.web_dir.resolve() not in path.parents or not path.is_file():
            return self._json(404, {"error": "not found"})
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def _do_search(self, query: Any, k: Any, dialog: dict | None = None) -> None:
        error = {"status": "error"} if dialog is not None else {}
        if not isinstance(query, str) or not query.strip():
            return self._json(400, {**error, "error": "Пустой запрос. Введите, что хотите посмотреть."})
        if len(query) > 500:
            return self._json(400, {**error, "error": "Запрос слишком длинный (максимум 500 символов)."})
        try:
            k = max(1, min(MAX_K, int(k if k is not None else 10)))
        except (TypeError, ValueError, OverflowError):
            k = 10
        if dialog is not None:
            return self._do_dialog(query.strip(), k, dialog)
        try:
            self._json(200, self.state.search(query.strip(), k))
        except SearchUnavailable:
            return self._json(503, {"status": "error", "code": "search_unavailable", "error": "Поиск временно недоступен."})
        except Exception as e:  # noqa: BLE001 — демо не должно падать молча
            self._json(500, {"error": f"Ошибка агента: {type(e).__name__}: {e}"})

    def _do_dialog(self, query: str, k: int, body: dict) -> None:
        from .session_search import InvalidContext

        conversation_id = body.get("conversation_id")
        context = body.get("context")
        cursor = body.get("cursor")
        if conversation_id is not None and (not isinstance(conversation_id, str)
                                            or not CONVERSATION_ID.fullmatch(conversation_id)):
            return self._json(400, {"status": "error", "error": "Некорректный идентификатор диалога."})
        if context is not None and not isinstance(context, dict):
            return self._json(400, {"status": "error", "error": "Некорректный контекст поиска."})
        if cursor is not None and (not isinstance(cursor, str) or not conversation_id):
            return self._json(400, {"status": "error", "error": "Некорректный курсор поиска."})
        try:
            data = self.state.search_dialog(query, k, conversation_id, context, cursor)
        except SearchUnavailable:
            return self._json(503, {"status": "error", "code": "search_unavailable", "error": "Поиск временно недоступен."})
        except CursorUnavailable:
            return self._json(409, {"status": "error", "code": "cursor_unavailable",
                                    "error": "Страница устарела. Повторите поиск."})
        except InvalidContext as exc:
            return self._json(400, {"status": "error", "error": str(exc)})
        except Exception:
            LOG.exception("Dialog search failed")
        else:
            return self._json(200, data)
        self._json(500, {"status": "error", "error": "Не удалось выполнить поиск."})

    # -- verbs
    def do_GET(self) -> None:
        u = urlsplit(self.path)
        if u.path == "/api/live":
            return self._json(200, {"status": "ok"})
        if u.path == "/api/ready":
            readiness = self.state.readiness()
            return self._json(200 if readiness["ready"] else 503, readiness)
        if u.path == "/api/health":
            return self._json(200, self.state.health("seans" if self.web_dir == SEANS_WEB_DIR else "legacy"))
        if u.path == "/api/examples":
            return self._json(200, {"examples": load_examples()})
        if u.path == "/api/search":
            qs = parse_qs(u.query)
            return self._do_search((qs.get("query") or qs.get("q") or [""])[0], (qs.get("k") or [None])[0])
        if match := STILL_IMAGE_PATH.fullmatch(u.path):
            data = self.state.still_image(match[1])
            if data is not None and data.startswith(b"\xff\xd8\xff"):
                return self._send(200, data, "image/jpeg")
        if u.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        self._static("" if u.path == "/" else u.path)

    do_HEAD = do_GET

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/search":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n > MAX_BODY:
            return self._json(413, {"error": "Слишком большой запрос"})
        if n < 0:
            return self._json(400, {"error": "Некорректный размер запроса"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"error": "Некорректный JSON"})
        identities = [obj["snapshot_id"] for obj in (body, body.get("context"))
                      if isinstance(obj, dict) and "snapshot_id" in obj]
        if any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) for value in identities):
            return self._json(400, {"status": "error", "error": "Некорректный идентификатор снимка."})
        current_id = self.state.deployment["snapshot_id"]
        if any(value != current_id for value in identities):
            return self._json(409, {"status": "error", "code": "snapshot_mismatch", "snapshot_id": current_id,
                                    "error": "Версия поиска изменилась. Начните новый поиск."})
        dialog = body if {"conversation_id", "context", "cursor"} & body.keys() else None
        self._do_search(body.get("query"), body.get("k"), dialog)


def make_server(host: str = "127.0.0.1", port: int = 8000, force_stub: bool = False, *,
                web: Path = WEB_DIR, scenes: Path = SCENES_PATH, scene_vectors: Path | None = None,
                scene_model: Path | None = None, plot_vectors: Path | None = None,
                bge_index: Path | None = None, bge_model: Path | None = None, bge_device: str = "cpu",
                trace_log: Path | None = None, require_scenes: bool = False) -> ThreadingHTTPServer:
    runtime = State(force_stub=force_stub, scenes_path=scenes, scene_vectors=scene_vectors,
                    scene_model=scene_model, plot_vectors=plot_vectors, trace_log=trace_log,
                    bge_index=bge_index, bge_model=bge_model, bge_device=bge_device,
                    web=web, require_scenes=require_scenes)

    class H(Handler):
        build = runtime.deployment["code_sha256"][:12]
        state = runtime
        web_dir = web

    class SearchServer(ThreadingHTTPServer):
        def server_close(self) -> None:
            try:
                super().server_close()
            finally:
                runtime.close()

    try:
        runtime.prepare()
        return SearchServer((host, port), H)
    except BaseException:
        runtime.close()
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Демо-сервер агента подбора фильмов Иви")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--stub", action="store_true", help="принудительно использовать заглушку")
    ap.add_argument("--require-scenes", action="store_true", help="готовность требует рабочего FTS")
    ap.add_argument("--scene-index", type=Path, default=SCENES_PATH, help="путь к индексу субтитров")
    ap.add_argument("--scene-vectors", type=Path, help="путь к дополнительному индексу E5")
    ap.add_argument("--plot-vectors", type=Path, help="путь к индексу E5 по синопсисам")
    ap.add_argument("--scene-model", type=Path, help="каталог локальной модели для индексов E5")
    ap.add_argument("--bge-index", type=Path, default=os.getenv("IVI_BGE_INDEX") or None,
                    help="путь к полному индексу BGE-M3 (IVI_BGE_INDEX)")
    ap.add_argument("--bge-model", type=Path, default=os.getenv("IVI_BGE_MODEL") or None,
                    help="каталог локальной модели BGE-M3 (IVI_BGE_MODEL)")
    ap.add_argument("--bge-device", choices=BGE_DEVICES, default=os.getenv("IVI_BGE_DEVICE") or "cpu",
                    help="устройство модели BGE-M3 (IVI_BGE_DEVICE, по умолчанию cpu)")
    ap.add_argument("--trace-log", type=Path, help="файл JSONL для локальной диагностики поиска")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if bool(a.scene_vectors or a.plot_vectors) != bool(a.scene_model):
        ap.error("Укажите --scene-model вместе с --plot-vectors или --scene-vectors")
    web = WEB_DIR if a.stub else SEANS_WEB_DIR
    if not (web / "index.html").is_file():
        ap.error("Витрина не собрана. Запустите docker compose up --build")
    with make_server(a.host, a.port, a.stub, web=web, scenes=a.scene_index,
                     scene_vectors=a.scene_vectors, scene_model=a.scene_model, plot_vectors=a.plot_vectors,
                     bge_index=a.bge_index, bge_model=a.bge_model, bge_device=a.bge_device,
                     trace_log=a.trace_log, require_scenes=a.require_scenes) as srv:
        srv.verbose = a.verbose  # type: ignore[attr-defined]
        print(f"Иви-агент: http://{a.host}:{srv.server_address[1]}/  (Ctrl+C для остановки)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
