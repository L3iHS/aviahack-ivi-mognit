"""HTTP-сервер демо-интерфейса (только stdlib).

Командный запуск: docker compose up --build
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import json
import logging
import mimetypes
import re
import secrets
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from .types import Constraints, Hit, QueryPlan, Response

if TYPE_CHECKING:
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
CURSOR = re.compile(r"([0-9a-f]{24})\.([1-9][0-9]{0,5})\.([0-9a-f]{64})")
LOG = logging.getLogger(__name__)

BUILTIN_EXAMPLES = [
    {"query": "французские комедии", "type": "filter"},
    {"query": "корейские дорамы", "type": "filter"},
    {"query": "советские фильмы про войну", "type": "hybrid"},
    {"query": "сериалы 90-х", "type": "filter"},
    {"query": "про зомби", "type": "semantic"},
    {"query": "фильмы про бои на истребителях", "type": "semantic"},
    {"query": "корейские фильмы про зомби", "type": "hybrid"},
    {"query": "драмы про бокс", "type": "hybrid"},
    {"query": "мелодрамы, но не турецкие", "type": "negation"},
    {"query": "комедии без 18+", "type": "negation"},
    {"query": "хочу поплакать", "type": "mood"},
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
class CursorUnavailable(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class SearchSnapshot:
    conversation_id: str
    result: ConversationResult


class State:
    def __init__(self, force_stub: bool = False, scenes_path: Path = SCENES_PATH, *,
                 scene_vectors: Path | None = None, scene_model: Path | None = None,
                 plot_vectors: Path | None = None, trace_log: Path | None = None) -> None:
        self._agent: Any = None
        self._stub = False
        self._lock = threading.Lock()
        self._dialog: SessionSearch | None = None
        self._scenes_path = scenes_path
        self._scene_vectors = scene_vectors
        self._scene_model = scene_model
        self._plot_vectors = plot_vectors
        self._trace_log = trace_log
        self._pages: OrderedDict[str, SearchSnapshot] = OrderedDict()
        self._cursor_key = secrets.token_bytes(32)
        self.force_stub = force_stub

    def modes(self) -> dict[str, str]:
        dialog = self._dialog

        def vector_mode(path: Path | None, loaded: bool) -> str:
            if dialog is None and path is not None:
                return "pending"
            return "active" if loaded else "off"

        return {
            "scene_fts": "active" if self._scenes_path.is_file() else "off",
            "scene_e5": vector_mode(self._scene_vectors, bool(dialog and dialog.vectors)),
            "plot_e5": vector_mode(self._plot_vectors, bool(dialog and dialog.plot.vector_version)),
        }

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
        agent, stub = self.agent()
        t0 = time.perf_counter()
        resp = agent.search(query, k=k)
        return serialize_response(resp, stub=stub, took_ms=(time.perf_counter() - t0) * 1000)

    def _dialog_agent(self) -> SessionSearch:
        from .session_search import SessionSearch

        base, stub = self.agent()
        if stub:
            raise RuntimeError("The dialog requires the catalogue search agent")
        with self._lock:
            if self._dialog is None:
                self._dialog = SessionSearch(base, self._scenes_path,
                                             scene_vectors=self._scene_vectors, scene_model=self._scene_model,
                                             plot_vectors=self._plot_vectors)
            return self._dialog

    def _record_trace(self, trace_id: str, result: ConversationResult, took_ms: float) -> None:
        if self._trace_log is None:
            return
        plan = result.response.plan
        data = {"trace_id": trace_id, "status": result.status, "strategy": plan.strategy,
                "constraints": to_jsonable(plan.constraints), "took_ms": round(took_ms, 1),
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

    def search_dialog(self, query: str, k: int, conversation_id: str | None,
                      context: dict | None, cursor: str | None) -> dict:
        t0 = time.perf_counter()
        conversation_id = conversation_id or secrets.token_hex(16)
        if cursor is None:
            trace_id, offset = secrets.token_hex(12), 0
            result = self._dialog_agent().search(query, context)
            self._record_trace(trace_id, result, (time.perf_counter() - t0) * 1000)
            snapshot = SearchSnapshot(conversation_id, result)
            if len(result.response.hits) > k:
                with self._lock:
                    self._pages[trace_id] = snapshot
                    if len(self._pages) > PAGE_CACHE_SIZE:
                        self._pages.popitem(last=False)
        else:
            trace_id, offset, snapshot = self._get_page(cursor, conversation_id, query)

        result = snapshot.result
        end = offset + k
        hits = result.response.hits
        page = dataclasses.replace(result.response, hits=hits[offset:end])
        data = serialize_response(page, took_ms=(time.perf_counter() - t0) * 1000)
        data.update(status=result.status, conversation_id=conversation_id, context=result.context,
                    interpretation=result.interpretation, clarification=result.clarification,
                    suggestions=list(result.suggestions), total=len(hits),
                    trace_id=trace_id, next_cursor=self._cursor(trace_id, end) if end < len(hits) else None)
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
                if not q or q in seen or per_type.get(t, 0) >= 2:
                    continue
                seen.add(q)
                per_type[t] = per_type.get(t, 0) + 1
                out.append({"query": q, "type": t, "answerable": d.get("answerable", True)})
        except (OSError, ValueError):
            out = []
    return out or list(BUILTIN_EXAMPLES)


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    state: State = State()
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
        u = urlparse(self.path)
        if u.path == "/api/health":
            stub = self.state._stub if self.state._agent is not None else None
            return self._json(200, {"status": "ok", "agent_loaded": self.state._agent is not None,
                                    "service": "ivi-foundation", "build": self.build,
                                    "ui": "seans" if self.web_dir == SEANS_WEB_DIR else "legacy",
                                    "modes": self.state.modes(), "stub": stub, "dialog_loaded": self.state._dialog is not None,
                                    "scene_index": self.state._scenes_path.is_file()})
        if u.path == "/api/examples":
            return self._json(200, {"examples": load_examples()})
        if u.path == "/api/search":
            qs = parse_qs(u.query)
            return self._do_search((qs.get("query") or qs.get("q") or [""])[0], (qs.get("k") or [None])[0])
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
        dialog = body if {"conversation_id", "context", "cursor"} & body.keys() else None
        self._do_search(body.get("query"), body.get("k"), dialog)


def make_server(host: str = "127.0.0.1", port: int = 8000, force_stub: bool = False, *,
                web: Path = WEB_DIR, scenes: Path = SCENES_PATH, scene_vectors: Path | None = None,
                scene_model: Path | None = None, plot_vectors: Path | None = None,
                trace_log: Path | None = None) -> ThreadingHTTPServer:
    fingerprint = hashlib.sha256()
    for folder, paths in [(ROOT / "ivi_agent", (ROOT / "ivi_agent").glob("*.py")),
                          (web, web.rglob("*"))]:
        for path in sorted(p for p in paths if p.is_file()):
            fingerprint.update(str(path.relative_to(folder)).encode() + b"\0")
            fingerprint.update(hashlib.sha256(path.read_bytes()).digest())

    class H(Handler):
        build = fingerprint.hexdigest()[:12]
        state = State(force_stub=force_stub, scenes_path=scenes, scene_vectors=scene_vectors,
                      scene_model=scene_model, plot_vectors=plot_vectors, trace_log=trace_log)
        web_dir = web
    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description="Демо-сервер агента подбора фильмов Иви")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--stub", action="store_true", help="принудительно использовать заглушку")
    ap.add_argument("--scene-index", type=Path, default=SCENES_PATH, help="путь к индексу субтитров")
    ap.add_argument("--scene-vectors", type=Path, help="путь к дополнительному индексу E5")
    ap.add_argument("--plot-vectors", type=Path, help="путь к индексу E5 по синопсисам")
    ap.add_argument("--scene-model", type=Path, help="каталог локальной модели для индексов E5")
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
                     trace_log=a.trace_log) as srv:
        srv.verbose = a.verbose  # type: ignore[attr-defined]
        print(f"Иви-агент: http://{a.host}:{srv.server_address[1]}/  (Ctrl+C для остановки)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
