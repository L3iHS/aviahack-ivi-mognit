"""HTTP-сервер демо-интерфейса (только stdlib).

Запуск:  python3 -m ivi_agent.server --port 8000
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .types import Constraints, Hit, QueryPlan, Response

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
QUERIES_PATH = ROOT / "eval" / "queries.jsonl"
MAX_BODY = 64 * 1024
MAX_K = 50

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
class State:
    def __init__(self, force_stub: bool = False) -> None:
        self._agent: Any = None
        self._stub = False
        self._lock = threading.Lock()
        self.force_stub = force_stub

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
    server_version = "IviDemo/1.0"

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
        path = (WEB_DIR / rel).resolve()
        if WEB_DIR.resolve() not in path.parents or not path.is_file():
            return self._json(404, {"error": "not found"})
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def _do_search(self, query: Any, k: Any) -> None:
        if not isinstance(query, str) or not query.strip():
            return self._json(400, {"error": "Пустой запрос: введите, что хотите посмотреть."})
        if len(query) > 500:
            return self._json(400, {"error": "Запрос слишком длинный (максимум 500 символов)."})
        try:
            k = max(1, min(MAX_K, int(k if k is not None else 10)))
        except (TypeError, ValueError):
            k = 10
        try:
            self._json(200, self.state.search(query.strip(), k))
        except Exception as e:  # noqa: BLE001 — демо не должно падать молча
            self._json(500, {"error": f"Ошибка агента: {type(e).__name__}: {e}"})

    # -- verbs
    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path == "/api/health":
            stub = self.state._stub if self.state._agent is not None else None
            return self._json(200, {"status": "ok", "agent_loaded": self.state._agent is not None,
                                    "stub": stub})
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
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"error": "Некорректный JSON"})
        self._do_search(body.get("query"), body.get("k"))


def make_server(host: str = "127.0.0.1", port: int = 8000, force_stub: bool = False) -> ThreadingHTTPServer:
    class H(Handler):
        state = State(force_stub=force_stub)
    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description="Демо-сервер агента подбора фильмов Иви")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--stub", action="store_true", help="принудительно использовать заглушку")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    srv = make_server(a.host, a.port, a.stub)
    srv.verbose = a.verbose  # type: ignore[attr-defined]
    print(f"Иви-агент: http://{a.host}:{srv.server_address[1]}/  (Ctrl+C для остановки)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
