"""Сравнение маршрутов «local» и «planner» на eval-наборе (T-0040).

Один процесс строит «Сеанс» (``SessionSearch`` с субтитрами) и прогоняет одни и те же запросы двумя способами:

* ``local`` — ``SessionSearch.search(..., use_planner=False)``: локальный разбор + взвешенный RRF
  (то же, что ``IVI_PLANNER=off``);
* ``planner`` — тот же ``SessionSearch`` через ``PlannerRouter`` (LLM-план, проверка, цикл, RRF). Вызовы идут
  в нескольких потоках; ответы модели кэшируются на диске по хэшу (модель, режим рассуждения, сообщения,
  схема), поэтому повторный прогон тех же запросов с тем же промптом не обращается к провайдеру.
  Кэш — только локальный каталог (``--cache-dir``), в git он не входит.

Наборы (``--suites``):

* ``bench`` — ``eval/queries.jsonl`` с делением dev/test (метрики и судья ``eval.run_eval.evaluate_query``);
* ``mvp`` — ``eval/mvp_cases.jsonl`` (dev → dev, heldout → test): золото — подтверждённые цели ``targets``;
* ``human`` — ``eval/human_cases/human_cases_10.jsonl`` (делимости нет: считаются dev): золото — ``ideal_top3``;
* ``tone`` — ``eval/viewer_tone_cases.jsonl`` (делимости нет: dev): золота по UID нет, считаются только
  операционные показатели и совпадение тонов плана с ожидаемыми ``preferences``.

Все запросы — одиночные реплики; диалогов с контекстом в наборах нет (``context`` в кейсе поддерживается).

    python -m eval.planner_eval run --split dev --out eval/results/t0040-planner-dev.json
    python -m eval.planner_eval run --split dev --replay-report eval/results/t0040-planner-dev.json --out /tmp/replay.json
    python -m eval.planner_eval langfuse --report /tmp/replay.json --dataset planner-dev --run-name r5-replay
    python -m eval.planner_eval timeout --out eval/results/t0040-planner-timeout.json
    python -m eval.planner_eval summary --dev … --test … --timeout … --out eval/results/t0040-planner-vs-local.json

Переменные окружения для живой модели: ``IVI_PLANNER=on IVI_PLANNER_PROVIDER=deepseek IVI_PLANNER_KEY_PROXY=1``
(ключ подставляет прокси среды; ключи нигде не печатаются и не записываются).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from eval import metrics as M
from eval.catalog import load_catalog
from eval.gold import load_queries
from eval.run_eval import aggregate, evaluate_query
from eval.rrf_grid import corpus_version, sha256

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval/results"
PROTOCOL = "t0040-planner-v1"
TYPE_ORDER = ("filter", "numeric", "negation", "semantic", "hybrid", "mood", "typo", "trap", "mvp", "human", "tone")
REPORT_KEYS = ("p@3", "ndcg@10", "recall@10", "mrr", "cvr@10", "parse_f1", "top3_clean")
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "ivi_planner_eval_cache"
EVAL_CASE_FILES = {"bench": "queries.jsonl", "mvp": "mvp_cases.jsonl",
                   "human": "human_cases/human_cases_10.jsonl", "tone": "viewer_tone_cases.jsonl"}
DEV_ONLY_SUITES = {"human", "tone"}

# Жёсткие условия человеческих кейсов (в самих кейсах они записаны словами). Только то, что проверяется
# по сырым полям каталога; мягкие («не на три часа») сюда не входят.
HUMAN_CONSTRAINTS = {
    "H02": {"kinds": ["movie"], "age_max": 16},
    "H08": {"kinds": ["series"], "countries_any": ["Южная Корея"]},
    "H09": {"kinds": ["movie"]},
    "H10": {"countries_any": ["Франция"], "genres_all": ["Комедии"], "age_max": 16},
}
MVP_CONSTRAINTS = {"kind": ("kinds", lambda v: [v]), "country": ("countries_any", lambda v: [v]),
                   "genre": ("genres_all", lambda v: [v]), "category": ("categories_any", lambda v: [v]),
                   "year_max": ("year_max", int), "age_max": ("age_max", int), "rating_min": ("rating_min", float)}


# ---------------------------------------------------------------------------
# Наборы
# ---------------------------------------------------------------------------
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mvp_case(row: dict) -> dict:
    constraints: dict = {}
    for key, value in row.get("required", {}).items():
        if key in MVP_CONSTRAINTS:
            name, convert = MVP_CONSTRAINTS[key]
            constraints[name] = convert(value)
        elif key == "year":                                  # точный год: пересечение интервала с [год, год]
            constraints["year_min"] = constraints["year_max"] = int(value)
    answerable = row["kind"] != "negative"
    return {"id": "mvp:" + row["id"], "split": "dev" if row["split"] == "dev" else "test", "type": "mvp",
            "suite": "mvp", "query": row["query"], "answerable": answerable, "expected_strategy": "hybrid",
            "expected_constraints": constraints, "gold_uids": {t["uid"]: 2 for t in row.get("targets", [])},
            "kind": row["kind"], "expect_warning": not answerable}


def _human_case(row: dict) -> dict:
    gold = {t["uid"]: int(t["grade"]) for t in row.get("ideal_top3", [])}
    for extra in row.get("acceptable_extra") or []:
        gold.setdefault(str(extra).split()[0], 1)
    return {"id": "human:" + row["id"], "split": "dev", "type": "human", "suite": "human", "query": row["query"],
            "answerable": bool(gold), "expected_strategy": "hybrid",
            "expected_constraints": HUMAN_CONSTRAINTS.get(row["id"], {}), "gold_uids": gold,
            "kind": row["type"], "expect_warning": not gold}


def _tone_case(row: dict) -> dict:
    return {"id": "tone:" + row["id"], "split": "dev", "type": "tone", "suite": "tone", "query": row["query"],
            "answerable": True, "expected_strategy": "hybrid", "expected_constraints": {}, "gold_uids": [],
            "preferences": row.get("preferences", []), "open_situation": bool(row.get("open_situation")),
            "kind": row["family"]}


def eval_files_sha256(split: str, suites: tuple[str, ...]) -> dict[str, str | None]:
    files = ["qrels.jsonl"]
    files.extend(filename for suite, filename in EVAL_CASE_FILES.items()
                 if suite in suites and (suite not in DEV_ONLY_SUITES or split in ("dev", "all")))
    return {name: sha256(ROOT / "eval" / name) for name in files}


def load_cases(split: str, suites: tuple[str, ...]) -> list[dict]:
    cases: list[dict] = []
    if "bench" in suites:
        cases += [dict(q, suite="bench") for q in load_queries(path=str(ROOT / "eval" / EVAL_CASE_FILES["bench"]), split=split)]
    if "mvp" in suites:
        cases += [c for c in map(_mvp_case, _jsonl(ROOT / "eval" / EVAL_CASE_FILES["mvp"])) if split in ("all", c["split"])]
    if "human" in suites and split in ("dev", "all"):
        cases += list(map(_human_case, _jsonl(ROOT / "eval" / EVAL_CASE_FILES["human"])))
    if "tone" in suites and split in ("dev", "all"):
        cases += list(map(_tone_case, _jsonl(ROOT / "eval" / EVAL_CASE_FILES["tone"])))
    return cases


# ---------------------------------------------------------------------------
# Клиент модели с дисковым кэшем
# ---------------------------------------------------------------------------
class CachingClient:
    """Обёртка над клиентом LLM: ответ хранится по хэшу запроса и промпта. Ошибки не кэшируются.

    Для каждого вызова в потоке ведётся журнал (измеренное и исходное время): по нему задержка запроса
    пересчитывается так, как если бы кэша не было."""

    def __init__(self, inner, cache_dir: Path | None, *, cache_only: bool = False):
        self.inner = inner
        self.cache_dir = cache_dir
        self.cache_only = cache_only
        self._local = threading.local()
        self.hits = self.misses = 0
        self._lock = threading.Lock()
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    model = property(lambda self: getattr(self.inner, "model", None))
    timeout = property(lambda self: getattr(self.inner, "timeout", None))

    def __repr__(self) -> str:
        return f"CachingClient({self.inner!r})"

    def key(self, messages, schema, name) -> str:
        blob = json.dumps({"model": self.model, "effort": getattr(self.inner, "effort", None),
                           "max_tokens": getattr(self.inner, "max_tokens", None), "name": name,
                           "provider": getattr(self.inner, "provider_name", None), "route": getattr(self.inner, "route", None),
                           "messages": messages, "schema": schema}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def reset(self, *, case_id: str | None = None) -> None:
        self._local.ledger = []

    def ledger(self) -> list[dict]:
        return list(getattr(self._local, "ledger", []))

    def _note(self, **entry) -> None:
        if not hasattr(self._local, "ledger"):
            self._local.ledger = []
        self._local.ledger.append(entry)

    def complete(self, messages, schema, *, name="agent_step", timeout=None):
        from ivi_agent.planner.llm import LLMError, LLMResult
        started = time.perf_counter()
        path = self.cache_dir / (self.key(messages, schema, name) + ".json") if self.cache_dir else None
        if path is not None and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            result = LLMResult(**data)
            with self._lock:
                self.hits += 1
            self._note(cached=True, measured=time.perf_counter() - started, original=result.seconds,
                       usage=result.usage, cost_rub=result.cost_rub, stage=name)
            return result
        if self.cache_only:
            self._note(cached=False, measured=0., original=0., usage={}, cost_rub=None, stage=name, error="cache_miss")
            raise LLMError("no_key", "eval cache miss")
        try:
            result = self.inner.complete(messages, schema, name=name, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - started
            self._note(cached=False, measured=elapsed, original=elapsed, usage=getattr(exc, "usage", {}),
                       cost_rub=getattr(exc, "cost_rub", None), stage=name, error=getattr(exc, "kind", type(exc).__name__))
            raise
        with self._lock:
            self.misses += 1
        self._note(cached=False, measured=time.perf_counter() - started, original=result.seconds,
                   usage=result.usage, cost_rub=result.cost_rub, stage=name)
        if path is not None:
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(dataclasses.asdict(result), ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        return result


class ReplayClient(CachingClient):
    """Подаёт сохранённые ответы модели по ID запроса в прежнем порядке."""

    def __init__(self, report: dict, cases: list[dict]):
        meta = report["meta"]
        super().__init__(SimpleNamespace(model=meta.get("model"), provider_name=meta.get("provider"),
                                        effort=meta.get("effort"), timeout=meta.get("timeout_s"),
                                        route=meta.get("route")), None)
        rows = report["per_query"]["planner"]
        by_id = {row["id"]: row for row in rows}
        if len(by_id) != len(rows) or any(by_id.get(case["id"], {}).get("query") != case["query"] for case in cases):
            raise ValueError("Запросы прогона и сохранённого отчёта различаются")
        self._turns = {row["id"]: row["digest"]["turns"] for row in rows}

    def reset(self, *, case_id: str | None = None) -> None:
        super().reset(case_id=case_id)
        self._local.turns = iter(self._turns[case_id])

    def complete(self, messages, schema, *, name="agent_step", timeout=None):
        from ivi_agent.planner.llm import ERROR_KINDS, LLMError, LLMResult

        turn = next(self._local.turns, None)
        raw = turn.get("raw") if turn is not None else None
        stats = {"cached": turn is not None, "measured": 0.0, "original": 0.0, "usage": {}, "cost_rub": None}
        if not isinstance(raw, str):
            error = turn.get("error") if turn is not None else None
            kind = (error or "").removeprefix("llm_")
            self._note(**stats, error=error or "replay_exhausted")
            raise LLMError(kind if kind in ERROR_KINDS else "provider")
        with self._lock:
            self.hits += 1
        self._note(**stats)
        return LLMResult(raw, model=self.model or "", provider=self.inner.provider_name)


class SerialSession:
    """Прокси SessionSearch для планировщика: локальный резервный поиск идёт под замком (как последовательный
    сервер); все остальные обращения — к исходному объекту."""

    def __init__(self, session):
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_lock", threading.Lock())

    def __getattr__(self, name):
        return getattr(self._session, name)

    def search(self, *args, **kwargs):
        with self._lock:
            return self._session.search(*args, **kwargs)


# ---------------------------------------------------------------------------
# Прогон
# ---------------------------------------------------------------------------
def _calls_view(step_trace: dict) -> list[dict]:
    out = []
    for call in step_trace.get("calls", []) or []:
        if isinstance(call, dict):
            args = {k: v for k, v in call.items() if k not in ("id",) and v not in (None, [], "", False)}
            out.append(args)
    return out


def plan_digest(trace: dict) -> dict:
    """Компактный след планировщика для разбора расхождений."""
    turns = []
    for record in trace.get("turns") or trace.get("planner_turns") or []:
        validation = record.get("validation") or {}
        entry = {"turn": record.get("turn"), "error": record.get("error"), "note": record.get("note"),
                 "action": validation.get("action"), "raw": record.get("raw_plan"),
                 "dropped": validation.get("dropped"), "notes": validation.get("notes"),
                 "results": record.get("results"), "after_hard_filters": record.get("after_hard_filters"),
                 "pool": record.get("pool"), "calls": _calls_view(validation),
                 "tool_status": [(c.get("tool"), c.get("status"), c.get("count")) for c in record.get("calls", [])
                                 if isinstance(c, dict)]}
        turns.append(entry)
    return {"turns": turns, "relaxed": trace.get("relaxed"), "stopped": trace.get("stopped")}


def tone_pref_hits(case: dict, trace: dict) -> dict | None:
    """Совпадение тонов плана с ожидаемыми preferences («cozy:whole», «!dark:ending»)."""
    if case["suite"] != "tone":
        return None
    seen: set[str] = set()
    situation = False
    for record in trace.get("turns") or []:
        for call in (record.get("validation") or {}).get("calls") or []:
            if isinstance(call, dict) and call.get("tool") == "tone_profile":
                seen.add(("!" if call.get("excluded") else "") + f"{call.get('tone')}:{call.get('part', 'whole')}")
                situation = situation or bool(call.get("situation"))
    expected = set(case.get("preferences") or [])
    return {"expected": sorted(expected), "seen": sorted(seen), "recall": (len(expected & seen) / len(expected)
                                                                           if expected else None),
            "situation": situation if case.get("open_situation") else None}


def evaluate_one(case: dict, response, ms: float, error: str | None, k: int, catalog: dict) -> dict:
    row = evaluate_query(case, response, ms, error, k, catalog)
    row["suite"] = case["suite"]
    row["viol_hits"] = sum(1 for v in row["violations"][:k] if any(x is True for x in v.values()))
    row["parse_ok"] = bool(row.get("parse_f1") == 1.0)
    return row


def slim(rows: list[dict]) -> list[dict]:
    """Строки для записи в файл: без объёмных полей, нужных только агрегации."""
    return [{k: v for k, v in row.items() if k not in ("bad_reasons", "_atoms")} for row in rows]


def run_local(session, cases: list[dict], k: int, catalog: dict) -> list[dict]:
    rows = []
    for case in cases:
        started = time.perf_counter()
        response, error = None, None
        try:
            response = session.search(case["query"], case.get("context"), use_planner=False).response
            response.hits = response.hits[:k]
        except Exception as exc:  # noqa: BLE001 — ошибка — часть результата
            error = f"{type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - started) * 1000
        row = evaluate_one(case, response, ms, error, k, catalog)
        row["planner"] = "local"
        rows.append(row)
    return rows


def run_planner(router, client: CachingClient, cases: list[dict], k: int, catalog: dict, workers: int,
                capture: bool = True) -> list[dict]:
    from ivi_agent.planner import loop as loop_module

    captured = threading.local()
    loop = router.loop
    original_fuse = loop._fuse

    def spying_fuse(execution, calls):
        outcome = original_fuse(execution, calls)
        if not hasattr(captured, "turns"):
            captured.turns = []
        captured.turns.append((execution, calls, outcome))
        return outcome

    if capture:
        loop._fuse = spying_fuse

    def one(case: dict) -> dict:
        client.reset(case_id=case["id"])
        captured.turns = []
        started = time.perf_counter()
        response, error = None, None
        try:
            response = router.search(case["query"], case.get("context")).response
            response.hits = response.hits[:k]
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        wall = (time.perf_counter() - started) * 1000
        ledger = client.ledger()
        adjusted = wall - sum(e["measured"] for e in ledger) * 1000 + sum(e["original"] for e in ledger) * 1000
        row = evaluate_one(case, response, wall, error, k, catalog)
        trace = (response.trace if response is not None else {}) or {}
        row["planner"] = trace.get("planner", "error")
        row["fallback_reason"] = trace.get("fallback_reason")
        row["latency_adjusted_ms"] = adjusted
        row["llm_calls"] = len(ledger)
        row["llm_cached"] = sum(1 for e in ledger if e["cached"])
        row["llm_errors"] = [e["error"] for e in ledger if e.get("error")]
        usage = Counter()
        for entry in ledger:
            usage.update({key: value for key, value in (entry["usage"] or {}).items() if isinstance(value, int)})
        row["usage"] = dict(usage)
        costs = [e["cost_rub"] for e in ledger]
        row["cost_rub"] = None if not costs or any(c is None for c in costs) else sum(costs)
        row["digest"] = plan_digest(trace)
        row["tone_prefs"] = tone_pref_hits(case, trace)
        if capture:
            row["diagnosis"] = diagnose(case, catalog, captured.turns, row["shown"], loop)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, cases))
    if capture:
        loop._fuse = original_fuse
    return rows


def diagnose(case: dict, catalog: dict, turns: list, shown: list[str], loop) -> list[dict]:
    """Где в каждом ходе оказались целевые UID: по инструментам, в маске, в пуле, после RRF."""
    from eval.gold import graded_gold

    gold = graded_gold(case, catalog)
    if not gold:
        return []
    out = []
    for execution, calls, outcome in turns:
        entry: dict = {"gold": len(gold), "mask": None if execution.mask is None else len(execution.mask & set(gold)),
                       "allowed": len(execution.allowed & set(gold)), "allowed_total": len(execution.allowed),
                       "pool": outcome.pool, "tools": {}}
        for call, result in execution.pairs:
            ranks = [i for i, uid in enumerate(result.uids, 1) if uid in gold]
            entry["tools"][f"{call.tool}:{call.id}"] = {
                "count": len(result.uids), "gold": len(ranks), "best_rank": ranks[0] if ranks else None,
                "status": result.status, "mask": None if result.mask is None else len(result.mask & set(gold)),
                "excluded_gold": len(result.exclude & set(gold)) if result.exclude else 0}
        fused = [e["uid"] for e in outcome.fusion["top"]]
        entry["fused_gold_in_top10"] = sum(1 for uid in fused[:10] if uid in gold)
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Агрегирование
# ---------------------------------------------------------------------------
def group(rows: list[dict]) -> dict:
    s = aggregate(rows)
    out = {key: s.get(key) for key in REPORT_KEYS}
    out.update(n=s["n"], n_relevance=s["n_relevance"], coverage=s.get("coverage"),
               error_rate=s.get("error_rate"), honest_empty_rate=s.get("honest_empty_rate"),
               false_refusal_rate=s.get("false_refusal_rate"),
               viol_queries=sum(1 for r in rows if r["viol_hits"]), viol_hits=sum(r["viol_hits"] for r in rows),
               viol_hits_parse_ok=sum(r["viol_hits"] for r in rows if r["parse_ok"]),
               latency_p50_ms=s.get("latency_p50_ms"), latency_p95_ms=s.get("latency_p95_ms"))
    return out


def summarize_rows(rows: list[dict]) -> dict:
    by_type = {}
    for t in TYPE_ORDER:
        part = [r for r in rows if r["type"] == t]
        if part:
            by_type[t] = group(part)
    return {"overall": group(rows), "by_type": by_type}


def ops(rows: list[dict]) -> dict:
    """Операционные показатели планировщика."""
    n = len(rows)
    fallback = [r for r in rows if r["planner"] == "fallback"]
    wall = [r["latency_ms"] for r in rows if not r["error"]]
    adjusted = [r["latency_adjusted_ms"] for r in rows if not r["error"]]
    usage = Counter()
    for r in rows:
        usage.update(r["usage"])
    costs = [r["cost_rub"] for r in rows]
    return {
        "n": n, "llm_n": sum(1 for r in rows if r["planner"] == "llm"), "fallback_n": len(fallback),
        "fallback_rate": len(fallback) / n if n else None,
        "fallback_reasons": dict(Counter(r["fallback_reason"] for r in fallback)),
        "errors": sum(1 for r in rows if r["error"]),
        "llm_calls": sum(r["llm_calls"] for r in rows), "llm_calls_cached": sum(r["llm_cached"] for r in rows),
        "llm_calls_per_query": sum(r["llm_calls"] for r in rows) / n if n else None,
        "tokens": dict(usage),
        "cost_rub": ("неизвестно" if any(c is None for c in costs) else round(sum(costs), 4)),
        "latency_wall_ms": M.latency_percentiles(wall) if wall else None,
        "latency_without_cache_ms": M.latency_percentiles(adjusted) if adjusted else None,
        "turns_hist": dict(Counter(len(r["digest"]["turns"]) for r in rows)),
        "dropped_fields": sum(len(t.get("dropped") or []) for r in rows for t in r["digest"]["turns"]),
        "queries_with_dropped": sum(1 for r in rows if any(t.get("dropped") for t in r["digest"]["turns"])),
    }


def comparison(local: list[dict], planner: list[dict]) -> dict:
    """Построчное сравнение: где planner хуже local по nDCG@10 / P@3 / нарушениям."""
    by_id = {r["id"]: r for r in local}
    worse, better, same = [], [], 0
    for r in planner:
        base = by_id[r["id"]]
        d_ndcg = (r.get("ndcg@10") or 0.0) - (base.get("ndcg@10") or 0.0)
        d_p3 = (r.get("p@3") or 0.0) - (base.get("p@3") or 0.0)
        d_viol = r["viol_hits"] - base["viol_hits"]
        item = {"id": r["id"], "type": r["type"], "query": r["query"], "d_ndcg10": round(d_ndcg, 4),
                "d_p3": round(d_p3, 4), "d_viol_hits": d_viol, "planner": r["planner"],
                "fallback_reason": r.get("fallback_reason")}
        if d_ndcg < -1e-9 or d_p3 < -1e-9 or d_viol > 0:
            worse.append(item)
        elif d_ndcg > 1e-9 or d_p3 > 1e-9 or d_viol < 0:
            better.append(item)
        else:
            same += 1
    return {"worse": sorted(worse, key=lambda x: x["d_ndcg10"] + x["d_p3"]),
            "better": sorted(better, key=lambda x: -(x["d_ndcg10"] + x["d_p3"])), "same": same}


def make_session(scenes: Path):
    from ivi_agent.agent import Agent
    from ivi_agent.session_search import SessionSearch
    return SessionSearch(Agent(), scenes if scenes.is_file() else None, planner=False)


def make_router(session, client, mode: str = "on"):
    from ivi_agent.planner.router import PlannerRouter
    return PlannerRouter(SerialSession(session), client=client, mode=mode)


def live_client(timeout: float | None = None, routerai_route: str | None = None):
    from ivi_agent.planner.llm import RouterAIClient, client_from_env
    if timeout is not None:
        os.environ["IVI_PLANNER_TIMEOUT_S"] = str(timeout)
    client = client_from_env()
    if client is None:
        raise SystemExit("Клиент LLM не создан: задайте IVI_PLANNER=on IVI_PLANNER_PROVIDER=deepseek "
                         "IVI_PLANNER_KEY_PROXY=1")
    if routerai_route:
        if not isinstance(client, RouterAIClient):
            raise SystemExit("--routerai-route применим только с IVI_PLANNER_PROVIDER=routerai")
        client.route = routerai_route
    return client


def rank_config(session) -> dict:
    cfg = session.cfg
    return json.loads(json.dumps(dataclasses.asdict(cfg), default=str)) if dataclasses.is_dataclass(cfg) else str(cfg)


def meta_block(args, session, cases: list[dict], client, *, eval_hashes: dict[str, str | None]) -> dict:
    from ivi_agent.planner.contract import version_fields

    inner = getattr(client, "inner", client)
    return {"protocol": PROTOCOL, "split": args.split, "suites": list(args.suites), "n": len(cases),
            "n_by_suite": dict(Counter(c["suite"] for c in cases)), "k": args.k,
            "model": getattr(client, "model", None), "effort": getattr(inner, "effort", None),
            "provider": getattr(inner, "provider_name", None), "route": getattr(inner, "route", None),
            "timeout_s": getattr(client, "timeout", None), "workers": args.workers,
            "rank_config": rank_config(session), "corpus": corpus_version(args.scenes),
            "eval_files_sha256": eval_hashes,
            "prompts_sha256": sha256(ROOT / "ivi_agent/planner/prompts.py"),
            "validate_sha256": sha256(ROOT / "ivi_agent/planner/validate.py"),
            **version_fields(),
            "revision": _revision(), "date": time.strftime("%Y-%m-%d"),
            "timestamp": datetime.now(timezone.utc).isoformat(), "context_dialogs": 0}


def _revision() -> str | None:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def print_table(local: dict, planner: dict, header: str) -> None:
    print(f"\n== {header} ==")
    print(f"{'type':<9}{'n':>4} | {'P@3 loc':>8}{'pln':>7} | {'nDCG loc':>9}{'pln':>7} | {'viol loc':>9}{'pln':>5} | "
          f"{'cvr loc':>8}{'pln':>7}")
    rows = list(planner["by_type"].items()) + [("ALL", planner["overall"])]
    for name, p in rows:
        loc = local["overall"] if name == "ALL" else local["by_type"][name]

        def f(v):
            return "   —  " if v is None else f"{v:6.3f}"
        print(f"{name:<9}{p['n']:>4} | {f(loc['p@3']):>8}{f(p['p@3']):>7} | {f(loc['ndcg@10']):>9}{f(p['ndcg@10']):>7} | "
              f"{loc['viol_hits']:>9}{p['viol_hits']:>5} | {f(loc['cvr@10']):>8}{f(p['cvr@10']):>7}")


def cmd_run(args) -> int:
    eval_hashes = eval_files_sha256(args.split, tuple(args.suites))
    catalog = load_catalog()
    cases = load_cases(args.split, tuple(args.suites))
    if args.types:
        cases = [c for c in cases if c["type"] in args.types]
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("По заданным параметрам нет запросов для оценки")
    source = json.loads(args.replay_report.read_text(encoding="utf-8")) if args.replay_report else None
    if source and (source["meta"]["corpus"] != corpus_version(args.scenes) or source["meta"]["k"] != args.k):
        raise SystemExit("Для повтора нужны исходный корпус и тот же размер выдачи")
    if source:
        client = ReplayClient(source, cases)
    else:
        client = CachingClient(live_client(args.timeout, args.routerai_route), None if args.no_cache else args.cache_dir)
    session = make_session(args.scenes)
    try:
        router = make_router(session, client)
        meta = meta_block(args, session, cases, client, eval_hashes=eval_hashes)
        if source:
            source_meta = source["meta"]
            meta["replay"] = {"source_report_sha256": sha256(args.replay_report),
                              "prompt_version": source_meta.get("planner_prompt_version") or source_meta.get("prompts_sha256"),
                              "contract_version": source_meta.get("planner_contract_version")}
        print(f"{len(cases)} запросов, модель {client.model}", flush=True)
        t0 = time.perf_counter()
        local_rows = run_local(session, cases, args.k, catalog)
        print(f"local: {time.perf_counter() - t0:.1f} с", flush=True)
        t0 = time.perf_counter()
        planner_rows = run_planner(router, client, cases, args.k, catalog, args.workers)
    finally:
        session.close()
    print(f"planner: {time.perf_counter() - t0:.1f} с; кэш {client.hits}, живых вызовов {client.misses}", flush=True)
    loc, pln = summarize_rows(local_rows), summarize_rows(planner_rows)
    meta["cache"] = {"hits": client.hits, "live_calls": client.misses}
    if source:
        meta["replay"]["exhausted_calls"] = sum(row["llm_errors"].count("replay_exhausted") for row in planner_rows)
    result = {"meta": meta, "local": {"summary": loc}, "planner": {"summary": pln, "ops": ops(planner_rows)},
              "comparison": comparison(local_rows, planner_rows),
              "per_query": {"local": slim(local_rows), "planner": slim(planner_rows)}}
    print_table(loc, pln, f"{args.split}, n={len(cases)}")
    print(json.dumps({k: v for k, v in result["planner"]["ops"].items() if k != "turns_hist"},
                     ensure_ascii=False, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if args.langfuse_dataset:
        _publish(args.langfuse_dataset, args.langfuse_run_name, cases, catalog, result)
    return 0


def cmd_timeout(args) -> int:
    """Искусственный таймаут провайдера: доля резервного пути должна быть 100%, выдача — как у local."""
    from ivi_agent.planner.contract import version_fields

    catalog = load_catalog()
    cases = [c for c in load_cases("dev", ("bench",))][:: max(1, 82 // args.n)][:args.n]
    session = make_session(args.scenes)
    inner = live_client(args.timeout_s)
    router = make_router(session, CachingClient(inner, None))
    client = router.client
    local_rows = run_local(session, cases, args.k, catalog)
    rows = run_planner(router, client, cases, args.k, catalog, args.workers, capture=False)
    by_id = {r["id"]: r for r in local_rows}
    identical = sum(1 for r in rows if r["shown"] == by_id[r["id"]]["shown"])
    loc, pln = summarize_rows(local_rows), summarize_rows(rows)
    result = {"meta": {"protocol": PROTOCOL + "-timeout", "n": len(cases), "timeout_s": args.timeout_s,
                       "model": client.model, "date": time.strftime("%Y-%m-%d"), "revision": _revision(),
                       **version_fields()},
              "ops": ops(rows), "identical_top10_with_local": identical,
              "local": loc["overall"], "planner": pln["overall"],
              "not_worse": all((pln["overall"][k] or 0) >= (loc["overall"][k] or 0) - 1e-9 for k in ("p@3", "ndcg@10")),
              "ids": [c["id"] for c in cases]}
    print(json.dumps({k: v for k, v in result.items() if k not in ("ids",)}, ensure_ascii=False, indent=1, default=str))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    session.close()
    return 0


def cmd_summary(args) -> int:
    dev, test = (json.loads(p.read_text(encoding="utf-8")) for p in (args.dev, args.test))
    timeout = json.loads(args.timeout.read_text(encoding="utf-8")) if args.timeout else None
    table = {}
    for name, report in (("dev", dev), ("test", test)):
        loc, pln = report["local"]["summary"], report["planner"]["summary"]
        table[name] = {"n": report["meta"]["n"], "local": loc, "planner": pln, "ops": report["planner"]["ops"],
                       "worse_than_local": len(report["comparison"]["worse"]),
                       "better_than_local": len(report["comparison"]["better"])}
    meta = dev["meta"]
    result = {"meta": {"protocol": PROTOCOL, "model": meta["model"], "effort": meta["effort"],
                       "provider": meta["provider"], "corpus": meta["corpus"],
                       "ivi_db_sha256": meta["corpus"]["ivi_db_sha256"], "rank_config": meta["rank_config"],
                       "n_dev": dev["meta"]["n"], "n_test": test["meta"]["n"],
                       "revision_dev": dev["meta"]["revision"], "revision_test": test["meta"]["revision"],
                       "planner_versions": {name: {key: report["meta"].get(key) for key in
                                                    ("planner_contract_version", "planner_prompt_version")}
                                            for name, report in (("dev", dev), ("test", test))},
                       "date_dev": dev["meta"]["date"], "date_test": test["meta"]["date"]},
              "results": table, "timeout": timeout}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"записано {args.out}")
    return 0


def _publish(dataset_name: str, run_name: str, cases: list[dict], catalog: dict, report: dict) -> None:
    from eval.planner_langfuse import publish_run

    try:
        meta = report["meta"]
        recorded = meta.get("eval_files_sha256")
        current = eval_files_sha256(meta["split"], tuple(meta["suites"]))
        if not isinstance(recorded, dict):
            raise ValueError("в отчёте отсутствуют хеши набора оценки")
        for filename, digest in current.items():
            if filename not in recorded or recorded[filename] != digest:
                raise ValueError(f"{filename} не подтверждён хешем исходного прогона")
        result = publish_run(dataset_name, run_name, cases, catalog, report)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Langfuse: {exc}. Локальный отчёт доступен.") from None
    print(json.dumps(result, ensure_ascii=False))


def cmd_langfuse(args) -> int:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    meta = report["meta"]
    cases = load_cases(meta["split"], tuple(meta["suites"]))
    if sha256(ROOT / "data/ivi.db") != meta["corpus"]["ivi_db_sha256"]:
        raise SystemExit("Для публикации нужен каталог из исходного прогона")
    _publish(args.dataset, args.run_name, cases, load_catalog(), report)
    return 0


def main(argv=None) -> int:
    from eval.intent_eval import add_run_options, cmd_run as cmd_intent_run

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--scenes", type=Path, default=ROOT / "data/scenes.db")
    common.add_argument("--k", type=int, default=10)
    common.add_argument("--workers", type=int, default=8)
    run = sub.add_parser("run", parents=[common])
    run.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    run.add_argument("--suites", nargs="+", default=["bench", "mvp", "human", "tone"])
    run.add_argument("--types", nargs="*")
    run.add_argument("--ids", nargs="*")
    run.add_argument("--limit", type=int)
    run.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("IVI_PLANNER_EVAL_CACHE", DEFAULT_CACHE)))
    run.add_argument("--no-cache", action="store_true")
    run.add_argument("--timeout", type=float, help="таймаут вызова модели, с (по умолчанию из окружения)")
    run.add_argument("--routerai-route", help="закрепить маршрут RouterAI без переключения провайдера")
    run.add_argument("--replay-report", type=Path, help="повторить сохранённые планы без вызовов модели")
    run.add_argument("--langfuse-dataset", help="после записи JSON добавить прогон на локальный Langfuse")
    run.add_argument("--langfuse-run-name", help="имя эксперимента в Langfuse")
    run.add_argument("--out", type=Path, required=True)
    to = sub.add_parser("timeout", parents=[common])
    to.add_argument("--n", type=int, default=20)
    to.add_argument("--timeout-s", type=float, default=0.05)
    to.add_argument("--out", type=Path, required=True)
    sm = sub.add_parser("summary")
    sm.add_argument("--dev", type=Path, required=True)
    sm.add_argument("--test", type=Path, required=True)
    sm.add_argument("--timeout", type=Path)
    sm.add_argument("--out", type=Path, required=True)
    lf = sub.add_parser("langfuse", help="опубликовать готовый отчёт на локальном Langfuse")
    lf.add_argument("--report", type=Path, required=True)
    lf.add_argument("--dataset", required=True)
    lf.add_argument("--run-name", required=True)
    intent_run = sub.add_parser("intent-run", parents=[common], help="проверить вариант стадии намерений")
    add_run_options(intent_run)
    args = ap.parse_args(argv)
    if args.cmd == "run" and bool(args.langfuse_dataset) != bool(args.langfuse_run_name):
        run.error("укажите оба параметра --langfuse-dataset и --langfuse-run-name")
    return {"run": cmd_run, "timeout": cmd_timeout, "summary": cmd_summary, "langfuse": cmd_langfuse,
            "intent-run": cmd_intent_run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
