"""Paired evaluation of viewing occasions on fixed JSONL dialogues."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

from eval import planner_eval
from ivi_agent.agent import Agent
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.query import parse_query
from ivi_agent.server import to_jsonable
from ivi_agent.session_search import SessionSearch
from ivi_agent.text import stems

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/occasion_cases.jsonl"
GOLD_SHA256 = "4536de1c38550a8fa1f7fe7df4a9da2e878554a0640d6b7ac4b08553dc74db26"
ARMS = {"P0": "off", "P1": "prompt", "P2": "on", "P2-local": "on"}


def case_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != GOLD_SHA256:
        raise ValueError("Хеш набора поводов отличается от зафиксированного")
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def explicit_fields(turn):
    query, source = turn["query"], turn.get("source")
    if source and turn["occasion_id"] not in (None, "none"):
        query = re.sub(re.escape(source), " ", query, count=1, flags=re.IGNORECASE)
    stated = {key for key, value in dataclasses.asdict(parse_query(query).constraints).items() if value is not None and value != set()}
    if re.search(r"\b(?:кино|кинцо|киношк\w*)\b", query, re.I):
        stated.add("kinds")
    return stated | turn["explicit_required"].keys()


def run_cases(cases, scenes, client, workers=4):
    base = Agent()
    sessions = []
    worker = threading.local()
    lock = threading.Lock()

    def state():
        if not hasattr(worker, "session"):
            with lock:
                worker.session = SessionSearch(base, scenes, planner=False)
                sessions.append(worker.session)
            worker.router = PlannerRouter(worker.session, client=client) if client is not None else None
        return worker.session, worker.router

    def run_case(case):
        session, router = state()
        context = None
        selection = []
        rows = []
        stated: set[str] = set()
        for turn, expected in enumerate(case["turns"], start=1):
            query = expected["query"]
            if client is not None:
                client.reset()
            started = perf_counter()
            result = router.search(query, context, selection) if router else session.search(query, context)
            elapsed = (perf_counter() - started) * 1000
            response = result.response
            trace = response.trace
            plan_turns = trace.get("turns", trace.get("planner_turns", []))
            raw_action = next((t["validation"]["action"] for t in reversed(plan_turns) if t.get("validation")), None)
            next_context = result.context
            action = ("discuss" if result.discussion_kind else "clarify" if result.clarification else
                      "refine" if context and len(next_context.get("turns", [])) > len(context["turns"]) else "new_search")
            hard = to_jsonable(response.plan.constraints)
            plot = set(stems(response.plan.semantic_text))
            forbidden = [part for part in expected["forbidden_plot_terms"] if set(stems(part)) and set(stems(part)) <= plot]
            if expected["action"] != "refine":
                stated.clear()
            stated.update(explicit_fields(expected))
            unexpected_hard = {key: value for key, value in hard.items()
                               if value is not None and value != [] and key not in stated}
            occasions = trace.get("occasion") or {}
            ids = list(dict.fromkeys([occasions.get("id"), *(match["id"] for match in occasions.get("matches", []))]))
            ids = [value for value in ids if value]
            gold = expected["occasion_id"]
            found = ids[0] if ids else None
            gold_labels = {gold, *expected["alternatives"]}
            alias = found in gold_labels or any(item in gold_labels for item in ids)
            usage = client.ledger() if client is not None else []
            adjusted = elapsed + sum((call["original"] - call["measured"]) * 1000 for call in usage)
            top = response.hits[:3]
            rows.append({"case": case["id"], "turn": turn, "split": case["split"], "query": query, "tags": case["tags"],
                         "expected": gold, "recognized": found, "labels": ids, "correct": alias, "hits": len(response.hits),
                         "top": [{"uid": hit.item.uid, "title": hit.item.title, "genres": list(hit.item.genres),
                                  "age": hit.item.age, "reasons": [{"kind": r.kind, "text": r.text, "source": r.source}
                                                                  for r in hit.reasons[:4]]} for hit in top],
                         "action": action, "model_action": raw_action, "expected_action": expected["action"],
                         "hard_leak": unexpected_hard if expected["forbid_hard_fields_from_occasion"] and gold != "none" else {},
                         "hard": hard, "plot_leak": forbidden, "semantic_text": response.plan.semantic_text,
                         "open_situation": (trace.get("strategy_detail", trace.get("strategy")) == "open_tone_selection"),
                         "expected_open_situation": expected["open_situation"], "route": trace.get("planner", "local"),
                         "fallback": trace.get("fallback_reason"), "elapsed_ms_with_live_time": round(adjusted, 3),
                         "calls": [{"cached": row["cached"], "usage": row["usage"], "price_rub": row["cost_rub"],
                                    **({"error": row["error"]} if row.get("error") else {})} for row in usage]})
            context, selection = next_context, response.hits[:10] if result.status == "ok" else []
        return rows

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [row for result in pool.map(run_case, cases) for row in result]
    finally:
        for session in sessions:
            session.close()


def metrics(rows):
    positive = [row for row in rows if row["expected"] not in (None, "none")]
    negative = [row for row in rows if row not in positive]
    shown = [hit for row in positive for hit in row["top"]]
    latency = sorted(row["elapsed_ms_with_live_time"] for row in rows)
    usage = Counter()
    for row in rows:
        for call in row["calls"]:
            usage.update(call["usage"])
    return {"turns": len(rows), "positive": len(positive), "positive_with_hits": sum(row["hits"] > 0 for row in positive),
            "positive_correct": sum(row["correct"] for row in positive),
            "negative": len(negative), "negative_with_occasion": sum(bool(row["recognized"]) for row in negative),
            "plot_leaks": sum(bool(row["plot_leak"]) for row in positive),
            "hard_leaks": sum(bool(row["hard_leak"]) for row in positive),
            "open_situation_expected": sum(row["expected_open_situation"] for row in rows),
            "open_situation_kept": sum(row["expected_open_situation"] and row["open_situation"] for row in rows),
            "top3_cards": len(shown), "occasion_explained": sum(any(r["kind"] == "occasion" for r in hit["reasons"]) for hit in shown),
            "latency_p50_ms": median(latency), "latency_p95_ms": latency[round(.95 * (len(latency) - 1))],
            "usage": usage, "planner_fallbacks": sum(bool(row["fallback"]) for row in rows),
            "call_errors": {name: n for name, n in Counter(c.get("error") for row in rows for c in row["calls"]).items() if name}}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--routerai-route")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def run(args, inner=None):
    if not args.scenes.is_file():
        raise ValueError("Сценовый индекс не найден")
    os.environ["IVI_OCCASION"] = ARMS[args.arm]
    os.environ["IVI_INTENT"] = os.environ["IVI_RERANK"] = "off"
    os.environ["IVI_PLANNER"] = "off" if args.arm == "P2-local" else "on"
    cases = [row for row in case_rows(GOLD) if args.split in ("all", row["split"])]
    client = None
    if args.arm != "P2-local":
        model = inner or planner_eval.live_client(routerai_route=args.routerai_route)
        client = planner_eval.CachingClient(model, args.cache_dir)
    rows = run_cases(cases, args.scenes, client, args.workers)
    report = {"arm": args.arm, "source_sha256": GOLD_SHA256, "model": client.model if client else None,
              "route": getattr(client.inner, "route", None) if client else None,
              "split": args.split, "corpus": planner_eval.corpus_version(args.scenes),
              "cache_hits": client.hits if client else 0,
              "summary": {name: metrics([r for r in rows if r["split"] == name]) for name in sorted({r["split"] for r in rows})},
              "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    run(parse_args())
