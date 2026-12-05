"""Оценка стадии намерений по размеченным репликам «Сеанса»."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import metrics as M
from eval import planner_eval as pe
from eval.intent_scoring import agreement, load_jsonl, metrics, ratio, score_turn, spans
from eval.intent_search_gold import EXTRA_FIELDS, active_after, constraints_of, extra_checks, spec_for

VARIANTS = ("A", "B1", "B2", "B3", "E", "F")
SUITES = ("dev", "dev-single", "dev-dialog", "legacy-test", "holdout", "paraphrases", "stability-seeds")
DEFAULT_GOLD = pe.ROOT / "eval/intent_cases.jsonl"
PARAPHRASES = pe.ROOT / "eval/intent_paraphrases.jsonl"


def _legacy(split: str) -> dict:
    return {case["id"]: case for case in pe.load_cases(split, ("bench", "mvp", "human", "tone"))}


def cases_for(args) -> tuple[list[dict], dict]:
    if args.suite == "legacy-test":
        legacy = _legacy("test")
        return [{"id": q["id"], "type": q["type"], "turns": [{"query": q["query"]}]} for q in legacy.values()], legacy
    if args.suite == "holdout":
        if not args.gold or not args.gold_sha256:
            raise ValueError("Для holdout нужны явный файл --gold и его зафиксированный --gold-sha256")
        if pe.sha256(args.gold) != args.gold_sha256:
            raise ValueError("Хеш holdout изменился со времени фиксации")
        cases = load_jsonl(args.gold)
        return [dict(case, split="holdout") for case in cases], {}
    cases = load_jsonl(args.gold or DEFAULT_GOLD)
    legacy = _legacy("dev")
    if args.suite == "dev-dialog":
        return [case for case in cases if len(case["turns"]) > 1], legacy
    if args.suite == "dev-single":
        return [case for case in cases if len(case["turns"]) == 1], legacy
    if args.suite in {"paraphrases", "stability-seeds"}:
        entries = load_jsonl(PARAPHRASES)
        base = {case["id"]: case for case in cases}
        if args.suite == "stability-seeds":
            return [base[group["id"]] for group in entries], legacy
        rewrites = []
        for group in entries:
            original = base[group["id"]]
            rewrites.append(dict(original, original_id=group["id"], paraphrase_index=0))
            for index, text in enumerate(group["variants"], 1):
                rewrites.append({"id": f"{group['id']}~{index}", "type": original["type"], "original_id": group["id"],
                                 "paraphrase_index": index, "turns": [{"query": text, "dialog_act": "new_search"}]})
        return rewrites, legacy
    return cases, legacy


def _neutral_messages(messages: list[dict], stage: str) -> list[dict]:
    """Одна переформулировка роли планировщика, общая для вариантов A и B3."""
    if stage != "agent_step":
        return messages
    edit = [dict(message) for message in messages]
    for message in edit:
        if message.get("role") == "system":
            content = message["content"]
            message["content"] = content.replace("реплике зрителя", "реплике пользователя", 1)
            if message["content"] == content:
                raise ValueError("В системном промпте не найдено выражение для нейтральной замены")
            break
    return edit


class EvalClient(pe.CachingClient):
    def __init__(self, inner, cache_dir: Path | None, *, cache_only: bool, neutral: bool):
        super().__init__(inner, cache_dir, cache_only=cache_only)
        self.neutral = neutral
        self.signatures = defaultdict(set)

    def complete(self, messages, schema, *, name="agent_step", timeout=None):
        if self.neutral:
            messages = _neutral_messages(messages, name)
        prompt = "\n".join(message["content"] for message in messages if message.get("role") == "system")
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        schema_hash = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        with self._lock:
            self.signatures[name].add((prompt_hash, schema_hash))
        return super().complete(messages, schema, name=name, timeout=timeout)


class TimedOutIntentClient:
    def complete(self, messages, schema, *, name="intent_frame", timeout=None):
        raise TimeoutError("synthetic intent timeout")


def _stage_totals(entries: list[dict]) -> dict:
    usage: Counter = Counter()
    for entry in entries:
        usage.update(entry.get("usage", {}))
    prices = [entry["cost_rub"] for entry in entries if entry.get("cost_rub") is not None]
    lengths = [entry["original"] * 1000 for entry in entries if entry.get("error") != "cache_miss"]
    return {"calls": len(entries), "cached": sum(entry["cached"] for entry in entries), "usage": dict(usage),
            "cost_rub_reported": sum(prices) if prices else None, "cost_known_calls": len(prices),
            "errors": dict(Counter(entry["error"] for entry in entries if entry.get("error"))),
            "latency_ms": M.latency_percentiles(lengths) if lengths else None}


def _scores_for_turn(trace: dict, expected: dict, text: list[str], dialogue: bool, variant: str) -> dict:
    intent = trace.get("intent") or {}
    frame = intent.get("frame") or []
    if isinstance(frame, dict):
        frame = frame.get("intents", [])
    ready = intent.get("mode") == "llm"
    plans = trace.get("turns") or trace.get("planner_turns") or []
    plan = next((step for step in reversed(plans) if "intents_covered" in step), {})
    covered = {item for ids in plan.get("intents_covered", {}).values() for item in ids}
    must = {entry["id"] for entry in frame if entry.get("strength") == "must" and entry.get("id")
            and entry.get("kind") != "other_requirement"}
    calls = plan.get("calls", [])
    uncovered_trace = intent.get("uncovered") or []
    raw = _raw_intents(intent)
    proposed = [{"polarity": "include", "strength": "must", "subject": "viewer", "relation": "new", **entry} for entry in raw]
    return {"intent_mode": "off" if variant == "A" else "llm" if ready else "skipped",
            "intent_skip_reason": intent.get("reason"), "intent_frame": frame,
            "intent_metrics": dict(score_turn(expected["intents"], proposed, text, dialogue=dialogue))
                              if variant != "A" and "intents" in expected else None,
            "intent_action": (intent.get("validation") or {}).get("dialog_act"),
            "intent_repair": bool(intent.get("repair")), "plan_repair": bool(intent.get("plan_repair")),
            "plan_hard_total": len(must) if ready and plan else 0,
            "plan_hard_covered": len(must & covered) if ready and plan else 0,
            "plan_checked_calls": len(calls) if ready and plan else 0,
            "plan_unlinked_calls": sum(not c.get("intent_ids") and not plan.get("intents_covered", {}).get(c.get("call_id"))
                                       for c in calls) if ready and plan else 0,
            "plan_dropped": sum(len((step.get("validation") or {}).get("dropped") or []) for step in plans),
            "raw_invalid_source": sum(not spans(entry.get("source"), text) for entry in raw),
            "raw_intents": len(raw), "intent_uncovered_fragments": len(uncovered_trace),
            "intent_versions": {key: value for key, value in intent.items() if isinstance(value, str) and "version" in key}}


def _raw_intents(intent: dict) -> list[dict]:
    frame = intent.get("raw_frame")
    if isinstance(frame, str):
        if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", frame.strip(), re.S):
            frame = fenced[1]
        try:
            frame = json.loads(frame)
        except ValueError:
            return []
    rows = frame.get("intents", []) if isinstance(frame, dict) else frame
    return [entry for entry in rows if isinstance(entry, dict)] if isinstance(rows, list) else []


def evaluate(cases: list[dict], legacy: dict, args, clients: tuple[EvalClient, ...], session, router, catalogue: dict) -> list[dict]:
    def session_rows(case: dict) -> list[dict]:
        context, selection = None, []
        history: list[str] = []
        gold_active: list[dict] = []
        rows = []
        for i, turn in enumerate(case["turns"], 1):
            case_id = case["id"]
            turn_id = f"{case_id}/{i}" if len(case["turns"]) > 1 else case_id
            for client in clients:
                client.reset(case_id=turn_id)
            query = turn["query"]
            llm_history = history if context is None else list(context.get("turns", history))
            before = time.perf_counter()
            result, error = None, None
            try:
                result = router.search(query, context, selection=selection)
            except Exception as exc:
                error = type(exc).__name__
            examined = (time.perf_counter() - before) * 1000
            ledger = [entry for client in clients for entry in client.ledger()]
            adjusted = examined - sum(entry["measured"] * 1000 for entry in ledger) + sum(entry["original"] * 1000 for entry in ledger)
            response = result.response if result is not None else None
            trace = response.trace if response is not None else {}
            if "intents" in turn:
                gold_active = active_after(gold_active, turn)
            baseline = legacy.get(case.get("original_id", case_id))
            if baseline:
                spec = dict(baseline, id=turn_id, query=query)
            else:
                spec = spec_for(case, turn, turn_id, gold_active, catalogue, session.credit)
            constraints = dict(spec.get("expected_constraints", {}))
            constraints.update({key: value for key, value in constraints_of(gold_active).items() if key in EXTRA_FIELDS})
            row = pe.evaluate_one(spec, response, examined, error, args.k, catalogue)
            row["legacy_viol_hits"] = row["viol_hits"]
            for uid, original in zip(row["shown"], row["violations"], strict=True):
                original.update(extra_checks(uid, catalogue, constraints, session.credit))
            row["viol_hits"] = sum(any(failed is True for failed in verdict.values()) for verdict in row["violations"])
            row["cvr@10"] = M.constraint_violation_rate(row["violations"], 10)
            row["cvr@3"] = M.constraint_violation_rate(row["violations"], 3)
            row["unverifiable@10"] = M.unverifiable_rate(row["violations"], 10)
            row.update(_scores_for_turn(trace, turn, [*llm_history, query], len(case["turns"]) > 1, args.variant))
            row.update(case_id=case_id, turn=i, original_id=case.get("original_id"),
                       paraphrase_index=case.get("paraphrase_index"), planner=trace.get("planner"),
                       fallback_reason=trace.get("fallback_reason"), latency_without_cache_ms=max(0.0, adjusted),
                       completion_ledger=ledger, expected_action=turn.get("dialog_act"),
                       status=(result.discussion_kind or result.status) if result else "error",
                       plan=pe.plan_digest(trace))
            if result is not None:
                if result.discussion_kind:
                    # State.search_dialog отображает предыдущую подборку при обсуждении.
                    row["visible_uids"] = [hit.item.uid for hit in selection[:args.k]]
                else:
                    selection = list(response.hits)
                    row["visible_uids"] = row["shown"]
                context = result.context
            history.append(query)
            rows.append(row)
        return rows

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return [row for result in pool.map(session_rows, cases) for row in result]


def _signature(frame: list[dict], *, with_values: bool) -> set[tuple]:
    return {tuple(str(intent.get(key, "")).casefold().replace("ё", "е").strip()
                  for key in (("kind", "polarity", "strength", "subject", "scope", "value") if with_values else
                              ("kind", "polarity", "strength", "subject", "scope"))) for intent in frame}


def _plan_shape(row: dict) -> tuple:
    steps = row["plan"]["turns"]
    step = next((entry for entry in reversed(steps) if entry["action"] is not None), None)
    if step is None:
        return (row["status"], None, ())
    calls = tuple(sorted((call["tool"], bool(call.get("required")), bool(call.get("excluded")))
                         for call in step["calls"]))
    return row["status"], step["action"], calls


def paraphrase_stability(rows: list[dict]) -> dict:
    by_original = defaultdict(list)
    for row in rows:
        if row.get("original_id"):
            by_original[row["original_id"]].append(row)
    complete = [sorted(group, key=lambda row: row["paraphrase_index"]) for group in by_original.values() if len(group) == 4]
    with_frames = [group for group in complete if all(row["intent_mode"] == "llm" for row in group)]
    matches = {"labels": 0, "labels_and_values": 0, "shown_top3": 0, "plan_shape": 0}
    for group in with_frames:
        for name, with_values in (("labels", False), ("labels_and_values", True)):
            start = _signature(group[0]["intent_frame"], with_values=with_values)
            matches[name] += all(start == _signature(row["intent_frame"], with_values=with_values) for row in group[1:])
    matches["shown_top3"] = sum(all(group[0].get("visible_uids", [])[:3] == row.get("visible_uids", [])[:3]
                                    for row in group[1:]) for group in complete)
    matches["plan_shape"] = sum(all(_plan_shape(group[0]) == _plan_shape(row) for row in group[1:]) for group in complete)
    return {"groups": len(complete), "groups_with_frames": len(with_frames), "matched": matches,
            "label_stability": ratio(matches["labels"], len(with_frames)),
            "value_stability": ratio(matches["labels_and_values"], len(with_frames)),
            "top3_stability": ratio(matches["shown_top3"], len(complete)),
            "plan_shape_stability": ratio(matches["plan_shape"], len(complete))}


def summarize(rows: list[dict]) -> dict:
    totals: Counter = Counter()
    types = defaultdict(list)
    stages = defaultdict(list)
    for row in rows:
        totals.update(row["intent_metrics"] or {})
        types[row["type"]].append(row)
        for entry in row["completion_ledger"]:
            stages[entry["stage"]].append(entry)
    enabled = [row for row in rows if row["intent_mode"] != "off"]
    skipped = [row for row in enabled if row["intent_mode"] == "skipped"]
    replay_safe = [row for row in rows if not row["error"] and not any(e.get("error") == "cache_miss" for e in row["completion_ledger"])]
    return {"overall": pe.group(rows), "by_type": {name: pe.group(part) for name, part in types.items()},
            "legacy_violation_counts": {"card_count": sum(row["legacy_viol_hits"] for row in rows),
                                       "queries": sum(bool(row["legacy_viol_hits"]) for row in rows)},
            "intent": metrics(totals) if totals else None, "stages": {name: _stage_totals(entries) for name, entries in stages.items()},
            "operations": {"turns": len(rows), "sessions": len({row["case_id"] for row in rows}),
                           "intent_skipped": len(skipped), "intent_skipped_rate": ratio(len(skipped), len(enabled)),
                           "intent_skip_reasons": dict(Counter(row["intent_skip_reason"] or "unreported" for row in skipped)),
                           "fallback_total": sum(row["planner"] == "fallback" for row in rows),
                           "plan_repairs": sum(row["plan_repair"] for row in rows),
                           "intent_repairs": sum(row["intent_repair"] for row in rows),
                           "hard_coverage": ratio(sum(r["plan_hard_covered"] for r in rows), sum(r["plan_hard_total"] for r in rows)),
                           "plan_calls_without_intent": sum(row["plan_unlinked_calls"] for row in rows),
                           "plan_checked_calls": sum(row["plan_checked_calls"] for row in rows),
                           "plan_dropped_fields": sum(row["plan_dropped"] for row in rows),
                           "raw_source_not_found": ratio(sum(row["raw_invalid_source"] for row in rows),
                                                        sum(row["raw_intents"] for row in rows)),
                           "latency_wall_ms": M.latency_percentiles([row["latency_ms"] for row in replay_safe]) if replay_safe else None,
                           "latency_without_cache_ms": M.latency_percentiles([row["latency_without_cache_ms"] for row in replay_safe]) if replay_safe else None},
            "paraphrases": paraphrase_stability(rows) if any(row["original_id"] for row in rows) else None}


def compare_stability(base: dict, neutral: dict) -> dict:
    before = {row["id"]: row for row in base["per_turn"]}
    after = {row["id"]: row for row in neutral["per_turn"]}
    if before.keys() != after.keys() or base["meta"]["variant"] != neutral["meta"]["variant"]:
        raise ValueError("Для сравнения нужна одна и та же рука и те же реплики")
    if not neutral["meta"]["neutral"] or base["meta"]["neutral"] or base["meta"]["corpus"] != neutral["meta"]["corpus"]:
        raise ValueError("Сравнение требует исходный и нейтральный промпты на одном корпусе")
    if any(base["meta"].get(key) != neutral["meta"].get(key) for key in ("model", "provider", "route", "effort")):
        raise ValueError("Сравнение требует одинаковую модель и способ вызова")
    if any(entry.get("error") == "cache_miss" for row in (*before.values(), *after.values())
           for entry in row["completion_ledger"]):
        raise ValueError("В сравнении отсутствуют ответы модели")
    changes = [key for key, row in before.items() if (row["status"], row.get("visible_uids", [])[:3]) !=
                                                   (after[key]["status"], after[key].get("visible_uids", [])[:3])]
    return {"variant": base["meta"]["variant"], "turns": len(before), "changed": len(changes),
            "changed_rate": ratio(len(changes), len(before)), "changed_ids": changes}


def cmd_run(args, *, inner=None) -> int:
    cases, legacy = cases_for(args)
    if args.ids:
        cases = [case for case in cases if case["id"] in args.ids or case.get("original_id") in args.ids]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("По заданным параметрам нет запросов для оценки")
    if args.inject_intent_timeout and (args.variant == "A" or not args.cache_only):
        raise SystemExit("Синтетический таймаут требует включённую стадию намерений и --cache-only")
    os.environ["IVI_INTENT"] = "off" if args.variant == "A" else "on"
    os.environ["IVI_INTENT_VARIANT"] = "B3" if args.variant == "A" else args.variant
    stage_client = None
    if inner is None:
        inner = pe.live_client(args.timeout, args.routerai_route)
        if args.variant != "A" and not args.inject_intent_timeout:
            from ivi_agent.planner.intent_stage import INTENT_MAX_TOKENS, INTENT_TIMEOUT

            stage_inner = copy.copy(inner)
            stage_inner.model = os.getenv("IVI_INTENT_MODEL", "").strip() or inner.model
            stage_inner.max_tokens = int(os.getenv("IVI_INTENT_MAX_TOKENS") or INTENT_MAX_TOKENS)
            stage_inner.timeout = float(os.getenv("IVI_INTENT_TIMEOUT_S") or INTENT_TIMEOUT)
            stage_client = EvalClient(stage_inner, args.cache_dir, cache_only=args.cache_only, neutral=False)
    client = EvalClient(inner, args.cache_dir, cache_only=args.cache_only, neutral=args.neutral)
    clients = (client, stage_client) if stage_client is not None else (client,)
    session = pe.make_session(args.scenes)
    catalogue = pe.load_catalog()
    try:
        from ivi_agent.planner.router import PlannerRouter

        intent_client = TimedOutIntentClient() if args.inject_intent_timeout else stage_client
        router = PlannerRouter(pe.SerialSession(session), client=client, mode="on", intent_client=intent_client)
        args.split = args.suite
        args.suites = (args.suite,)
        gold = args.gold or DEFAULT_GOLD
        hashes = {**pe.eval_files_sha256("dev" if args.suite != "legacy-test" else "test", ("bench", "mvp", "human", "tone")),
                  gold.name: pe.sha256(gold)}
        meta = pe.meta_block(args, session, [dict(case, suite=case.get("suite", args.suite)) for case in cases], client,
                             eval_hashes=hashes)
        meta.update(protocol="t0043-intent-v1", variant=args.variant, suite=args.suite,
                    neutral=args.neutral, cache_only=args.cache_only, cases=len(cases),
                    context_dialogs=sum(len(case["turns"]) > 1 for case in cases),
                    artificial_intent_timeout=args.inject_intent_timeout,
                    n=sum(len(case["turns"]) for case in cases), gold_sha256=pe.sha256(args.gold or DEFAULT_GOLD)
                    if args.suite != "legacy-test" else None,
                    paraphrase_sha256=pe.sha256(PARAPHRASES) if args.suite in {"paraphrases", "stability-seeds"} else None)
        rows = evaluate(cases, legacy, args, clients, session, router, catalogue)
    finally:
        session.close()
    meta["cache"] = {"hits": sum(item.hits for item in clients), "returned_live": sum(item.misses for item in clients)}
    meta["intent_versions"] = sorted({(name, value) for row in rows for name, value in row["intent_versions"].items()})
    signatures = defaultdict(set)
    for item in clients:
        for stage, values in item.signatures.items():
            signatures[stage].update(values)
    meta["request_signatures"] = {stage: [{"prompt_sha256": prompt, "schema_sha256": schema}
                                        for prompt, schema in sorted(values)] for stage, values in signatures.items()}
    result = {"meta": meta, "summary": summarize(rows), "per_turn": pe.slim(rows)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"variant": args.variant, "suite": args.suite, "cache": meta["cache"],
                      **{key: result["summary"][key] for key in ("overall", "operations", "stages")}}, ensure_ascii=False))
    return 0


def add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--suite", choices=SUITES, default="dev")
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--gold-sha256")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache-dir", type=Path, default=pe.DEFAULT_CACHE)
    parser.add_argument("--cache-only", action="store_true", help="не вызывать модель при пропуске кэша")
    parser.add_argument("--routerai-route")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--inject-intent-timeout", action="store_true", help="проверить резервный путь на кэше")
    parser.add_argument("--neutral", action="store_true", help="нейтральная переформулировка роли в agent_step")
    parser.add_argument("--out", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    blind = subs.add_parser("agreement", help="совпадение двух независимых разметок")
    blind.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    blind.add_argument("--second", type=Path, required=True)
    stable = subs.add_parser("stability", help="сравнить исходный прогон и нейтральную правку")
    stable.add_argument("--base", type=Path, required=True)
    stable.add_argument("--neutral", type=Path, required=True)
    for command in (blind, stable):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "agreement":
        result = agreement(load_jsonl(args.gold), load_jsonl(args.second))
    else:
        result = compare_stability(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.base, args.neutral)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
