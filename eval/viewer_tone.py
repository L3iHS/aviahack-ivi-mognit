"""Run T-0024 ablations, prepare two blind packets and summarize their ratings."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import UUID

import numpy as np

from ivi_agent.agent import Agent
from ivi_agent.data import DEFAULT_DB
from ivi_agent.film_tone import FILM_TONE_PATH
from ivi_agent.mood import PROFILES_PATH, detect_mood
from ivi_agent.session_search import DATA_DIR, SessionSearch
from ivi_agent.text import stems
from ivi_agent.types import Constraints, Hit, QueryPlan, Reason

CASES = Path(__file__).with_name("viewer_tone_cases.jsonl")
MODES = {
    "legacy": "Прежний разбор настроения и восемь тонов",
    "raw_lsa": "Косинус LSA исходной фразы по каталогу без разбора пожелания и фильтров",
    "structured_legacy": "Структурированное пожелание и прежние профили",
    "profile": "Структурированное пожелание и профили фильма и его частей",
}
TOP_K = 3
SCHEMA = 1
UNKNOWN = "unknown"
RESPONSE_FIELDS = ("situation_as_plot", "unnecessary_clarification")
CARD_FIELDS = ("relevance", "preference_violation", "reason_useful")


def _digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _raw_search(base, query):
    plan = QueryPlan(query, Constraints(), query, strategy="semantic")
    result = base.index.semantic(plan)
    cosines = result.parts["lsa"]
    hits = []
    order = np.lexsort((result.idx, -cosines))
    for pos in order:
        item = base.index.items[result.idx[pos]]
        if cosines[pos] <= 0:
            break
        synopsis = " ".join(item.synopsis.split())
        if not synopsis:
            continue
        excerpt = synopsis if len(synopsis) <= 250 else synopsis[:250].rsplit(" ", 1)[0] + "…"
        hits.append(Hit(item, float(cosines[pos]), len(hits) + 1, [Reason(
            "text", f"В описании: «{excerpt}»", "catalog:synopsis", item.url,
        )]))
        if len(hits) == TOP_K:
            break
    return plan, hits


def _card(hit):
    return {
        "rank": hit.rank, "uid": hit.item.uid, "title": hit.item.title, "year": hit.item.year_from,
        "url": hit.item.url,
        "reasons": [{"text": reason.text, "url": reason.url} for reason in hit.reasons],
    }


def _diagnostics(case, plan, hits, clarification, suggestions, intent, offered_tones):
    story = set(stems(plan.semantic_text))
    viewer_words = set(stems(case.get("viewer_words", "")))
    plot_words = set(stems(case.get("plot_words", "")))
    exclusions = set(stems(case.get("exclusion_terms", "")))
    avoid = set(stems(case.get("avoid_synopsis_words", "")))
    actual = [f"{'!' if pref['excluded'] else ''}{pref['tone']}:{pref['part']}"
              for pref in intent.get("preferences", [])]
    return {
        "viewer_words_in_plot": sorted(viewer_words & story),
        "missing_plot_words": sorted(plot_words - story),
        "missing_exclusion_terms": sorted(exclusions - set(plan.not_terms)),
        "expected_tone_and_scope": case.get("preferences", []),
        "actual_tone_and_scope": actual,
        "top3_exclusion_marker_hits": [hit.item.uid for hit in hits if avoid & set(stems(hit.item.synopsis))],
        "unnecessary_clarification": bool(clarification),
        "open_screen_pass": (len(hits) >= 2 and len(set(offered_tones)) >= 2 and bool(suggestions)
                             and not clarification and all(any(reason.url for reason in hit.reasons) for hit in hits))
                            if case.get("open_situation") else None,
    }


def _run_case(base, worker, mode, case):
    query = case["query"]
    started = perf_counter()
    if worker is None:
        plan, hits = _raw_search(base, query)
        status = "ok" if hits else "no_results"
        clarification, suggestions = None, ()
        interpretation, trace = {}, {}
        message, warnings = (f"В подборке: {len(hits)}" if hits else "В текущей подборке ничего не нашли"), []
    else:
        outcome = worker.search(query)
        plan = outcome.response.plan
        hits = outcome.response.hits[:TOP_K]
        status, interpretation = outcome.status, outcome.interpretation
        clarification, suggestions = outcome.clarification, outcome.suggestions
        trace = outcome.response.trace
        message, warnings = outcome.response.message, outcome.response.warnings
    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    intent = trace.get("viewer_intent", {})
    if mode == "legacy" and (tone := detect_mood(query).tone):
        intent = {"preferences": [{"tone": tone, "part": "whole", "excluded": False}]}
    return {
        "status": status, "clarification": clarification, "suggestions": suggestions,
        "interpretation": interpretation, "message": message, "warnings": warnings,
        "indexes": trace.get("indexes", {}), "took_ms": elapsed_ms,
        "diagnostics": _diagnostics(case, plan, hits, clarification, suggestions, intent,
                                    trace.get("offered_tones", [])),
        "top3": [_card(hit) for hit in hits],
    }


def _scripted_metrics(rows):
    diagnostics = [row["diagnostics"] for row in rows]
    return {
        "queries": len(rows),
        "viewer_situation_leaks": sum(bool(d["viewer_words_in_plot"]) for d in diagnostics),
        "plot_words_lost": sum(bool(d["missing_plot_words"]) for d in diagnostics),
        "exclusions_lost": sum(bool(d["missing_exclusion_terms"]) for d in diagnostics),
        "tone_or_scope_errors": sum(d["actual_tone_and_scope"] != d["expected_tone_and_scope"]
                                    for d in diagnostics),
        "top3_exclusion_marker_hits": sum(len(d["top3_exclusion_marker_hits"]) for d in diagnostics),
        "unnecessary_clarifications": sum(d["unnecessary_clarification"] for d in diagnostics),
        "open_screens_passed": sum(d["open_screen_pass"] is True for d in diagnostics),
        "open_screen_cases": sum(d["open_screen_pass"] is not None for d in diagnostics),
        "with_cards": sum(bool(row["top3"]) for row in rows),
        "mean_ms": round(mean(row["took_ms"] for row in rows), 2),
    }


def run(cases_path, db, scenes):
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("The case list must contain unique case IDs")
    base = Agent(db_path=str(db))
    by_mode = {}
    for mode in MODES:
        worker = None if mode == "raw_lsa" else SessionSearch(base, scenes, tone_mode=mode)
        try:
            by_mode[mode] = [_run_case(base, worker, mode, case) for case in cases]
        finally:
            if worker:
                worker.close()
    for pos, case in enumerate(cases):
        case["variants"] = {mode: rows[pos] for mode, rows in by_mode.items()}
    return {
        "schema": SCHEMA,
        "scope": "Сценарная диагностика по словарным маркерам и трассам. Оценки зрителей считаются отдельной командой.",
        "dataset": {
            "catalog_items": len(base.items), "catalog_sha256": _digest(db),
            "legacy_profiles_sha256": _digest(PROFILES_PATH), "cases_sha256": _digest(cases_path),
            "film_tone_profiles_sha256": _digest(FILM_TONE_PATH) if FILM_TONE_PATH.is_file() else None,
            "scene_index_present": scenes.is_file(),
        },
        "methods": MODES,
        "scripted": {mode: _scripted_metrics(rows) for mode, rows in by_mode.items()},
        "changed_top3_order": sum(
            [hit["uid"] for hit in case["variants"]["profile"]["top3"]]
            != [hit["uid"] for hit in case["variants"]["structured_legacy"]["top3"]]
            for case in cases
        ),
        "cases": cases,
    }


INSTRUCTIONS = {
    "reviewer": "Запишите свой идентификатор. Оценивайте независимо и не сверяйтесь с ключом или другим зрителем.",
    "unknown": "Если основания или знакомства с фильмом недостаточно, запишите строку unknown. Заполните все поля.",
    "situation_as_plot": "Система искала обстоятельства зрителя в сюжете? true или false.",
    "unnecessary_clarification": "Ответ потребовал уточнения, хотя уже можно показать варианты? true или false. "
                                 "Предложение уточнить после карточек не считается требованием.",
    "relevance": "Насколько фильм подходит пожеланию? 0 — не подходит, 1 — подходит частично, 2 — подходит.",
    "preference_violation": "Фильм противоречит явному пожеланию, исключению или порядку частей? true или false.",
    "reason_useful": "Помогает ли приведённое проверяемое основание понять выбор фильма? true или false.",
}


def packets(report, out, seed=None):
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / name for name in ("reviewer-1.json", "reviewer-2.json", "key.json")]
    if any(path.exists() for path in paths):
        raise ValueError(f"Reviewer files already exist in {out}")
    key = {"schema": SCHEMA, "dataset": report["dataset"], "packets": {}}
    for path in paths[:2]:
        packet_id = UUID(int=rng.getrandbits(128), version=4).hex
        mapping = key["packets"][packet_id] = {}
        shuffled_cases = list(report["cases"])
        rng.shuffle(shuffled_cases)
        reviews = []
        for case in shuffled_cases:
            variants = list(case["variants"].items())
            rng.shuffle(variants)
            review = {"query": case["query"], "goal": case["goal"], "variants": []}
            for mode, row in variants:
                variant_id = UUID(int=rng.getrandbits(128), version=4).hex
                mapping[variant_id] = {"mode": mode, "case": case["id"],
                                       "ranks": [card["rank"] for card in row["top3"]]}
                variant = {"id": variant_id, **{k: row[k] for k in (
                    "status", "clarification", "suggestions", "interpretation", "message", "warnings",
                )}, "ratings": dict.fromkeys(RESPONSE_FIELDS)}
                variant["cards"] = [{**{k: v for k, v in card.items() if k != "uid"},
                                     "ratings": dict.fromkeys(CARD_FIELDS)} for card in row["top3"]]
                review["variants"].append(variant)
            reviews.append(review)
        _write_json(path, {"schema": SCHEMA, "packet_id": packet_id, "reviewer": None,
                           "instructions": INSTRUCTIONS, "reviews": reviews})
    _write_json(paths[2], key)


def _read_ratings(packet, mapping):
    def checked(ratings, fields):
        if set(ratings) != set(fields):
            raise ValueError("Unexpected or missing rating fields")
        for field in fields:
            value = ratings[field]
            valid = (type(value) is int and value in (0, 1, 2)) if field == "relevance" else type(value) is bool
            if not valid and value != UNKNOWN:
                raise ValueError(f"Fill in {field} or enter {UNKNOWN!r}")
        return ratings

    indexed = {}
    seen = set()
    for review in packet["reviews"]:
        for variant in review["variants"]:
            variant_id = variant["id"]
            if variant_id in seen or variant_id not in mapping:
                raise ValueError("Duplicate or unrecognized blind variant ID")
            seen.add(variant_id)
            target = mapping[variant_id]
            cards = variant["cards"]
            if [card["rank"] for card in cards] != target["ranks"]:
                raise ValueError("Card ranks do not match the key")
            indexed[target["case"], target["mode"]] = (
                checked(variant["ratings"], RESPONSE_FIELDS),
                [checked(card["ratings"], CARD_FIELDS) for card in cards],
            )
    if seen != set(mapping):
        raise ValueError("Ratings must include all variants in the packet")
    return indexed


def _rate(values):
    known = [value for value in values if value != UNKNOWN]
    return {"positive": sum(known), "known": len(known), "unknown": len(values) - len(known),
            "rate": round(mean(known), 4) if known else None}


def _utility(cards):
    relevances = [card["relevance"] for card in cards]
    return None if UNKNOWN in relevances else sum(relevances) / (2 * TOP_K)


def _top3(rows):
    scores = [score for _, cards in rows if (score := _utility(cards)) is not None]
    return {"mean": round(mean(scores), 4) if scores else None, "known": len(scores),
            "unknown": len(rows) - len(scores)}


def summarize(key, reviews):
    ids = {packet["packet_id"] for packet in reviews}
    names = [packet.get("reviewer") for packet in reviews]
    if (len(reviews) != 2 or len(ids) != 2 or ids != set(key["packets"])
            or key.get("schema") != SCHEMA or any(packet.get("schema") != SCHEMA for packet in reviews)
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len({name.strip().casefold() for name in names}) != 2):
        raise ValueError("Provide the two matching packets with distinct reviewer identifiers")
    ratings = [_read_ratings(packet, key["packets"][packet["packet_id"]]) for packet in reviews]
    if ratings[0].keys() != ratings[1].keys():
        raise ValueError("Reviewer cases and modes differ")
    metrics = {}
    for mode in MODES:
        rows = [value for reviewer in ratings for (_, current), value in reviewer.items() if current == mode]
        metrics[mode] = {
            **{field: _rate([response[field] for response, _ in rows]) for field in RESPONSE_FIELDS},
            **{field: _rate([card[field] for _, cards in rows for card in cards])
               for field in ("preference_violation", "reason_useful")},
            "top3_relevance": _top3(rows),
        }
    pairs = [(_utility(result[1]), _utility(reviewer[case, "structured_legacy"][1]))
             for reviewer in ratings for (case, mode), result in reviewer.items() if mode == "profile"]
    deltas = [profile - legacy for profile, legacy in pairs if profile is not None and legacy is not None]
    outcomes = Counter("wins" if delta > 0 else "losses" if delta < 0 else "ties" for delta in deltas)
    agreement = {field: [] for field in (*RESPONSE_FIELDS, *CARD_FIELDS)}
    for item, (first, first_cards) in ratings[0].items():
        second, second_cards = ratings[1][item]
        for one, two in [(first, second), *zip(first_cards, second_cards, strict=True)]:
            for field in one:
                value = UNKNOWN if UNKNOWN in (one[field], two[field]) else one[field] == two[field]
                agreement[field].append(value)
    return {
        "schema": SCHEMA, "dataset": key["dataset"], "reviewers": 2, "by_mode": metrics,
        "top3_definition": "Sum of 0–2 relevance over 3 slots, divided by 6. Empty slots are zero. "
                           "Variants with unknown movie relevance are omitted from this mean.",
        "paired_profile_gain": {"mean": round(mean(deltas), 4) if deltas else None,
                                "known": len(deltas), "unknown": len(pairs) - len(deltas),
                                **{name: outcomes[name] for name in ("wins", "ties", "losses")}},
        "reviewer_agreement": {field: _rate(compare) for field, compare in agreement.items()},
    }


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ablation = commands.add_parser("run")
    ablation.add_argument("--cases", type=Path, default=CASES)
    ablation.add_argument("--db", type=Path, default=Path(DEFAULT_DB))
    ablation.add_argument("--scenes", type=Path, default=DATA_DIR / "scenes.db")
    ablation.add_argument("--out", type=Path, required=True)
    ablation.add_argument("--packets", type=Path)
    ablation.add_argument("--seed", type=int, help="Use a fixed seed only for scripted reproduction")
    scoring = commands.add_parser("summarize")
    scoring.add_argument("--key", type=Path, required=True)
    scoring.add_argument("--ratings", type=Path, nargs=2, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run(args.cases, args.db, args.scenes)
            if args.packets:
                packets(report, args.packets, args.seed)
        else:
            key = json.loads(args.key.read_text(encoding="utf-8"))
            reviews = [json.loads(path.read_text(encoding="utf-8")) for path in args.ratings]
            report = summarize(key, reviews)
        _write_json(args.out, report)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
