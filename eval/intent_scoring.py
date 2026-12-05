"""Сопоставление разметок намерений по дословным фрагментам реплики."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

LABELS = ("kind", "polarity", "strength")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold().replace("ё", "е"))


def spans(source: object, utterances: list[str]) -> set[tuple[int, int]]:
    """Индексы токенов source в реплике или истории. Фраза не пересекает границу реплик."""
    tokens = _words(source) if isinstance(source, str) else []
    if not tokens:
        return set()
    result = set()
    for turn, text in enumerate(utterances):
        words = _words(text)
        for offset in range(len(words) - len(tokens) + 1):
            if words[offset:offset + len(tokens)] == tokens:
                result.update((turn, i) for i in range(offset, offset + len(tokens)))
    return result


def match(gold: list[dict], predicted: list[dict], utterances: list[str], fields: tuple[str, ...]) -> list[tuple[int, int]]:
    """Максимальное взаимно-однозначное паросочетание по source и указанным полям."""
    gold_spans = [spans(intent.get("source"), utterances) for intent in gold]
    predicted_spans = [spans(intent.get("source"), utterances) for intent in predicted]
    candidates = []
    for index, expected in enumerate(gold):
        edges = []
        for other, actual in enumerate(predicted):
            overlap = len(gold_spans[index] & predicted_spans[other])
            if overlap and all(expected.get(field) == actual.get(field) for field in fields):
                edges.append((overlap / len(gold_spans[index] | predicted_spans[other]), other))
        candidates.append([other for _, other in sorted(edges, reverse=True)])
    connects: dict[int, int] = {}

    def assign(index: int, seen: set[int]) -> bool:
        for other in candidates[index]:
            if other in seen:
                continue
            seen.add(other)
            if other not in connects or assign(connects[other], seen):
                connects[other] = index
                return True
        return False

    for index in range(len(gold)):
        assign(index, set())
    return sorted((index, other) for other, index in connects.items())


def score_turn(gold: list[dict], predicted: list[dict], utterances: list[str], *, dialogue: bool) -> Counter:
    pairs = match(gold, predicted, utterances, LABELS)
    matched = {index for index, _ in pairs}
    quote_pairs = match(gold, predicted, utterances, ("kind",))
    return Counter({
        "gold": len(gold), "predicted": len(predicted), "matched": len(pairs),
        "must_total": sum(intent["strength"] == "must" for intent in gold),
        "must_uncovered": sum(intent["strength"] == "must" and n not in matched for n, intent in enumerate(gold)),
        "invalid_source": sum(not spans(intent.get("source"), utterances) for intent in predicted),
        "quote_total": sum(intent["subject"] == "character_quote" for intent in gold),
        "quote_correct": sum(gold[i]["subject"] == "character_quote" and predicted[j].get("subject") == "character_quote"
                             for i, j in quote_pairs),
        "relation_total": len(gold) if dialogue else 0,
        "relation_correct": sum(gold[i]["relation"] == predicted[j].get("relation") for i, j in pairs) if dialogue else 0,
    })


def ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def metrics(totals: Counter) -> dict:
    return {
        "counts": dict(totals),
        "precision": ratio(totals["matched"], totals["predicted"]),
        "recall": ratio(totals["matched"], totals["gold"]),
        "f1": ratio(2 * totals["matched"], totals["predicted"] + totals["gold"]),
        "required_uncovered_rate": ratio(totals["must_uncovered"], totals["must_total"]),
        "invalid_source_rate": ratio(totals["invalid_source"], totals["predicted"]),
        "quote_subject_accuracy": ratio(totals["quote_correct"], totals["quote_total"]),
        "dialogue_relation_accuracy": ratio(totals["relation_correct"], totals["relation_total"]),
    }


def agreement(records: list[dict], second: list[dict]) -> dict:
    turns = {f"{case['id']}/{i}": (turn, [previous["query"] for previous in case["turns"][:i]])
             for case in records for i, turn in enumerate(case["turns"], 1)}
    if len({row.get("id") for row in second}) != len(second):
        raise ValueError("Во второй разметке повторяются ID реплик")
    counts: Counter = Counter()
    differences: list[dict[str, Any]] = []
    for row in second:
        expected, utterances = turns[row["id"]]
        if row.get("query") is not None and row["query"] != expected["query"]:
            raise ValueError(f"Текст второй разметки отличается от первого для {row['id']}")
        gold, other = expected["intents"], row["intents"]
        pairs = match(gold, other, utterances, ())
        counts["positions"] += max(len(gold), len(other))
        counts["matched_spans"] += len(pairs)
        counts["kind"] += sum(gold[i]["kind"] == other[j].get("kind") for i, j in pairs)
        counts["strength"] += sum(gold[i]["strength"] == other[j].get("strength") for i, j in pairs)
        diff = [{"source": gold[i]["source"], "first": {f: gold[i][f] for f in ("kind", "strength")},
                 "second": {f: other[j].get(f) for f in ("kind", "strength")}}
                for i, j in pairs if any(gold[i][f] != other[j].get(f) for f in ("kind", "strength"))]
        missing = [g["source"] for i, g in enumerate(gold) if i not in {a for a, _ in pairs}]
        extra = [v.get("source") for j, v in enumerate(other) if j not in {b for _, b in pairs}]
        if diff or missing or extra:
            differences.append({"id": row["id"], "labels": diff, "first_only": missing, "second_only": extra})
    return {"turns": len(second), "positions": counts["positions"], "matched_spans": counts["matched_spans"],
            "kind_agreement": ratio(counts["kind"], counts["matched_spans"]),
            "strength_agreement": ratio(counts["strength"], counts["matched_spans"]),
            "kind_with_unmatched": ratio(counts["kind"], counts["positions"]),
            "strength_with_unmatched": ratio(counts["strength"], counts["positions"]), "differences": differences}
