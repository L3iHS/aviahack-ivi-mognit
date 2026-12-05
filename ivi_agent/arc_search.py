"""Soft preferences about the shape of the dialogue's emotional curve."""
from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from .types import Reason

ARC_WEIGHT = 1.0
ARC_OPPOSITE_WEIGHT = -0.5
ARC_SCOPES = {"arc_ending": "ending", "arc_opening": "beginning", "arc_shape": "whole"}
ARC_FIELDS = tuple(ARC_SCOPES)
ARC_WARNING = "Форма сюжета пока известна только для части фильмов. Это пожелание не повлияло на порядок."

_PATTERNS = (
    ("arc_ending", "not_heavy", r"\b(?:без\s+(?:тяж[её]лого|мрачного|грустного)\s+(?:финала|конца)|(?:чтобы\s+)?не\s+(?:грустно|тяжело)\s+в\s+конце)\b"),
    ("arc_ending", "bright", r"\b(?:(?:чтобы\s+)?(?:вс[её]\s+)?(?:кончилось|закончилось)\s+(?:вс[её]\s+)?хорошо|(?:со|с)\s+(?:(?:счастливым|хорошим|светлым)\s+(?:концом|финалом))|(?:счастливый|светлый|хороший)\s+финал|с\s+х[эе]ппи[-\s]эндом)\b"),
    ("arc_opening", "slow_then_gripping", r"\b(?:начинается\s+медленно|медленное\s+начало|раскачивается)[,\s]+(?:а\s+)?потом\s+(?:не\s+оторваться|затягивает|захватывает)\b"),
    ("arc_shape", "man_in_hole", r"\b(?:чтобы\s+)?сначала\s+(?:вс[её]\s+)?плохо[,]?\s+(?:а\s+)?потом\s+(?:вс[её]\s+)?(?:(?:бы)\s+)?налад(?:илось|ится)\b"),
)
_RULES = tuple((field, value, re.compile(pattern, re.I)) for field, value, pattern in _PATTERNS)
_QUOTED = re.compile(r'«[^»]+»|„[^“]+“|“[^”]+”|"[^"]+"')
_NEGATED = re.compile(r"\b(?:не(?:\s+(?:хочу|нуж(?:ен|на|но|ны)|надо))?|без)[,\s]*$", re.I)


def arcs_enabled() -> bool:
    return os.getenv("IVI_EMOTION_ARCS", "auto").strip().lower() in {"auto", "on"}


def arc_matches(text: str) -> Iterator[tuple[str, str, re.Match[str]]]:
    quoted = [match.span() for match in _QUOTED.finditer(text)]
    for field, value, pattern in _RULES:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < b and end > a for a, b in quoted) or _NEGATED.search(text[:start]):
                continue
            yield field, value, match


def extract_arc(text: str) -> tuple[str, dict[str, str]]:
    """Recognize the explicit demo requests and keep the rest of the original text."""
    result = text
    requests = {}
    for field, value, match in arc_matches(text):
        start, end = match.span()
        requests[field] = value
        result = result[:start] + " " * (end - start) + result[end:]
    if not requests:
        return text, requests
    return re.sub(r"\s+", " ", result).strip(" ,.!?—-"), requests


def arc_labels(requests: dict[str, str]) -> list[str]:
    labels = {
        ("arc_ending", "bright"): "Светлый финал",
        ("arc_ending", "not_heavy"): "Финал без тяжёлого тона",
        ("arc_opening", "slow_then_gripping"): "Медленное начало с ростом напряжения",
        ("arc_shape", "man_in_hole"): "Форма сюжета · падение и подъём",
    }
    return [labels.get((field, value), "Пожелание к форме сюжета") for field, value in requests.items()]


def requested_arcs(calls) -> dict[str, str]:
    return {field: value for call in calls if call.tool == "tone_profile"
            for field in ARC_FIELDS if (value := getattr(call, field, None))}


@dataclass
class ArcVotes:
    positive: list[str]
    opposite: list[str]
    reasons: dict[str, list[Reason]]
    checked: int

    def trace(self, requests) -> dict:
        return {"requested": requests, "checked": self.checked,
                "matched_uids": self.positive, "opposite_uids": self.opposite}


def arc_votes(index, pool, requests: dict[str, str]) -> ArcVotes:
    scores = defaultdict(int)
    reasons: dict[str, list[Reason]] = defaultdict(list)
    checked = 0
    for uid in pool:
        if not any(index.known(uid, field) for field in requests):
            continue
        checked += 1
        for field, value in requests.items():
            match = index.match(uid, **{field: value})
            if match is None:
                continue
            scores[uid] += match.direction
            if match.direction > 0:
                reasons[uid].append(Reason("arc", match.reason, "subtitles:emotion-arc-v1"))
    positive = sorted((uid for uid, score in scores.items() if score > 0), key=lambda uid: (-scores[uid], uid))
    opposite = sorted((uid for uid, score in scores.items() if score < 0), key=lambda uid: (scores[uid], uid))
    return ArcVotes(positive, opposite, {uid: reasons[uid] for uid in positive}, checked)
