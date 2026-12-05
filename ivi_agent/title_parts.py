"""Verify numbered movie series against cast credits or catalogue descriptions."""
from __future__ import annotations

from collections import defaultdict
from itertools import permutations
import re

from .credits import CreditIndex
from .enrich import parse_title
from .text import normalize
from .types import Item, Reason

# Independent catalogue evidence about the film itself, e.g. «Сиквел хитовой
# сказки». Plot references to the continuation of an event are insufficient.
SEQUEL_DESCRIPTION = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:хитовое|долгожданное)\s+)?(?:сиквел\b|"
    r"продолжение\s+(?:[а-яё-]+\s+){0,3}(?:фильм|боевик|комеди|триллер|фэнтези|франшиз|мелодрам|хит)\w*)|"
    r"\bв\s+продолжении\s+(?:семейного|народного)\s+хита\b|"
    r"(?:^|[.!?]\s+)(?:вторая|третья|четв[её]ртая|пятая)\s+часть\s+"
    r"(?:[а-яё-]+\s+){0,3}(?:серии|киносказки|мелодрамы|комедии|франшизы)\b", re.I,
)
NUMBERED_END = re.compile(r"[\s-](?:\d{1,2}|[ivx]+)$")


def verified_parts(items: list[Item], credits: CreditIndex) -> dict[str, dict[str, Reason]]:
    groups = defaultdict(list)
    for item in items:
        if item.kind != "movie" or not item.country or item.year_from is None:
            continue
        key, number, _ = parse_title(item.title)
        if number and not NUMBERED_END.search(normalize(item.title)):
            continue
        groups[key, item.country].append((number or 1, item))

    related = defaultdict(dict)
    for group in groups.values():
        if len(group) < 2:
            continue
        unique_original = sum(number == 1 for number, item in group) == 1
        for (a, anchor), (b, candidate) in permutations(group, 2):
            if a == b or (a - b) * (anchor.year_from - candidate.year_from) < 0:
                continue
            prefix = f"Другая часть той же серии, что и «{anchor.title}»."
            cast = credits.shared_cast(anchor.uid, candidate.uid)
            if cast:
                names, url = cast
                reason = Reason("franchise", f"{prefix} В обоих фильмах играют {' и '.join(names)}.",
                                "wikidata:P161", url)
            elif unique_original and min(a, b) == 1:
                sequel = anchor if a > b else candidate
                if not SEQUEL_DESCRIPTION.search(sequel.synopsis):
                    continue
                reason = Reason("franchise", f"{prefix} Иви называет «{sequel.title}» продолжением.",
                                "catalog:synopsis", sequel.url)
            else:
                continue
            related[anchor.uid][candidate.uid] = reason
    return dict(related)
