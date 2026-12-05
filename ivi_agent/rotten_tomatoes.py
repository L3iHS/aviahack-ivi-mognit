"""Use the catalogue-bound Rotten Tomatoes snapshot for dual-rating requests."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .types import Item, Reason

RATINGS_PATH = Path(__file__).resolve().parents[1] / "data/rotten_tomatoes/ratings.csv"
_BRAND = r"(?:rotten\s+tomatoes|роттен\s+томатос)"
_SOURCE_PREFIX = (r"(?:ориентир\w*\s+на|(?:судя|ориентируясь)\s+по|"
                  r"по(?:\s+(?:оценкам|рейтингу|данным))?|на)")
_SOURCE = re.compile(
    rf"(?:\b{_SOURCE_PREFIX}\s+|(?:^|(?<=[.,;:(]))\s*)[«\"]?{_BRAND}\b[»\"]?", re.I,
)
_EXCLUDED_SOURCE = re.compile(
    rf"\b(?:без(?:\s+(?:оценок|рейтинга|данных)(?:\s+(?:на|по))?)?|"
    rf"не\s+(?:{_SOURCE_PREFIX}|учитыва\w*))\s+[«\"]?{_BRAND}\b", re.I,
)
_CRITICS = r"(?:кино)?критик(?:и|ов|ам|ами)"
_AUDIENCE = r"зрител(?:и|ей|ям|ями)"
_JOIN = r"\s*,?\s+и\s+"
_GROUPS = rf"(?:и\s+)?(?:{_CRITICS}{_JOIN}{_AUDIENCE}|{_AUDIENCE}{_JOIN}{_CRITICS})\b"
_PRAISE = r"(?:хвалят|хвалили|одобряют|одобряли|нравится|нравятся|ставят\s+высокие\s+оценки)"
_INTENSIFIER = r"(?:(?:реально|действительно)\s+)?"
_RELATIVE = rf"(?:котор\w+\s+)?{_INTENSIFIER}"
_QUALITY = re.compile(
    rf"\b{_RELATIVE}(?:{_PRAISE}\s+{_GROUPS}|{_GROUPS}\s+{_PRAISE}\b|"
    rf"(?:с\s+)?высок\w+\s+(?:оценк\w*|рейтинг\w*)\s+(?:от|у)\s+{_GROUPS})", re.I,
)
_NEGATIVE_QUALITY = re.compile(rf"\bне\s+{_INTENSIFIER}{_PRAISE}\b", re.I)
_METER_NAME = r"(?:томатометр\w*|попкорнометр\w*|tomatometer|popcornmeter)"
_THRESHOLD = re.compile(
    rf"\b(?:и\s+)?(?P<meter>{_METER_NAME})\s*(?:от\s+|не\s+(?:ниже|меньше)\s+|минимум\s+|≥\s*)"
    r"(?P<minimum>\d{1,3})(?!\d|[.,]\d)(?:\s*(?:%|процент(?:а|ов)?\b))?", re.I,
)
_UNPARSED_SCORE = re.compile(rf"\b{_METER_NAME}\b|\d\s*(?:%|процент\w*\b)", re.I)


@dataclass(frozen=True)
class DualRatingRequest:
    remaining_query: str
    critic_minimum: int
    audience_minimum: int

    @property
    def label(self) -> str:
        return (f"Rotten Tomatoes · критики от {self.critic_minimum}%, "
                f"зрители от {self.audience_minimum}%")

    def accepts(self, rating: RottenTomatoesRating) -> bool:
        return rating.critic >= self.critic_minimum and rating.audience >= self.audience_minimum


def parse_dual_rating_request(query: str) -> DualRatingRequest | None:
    if _EXCLUDED_SOURCE.search(query) or _NEGATIVE_QUALITY.search(query):
        return None
    thresholds = {}
    for match in _THRESHOLD.finditer(query):
        minimum = int(match["minimum"])
        if minimum > 100:
            return None
        meter = "critics" if match["meter"].lower().startswith(("томатометр", "tomatometer")) else "audience"
        thresholds[meter] = minimum
    text = _THRESHOLD.sub(" ", query)
    text, source = _SOURCE.subn(" ", text)
    text, quality = _QUALITY.subn(" ", text)
    if not (len(thresholds) == 2 or (source and quality)) or _UNPARSED_SCORE.search(text):
        return None
    return DualRatingRequest(text.strip(" ,.!?"), thresholds.get("critics", 95), thresholds.get("audience", 90))


@dataclass(frozen=True)
class RottenTomatoesRating:
    critic: int
    audience: int
    url: str

    def reason(self) -> Reason:
        return Reason("rating", f"Rotten Tomatoes · критики {self.critic}%, зрители {self.audience}%",
                      "rottentomatoes:ratings", self.url)


def load_ratings(items: dict[str, Item], path: Path = RATINGS_PATH) -> dict[str, RottenTomatoesRating]:
    ratings = {}
    try:
        stream = path.open(encoding="utf-8-sig", newline="")
    except OSError:
        return ratings
    with stream:
        for row in csv.DictReader(stream):
            uid = row.get("uid")
            item = items.get(uid)
            if item is None or item.year_from is None:
                continue
            if (row.get("ivi_id"), row.get("kind"), row.get("title"), row.get("year")) != (
                str(item.id), item.kind, item.title, str(item.year_from),
            ):
                continue
            url = row.get("rt_url") or ""
            section = "m" if item.kind == "movie" else "tv"
            if not re.fullmatch(rf"https://www\.rottentomatoes\.com/{section}/[a-z0-9_-]+/?", url):
                continue
            critic, audience = (row.get(field) or "" for field in ("tomatometer", "popcornmeter"))
            if all(re.fullmatch(r"(?:100|[1-9]?[0-9])", value) for value in (critic, audience)):
                ratings[item.uid] = RottenTomatoesRating(int(critic), int(audience), url)
    return ratings
