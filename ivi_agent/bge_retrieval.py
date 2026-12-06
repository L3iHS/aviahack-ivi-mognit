"""Turn BGE passage neighbours into source-bound, explicitly semantic suggestions."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from time import perf_counter

from . import lexicon
from .text import stems
from .types import Item, Reason

GROUPS = {
    "synopses": ("card", "description"),
    "episodes": ("season_description", "episode"),
    "subtitles": ("subtitle",),
}
# Compare to the tail of each channel, not to cosine values from other kinds
# of text. A scoped search with fewer than 20 passages lacks that comparison.
POOL = 20
IVI_URL = re.compile(r"https://(?:www\.)?ivi\.ru/watch/([A-Za-z0-9][A-Za-z0-9_-]*)/?")
LOG = logging.getLogger(__name__)


def canonical_series_url(index, uid):
    url = getattr(index, "canonical_urls", {}).get(uid)
    match = IVI_URL.fullmatch(url or "")
    return url if match and not match[1].isdigit() else None


@dataclass(kw_only=True)
class SemanticReason(Reason):
    uid: str
    layer: str
    source_file: str
    match_kind: str = "semantic"
    retrieval: str = "bge-m3"


@dataclass(kw_only=True)
class EpisodeReason(SemanticReason):
    season: str
    episode: str | None
    episode_id: int | None


@dataclass(kw_only=True)
class SubtitleReason(SemanticReason):
    start_ms: int
    end_ms: int
    release: str
    manifest_ref: str
    track_file: str
    sha256: str
    time_label: str = "время в дорожке"


def _excerpt(text: str, words: set[str], limit: int) -> str:
    """Keep the most relevant sentence and as much consecutive context as fits."""
    if len(text) <= limit:
        return text
    keys = {w[:5] for w in words}
    starts = [0, *(m.end() for m in re.finditer(r"[.!?…]\s+", text))]
    ends = [*starts[1:], len(text)]

    def relevance(span):
        begin, end = span
        covered = len(keys.intersection(w[:5] for w in stems(text[begin:end])))
        return covered, covered / max(1, end - begin)

    start, _ = max(zip(starts, ends), key=relevance)
    end = start + limit - 2
    if end < len(text):
        # Avoid cutting through a word in the middle of the visible excerpt.
        end = text.rfind(" ", start, end) if " " in text[start:end] else end
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def _reason(row, item: Item, query_words, collision, canonical_url):
    uid, layer, source = row["uid"], row["layer"], row["source"]
    filename = source.get("file", "")
    text = row["text"].strip()
    if not text:
        return None
    common = dict(uid=uid, layer=layer, source_file=filename)
    if layer == "subtitle":
        start, end = source.get("start_ms"), source.get("end_ms")
        if (item.kind != "movie" or filename != f"subtitles/{item.id}.ru.srt"
                or source.get("source") != "OpenSubtitles"
                or not re.fullmatch(r"subtitles/manifest\.csv#L[1-9]\d*", source.get("manifest", ""))
                or not re.fullmatch(r"[a-f0-9]{64}", source.get("sha256", ""))
                or not all(isinstance(ms, int) and not isinstance(ms, bool) for ms in (start, end))
                or not 0 <= start < end):
            return None
        return SubtitleReason("scene", "Похожая по смыслу реплика. " + _excerpt(text, query_words, 160),
                              "subtitles:OpenSubtitles", None, **common, start_ms=start, end_ms=end,
                              release=source.get("release", ""), manifest_ref=source["manifest"],
                              track_file=filename, sha256=source["sha256"])

    # Index preparation verifies kind, id and title against the source front
    # matter. Check the source path again before binding the passage to a hit.
    if layer == "card":
        if filename != "data/ivi.db":
            return None
        text = item.synopsis.strip()
    else:
        sections = ("episodes", "description") if layer == "season_description" else (
            "episodes" if layer == "episode" else "description",)
        if filename not in {f"data/ivi_scrape/{section}/{item.kind}/{item.id}.md" for section in sections}:
            return None
        text = text.removeprefix(item.title + ". ").strip()
    url = source.get("url")
    match = IVI_URL.fullmatch(url or "")
    if not match or (match[1].isdigit() and int(match[1]) != item.id):
        return None
    if not match[1].isdigit() and canonical_url and url != canonical_url:
        return None
    if collision and match[1].isdigit():
        url = canonical_url
    if layer in GROUPS["episodes"]:
        season, episode = source.get("season"), source.get("episode")
        if item.kind != "series" or not season or (layer == "episode" and not episode):
            return None
        text = text.removeprefix(season + ". ").removeprefix((episode or "") + ". ")
        text = re.sub(r"^\d+\s+мин\b\s*", "", text).strip()
        if not text:
            return None
        return EpisodeReason("episode", "Похожее описание на Иви. " + _excerpt(text, query_words, 320),
                             "ivi:" + layer, url, **common, season=season, episode=episode,
                             episode_id=source.get("episode_id"))
    if not text:
        return None
    return SemanticReason("story", "Похожий сюжет в описании Иви. " + _excerpt(text, query_words, 320),
                          "catalog:synopsis" if layer == "card" else "ivi:description", url, **common)


def retrieve(index, story, eligible, items, movie_ids, *, strict_quote, episode_only=False, topic=None,
             synopsis_only=False, query_vector=None):
    started = perf_counter()
    trace = {"groups": {}, "selected_uids": [], "count": 0}
    words = set(stems(story))
    anchors = {w[:5] for w in words if len(w) >= 4}
    if index is None or strict_quote or (len(words) < 2 and not topic and not (words and synopsis_only)):
        trace["status"] = ("disabled" if index is None else "exact_quote_only" if strict_quote
                           else "short_query" if words else "no_story")
        return [], trace
    layers_by_group = {"episodes": ("episode",)} if episode_only else GROUPS
    query = story
    if synopsis_only:
        layers_by_group = {"synopses": GROUPS["synopses"]}
    if topic:
        layers_by_group = {"synopses": GROUPS["synopses"]}
        query = lexicon.concept_name(topic)
        words.update(lexicon.topic_vocabulary(topic))
    try:
        options = {"query_vector": query_vector} if query_vector is not None and not topic else {}
        groups = index.search_groups(query, groups=layers_by_group, top_k=POOL, allowed_uids=eligible, **options)
    except (OSError, RuntimeError, ValueError):
        LOG.warning("BGE passage search unavailable", exc_info=True)
        trace.update(status="unavailable", ms=round((perf_counter() - started) * 1000, 2))
        return [], trace
    selected = []
    for group, layers in layers_by_group.items():
        rows = [row for row in groups[group] if row["uid"] in eligible and row["layer"] in layers]
        tail = rows[-1]["score"] if len(rows) == POOL else None
        by_uid = {}
        decisions = []
        for row in rows:
            uid, score = row["uid"], row["score"]
            if uid in by_uid:
                continue
            # A nearest neighbour exists for nonsense too. Long prose may
            # qualify without a shared word. Isolated subtitle exclamations
            # need stronger similarity or a distinctive textual anchor.
            gap = score - tail if tail is not None else 0
            strong = score >= (.70 if group == "subtitles" else .62)
            if group == "subtitles":
                passage_words = {w[:5] for w in stems(row["text"]) if len(w) >= 5}
                anchored = bool(passage_words.intersection(anchors))
                supported = strong or (score >= .55 and gap >= .055 and anchored)
            else:
                supported = strong or (score >= .55 and gap >= .05)
            narrow_prose = tail is None and group != "subtitles"
            if not supported and not (narrow_prose or topic):
                continue
            item = items[uid]
            collision = item.kind == "series" and item.id in movie_ids
            canonical = canonical_series_url(index, uid) if collision else getattr(index, "canonical_urls", {}).get(uid)
            reason = _reason(row, item, words, collision, canonical)
            if not reason:
                continue
            if not supported:
                # Corroborate a short topic with distinct terms from the displayed
                # passage. For narrow pools require a majority of query anchors.
                excerpt = reason.text.partition(". ")[2]
                matching = anchors.intersection(w[:5] for w in stems(excerpt))
                if topic:
                    matching = lexicon.topic_vocabulary(topic).intersection(stems(excerpt))
                if len(matching) < max(2, len(anchors) // 2 + 1):
                    continue
            by_uid[uid] = (score, reason)
            decisions.append({"uid": uid, "layer": reason.layer, "passage_id": row.get("id"),
                              "score": round(score, 4), "rule": ("strong" if strong else
                                      "separated" if supported else "topic_text_support" if topic else "narrow_text_support")})
        selected.extend(by_uid.values())
        trace["count"] += len(rows)
        trace["groups"][group] = {"count": len(rows), "candidate_uids": list(dict.fromkeys(r["uid"] for r in rows)),
                                  "pool_tail_score": round(tail, 4) if tail is not None else None,
                                  "accepted_uids": list(by_uid), "accepted": decisions}
    trace.update(status="used", ms=round((perf_counter() - started) * 1000, 2))
    selected.sort(key=lambda hit: -hit[0])
    return selected, trace
