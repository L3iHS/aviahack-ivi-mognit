"""Small, manually anchored free-text check for the catalogue and scene search.

Use --split dev for development and compare heldout only after fixing the
configuration. The gold is open for discovery: an unlabelled hit is unknown.
Negatives are scoped to this catalogue and, for literal quotes, saved Russian
tracks used by the index. This is a targeted regression set, not a population
sample. No judgement uses the searcher's own query plan, snippets or scoring.
Grounds are a separate check of the explanations the user actually sees.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
from dataclasses import dataclass
import hashlib
from html import unescape
import json
from math import ceil
from pathlib import Path
import platform
import re
import sqlite3
import sys
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from .catalog import load_catalog

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "eval/mvp_cases.jsonl"
DEFAULT_DATA = ROOT / "data"
MANIFEST = ROOT / "subtitles/manifest.csv"
WARMUP = "Помню сцену, где героя случайно заперли в гараже на набережной."
STATIC_FIELDS = {
    "title": ("title", lambda actual, expected: actual.casefold() == expected.casefold()),
    "kind": ("kind", lambda actual, expected: actual == expected),
    "country": ("country", lambda actual, expected: actual == expected),
    "genre": ("labels", lambda actual, expected: expected in actual),
    "category": ("categories_raw", lambda actual, expected: expected in actual),
    "year": ("years", lambda actual, expected: expected in actual),
    "year_max": ("year_from", lambda actual, expected: actual <= expected),
    "age_max": ("age", lambda actual, expected: actual <= expected),
    "rating_min": ("rating", lambda actual, expected: actual >= expected),
}
REQUIRED_FIELDS = STATIC_FIELDS.keys() | {"actor", "runtime_max", "literal_quote"}


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def contains(text, phrase):
    return f" {words(phrase)} " in f" {words(text)} "


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def milliseconds(timestamp):
    hours, minutes, seconds, millisecond = map(int, re.split("[:,.]", timestamp))
    return (((hours * 60) + minutes) * 60 + seconds) * 1000 + millisecond


@dataclass(frozen=True)
class Track:
    uid: str
    filename: str
    manifest_ref: str
    release: str
    source_url: str


@dataclass(frozen=True)
class Cue:
    id: str
    start_ms: int
    end_ms: int
    text: str


class Evidence:
    """Verify mandatory conditions using catalogue fields and saved source rows."""

    def __init__(self, data):
        self.catalogue = load_catalog(str(data / "ivi.db"))
        self.credits = {}
        self.cast = {}
        for file in ("credits.ivi.jsonl", "cast.wikidata.jsonl"):
            for row in lines(data / file):
                uid = row["uid"]
                item = self.catalogue.get(uid)
                if item is None or row["year"] != item.year_from or row["title"] != item.title:
                    continue
                names = self.cast.setdefault(uid, set())
                for person in row["cast"]:
                    names.update(words(person[key]) for key in ("name", "name_en", "name_ru") if person.get(key))
                if file == "credits.ivi.jsonl":
                    self.credits[uid] = row
        self.story_facts = {(row["uid"], row["source"]): row for row in lines(data / "story_facts.jsonl")}
        with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
            # #L is the 1-based CSV record number (header included), not a physical
            # line number: quoted CSV fields can themselves contain newlines.
            self.tracks = {
                f"m:{row['ivi_id']}": Track(
                    f"m:{row['ivi_id']}", row["srt_file"], f"subtitles/manifest.csv#L{number}", row["release"], row["source_url"]
                )
                for number, row in enumerate(csv.DictReader(stream), 2)
                if row["status"] == "saved" and row["subtitle_source"] == "OpenSubtitles"
            }
        self.cues = {}
        self.track_text = {}

    def track_cues(self, uid):
        if uid not in self.cues:
            track = self.tracks[uid]
            source = (MANIFEST.parent / track.filename).read_text(encoding="utf-8-sig")
            self.cues[uid] = [
                Cue(cue_id, milliseconds(start), milliseconds(end), unescape(re.sub(r"<[^>]*>", "", text)))
                for cue_id, start, end, text in re.findall(
                    r"(?m)^(\d+)\s*\n(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)[^\n]*\n"
                    r"(.*?)(?=\n\s*\n|\Z)", source, re.S
                )
            ]
        return self.cues[uid]

    def quote_in_track(self, uid, quote):
        if uid not in self.tracks or not (MANIFEST.parent / self.tracks[uid].filename).exists():
            return None
        if uid not in self.track_text:
            self.track_text[uid] = f" {words(' '.join(cue.text for cue in self.track_cues(uid)))} "
        return f" {words(quote)} " in self.track_text[uid]

    def conditions(self, uid, requirements):
        item = self.catalogue.get(uid)
        if item is None:
            return {"catalogue": "violated"}

        outcome = {}
        for field, expectation in requirements.items():
            if field == "runtime_max":
                minutes = self.credits.get(uid, {}).get("runtime_minutes")
                satisfied = minutes <= expectation if minutes is not None else None
            elif field == "actor":
                satisfied = True if words(expectation) in self.cast.get(uid, ()) else None
            elif field == "literal_quote":
                satisfied = self.quote_in_track(uid, expectation)
            else:
                attribute, check = STATIC_FIELDS[field]
                actual = getattr(item, attribute)
                satisfied = check(actual, expectation) if actual is not None and actual != () else None
            outcome[field] = {True: "pass", False: "violated", None: "unverified"}[satisfied]
        return outcome

    def audit_labels(self, cases):
        for case in cases:
            for target in case["targets"]:
                uid = target["uid"]
                assert self.catalogue[uid].title == target["title"], (case["id"], target)
                assert all(value == "pass" for value in self.conditions(uid, case["required"]).values()), (
                    case["id"], target["uid"], self.conditions(uid, case["required"])
                )
                for ground in target["grounds"]:
                    source = ground["source"]
                    assert (source in {"catalog:synopsis", "catalog:title", "ivi:cast"}
                            or (uid, source) in self.story_facts
                            or source == "subtitles:OpenSubtitles" and "manifest_ref" in ground), (case["id"], ground)
                    if ground["source"] == "catalog:synopsis":
                        text = self.catalogue[uid].synopsis
                        assert all(contains(text, phrase) for phrase in ground["text_all"]), (case["id"], ground)
                    if fact := self.story_facts.get((uid, ground["source"])):
                        assert all(contains(fact["text"], phrase) for phrase in ground["text_all"]), (
                            case["id"], ground
                        )
                    if "manifest_ref" not in ground:
                        continue
                    track = self.tracks[uid]
                    manifest_refs = {ref for ref in target["refs"] if ref.startswith("subtitles/manifest.csv#")}
                    assert manifest_refs == {track.manifest_ref} and ground["srt_ref"] in target["refs"], (case["id"], target)
                    name, cue_ids = ground["srt_ref"].split("#cue=")
                    assert track.manifest_ref == ground["manifest_ref"], (case["id"], ground)
                    assert name == f"subtitles/{track.filename}", (case["id"], ground)
                    cues = [cue for cue in self.track_cues(uid) if cue.id in cue_ids.split(",")]
                    assert len(cues) == len(cue_ids.split(",")), (case["id"], ground)
                    assert min(cue.start_ms for cue in cues) == ground["start_ms"], (case["id"], ground)
                    assert max(cue.end_ms for cue in cues) == ground["end_ms"], (case["id"], ground)
                    text = " ".join(cue.text for cue in cues)
                    assert all(contains(text, phrase) for phrase in ground["text_all"]), (case["id"], ground)
            if case["kind"] == "negative":
                requirements = dict(case["required"])
                quote = requirements.pop("literal_quote", None)
                for uid in self.catalogue:
                    if not all(value == "pass" for value in self.conditions(uid, requirements).values()):
                        continue
                    assert quote and not self.quote_in_track(uid, quote), (case["id"], uid)

    def supports(self, uid, reason, ground):
        if reason.get("source") != ground["source"] or reason.get("kind") == "caveat":
            return False
        if not isinstance(reason.get("text"), str) or not all(contains(reason["text"], phrase) for phrase in ground.get("text_all", ())):
            return False
        text = reason.get("text", "")
        item = self.catalogue.get(uid)
        if not item or not isinstance(text, str) or not words(text):
            return False
        source = ground["source"]
        if source == "catalog:synopsis":
            if reason.get("url") not in (None, f"https://www.ivi.ru/watch/{item.id}"):
                return False
            prefix = "Похожее описание в каталоге. "
            if text.startswith(prefix):
                return contains(item.synopsis or "", text[len(prefix):])
            if text.startswith("в описании: "):
                quoted = re.findall(r"«([^»]+)»", text)
                return bool(quoted) and text == "в описании: " + ", ".join(f"«{q}»" for q in quoted) and all(contains(item.synopsis or "", q) for q in quoted)
            return contains(item.synopsis or "", text)
        if source == "catalog:title":
            return (reason.get("kind") == "title" and words(text) == "совпадает название"
                    and reason.get("url") in (None, f"https://www.ivi.ru/watch/{item.id}"))
        if source == "ivi:cast":
            credit = self.credits.get(uid, {})
            return (reason.get("kind") == "actor" and bool(credit.get("credits_url"))
                    and reason.get("url") == credit["credits_url"]
                    and any(words(text) == words("В ролях — " + person.get("name", ""))
                            for person in credit.get("cast", [])))
        if fact := self.story_facts.get((uid, source)):
            return bool(fact.get("url")) and reason.get("url") == fact["url"] and words(text) == words(fact["text"])
        if "manifest_ref" not in ground:
            return False

        start = reason.get("start_ms")
        end = reason.get("end_ms")
        track = self.tracks.get(uid)
        valid = (
            track is not None
            and reason.get("kind") == "scene"
            and reason.get("manifest_ref") == ground["manifest_ref"] == track.manifest_ref
            and reason.get("release") == track.release
            and reason.get("url") in (None, track.source_url)
            and reason.get("time_label") == "время в дорожке"
            and isinstance(start, int) and not isinstance(start, bool)
            and isinstance(end, int) and not isinstance(end, bool)
            and 0 <= start < end
            and start < ground["end_ms"] and end > ground["start_ms"]
        )
        if not valid:
            return False
        source_text = " ".join(c.text for c in self.track_cues(uid) if c.start_ms >= start and c.end_ms <= end)
        return contains(source_text, text)


def run_case(search, case, evidence, k, repeats):
    times, server_times = [], []
    for _ in range(repeats):
        start = perf_counter()
        response = search(case["query"], k)
        times.append(round((perf_counter() - start) * 1000, 3))
        if response.get("took_ms") is not None:
            server_times.append(response["took_ms"])
        if response.get("stub") or response["status"] not in {"ok", "no_results", "needs_clarification"}:
            raise RuntimeError(f"Bad response for {case['id']}: {response['status']}")
        uids = [hit["item"]["uid"] for hit in response["hits"]]
        if len(uids) != len(set(uids)):
            raise ValueError(f"Duplicate UID in response for {case['id']}")
    targets = {target["uid"]: target for target in case["targets"]}
    shown = []
    for rank, hit in enumerate(response["hits"], 1):
        uid = hit["item"]["uid"]
        target = targets.get(uid)
        conditions = evidence.conditions(uid, case["required"])
        reasons = hit["reasons"]
        support = next((
            reason for reason in reasons for ground in target["grounds"]
            if evidence.supports(uid, reason, ground)
        ), None) if target else None
        row = {
            "uid": uid,
            "rank": rank,
            "title": hit["item"]["title"],
            "required": conditions,
            "labelled": target is not None,
            "grounded": support is not None,
        }
        if support:
            row["matched_ground"] = support
        shown.append(row)
    eligible = [
        hit for hit in shown[:3] if hit["labelled"] and all(v == "pass" for v in hit["required"].values())
    ]
    trace = response.get("trace", {})
    return {
        "id": case["id"],
        "split": case["split"],
        "kind": case["kind"],
        "status": response["status"],
        "total": response.get("total", len(shown)),
        "latency_ms": times,
        "server_ms": server_times,
        "known_rank": next((row["rank"] for row in shown if row["labelled"]), None),
        "eligible_hit_at_3": bool(eligible) if targets else None,
        "grounded_hit_at_3": any(row["grounded"] for row in eligible) if targets else None,
        "false_show": bool(shown) if case["kind"] == "negative" else None,
        "unexpected_clarification": response["status"] == "needs_clarification",
        "trace": {
            key: value for key, value in trace.items()
            if key in {"indexes", "why_empty", "strategy", "scene_vector_search"}
        },
        "shown": shown,
    }


def fraction(numerator, denominator):
    return {
        "count": numerator,
        "total": denominator,
        "rate": round(numerator / denominator, 4) if denominator else None,
    }


def group_metrics(rows, kind, key):
    group = [row for row in rows if row["kind"] == kind]
    return fraction(sum(bool(row[key]) for row in group), len(group))


def p95(values):
    return sorted(values)[ceil(len(values) * 0.95) - 1] if values else None


def summary(rows):
    checked_hits = [hit for row in rows for hit in row["shown"] if hit["required"]]
    outcomes = Counter(value for hit in checked_hits for value in hit["required"].values())
    negatives = [row for row in rows if row["kind"] == "negative"]
    return {
        "queries": len(rows),
        "identification_hit_at_3": group_metrics(rows, "identification", "eligible_hit_at_3"),
        "identification_grounded_hit_at_3": group_metrics(rows, "identification", "grounded_hit_at_3"),
        "discovery_known_hit_at_3": group_metrics(rows, "discovery", "eligible_hit_at_3"),
        "discovery_known_grounded_hit_at_3": group_metrics(rows, "discovery", "grounded_hit_at_3"),
        "direct_control_hit_at_3": group_metrics(rows, "control", "eligible_hit_at_3"),
        "shown_cards": sum(len(row["shown"]) for row in rows),
        "required_pass_all": fraction(
            sum(all(v == "pass" for v in hit["required"].values()) for hit in checked_hits), len(checked_hits)
        ),
        "condition_checks": {key: outcomes[key] for key in ("pass", "violated", "unverified")},
        "negative_false_show": fraction(sum(row["false_show"] for row in negatives), len(negatives)),
        "negative_false_cards": sum(len(row["shown"]) for row in negatives),
        "negative_empty": fraction(sum(row["status"] == "no_results" for row in negatives), len(negatives)),
        "unexpected_clarifications": sum(row["unexpected_clarification"] for row in rows),
        "p95_ms": p95([time for row in rows for time in row["latency_ms"]]),
        "server_p95_ms": p95([time for row in rows for time in row["server_ms"]]),
    }


def health_http(url, timeout):
    parts = urlsplit(url)
    health_url = urlunsplit((parts.scheme, parts.netloc, "/api/health", "", ""))
    try:
        with urlopen(Request(health_url, headers={"Accept": "application/json"}), timeout=timeout) as response:
            return {"status": "observed", "health": json.load(response), "manifest_verified": False}
    except (OSError, ValueError) as error:
        return {"status": "unavailable", "error": type(error).__name__, "manifest_verified": False}


def check_runtime_manifest(runtime, data):
    health = runtime.get("health", {})
    deployment = health.get("deployment")
    if not isinstance(deployment, dict) or health.get("snapshot_id") is None:
        return
    unsigned = {key: value for key, value in deployment.items() if key != "snapshot_id"}
    digest = hashlib.sha256(json.dumps(unsigned, sort_keys=True, ensure_ascii=False,
                                       separators=(",", ":")).encode()).hexdigest()
    if digest != health["snapshot_id"] or deployment.get("snapshot_id") != digest:
        raise RuntimeError("Invalid server deployment manifest digest")
    artifacts = deployment.get("artifacts", {})
    files = {"catalog": data / "ivi.db", "credits_ivi": data / "credits.ivi.jsonl",
             "cast_wikidata": data / "cast.wikidata.jsonl", "story_facts": data / "story_facts.jsonl",
             "subtitle_manifest": MANIFEST}
    matches = {name: artifacts.get(name, {}).get("sha256") == sha256(path) for name, path in files.items()}
    runtime["manifest_digest_matches"] = True
    runtime["judge_artifacts_match"] = matches
    if not all(matches.values()):
        raise RuntimeError("Server-reported artifacts differ from judge snapshot: " +
                           ", ".join(name for name, matches_file in matches.items() if not matches_file))


def search_http(url, timeout, runtime=None):
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/api/search"):
        endpoint += "/api/search"
    runtime = runtime if runtime is not None else {}
    health = runtime.get("health", {})
    snapshot_id = health.get("snapshot_id")
    deployment = health.get("deployment")
    if snapshot_id is not None:
        if (not isinstance(snapshot_id, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot_id)
                or not isinstance(deployment, dict) or deployment.get("snapshot_id") != snapshot_id):
            raise RuntimeError("Invalid server snapshot identity")
    runtime["snapshot_binding"] = "unavailable"

    def search(query, k):
        body = {
            "query": query, "k": k, "conversation_id": uuid4().hex,
        }
        if snapshot_id:
            body["snapshot_id"] = snapshot_id
        request = Request(endpoint, json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        if snapshot_id:
            if result.get("snapshot_id") != snapshot_id:
                raise RuntimeError("Search response does not match server snapshot")
            runtime["snapshot_binding"] = "server_reported_match"
        return result

    return search


def search_local(args):
    if args.agent_root:
        sys.path.insert(0, str(args.agent_root.resolve()))
    from ivi_agent.agent import Agent
    from ivi_agent.server import serialize_response
    from ivi_agent.session_search import SessionSearch

    optional = {
        key: getattr(args, key)
        for key in ("scene_vectors", "scene_model", "plot_vectors")
        if getattr(args, key) is not None
    }
    worker = SessionSearch(Agent(db_path=str(args.data / "ivi.db")), args.scenes, **optional)

    def search(query, k):
        result = worker.search(query)
        response = result.response
        total = len(response.hits)
        response.hits = response.hits[:k]
        return {**serialize_response(response), "status": result.status, "total": total}

    return worker, search


def source_metadata(scenes):
    with closing(sqlite3.connect(f"{scenes.resolve().as_uri()}?mode=ro", uri=True)) as db:
        return json.loads(db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scenes", type=Path, help="Local FTS5 SQLite index")
    mode.add_argument("--url", help="Server base URL or full dialog endpoint")
    parser.add_argument("--agent-root", type=Path, help="Local source snapshot for SessionSearch")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Fixed catalogue/credit judging snapshot")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--split", choices=("all", "dev", "heldout"), default="all")
    parser.add_argument("--scene-vectors", type=Path)
    parser.add_argument("--scene-model", type=Path)
    parser.add_argument("--plot-vectors", type=Path)
    parser.add_argument("--revision", help="Code revision or descriptive configuration identifier")
    parser.add_argument("--k", type=int, default=10, help="Number of visible cards to audit")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 3 <= args.k <= 50 or args.repeats < 1:
        parser.error("--k must be 3–50 and --repeats must be at least one")
    if args.scenes and not args.scenes.is_file():
        parser.error(f"Scene index does not exist: {args.scenes}")
    if args.url and any((args.agent_root, args.scene_vectors, args.scene_model, args.plot_vectors)):
        parser.error("Configure vector indexes on the server when using --url")
    cases = [case for case in lines(args.cases) if args.split in {"all", case["split"]}]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        parser.error("Selected cases must have distinct IDs")
    for case in cases:
        unknown = case["required"].keys() - REQUIRED_FIELDS
        if unknown:
            parser.error(f"Unknown required conditions in {case['id']}: {sorted(unknown)}")
    evidence = Evidence(args.data)
    evidence.audit_labels(cases)
    worker = None
    runtime_snapshot = health_http(args.url, args.timeout) if args.url else None
    if runtime_snapshot:
        check_runtime_manifest(runtime_snapshot, args.data)
    try:
        if args.url:
            search = search_http(args.url, args.timeout, runtime_snapshot)
        else:
            worker, search = search_local(args)
        search(WARMUP, args.k)
        rows = [run_case(search, case, evidence, args.k, args.repeats) for case in cases]
    finally:
        if worker:
            worker.close()
    split_names = sorted({case["split"] for case in cases})
    data_files = ("ivi.db", "credits.ivi.jsonl", "cast.wikidata.jsonl", "story_facts.jsonl")
    data_versions = {file: sha256(args.data / file) for file in data_files}
    report = {
        "protocol": "mvp-free-text-v2-strict-grounding",
        "revision": args.revision,
        "transport": "HTTP dialog" if args.url else "SessionSearch in process",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "k": args.k,
        "repeats": args.repeats,
        "warmup_queries_excluded": 1,
        "warmup_query": WARMUP,
        "latency_definition": "Wall-clock warm request, nearest-rank p95. Excludes startup and judging.",
        "cases_sha256": sha256(args.cases),
        "manifest_sha256": sha256(MANIFEST),
        "judge_data_sha256": data_versions,
        "runtime_snapshot": runtime_snapshot,
        "scene_corpus": source_metadata(args.scenes) if args.scenes else None,
        "vector_configuration": {
            name: {"file": path.name, "sha256": sha256(path)}
            for name in ("scene_vectors", "plot_vectors")
            if (path := getattr(args, name)) is not None
        },
        "scene_model": args.scene_model.name if args.scene_model else None,
        "metrics": {split: summary([row for row in rows if row["split"] == split]) for split in split_names},
        "cases": rows,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
