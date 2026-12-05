"""Bounded RouterAI comparison on frozen Russian queries, with replayable caching."""

import argparse
from collections import Counter
import csv
import fcntl
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import time
from urllib.parse import urlencode

import numpy as np

from eval.compare_plot_texts import plain_text
from eval.embedding_probe import HOST, MODEL as QWEN
from eval.index_budget import file_sha256
from ivi_agent.data import DEFAULT_DB, load_catalog
from ivi_agent.scene_search import parse_srt
from ivi_agent.scene_vectors import MODEL as E5, MODEL_REVISION, _encoder, _windows

CASE_PATH = Path("eval/router_pilot_cases.jsonl")
OLD_CASES = Path("eval/mvp_cases.jsonl")
COHERE = "cohere/rerank-5-fast"
PREFIX = "Instruct: Retrieve film descriptions or subtitle passages matching the events described by the viewer.\nQuery: "
FILMS = 48
BATCH = 16
TOP_PER_STREAM = 5


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class Document:
    key: str
    uid: str
    layer: str
    text: str
    source: str
    source_sha256: str
    start_ms: int | None = None
    end_ms: int | None = None


def read_cases():
    return [json.loads(line) for line in CASE_PATH.read_text().splitlines()]


def documents(scene_db):
    old = {
        t["uid"]
        for line in OLD_CASES.read_text().splitlines()
        for t in json.loads(line).get("targets", [])
    }
    with sqlite3.connect(scene_db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        tracks = {
            r[0]: r[1:]
            for r in db.execute(
                "select distinct uid,srt_file,sha256,manifest_ref from scenes"
            )
        }
        build = json.loads(
            db.execute("select value from metadata where key='build'").fetchone()[0]
        )
    manifest = Path("subtitles/manifest.csv")
    if file_sha256(manifest) != build["manifest_sha256"]:
        raise ValueError("Stale scene database")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    eligible = [
        i for i in load_catalog() if i.uid in tracks and i.uid not in old and i.synopsis
    ]
    selected = sorted(eligible, key=lambda i: digest("ivi23-v1:" + i.uid))[:FILMS]
    catalog_hash = file_sha256(Path(DEFAULT_DB))
    docs = []
    for item in selected:
        uid = item.uid
        text = f"{item.title}. {plain_text(item.synopsis)}"
        docs.append(
            Document(
                f"{uid}/plot", uid, "plot", text, "data/ivi.db#" + uid, catalog_hash
            )
        )
        filename, track_hash, ref = tracks[uid]
        path = Path("subtitles") / filename
        row = manifest_rows[int(ref.split("#L")[-1]) - 2]
        if (
            row["ivi_id"] != str(item.id)
            or row["srt_file"] != filename
            or row["status"] != "saved"
            or row["subtitle_source"] != "OpenSubtitles"
            or file_sha256(path) != track_hash
        ):
            raise ValueError(f"Bad track binding for {uid}")
        cues, _ = parse_srt(path.read_text(encoding="utf-8-sig"))
        windows = list(_windows(cues))
        for quartile in (1, 2, 3):
            left, right, text = windows[len(windows) * quartile // 4]
            start, end = cues[left][1], cues[right - 1][2]
            docs.append(
                Document(
                    f"{uid}/{start}",
                    uid,
                    "scene",
                    text,
                    str(path),
                    track_hash,
                    start,
                    end,
                )
            )
    if len(docs) != FILMS * 4 or len({d.key for d in docs}) != len(docs):
        raise ValueError("Incomplete pilot corpus")
    return docs, build


def matches(case, doc):
    if case.get("uid") != doc.uid or case["layer"] != doc.layer:
        return False
    return doc.layer == "plot" or (case["start_ms"], case["end_ms"]) == (
        doc.start_ms,
        doc.end_ms,
    )


def get_key():
    key = os.getenv("ROUTERAI_API_KEY", "").strip()
    if not key and Path(".env").exists():
        with Path(".env").open() as stream:
            for line in stream:
                name, _, value = line.partition("=")
                if name.strip() == "ROUTERAI_API_KEY":
                    key = value.strip().strip("'\042")
                    break
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("No valid ROUTERAI_API_KEY")
    return key


def api_request(path, key, payload=None):
    conn = http.client.HTTPSConnection(HOST, timeout=60)
    start = time.perf_counter()
    try:
        conn.request(
            "GET" if payload is None else "POST",
            "/api/v1/" + path,
            body=json.dumps(payload, ensure_ascii=False).encode()
            if payload is not None
            else None,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"RouterAI {path.split('?')[0]} HTTP {response.status}")
        raw = response.read(12 * 1024 * 1024 + 1)
        if len(raw) > 12 * 1024 * 1024:
            raise ValueError("Oversize API response")
        generation_id = response.getheader("X-Generation-Id")
    finally:
        conn.close()
    return json.loads(raw), time.perf_counter() - start, generation_id


def usage_record(path, key, payload):
    response, seconds, generation_id = api_request(path, key, payload)
    usage = response.get("usage") or {}
    fields = ("prompt_tokens", "input_tokens", "total_tokens", "cost")
    record = {
        "seconds": seconds,
        "model": payload["model"],
        "endpoint": path,
        "usage": {
            k: v for k, v in usage.items() if k in fields and type(v) in (float, int)
        },
    }
    generation_id = generation_id or response.get("id")
    if generation_id:
        try:
            details, _, _ = api_request(
                "generation?" + urlencode({"id": generation_id}), key
            )
            details = details["data"]
            if details.get("model") == payload["model"]:
                record.update(
                    {
                        k: details[k]
                        for k in ("total_cost", "latency_ms")
                        if type(details.get(k)) in (int, float)
                    }
                )
                billed_tokens = (details.get("usage") or {}).get("input_tokens")
                if type(billed_tokens) is int:
                    record["billed_tokens"] = billed_tokens
                provider = details.get("provider")
                if isinstance(provider, str) and key not in provider:
                    record["provider"] = provider
        except (RuntimeError, ValueError, OSError, http.client.HTTPException, KeyError):
            pass
    return response, record


class Cache:
    def __init__(self, path, live):
        self.live = live
        self.writer_lock = None
        if live:
            self.writer_lock = Path(str(path) + ".writer.lock").open("a")
            try:
                fcntl.flock(self.writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.writer_lock.close()
                raise RuntimeError("Another paid run is using this cache") from None
        self.db = sqlite3.connect(path)
        self.db.execute(
            "create table if not exists vectors(key primary key, data blob, request_key text)"
        )
        self.db.execute(
            "create table if not exists requests(key primary key, summary text, result text)"
        )
        self.used = {}

    def close(self):
        self.db.close()
        if self.writer_lock:
            self.writer_lock.close()

    def record(self, key):
        summary, result = self.db.execute(
            "select summary,result from requests where key=?", (key,)
        ).fetchone()
        self.used[key] = json.loads(summary)
        return json.loads(result)

    def store(self, key, summary, result=None):
        self.db.execute(
            "insert into requests values (?,?,?)",
            (key, json.dumps(summary), json.dumps(result)),
        )
        self.used[key] = summary

    def vectors(self, texts, role):
        keys = [digest(QWEN + "\0" + t) for t in texts]
        found, absent = {}, {}
        for k, t in zip(keys, texts, strict=True):
            row = self.db.execute(
                "select data,request_key from vectors where key=?", (k,)
            ).fetchone()
            if row:
                found[k] = np.frombuffer(row[0], dtype="<f4")
                self.record(row[1])
            else:
                absent[k] = t
        for start in range(0, len(absent), BATCH):
            if not self.live:
                raise ValueError("Cache miss. Use --live to authorize a paid pilot")
            batch = list(absent.items())[start : start + BATCH]
            payload = {
                "model": QWEN,
                "input": [t for _, t in batch],
                "encoding_format": "float",
            }
            response, summary = usage_record("embeddings", get_key(), payload)
            rows = sorted(response["data"], key=lambda r: r["index"])
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise ValueError("Incomplete embedding indices")
            matrix = np.asarray([r["embedding"] for r in rows], dtype="<f4")
            norms = np.linalg.norm(matrix, axis=1)
            if (
                matrix.shape != (len(batch), 4096)
                or not np.isfinite(matrix).all()
                or np.any(norms == 0)
            ):
                raise ValueError("Invalid Qwen vectors")
            request_key = digest(QWEN + json.dumps([k for k, _ in batch]))
            with self.db:
                self.store(request_key, {**summary, "items": len(batch), "role": role})
                for (k, _), v in zip(batch, matrix / norms[:, None], strict=True):
                    self.db.execute(
                        "insert into vectors values (?,?,?)",
                        (k, v.tobytes(), request_key),
                    )
                    found[k] = v
            print(
                f"Qwen {role}: {min(start+BATCH,len(absent))}/{len(absent)}", flush=True
            )
        return np.stack([found[k] for k in keys])

    def rerank(self, query, documents):
        payload = {
            "model": COHERE,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }
        key = digest(json.dumps(payload, sort_keys=True, ensure_ascii=False))
        if self.db.execute("select 1 from requests where key=?", (key,)).fetchone():
            return self.record(key)
        if not self.live:
            raise ValueError("Missing rerank request in cache")
        response, summary = usage_record("rerank", get_key(), payload)
        results = response["results"]
        if sorted(row["index"] for row in results) != list(
            range(len(documents))
        ) or not all(math.isfinite(row["relevance_score"]) for row in results):
            raise ValueError("Invalid reranker response")
        order = [
            r["index"] for r in sorted(results, key=lambda r: -r["relevance_score"])
        ]
        with self.db:
            self.store(
                key, {**summary, "role": "rerank", "items": len(documents)}, order
            )
        return order


def freeze(docs, cases):
    for case in cases:
        if sum(matches(case, doc) for doc in docs) != int(case["layer"] != "absent"):
            raise ValueError(f"Invalid target: {case['id']}")
    return digest(
        json.dumps([asdict(doc) for doc in docs], ensure_ascii=False, sort_keys=True)
    )


def lexical_scores(docs, cases):
    from ivi_agent.text import stems

    scores = np.full((len(cases), len(docs)), -np.inf)
    with sqlite3.connect(":memory:") as db:
        db.execute("create virtual table passages using fts5(stems)")
        db.executemany(
            "insert into passages(rowid,stems) values (?,?)",
            ((i + 1, " ".join(stems(d.text))) for i, d in enumerate(docs)),
        )
        for j, case in enumerate(cases):
            expression = " OR ".join(
                '"' + s.replace('"', '""') + '"'
                for s in sorted(set(stems(case["query"])))
            )
            if expression:
                for i, rank in db.execute(
                    "select rowid,bm25(passages) from passages where passages match ?",
                    (expression,),
                ):
                    scores[j, i - 1] = -rank
    return scores


def local_scores(model, docs, cases, query_prefix, passage_prefix):
    from ivi_agent.scene_vectors import MAX_TOKENS

    model.max_seq_length = MAX_TOKENS
    options = dict(batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False)
    texts = [passage_prefix + d.text for d in docs]
    lengths = [
        len(t)
        for t in model.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
    ]
    started = time.perf_counter()
    vectors = model.encode(texts, **options)
    encode_seconds = time.perf_counter() - started
    scores, seconds = [], []
    for case in cases:
        started = time.perf_counter()
        q = model.encode(query_prefix + case["query"], **options)
        scores.append(q @ vectors.T)
        seconds.append(time.perf_counter() - started)
    return np.stack(scores), {
        "dimension": int(vectors.shape[1]),
        "max_tokens": MAX_TOKENS,
        "document_count_truncated": sum(n > MAX_TOKENS for n in lengths),
        "document_seconds": encode_seconds,
        "documents_per_second": len(docs) / encode_seconds,
        "query_seconds": seconds,
        "p50_query_seconds": float(np.percentile(seconds, 50)),
        "p95_query_seconds": float(np.percentile(seconds, 95)),
    }


def streams(scores, docs):
    order = [
        int(i) for i in np.argsort(-scores, kind="stable") if np.isfinite(scores[i])
    ]
    return {
        layer: [i for i in order if docs[i].layer == layer]
        for layer in ("plot", "scene")
    }


def fixed_pool(by_model):
    # Both retrieval channels contribute even when the other already has matches.
    return sorted(
        {
            i
            for model in ("e5", "qwen8")
            for ids in by_model[model].values()
            for i in ids[:TOP_PER_STREAM]
        }
    )


def measure(case, docs, ids):
    displayed = {}
    ground_rank = None
    for j, i in enumerate(ids, 1):
        doc = docs[i]
        displayed.setdefault(doc.uid, doc)
        if ground_rank is None and matches(case, doc):
            ground_rank = j
    uid = case.get("uid")
    title_rank = list(displayed).index(uid) + 1 if uid in displayed else None
    return {
        "uid_rank": title_rank,
        "ground_doc_rank": ground_rank,
        "displayed_ground_for_target": bool(
            title_rank and matches(case, displayed[uid])
        ),
        "top": docs[ids[0]].key if ids else None,
    }


def aggregate(rows):
    answered = len(rows)

    def within(r, key, k):
        return r[key] is not None and r[key] <= k

    urls = [r["uid_rank"] for r in rows if r["uid_rank"]]
    correct_top3 = sum(within(r, "uid_rank", 3) for r in rows)
    grounded_top3 = sum(
        within(r, "uid_rank", 3) and r["displayed_ground_for_target"] for r in rows
    )
    return {
        "n": answered,
        "uid_hit1": sum(within(r, "uid_rank", 1) for r in rows),
        "uid_hit3": correct_top3,
        "uid_recall10": sum(within(r, "uid_rank", 10) for r in rows),
        "uid_mrr": round(sum(1 / r for r in urls) / answered, 4),
        "ground_hit3": sum(within(r, "ground_doc_rank", 3) for r in rows),
        "ground_recall10": sum(within(r, "ground_doc_rank", 10) for r in rows),
        "ground_mrr": round(
            sum(1 / r["ground_doc_rank"] for r in rows if r["ground_doc_rank"])
            / answered,
            4,
        ),
        "displayed_grounded_target_top3": grounded_top3,
        "displayed_ground_accuracy_among_target_top3": round(
            grounded_top3 / correct_top3, 4
        )
        if correct_top3
        else None,
    }


def cloud_stats(records):
    out = {}
    for role in ("document", "query", "rerank"):
        rows = [r for r in records if r["role"] == role]
        times = [r["seconds"] for r in rows]
        costs = [r["total_cost"] for r in rows if r.get("total_cost") is not None]
        tokens = [
            r.get("billed_tokens")
            if r.get("billed_tokens") is not None
            else r["usage"].get("total_tokens")
            for r in rows
        ]
        out[role] = {
            "calls": len(times),
            "items": sum(r["items"] for r in rows),
            "providers": dict(Counter(r.get("provider", "unknown") for r in rows)),
            "measured_seconds": sum(times),
            "p50_seconds": float(np.percentile(times, 50)),
            "p95_seconds": float(np.percentile(times, 95)),
            "items_per_request_second": sum(r["items"] for r in rows) / sum(times),
            "observed_generation_cost": sum(costs) if costs else None,
            "calls_with_cost": len(costs),
            "observed_input_tokens": sum(t for t in tokens if t is not None),
            "calls_with_tokens": sum(t is not None for t in tokens),
        }
    return out


def evaluate(docs, cases, scores, cache):
    results = []
    for j, case in enumerate(cases):
        orders = {name: streams(matrix[j], docs) for name, matrix in scores.items()}
        pool = fixed_pool(orders)
        variants = {}
        for name, channels in orders.items():
            for channel, indices in channels.items():
                variants[name + "/" + channel] = indices
            union = {i for ids in channels.values() for i in ids[:10]}
            variants[name + "/union10"] = sorted(
                union, key=lambda i: (-scores[name][j, i], i)
            )
        for name in ("e5", "qwen8"):
            variants[name + "/fixed"] = sorted(
                pool, key=lambda i: (-scores[name][j, i], i)
            )
        variants["cohere/fixed"] = [
            pool[i] for i in cache.rerank(case["query"], [docs[i].text for i in pool])
        ]
        row = {
            "id": case["id"],
            "layer": case["layer"],
            "uid": case.get("uid"),
            "fixed_pool": [docs[i].key for i in pool],
            "ranks": {name: measure(case, docs, ids) for name, ids in variants.items()},
        }
        results.append(row)
        print(f"Ranked {case['id']}", flush=True)
    stats = {
        layer: {
            name: aggregate([r["ranks"][name] for r in results if r["layer"] == layer])
            for name in results[0]["ranks"]
        }
        for layer in ("plot", "scene")
    }
    return results, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes-db", type=Path, required=True)
    parser.add_argument("--e5", type=Path, required=True)
    parser.add_argument("--local-qwen", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--live", action="store_true", help="authorize missing paid API calls"
    )
    args = parser.parse_args()
    docs, build = documents(args.scenes_db)
    cases = read_cases()
    corpus_hash = freeze(docs, cases)
    if (
        corpus_hash
        != "60528d977f25e3da2bdde2d2696dfa74f7a476fb5c17d4b49d2a47cb67bd47b0"
        or file_sha256(CASE_PATH)
        != "228d3335ead76c741b6d41d1606bb2c3b125730ba2d1c64e0416861115cdefd0"
    ):
        raise ValueError("Input differs from frozen paid pilot")
    cache = Cache(args.cache, args.live)
    scores = {"fts_or": lexical_scores(docs, cases)}
    e5, e5_stats = local_scores(
        _encoder(args.e5, "cpu"), docs, cases, "query: ", "passage: "
    )
    scores["e5"] = e5
    local = {"e5": {**e5_stats, "model": E5, "revision": MODEL_REVISION}}
    if args.local_qwen:
        from eval.compare_local_embeddings import (
            load_qwen,
            QWEN as SMALL_QWEN,
            QWEN_REVISION,
        )

        scores["qwen06"], stats = local_scores(
            load_qwen(args.local_qwen), docs, cases, PREFIX, ""
        )
        local["qwen06"] = {**stats, "model": SMALL_QWEN, "revision": QWEN_REVISION}
    qwen_docs = cache.vectors([d.text for d in docs], "document")
    qwen_queries = np.vstack(
        [cache.vectors([PREFIX + c["query"]], "query") for c in cases]
    )
    scores["qwen8"] = qwen_queries @ qwen_docs.T
    results, stats = evaluate(docs, cases, scores, cache)
    records = list(cache.used.values())
    report = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "input_sha256": corpus_hash,
        "case_sha256": file_sha256(CASE_PATH),
        "scene_source": build,
        "normalization": "dense L2; exact cosine; no similarity threshold",
        "qwen_instruction": PREFIX,
        "qwen_dimension": int(qwen_docs.shape[1]),
        "batch_size": BATCH,
        "candidate_protocol": "Top 10 documents per channel per model for /union10. /fixed uses union of top 5 per channel for E5 and Qwen8, then identical candidates scored independently.",
        "documents": [
            {k: v for k, v in asdict(d).items() if k != "text"}
            | {"text_sha256": digest(d.text)}
            for d in docs
        ],
        "local": local,
        "cloud": cloud_stats(records),
        "requests": records,
        "metrics": stats,
        "cases": results,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    cache.close()


if __name__ == "__main__":
    main()
