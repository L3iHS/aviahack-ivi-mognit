"""Build and query a local dense BAAI/bge-m3 corpus (SQLite, resumable).

Run prepare, benchmark, encode, then search via python -m eval.bge_index.
Use --help for options. The encoder reads the pinned Hugging Face snapshot
locally. Required files are pytorch_model.bin, config.json, tokenizer.json,
tokenizer_config.json and special_tokens_map.json. Dependencies: torch,
transformers, numpy, PyYAML. No corpus text is sent to any service.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import re
import sqlite3
from threading import Lock
import time

import numpy as np

from eval.index_budget import META, clean, file_sha256
from ivi_agent.data import load_catalog
from ivi_agent.scene_search import SRT_PARSER_VERSION, parse_srt
from ivi_agent.scene_vectors import _windows

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
WEIGHTS_SHA = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
TOKENIZER_SHA = "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
MODEL = "BAAI/bge-m3"
DEFAULT = Path("build/bge-m3")
SCHEMA = 1
DIM = 1024
EMPTY_DESCRIPTION = "(empty)"


def compact(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Document:
    uid: str
    layer: str
    text: str
    source: dict


def sections(body, level):
    parts = re.split(r"(?m)^" + "#" * level + r" ([^\n]+)\n", body)
    return zip(parts[1::2], parts[2::2])


def fields(values):
    return ". ".join(
        f"{key}: {value}"
        for key, value in values.items()
        if value is not None and value != "" and value != []
    )


def scrape_documents(item, layer, source, meta, body):
    def doc(kind, text, **extra):
        return Document(item.uid, kind, clean(item.title + ". " + text), {**source, **extra})

    if layer == "meta":
        values = {k: meta[k] for k in (*META, "artists") if k in meta and "rating" not in k}
        yield doc("metadata", fields(values))
    elif layer == "description":
        for heading, content in sections(body, 2):
            if heading == "seasons_description":
                for season, prose in sections(content, 3):
                    if clean(prose) not in {"", EMPTY_DESCRIPTION}:
                        yield doc("season_description", season + ". " + prose, season=season)
            else:
                description = clean(content)
                if (description not in {"", EMPTY_DESCRIPTION}
                        and (heading != "synopsis" or description != clean(item.synopsis))):
                    yield doc("description", content, section=heading)
    elif layer == "episodes":
        for season, content in sections(body, 2):
            intro = re.split(r"(?m)^### ", content, maxsplit=1)[0].strip()
            if clean(intro) not in {"", EMPTY_DESCRIPTION}:
                yield doc("season_description", season + ". " + intro, season=season)
            for episode, info in sections(content, 3):
                match = re.search(r"(?m)^- id эпизода на Иви: (\d+)(?:, ([^\n]*))?$", info)
                extra = {"season": season, "episode": episode}
                if match:
                    extra["episode_id"] = int(match[1])
                    info = info[: match.start()] + (match[2] or "") + info[match.end() :]
                yield doc("episode", season + ". " + episode + ". " + info, **extra)
    elif layer == "cast":
        for role, table in sections(re.sub(r"(?m)^### ", "## ", body), 2):
            people = []
            for line in table.splitlines():
                if line.startswith("| ") and not line.startswith("| Имя"):
                    people.append(" / ".join(x.strip() for x in line.strip("|").split("|")[:2] if x.strip()))
            if people:
                yield doc("people", role + ": " + ", ".join(people), role=role)
    else:
        text = re.sub(r"; id персон на Иви:.*", "", body)
        yield doc("awards", re.sub(r"(?m)^#+\s*", "", text))


def track_cues(raw, *, parser=SRT_PARSER_VERSION):
    if parser == SRT_PARSER_VERSION:
        return parse_srt(raw.decode("utf-8-sig"))
    if parser is not None:
        raise ValueError(f"Unknown subtitle parser version: {parser}")
    # Reproduce the cue positions stored in BGE snapshots built before versioning.
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    cues, invalid = parse_srt(text, legacy_separators=True)
    if any("-->" in cue[3] for cue in cues):
        # A few SRTs omit the blank separator before a numbered cue.
        text = re.sub(r"(?m)^(?=[ \t]*\d+[ \t]*\n[ \t]*\d+:\d{2}:\d{2}[,.]\d{3}\s*-->)", "\n", text)
        cues, invalid = parse_srt(text, legacy_separators=True)
        if any("-->" in cue[3] for cue in cues):
            raise ValueError("Unrecovered nested SRT timing line")
    return cues, invalid


def card_document(item):
    """The catalog representation shared by the index builder and the deployment check."""
    text = fields(
        {
            "Тип": item.kind,
            "Годы": item.year_from,
            "По": item.year_to,
            "Жанры": ", ".join(item.genres),
            "Метки": ", ".join(item.tags),
            "Категории": ", ".join(item.categories),
            "Страна": item.country,
            "Возраст": item.age,
        }
    )
    return Document(
        item.uid,
        "card",
        clean(f"{item.title}. {text}. {item.synopsis}"),
        {"file": "data/ivi.db", "url": item.url},
    )


def documents(root, counts):
    import yaml

    items = {x.uid: x for x in load_catalog(str(root / "data/ivi.db"))}
    for item in items.values():
        yield card_document(item)
    seasons = {}
    for layer in ("meta", "description", "cast", "awards", "episodes"):
        for path in sorted((root / "data/ivi_scrape" / layer).rglob("*.md")):
            header, body = path.read_text().removeprefix("---\n").split("\n---\n", 1)
            meta = yaml.load(header, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            uid = {"movie": "m:", "series": "c:"}[meta["kind"]] + str(meta["id"])
            item = items.get(uid)
            if (
                not item
                or item.kind != path.parent.name
                or str(item.id) != path.stem
                or item.title != meta["title"]
            ):
                counts["unbound_scrape_" + layer] += 1
                continue
            source = {"file": path.relative_to(root).as_posix(), "url": meta.get("source_url", item.url)}
            for doc in scrape_documents(item, layer, source, meta, body):
                if doc.layer != "season_description":
                    yield doc
                    continue
                key = (doc.uid, doc.source["season"], doc.text)
                if key in seasons:
                    seasons[key].source.setdefault("also_in", []).append(doc.source)
                    counts["duplicate_season_sources"] += 1
                else:
                    seasons[key] = doc
    yield from seasons.values()
    filename = "data/ivi_original_titles.csv"
    with (root / filename).open(newline="") as stream:
        for row in csv.DictReader(stream):
            item = items.get(row["uid"])
            if not item or item.title != row["title"]:
                counts["unbound_original_title"] += 1
                continue
            if row["original_title"]:
                yield Document(
                    item.uid,
                    "original_title",
                    clean(item.title + ". Оригинальное название: " + row["original_title"]),
                    {"file": filename, "url": row["source_url"]},
                )
    for name in (
        "cast.wikidata",
        "credits.ivi",
        "story_facts",
        "enriched",
        "mood_profiles",
        "film_tone_profiles",
    ):
        file = "data/" + name + ".jsonl"
        with (root / file).open() as stream:
            for line in stream:
                row = json.loads(line)
                item = items.get(row["uid"])
                if not item or row.get("title", item.title) != item.title:
                    counts["unbound_" + name] += 1
                    continue
                source = {
                    "file": file,
                    "url": row.get("url") or row.get("source_url") or row.get("credits_url") or item.url,
                }
                if name in ("cast.wikidata", "credits.ivi"):
                    values = {}
                    for key, label in (("cast", "Актёры"), ("dub_cast", "Дубляж")):
                        values[label] = ", ".join(
                            " / ".join(
                                dict.fromkeys(
                                    filter(None, (p.get("name") or p.get("name_ru"), p.get("name_en")))
                                )
                            )
                            for p in row.get(key, [])
                        )
                    values["Длительность, мин"] = row.get("runtime_minutes")
                    text = fields(values)
                elif name == "story_facts":
                    text = row["text"]
                elif name == "enriched":
                    extras = row.get("extras", {})
                    text = (
                        "Вычисленные признаки. "
                        + fields(
                            {
                                k: extras.get(k)
                                for k in (
                                    "audience",
                                    "decade",
                                    "era",
                                    "flags",
                                    "format",
                                    "mood",
                                    "franchise_key",
                                    "sequel_number",
                                    "related",
                                )
                            }
                        )
                        + ". "
                        + fields(row.get("concepts", {}))
                    )
                elif name == "mood_profiles":
                    sub = row.get("subtitle") or {}
                    text = (
                        "Вычисленный тон. "
                        + fields({k: row.get(k) for k in ("tones", "concepts")})
                        + ". "
                        + fields({k: sub.get(k) for k in ("tones", "signals", "bins")})
                    )
                else:
                    axes = row["catalog"]["axes"]
                    text = "Вычисленный тон каталога. " + fields({k: v["score"] for k, v in axes.items()})
                    sub = row.get("subtitle") or {}
                    for section, analysis in {"whole": sub, **sub.get("parts", {})}.items():
                        scores = fields({k: v["score"] for k, v in analysis.get("axes", {}).items()})
                        if scores:
                            text += f". Субтитры, {section}: {scores}"
                    if sub:
                        source["track"] = sub["file"]
                        source["sha256"] = sub["sha256"]
                if text:
                    yield Document(item.uid, name, clean(item.title + ". " + text), source)
    manifest = "subtitles/manifest.csv"
    seen = set()
    with (root / manifest).open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            if row["status"] != "saved":
                continue
            if row["subtitle_source"] != "OpenSubtitles":
                counts["excluded_track_source"] += 1
                continue
            uid = "m:" + row["ivi_id"]
            filename = row["srt_file"]
            if (
                uid in seen
                or uid not in items
                or filename != row["ivi_id"] + ".ru.srt"
                or row["title"] != items[uid].title
            ):
                raise ValueError(f"Invalid track binding {uid} on line {i}")
            seen.add(uid)
            raw = (root / "subtitles" / filename).read_bytes()
            cues, invalid = track_cues(raw)
            counts["invalid_cues"] += invalid
            counts["valid_cues"] += len(cues)
            counts["tracks"] += bool(cues)
            source = {
                "file": "subtitles/" + filename,
                "source": "OpenSubtitles",
                "manifest": f"{manifest}#L{i}",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "release": row["release"],
            }
            for left, right, text in _windows(cues):
                yield Document(
                    uid,
                    "subtitle",
                    text,
                    {
                        **source,
                        "first_cue": left,
                        "end_cue_exclusive": right,
                        "start_ms": cues[left][1],
                        "end_ms": max(c[2] for c in cues[left:right]),
                    },
                )


def tokenizer_at(path):
    from transformers import AutoTokenizer

    hashes = {
        "tokenizer.json": TOKENIZER_SHA,
        "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
        "tokenizer_config.json": "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
    }
    if any(file_sha256(path / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Unexpected BGE tokenizer")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def store_ratings(db, root):
    """Preserve numeric ranker inputs and provenance without generating rating-only vectors."""
    db.execute("""CREATE TABLE ratings (uid TEXT, provider TEXT, rating REAL, votes INTEGER,
               tomatometer INTEGER, popcornmeter INTEGER, source TEXT NOT NULL, PRIMARY KEY(uid,provider))""")
    titles = {item.uid: item.title for item in load_catalog(str(root / "data/ivi.db"))}
    for path, provider in (("data/ivi_rating_votes.csv", "ivi"), ("data/rotten_tomatoes/ratings.csv", "rt")):
        with (root / path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                if titles.get(row["uid"]) != row["title"]:
                    raise ValueError(f"Unbound rating in {path} for {row['uid']}")
                source = {"file": path, "url": row.get("source_url") or row["rt_url"]}
                if row.get("fetched_at"):
                    source["fetched_at"] = row["fetched_at"]
                db.execute(
                    "INSERT INTO ratings VALUES (?,?,?,?,?,?,?)",
                    (
                        row["uid"],
                        provider,
                        row.get("ivi_rating_10"),
                        row.get("ivi_rating_10_count"),
                        row.get("tomatometer") or None,
                        row.get("popcornmeter") or None,
                        compact(source),
                    ),
                )


def prepare(args):
    tokenizer = tokenizer_at(args.model)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    counts = Counter()
    digest = hashlib.sha256()
    try:
        # A single transaction publishes the complete snapshot or rolls everything back.
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("""CREATE TABLE docs (id TEXT PRIMARY KEY, uid TEXT NOT NULL, layer TEXT NOT NULL,
                   text TEXT NOT NULL, source TEXT NOT NULL, tokens BLOB NOT NULL, n INTEGER NOT NULL,
                   vector BLOB CHECK(vector IS NULL OR length(vector)=2048))""")
        db.execute("CREATE INDEX pending ON docs(n,id) WHERE vector IS NULL")
        started = time.monotonic()
        for batch in itertools.batched(documents(args.root, counts), 128):
            texts = [doc.text for doc in batch]
            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                return_attention_mask=False,
                return_offsets_mapping=True,
                verbose=False,
            )
            for doc, ids, offsets in zip(batch, encoded["input_ids"], encoded["offset_mapping"]):
                # Balanced pieces keep the last embedding from being only punctuation or one word.
                capacity = args.max_tokens - 2
                chunks = max(1, (len(ids) + capacity - 1) // capacity)
                size = max(1, (len(ids) + chunks - 1) // chunks)
                for start in range(0, len(ids), size):
                    end = min(start + size, len(ids))
                    encoded_ids = [tokenizer.cls_token_id, *ids[start:end], tokenizer.sep_token_id]
                    input_bytes = np.asarray(encoded_ids, dtype="<i4").tobytes()
                    text = doc.text[offsets[start][0] : offsets[end - 1][1]]
                    source = compact(doc.source)
                    identity = compact([doc.uid, doc.layer, source, start, text])
                    key = hashlib.sha256(identity.encode()).hexdigest()
                    db.execute(
                        "INSERT INTO docs VALUES(?,?,?,?,?,?,?,NULL)",
                        (key, doc.uid, doc.layer, text, source, input_bytes, len(encoded_ids)),
                    )
                    digest.update(bytes.fromhex(key))
                    digest.update(input_bytes)
        store_ratings(db, args.root)
        metadata = dict(
            schema=SCHEMA,
            model=MODEL,
            revision=REVISION,
            tokenizer=TOKENIZER_SHA,
            corpus_sha256=digest.hexdigest(),
            srt_parser=SRT_PARSER_VERSION,
            max_tokens=args.max_tokens,
            counts=dict(counts),
        )
        db.executemany("INSERT INTO meta VALUES (?,?)", [(k, compact(v)) for k, v in metadata.items()])
        db.commit()
        print(
            compact(
                {
                    **metadata,
                    "rows": dict(db.execute("SELECT layer,count(*) FROM docs GROUP BY layer")),
                    "structured_ratings": dict(
                        db.execute("SELECT provider,count(*) FROM ratings GROUP BY provider")
                    ),
                    "seconds": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    finally:
        db.close()


def load_model(model_path, device, threads):
    import torch
    from transformers import AutoModel

    config_sha = "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa"
    if (
        file_sha256(model_path / "config.json") != config_sha
        or file_sha256(model_path / "pytorch_model.bin") != WEIGHTS_SHA
    ):
        raise ValueError(f"Incorrect weights for {MODEL}@{REVISION}")
    if device == "cpu":
        torch.set_num_threads(threads)
    dtype = torch.float32 if device == "cpu" else torch.float16
    return AutoModel.from_pretrained(
        model_path, local_files_only=True, use_safetensors=False, dtype=dtype,
    ).eval().to(device)


def embed(model, sequences, *, dtype="<f2"):
    import torch
    from torch.nn import functional as F

    width = max(map(len, sequences))
    # Round up to fixed bins to avoid compiling hundreds of different Metal shapes.
    width = (width + 7) // 8 * 8
    padded = np.full((len(sequences), width), 1, dtype=np.int64)
    mask = np.zeros_like(padded)
    for i, ids in enumerate(sequences):
        padded[i, : len(ids)] = ids
        mask[i, : len(ids)] = 1
    with torch.inference_mode():
        hidden = model(
            input_ids=torch.from_numpy(padded).to(model.device),
            attention_mask=torch.from_numpy(mask).to(model.device),
        ).last_hidden_state
        vectors = F.normalize(hidden[:, 0].float(), dim=-1).cpu().numpy()
    if (
        vectors.shape != (len(sequences), DIM)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Invalid BGE-M3 vectors")
    return vectors.astype(dtype, copy=False)


def encode_queries(model, tokenizer, queries):
    ids = [tokenizer(query, truncation=True, max_length=8192)["input_ids"] for query in queries]
    return embed(model, ids).astype(np.float32)


def encode_batch(db, model, batch):
    vectors = embed(model, [np.frombuffer(blob, dtype="<i4") for _, blob in batch])
    with db:
        db.executemany(
            "UPDATE docs SET vector=? WHERE id=? AND vector IS NULL",
            [(v.tobytes(), key) for (key, _), v in zip(batch, vectors)],
        )


def benchmark(db, model, args):
    # Weighted, length-stratified sampling represents the same sorted batches as a full build.
    # Within each stratum the hash ordering is independent of kind, title and source.
    populations = list(db.execute("SELECT (n-1)/32 AS b, count(*) FROM docs GROUP BY b ORDER BY b"))
    results = []
    for bucket, count in populations:
        rows = list(
            db.execute(
                "SELECT id,tokens FROM docs WHERE n BETWEEN ? AND ? ORDER BY id LIMIT ?",
                (bucket * 32 + 1, (bucket + 1) * 32, args.batch_size * args.repeats),
            )
        )
        rows.sort(key=lambda r: len(r[1]))
        batches = list(itertools.batched(rows, args.batch_size))
        embed(model, [np.frombuffer(blob, dtype="<i4") for _, blob in batches[0]])
        elapsed = []
        for batch in batches:
            start = time.monotonic()
            encode_batch(db, model, batch)
            elapsed.append(time.monotonic() - start)
        seconds = sum(elapsed)
        result = dict(
            batch_seconds=elapsed,
            max_tokens=(bucket + 1) * 32,
            population=count,
            sample=len(rows),
            seconds=seconds,
            estimate_seconds=seconds * count / len(rows),
        )
        print(compact(result), flush=True)
        results.append(result)
    return dict(
        sample=sum(x["sample"] for x in results),
        rows=sum(x["population"] for x in results),
        eta_hours=sum(x["estimate_seconds"] for x in results) / 3600,
        strata=results,
        layers=dict(db.execute("SELECT layer,count(*) FROM docs WHERE vector IS NOT NULL GROUP BY layer")),
    )


def encode(db, model, args):
    started = time.monotonic()
    n = 0
    remaining = db.execute("SELECT count(*) FROM docs WHERE vector IS NULL").fetchone()[0]
    while True:
        rows = db.execute(
            "SELECT id,tokens FROM docs WHERE vector IS NULL ORDER BY n,id LIMIT ?", (args.batch_size * 32,)
        ).fetchall()
        if not rows:
            break
        for batch in itertools.batched(rows, args.batch_size):
            encode_batch(db, model, batch)
            n += len(batch)
        print(compact(dict(encoded=n, target=remaining, seconds=time.monotonic() - started)), flush=True)
    return {"new_vectors": n, "complete": True, "seconds": time.monotonic() - started}


def read_metadata(db):
    meta = {k: json.loads(v) for k, v in db.execute("SELECT name,value FROM meta")}
    if (meta["schema"], meta["revision"], meta["tokenizer"]) != (SCHEMA, REVISION, TOKENIZER_SHA):
        raise ValueError("Incompatible corpus or model")
    return meta


def verify(db, root, *, allow_partial=False):
    """Audit the complete matrix and resolve every scene binding to the original SRT cues."""
    meta = read_metadata(db)
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity check failed")
    catalog = {item.uid for item in load_catalog(str(root / "data/ivi.db"))}
    if catalog != {uid for (uid,) in db.execute("SELECT DISTINCT uid FROM docs")}:
        raise ValueError("Index and catalog UIDs differ")
    total = encoded = 0
    min_norm, max_norm = float("inf"), 0.0
    digest = hashlib.sha256()
    for batch in itertools.batched(db.execute("SELECT id,n,tokens,vector FROM docs ORDER BY rowid"), 512):
        for key, n, tokens, vector in batch:
            if (
                not 3 <= n <= meta["max_tokens"]
                or len(tokens) != n * 4
                or (vector is None and not allow_partial)
                or (vector is not None and len(vector) != DIM * 2)
            ):
                raise ValueError(f"Missing or invalid data in passage {key}")
            digest.update(bytes.fromhex(key))
            digest.update(tokens)
        total += len(batch)
        vectors = [row[3] for row in batch if row[3] is not None]
        if not vectors:
            continue
        encoded += len(vectors)
        matrix = np.frombuffer(b"".join(vectors), dtype="<f2").reshape(-1, DIM)
        norms = np.linalg.norm(matrix.astype(np.float32), axis=1)
        if not np.all(np.isfinite(norms)) or not np.allclose(norms, 1, atol=0.001):
            raise ValueError("Non-finite or non-unit BGE vector")
        min_norm, max_norm = min(min_norm, float(norms.min())), max(max_norm, float(norms.max()))
    if digest.hexdigest() != meta["corpus_sha256"]:
        raise ValueError("Passage IDs or tokens differ from prepared snapshot")
    with (root / "subtitles/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {
            f"m:{r['ivi_id']}": (i, r)
            for i, r in enumerate(csv.DictReader(stream), 2)
            if r["status"] == "saved" and r["subtitle_source"] == "OpenSubtitles"
        }
    checked_tracks, checked_windows, checked_cues = set(), 0, 0
    scenes = db.execute("SELECT uid,source FROM docs WHERE layer='subtitle' ORDER BY uid")
    for uid, group in itertools.groupby(scenes, key=lambda row: row[0]):
        line, row = manifest[uid]
        path = "subtitles/" + row["srt_file"]
        raw = (root / path).read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        cues, _ = track_cues(raw, parser=meta.get("srt_parser"))
        expected = {
            (left, right): (cues[left][1], max(c[2] for c in cues[left:right]))
            for left, right, _ in _windows(cues)
        }
        seen = set()
        for _, source in group:
            data = json.loads(source)
            window = (data["first_cue"], data["end_cue_exclusive"])
            if (data["source"], data["file"], data["sha256"], data["release"], data["manifest"]) != (
                "OpenSubtitles",
                path,
                checksum,
                row["release"],
                f"subtitles/manifest.csv#L{line}",
            ):
                raise ValueError(f"Subtitle source mismatch for {uid}")
            if expected.get(window) != (data["start_ms"], data["end_ms"]):
                raise ValueError(f"Subtitle timing mismatch for {uid}, {window}")
            seen.add(window)
        if seen != set(expected):
            raise ValueError(f"Missing scene windows for {uid}")
        checked_tracks.add(uid)
        checked_windows += len(seen)
        checked_cues += len(cues)
    if checked_tracks != set(manifest):
        raise ValueError("Unexpected subtitle track coverage")
    return dict(
        corpus_sha256=digest.hexdigest(),
        rows=total,
        encoded=encoded,
        complete=encoded == total,
        dimensions=DIM,
        all_finite=True,
        min_norm=min_norm if encoded else None,
        max_norm=max_norm if encoded else None,
        catalog_uids=len(catalog),
        subtitle_tracks=len(checked_tracks),
        subtitle_windows=checked_windows,
        valid_cues=checked_cues,
    )


def _legacy_empty_description_rows(db):
    """Find old placeholders without dropping prose that happens to contain the marker."""
    candidates = db.execute(
        "SELECT rowid,uid,layer,text,source FROM docs "
        "WHERE vector IS NOT NULL AND layer IN ('description','season_description') AND text LIKE ?",
        ("%" + EMPTY_DESCRIPTION,),
    ).fetchall()
    if not candidates:
        return set()
    # Card text starts with the same cleaned title as the scraped passages.
    titles = {}
    for uid, text in db.execute("SELECT uid,text FROM docs WHERE layer='card' ORDER BY rowid"):
        title, delimiter, _ = text.partition(". Тип: ")
        if delimiter:
            titles.setdefault(uid, title)
    empty_rows = set()
    for rowid, uid, layer, text, source in candidates:
        if text == EMPTY_DESCRIPTION:
            empty_rows.add(rowid)
            continue
        if uid not in titles:
            continue
        prefix = titles[uid] + ". "
        if layer == "season_description":
            season = json.loads(source).get("season")
            if not isinstance(season, str):
                continue
            prefix += clean(season) + ". "
        if text == prefix + EMPTY_DESCRIPTION:
            empty_rows.add(rowid)
    return empty_rows


class BgeIndex:
    """Load a frozen corpus and encoder once. Hits are passages with their own sources."""

    def __init__(self, db_path, model_path, *, device="cpu", threads=4, allow_partial=False):
        self._lock = Lock()
        self._db = sqlite3.connect(
            Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False
        )
        try:
            self._db.execute("BEGIN")
            self.metadata = read_metadata(self._db)
            self.rows, self.encoded = self._db.execute("SELECT count(*),count(vector) FROM docs").fetchone()
            if not self.encoded or (self.encoded != self.rows and not allow_partial):
                raise ValueError(f"Incomplete BGE index: {self.encoded}/{self.rows}")
            self._matrix = np.empty((self.encoded, DIM), dtype=np.float32)
            self._rowids = []
            uids, layers = [], []
            cursor = self._db.execute(
                "SELECT rowid,uid,layer,vector FROM docs WHERE vector IS NOT NULL ORDER BY rowid"
            )
            position = 0
            for batch in itertools.batched(cursor, 512):
                rowids, uid_batch, layer_batch, vectors = zip(*batch)
                self._rowids.extend(rowids)
                uids.extend(uid_batch)
                layers.extend(layer_batch)
                self._matrix[position : position + len(batch)] = np.frombuffer(
                    b"".join(vectors), dtype="<f2"
                ).reshape(-1, DIM)
                position += len(batch)
            empty_rows = _legacy_empty_description_rows(self._db)
            self._searchable = np.flatnonzero([rowid not in empty_rows for rowid in self._rowids])
            self._uids = np.array(uids)
            self._layers = np.array(layers)
            self.canonical_urls = {}
            for uid, source in self._db.execute("SELECT uid,source FROM docs WHERE layer='metadata'"):
                url = json.loads(source).get("url")
                if url:
                    self.canonical_urls[uid] = url
            # Keep the read snapshot used for the matrix and its matching source rows until close.
            self._tokenizer = tokenizer_at(Path(model_path))
            self._model = load_model(Path(model_path), device, threads)
        except BaseException:
            self.close()
            raise

    def encode_query(self, query):
        """Use the same locked encoder for corpus passages and supplemental indexes."""
        if not query.strip():
            raise ValueError("Expected a query")
        with self._lock:
            return encode_queries(self._model, self._tokenizer, [query])[0]

    def search_groups(self, query, *, groups, allowed_uids=None, top_k=5, query_vector=None):
        """Encode a query once and return top passages within each requested group of layers."""
        if top_k <= 0 or not query.strip():
            raise ValueError("Expected a query and a positive top_k")
        results = {name: [] for name in groups}
        eligible = self._searchable
        if allowed_uids is not None:
            eligible = eligible[np.isin(self._uids[eligible], tuple(allowed_uids))]
        if not len(eligible) or not groups:
            return results
        layers = self._layers[eligible]
        vector = self.encode_query(query) if query_vector is None else np.asarray(query_vector, dtype=np.float32)
        if vector.shape != (DIM,) or not np.isfinite(vector).all():
            raise ValueError("Invalid BGE-M3 query vector")
        with self._lock:
            if len(eligible) < self.encoded // 16:
                scores = self._matrix[eligible] @ vector
            else:
                scores = (self._matrix @ vector)[eligible]
            for name, group in groups.items():
                positions = np.arange(len(eligible)) if group is None else np.flatnonzero(np.isin(layers, tuple(group)))
                top = positions[np.argsort(-scores[positions], kind="stable")[:top_k]]
                for position in top:
                    rowid = self._rowids[eligible[position]]
                    key, uid, layer, text, source = self._db.execute(
                        "SELECT id,uid,layer,text,source FROM docs WHERE rowid=?", (rowid,),
                    ).fetchone()
                    results[name].append(dict(
                        id=key, uid=uid, layer=layer, score=float(scores[position]), text=text, source=json.loads(source),
                    ))
        return results

    def search(self, query, *, top_k=5, allowed_uids=None, layers=None):
        """Return nearest passages with short excerpts for interactive CLI output."""
        hits = self.search_groups(query, groups={"all": layers}, top_k=top_k, allowed_uids=allowed_uids)["all"]
        return [dict(hit, text=hit["text"][:160]) for hit in hits]

    def close(self):
        self._db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "benchmark", "encode", "search", "verify"))
    parser.add_argument("--db", type=Path, default=DEFAULT / "full.sqlite")
    parser.add_argument("--model", type=Path, default=DEFAULT / "model")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--query")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--uid", action="append", help="restrict search to this UID (repeatable)")
    parser.add_argument("--layer", action="append", help="restrict search to this layer (repeatable)")
    parser.add_argument(
        "--allow-partial", action="store_true", help="read an unfinished checkpoint for diagnostics"
    )
    args = parser.parse_args()
    if not 3 <= args.max_tokens <= 8192 or min(args.repeats, args.batch_size, args.threads, args.top) < 1:
        parser.error("Choose positive sizes and a token limit from 3 to 8192")
    if args.action == "prepare":
        prepare(args)
        return
    if args.action == "verify":
        from contextlib import closing

        with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            print(compact(verify(db, args.root, allow_partial=args.allow_partial)), flush=True)
        return
    if args.action == "search" and not args.query:
        parser.error("--query is required for search")
    import fcntl
    import platform
    import torch
    import transformers
    from contextlib import ExitStack, closing

    with ExitStack() as stack:
        if args.action == "search":
            index = stack.enter_context(
                closing(
                    BgeIndex(
                        args.db,
                        args.model,
                        device=args.device,
                        threads=args.threads,
                        allow_partial=args.allow_partial,
                    )
                )
            )
            meta = index.metadata
            result = {
                "hits": index.search(args.query, top_k=args.top, allowed_uids=args.uid, layers=args.layer),
                "encoded": index.encoded,
                "rows": index.rows,
                "complete": index.encoded == index.rows,
            }
        else:
            lock = stack.enter_context(args.db.resolve().with_suffix(".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db = stack.enter_context(
                closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=rw", uri=True))
            )
            meta = read_metadata(db)
            if (
                args.action == "encode"
                and not db.execute("SELECT 1 FROM docs WHERE vector IS NULL LIMIT 1").fetchone()
            ):
                result = {"new_vectors": 0, "complete": True, "seconds": 0.0}
            else:
                model = load_model(args.model, args.device, args.threads)
                result = benchmark(db, model, args) if args.action == "benchmark" else encode(db, model, args)
        print(
            compact(
                {
                    "action": args.action,
                    "model": MODEL,
                    "revision": REVISION,
                    "device": args.device,
                    "batch_size": args.batch_size,
                    "max_tokens": meta["max_tokens"],
                    "corpus_sha256": meta["corpus_sha256"],
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "platform": platform.platform(),
                    **result,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
