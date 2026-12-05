"""Fingerprint the read-only files used by one running search deployment."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
from pathlib import Path
import platform
import re
import sqlite3
from typing import TYPE_CHECKING

from .planner.rerank import MODEL as RERANK_MODEL, MODEL_HASHES as RERANK_MODEL_HASHES, MODEL_REVISION as RERANK_REVISION
from .scene_search import VERSION as FTS_VERSION

if TYPE_CHECKING:
    from .types import Item


DATA_FILES = {
    "viewing_occasions": "viewing-occasions-v1.json",
    "catalog": "ivi.db", "enrichment": "enriched.jsonl", "cast_wikidata": "cast.wikidata.jsonl",
    "credits_ivi": "credits.ivi.jsonl", "cast_runtime_ivi": "cast_runtime.ivi.jsonl.gz",
    "rotten_tomatoes_ratings": "rotten_tomatoes/ratings.csv",
    "mood": "mood_profiles.jsonl",
    "mood_ivi_inputs": "mood_ivi_inputs.jsonl.gz", "film_tone": "film_tone_profiles.jsonl", "story_facts": "story_facts.jsonl",
    "rating_votes": "ivi_rating_votes.csv", "original_titles": "ivi_original_titles.csv",
}
STILLS_VECTORS = Path("data/visual_demo/stills-bge-m3.npz")
STILLS_INPUTS = {
    "metadata": Path("data/visual_demo/stills-bge-m3.json"),
    "manifest": Path("data/visual_demo/manifest.jsonl"),
    "captions": Path("data/visual_demo/captions.jsonl"),
    "collection": Path("data/visual_demo/collection.json"),
}
ARCS_DATA = Path("data/emotion_arcs.jsonl")
ARC_TRACKS = {f"m:{movie_id}": Path(f"subtitles/{movie_id}.ru.srt") for movie_id in (109726, 439400, 33531)}
SCENE_COLUMNS = {"uid", "text", "start_ms", "end_ms", "cue_ids", "source", "source_url",
                 "manifest_ref", "srt_file", "release", "sha256", "normalized"}
BGE_MODEL_FILES = {"config.json", "pytorch_model.bin", "tokenizer.json",
                   "tokenizer_config.json", "special_tokens_map.json"}
BGE_CODE_FILES = ("eval/bge_index.py", "eval/index_budget.py")


def digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def file_record(path: Path | None) -> dict:
    if path is None:
        return {"status": "off"}
    try:
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        return {"status": "missing"}
    except OSError:
        return {"status": "invalid"}
    return {"status": "present", "sha256": checksum}


def stills_record(root: Path) -> dict:
    record = {**file_record(root / STILLS_VECTORS),
              "inputs": {name: file_record(root / path) for name, path in STILLS_INPUTS.items()}}
    if record["status"] == "present" and record["inputs"]["metadata"]["status"] == "present":
        try:
            metadata = json.loads((root / STILLS_INPUTS["metadata"]).read_bytes())
            if metadata["vectors_sha256"] == record["sha256"] and isinstance(metadata["version"], str):
                record["version"] = metadata["version"]
        except (KeyError, OSError, TypeError, ValueError):
            pass  # The runtime loader reports the error when the source is enabled.
    return record


def sqlite_wal(path: Path) -> Path:
    return Path(str(path.resolve()) + "-wal")


def sqlite_record(path: Path) -> dict:
    record = file_record(path)
    if record["status"] != "present":
        return record
    try:
        wal = sqlite_wal(path)
        if wal.stat().st_size:
            wal_record = file_record(wal)
            if wal_record["status"] == "present":
                record["wal_sha256"] = wal_record["sha256"]
            else:
                record["status"] = "invalid"
    except FileNotFoundError:
        pass
    except OSError:
        record["status"] = "invalid"
    return record


def model_files(path: Path, *, include_bin: bool = False):
    # The torch loader reads its weights, tokenizer, module and pooling configs.
    # Alternative exports and download caches do not participate in this backend.
    return (p for p in path.rglob("*")
            if p.is_file() and not any(part.startswith(".") or part in {"onnx", "openvino"}
                                       for part in p.relative_to(path).parts)
            and (p.suffix in {".json", ".model", ".safetensors", ".txt"} or
                 (include_bin and p.suffix == ".bin")))


def startup_stamps(root: Path, scenes: Path, scene_vectors: Path | None, plot_vectors: Path | None,
                   model: Path | None, bge_index: Path | None = None, bge_model: Path | None = None,
                   rerank_model: Path | None = None) -> dict:
    paths = [root / "data" / name for name in DATA_FILES.values()]
    paths.extend([scenes, root / "subtitles/manifest.csv", root / "requirements.txt",
                  sqlite_wal(scenes), sqlite_wal(root / "data/ivi.db"), scene_vectors, plot_vectors])
    paths.extend(root / path for path in (STILLS_VECTORS, *STILLS_INPUTS.values(), ARCS_DATA, *ARC_TRACKS.values()))
    if model is not None and model.is_dir():
        paths.extend(model_files(model))
    if bge_index is not None:
        paths.extend([bge_index, sqlite_wal(bge_index)])
    if bge_model is not None:
        paths.append(bge_model)
        paths.extend(model_files(bge_model, include_bin=True))
    if rerank_model is not None:
        paths.extend(rerank_model / name for name in RERANK_MODEL_HASHES)
    paths.extend(root / path for path in BGE_CODE_FILES)
    result = {}
    for path in (p for p in paths if p is not None):
        try:
            st = path.stat()
        except OSError:
            result[path] = None
        else:
            result[path] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return result


def code_hash(root: Path, web: Path) -> str:
    files = {}
    for folder, prefix, paths in [(root / "ivi_agent", "python/", (root / "ivi_agent").rglob("*.py")),
                                   (web, "ui/", web.rglob("*"))]:
        for path in paths:
            if path.is_file():
                files[prefix + path.relative_to(folder).as_posix()] = file_record(path)["sha256"]
    files.update((name, file_record(root / name)["sha256"]) for name in BGE_CODE_FILES if (root / name).is_file())
    return digest(files)


def scene_record(path: Path, manifest: dict) -> dict:
    record = sqlite_record(path)
    if record["status"] != "present":
        return record
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                raise ValueError("sqlite_integrity")
            columns = {r[1] for r in db.execute("PRAGMA table_info(scenes)")}
            if not SCENE_COLUMNS.issubset(columns):
                raise ValueError("scene_schema")
            row = db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()
            metadata = json.loads(row[0]) if row else None
            if (not isinstance(metadata, dict) or metadata.get("version") != FTS_VERSION
                    or not isinstance(metadata.get("manifest_sha256"), str)
                    or not re.fullmatch(r"[a-f0-9]{64}", metadata["manifest_sha256"])):
                raise ValueError("source_metadata")
            db.execute("SELECT bm25(scene_fts) FROM scene_fts WHERE scene_fts MATCH ? LIMIT 1",
                       ('stems:"фильм" OR concepts:"conceptfilm"',)).fetchone()
            # These columns are consumed by the hit serializer. Reject a broken
            # row at boot rather than raising while serving its matching phrase.
            invalid = db.execute("""
                SELECT 1 FROM scenes WHERE typeof(text) != 'text' OR typeof(normalized) != 'text'
                  OR typeof(uid) != 'text' OR typeof(start_ms) != 'integer' OR typeof(end_ms) != 'integer'
                  OR start_ms < 0 OR end_ms <= start_ms OR NOT json_valid(cue_ids)
                  OR cue_ids IS NULL OR json_type(cue_ids) != 'array' LIMIT 1
            """).fetchone()
            if invalid:
                raise ValueError("invalid_scene")
            counts = db.execute("SELECT (SELECT COUNT(*) FROM scenes),(SELECT COUNT(*) FROM scene_fts)").fetchone()
            if counts != (metadata.get("windows"), metadata.get("windows")):
                raise ValueError("window_count")
    except (sqlite3.Error, ValueError, TypeError, OSError):
        return {**record, "status": "invalid"}
    status = "active" if manifest.get("sha256") == metadata["manifest_sha256"] else "stale"
    return {**record, "status": status, "version": FTS_VERSION, "windows": counts[0],
            "manifest_sha256": metadata["manifest_sha256"]}


def model_record(path: Path | None) -> dict:
    if path is None:
        return {"status": "off"}
    if not path.is_dir():
        return {"status": "invalid" if path.exists() else "missing"}
    files = {p.relative_to(path).as_posix(): file_record(p) for p in model_files(path)}
    weights = files.get("model.safetensors", {})
    return {"status": weights.get("status", "missing"), "sha256": digest(files),
            "weights_sha256": weights.get("sha256")}


def bge_model_record(path: Path | None) -> dict:
    if path is None:
        return {"status": "off"}
    if not path.is_dir():
        return {"status": "invalid" if path.exists() else "missing"}
    files = {p.relative_to(path).as_posix(): file_record(p) for p in model_files(path, include_bin=True)}
    status = "present"
    if any(record["status"] == "invalid" for record in files.values()):
        status = "invalid"
    elif any(files.get(name, {}).get("status") != "present" for name in BGE_MODEL_FILES):
        status = "missing"
    return {"status": status, "sha256": digest(files),
            "weights_sha256": files.get("pytorch_model.bin", {}).get("sha256")}


def rerank_model_record(path: Path | None) -> dict:
    if path is None:
        return {"status": "off"}
    files = {name: file_record(path / name) for name in RERANK_MODEL_HASHES}
    if any(record["status"] == "missing" for record in files.values()):
        status = "missing"
    elif any(record.get("sha256") != RERANK_MODEL_HASHES[name] for name, record in files.items()):
        status = "invalid"
    else:
        status = "present"
    return {"status": status, "model": RERANK_MODEL, "revision": RERANK_REVISION,
            "sha256": digest(files), "weights_sha256": files["model.safetensors"].get("sha256")}


def bge_index_details(path: Path, items: list[Item]) -> dict:
    from eval.bge_index import DIM, MODEL, card_document, read_metadata

    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            meta = read_metadata(db)
            if (meta["model"] != MODEL or not re.fullmatch(r"[a-f0-9]{64}", meta["corpus_sha256"])
                    or not isinstance(meta["max_tokens"], int) or not 3 <= meta["max_tokens"] <= 8192):
                raise ValueError("Invalid BGE build metadata")
            result = {key: meta[key] for key in ("schema", "model", "revision", "tokenizer",
                                                  "corpus_sha256", "max_tokens")}
            result["dimensions"] = DIM
            checksum = hashlib.sha256()
            counts = Counter()
            uids = set()
            encoded = 0
            for key, uid, layer, n, tokens, vector_size, source_ok in db.execute("""
                    SELECT id,uid,layer,n,tokens,length(vector),
                           typeof(text) = 'text' AND length(text) > 0 AND json_type(source) = 'object'
                    FROM docs ORDER BY rowid
            """):
                identity = bytes.fromhex(key)
                if (len(identity) != 32 or not 3 <= n <= meta["max_tokens"] or len(tokens) != n * 4
                        or vector_size not in (None, DIM * 2) or not source_ok):
                    raise ValueError("Invalid BGE passage")
                checksum.update(identity)
                checksum.update(tokens)
                counts[layer] += 1
                uids.add(uid)
                encoded += vector_size is not None
            rows = sum(counts.values())
            result.update(rows=rows, encoded=encoded, layers=dict(counts), catalog_uids=len(uids))
            if not rows or checksum.hexdigest() != meta["corpus_sha256"]:
                return {**result, "status": "invalid", "issue": "corpus_fingerprint"}
            if rows != encoded:
                return {**result, "status": "partial"}
            expected = {item.uid: card_document(item) for item in items}
            found = defaultdict(list)
            for uid, text, source in db.execute("SELECT uid,text,source FROM docs WHERE layer='card' ORDER BY rowid"):
                if uid not in expected or json.loads(source) != expected[uid].source:
                    return {**result, "status": "stale", "issue": "catalog_binding"}
                found[uid].append(text)
            # Token offsets can split a word. Compare all characters apart from whitespace,
            # including the synopsis and the catalogue fields used to build the vectors.
            if (uids != expected.keys() or found.keys() != expected.keys() or
                    any("".join("".join(found[uid]).split()) != "".join(card.text.split())
                        for uid, card in expected.items())):
                return {**result, "status": "stale", "issue": "catalog_binding"}
            return {**result, "status": "present"}
    except (sqlite3.Error, OSError, TypeError, KeyError, ValueError):
        return {"status": "invalid", "issue": "index_metadata"}


def deployment_inputs(root: Path, web: Path, scenes: Path, scene_vectors: Path | None,
                      plot_vectors: Path | None, model: Path | None, *,
                      bge_index: Path | None = None, bge_model: Path | None = None,
                      rerank_model: Path | None = None) -> dict:
    artifacts = {name: (sqlite_record if name == "catalog" else file_record)(root / "data" / filename)
                 for name, filename in DATA_FILES.items()}
    manifest = file_record(root / "subtitles/manifest.csv")
    artifacts.update(subtitle_manifest=manifest, scene_fts=scene_record(scenes, manifest),
                     scene_e5=file_record(scene_vectors), plot_e5=file_record(plot_vectors),
                     e5_model=model_record(model), requirements=file_record(root / "requirements.txt"),
                     bge_m3=sqlite_record(bge_index) if bge_index is not None else {"status": "off"},
                     bge_model=bge_model_record(bge_model), rerank_model=rerank_model_record(rerank_model))
    artifacts["stills_bge"] = stills_record(root)
    artifacts["emotion_arcs"] = {**file_record(root / ARCS_DATA),
                                 "tracks": {uid: file_record(root / path) for uid, path in ARC_TRACKS.items()}}
    include_bge = bge_index is not None or bge_model is not None
    packages = ["numpy", "snowballstemmer"]
    if model is not None or rerank_model is not None:
        packages.extend(("torch", "sentence-transformers", "transformers", "tokenizers"))
    if include_bge or rerank_model is not None:
        packages.extend(("torch", "transformers", "tokenizers", "safetensors"))
    runtime = {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
               "os": platform.system(), "machine": platform.machine()}
    for package in dict.fromkeys(packages):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            runtime[package] = None
    return {"version": 1, "code_sha256": code_hash(root, web),
            "artifacts": artifacts, "runtime": runtime}
