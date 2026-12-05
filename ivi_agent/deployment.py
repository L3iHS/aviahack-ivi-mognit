"""Fingerprint the read-only files used by one running search deployment."""
from __future__ import annotations

from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
from pathlib import Path
import platform
import re
import sqlite3

from .scene_search import VERSION as FTS_VERSION


DATA_FILES = {
    "catalog": "ivi.db", "enrichment": "enriched.jsonl", "cast_wikidata": "cast.wikidata.jsonl",
    "credits_ivi": "credits.ivi.jsonl", "mood": "mood_profiles.jsonl",
    "mood_ivi_inputs": "mood_ivi_inputs.jsonl.gz", "film_tone": "film_tone_profiles.jsonl", "story_facts": "story_facts.jsonl",
    "rating_votes": "ivi_rating_votes.csv", "original_titles": "ivi_original_titles.csv",
}
SCENE_COLUMNS = {"uid", "text", "start_ms", "end_ms", "cue_ids", "source", "source_url",
                 "manifest_ref", "srt_file", "release", "sha256", "normalized"}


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


def sqlite_record(path: Path) -> dict:
    record = file_record(path)
    wal = Path(str(path) + "-wal")
    if wal.is_file() and wal.stat().st_size:
        record["wal_sha256"] = file_record(wal).get("sha256")
    return record


def model_files(path: Path):
    # The torch loader reads its weights, tokenizer, module and pooling configs.
    # Alternative exports and download caches do not participate in this backend.
    return (p for p in path.rglob("*")
            if p.is_file() and not any(part.startswith(".") or part in {"onnx", "openvino"}
                                       for part in p.relative_to(path).parts)
            and p.suffix in {".json", ".model", ".safetensors", ".txt"})


def startup_stamps(root: Path, scenes: Path, scene_vectors: Path | None, plot_vectors: Path | None,
                   model: Path | None) -> dict:
    paths = [root / "data" / name for name in DATA_FILES.values()]
    paths.extend([scenes, root / "subtitles/manifest.csv", root / "requirements.txt",
                  Path(str(scenes) + "-wal"), root / "data/ivi.db-wal", scene_vectors, plot_vectors])
    if model is not None and model.is_dir():
        paths.extend(model_files(model))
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
    for folder, prefix, paths in [(root / "ivi_agent", "python/", (root / "ivi_agent").glob("*.py")),
                                   (web, "ui/", web.rglob("*"))]:
        for path in paths:
            if path.is_file():
                files[prefix + path.relative_to(folder).as_posix()] = file_record(path)["sha256"]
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


def deployment_inputs(root: Path, web: Path, scenes: Path, scene_vectors: Path | None,
                      plot_vectors: Path | None, model: Path | None) -> dict:
    artifacts = {name: (sqlite_record if name == "catalog" else file_record)(root / "data" / filename)
                 for name, filename in DATA_FILES.items()}
    manifest = file_record(root / "subtitles/manifest.csv")
    artifacts.update(subtitle_manifest=manifest, scene_fts=scene_record(scenes, manifest),
                     scene_e5=file_record(scene_vectors), plot_e5=file_record(plot_vectors),
                     e5_model=model_record(model), requirements=file_record(root / "requirements.txt"))
    packages = ["numpy", "snowballstemmer"]
    if model is not None:
        packages.extend(("torch", "sentence-transformers", "transformers", "tokenizers"))
    runtime = {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
               "os": platform.system(), "machine": platform.machine()}
    for package in packages:
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            runtime[package] = None
    return {"version": 1, "code_sha256": code_hash(root, web), "artifacts": artifacts, "runtime": runtime}
