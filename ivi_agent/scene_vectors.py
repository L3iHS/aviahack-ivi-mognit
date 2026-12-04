"""Optional, local E5 scene index and source-backed subtitle candidates.

Build from the same manifest, tracks and FTS database as scene_search:
python -m ivi_agent.scene_vectors build --db data/scenes.db \
    --model /path/to/e5-snapshot --output data/scene-vectors.npz

The model is loaded from disk with no network access. Vectors are retrieval
signals. Returned excerpts come from the corresponding short FTS windows.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
from threading import Lock
import time

from .scene_search import VERSION as FTS_VERSION, SceneHit, parse_srt
from .text import normalize, stem_word, tokens

VERSION = "scene-e5-v1"
MODEL = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
WEIGHTS_SHA256 = "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
DIMENSION = 384
WINDOW_MS = 60_000
OVERLAP_MS = 12_000
MAX_TOKENS = 384
COARSE_LIMIT = 64
MIN_SIMILARITY = 0.86
MIN_RANK_SCORE = 0.855
TRACK_FIELDS = ("uid", "sha256", "source", "srt_file", "manifest_ref", "release")
SUBTITLE_CREDITS = re.compile(
    r"^(?:subtitled by|subtitles? (?:by|created|synced)|"
    r"создание субтитров|перевод субтитров|субтитры (?:подготов\w*|синхрони\w*)|посвящается памяти)\b"
)


def _connect(path: str | Path) -> sqlite3.Connection:
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _build_metadata(db: sqlite3.Connection) -> dict:
    row = db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()
    metadata = json.loads(row[0]) if row else {}
    if metadata.get("version") != FTS_VERSION:
        raise ValueError(f"Expected a {FTS_VERSION} scene database")
    return metadata


def _encoder(model_path: str | Path, device: str):
    import torch
    from sentence_transformers import SentenceTransformer

    model_path = Path(model_path).resolve()
    weights = model_path / "model.safetensors"
    if not weights.is_file():
        raise ValueError(f"Local E5 weights not found: {model_path}")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Local E5 weights do not match {MODEL_REVISION}")
    if device == "cpu":
        torch.set_num_threads(4)
    model = SentenceTransformer(str(model_path), device=device, trust_remote_code=False, local_files_only=True)
    model.max_seq_length = MAX_TOKENS
    if model.get_embedding_dimension() != DIMENSION:
        raise ValueError("Local model has an unexpected embedding dimension")
    return model


def _windows(cues):
    starts = [cue[1] for cue in cues]
    left = 0
    while left < len(cues):
        right = bisect_left(starts, starts[left] + WINDOW_MS, lo=left + 1)
        yield left, right, " ".join(cue[3] for cue in cues[left:right])
        if right == len(cues):
            break
        # Keep a question and its answer together across a bin boundary.
        left = bisect_left(starts, starts[left] + WINDOW_MS - OVERLAP_MS, lo=left + 1, hi=right)


def build_scene_vectors(db_path: str | Path, model_path: str | Path, output_path: str | Path,
                        manifest_path: str | Path = "subtitles/manifest.csv", srt_dir: str | Path = "subtitles",
                        batch_size: int = 32, device: str = "cpu") -> dict:
    import numpy as np

    manifest_path, srt_dir, output_path = Path(manifest_path), Path(srt_dir), Path(output_path)
    with closing(_connect(db_path)) as db:
        source = _build_metadata(db)
        sources = {row["uid"]: row for row in db.execute("""
            SELECT uid, MIN(rowid) AS first_row, MAX(rowid) AS last_row, COUNT(*) AS cues,
                   MIN(sha256) AS sha256, MAX(sha256) AS last_sha256, MIN(source) AS source,
                   MAX(source) AS last_source, MIN(srt_file) AS srt_file, MAX(srt_file) AS last_srt_file,
                   MIN(manifest_ref) AS manifest_ref, MAX(manifest_ref) AS last_manifest_ref,
                   MIN(release) AS release, MAX(release) AS last_release
            FROM scenes GROUP BY uid ORDER BY first_row
        """)}
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != source["manifest_sha256"]:
        raise ValueError("Scene database was built from a different subtitle manifest")
    if len(sources) != source["indexed_tracks"] or sum(r["cues"] for r in sources.values()) != source["windows"]:
        raise ValueError("Scene database coverage disagrees with its build metadata")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    tracks, windows, passages = [], [], []
    with manifest_path.open(encoding="utf-8-sig", newline="") as manifest:
        for row_number, row in enumerate(csv.DictReader(manifest), 2):
            if row.get("status") != "saved" or row.get("subtitle_source") != "OpenSubtitles":
                continue
            uid = f"m:{int(row['ivi_id'])}"
            binding = sources.pop(uid, None)
            if binding is None:
                continue
            filename = row.get("srt_file", "")
            if filename != f"{row['ivi_id']}.ru.srt":
                raise ValueError(f"Invalid subtitle filename for {uid}")
            raw = (srt_dir / filename).read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            cues, _ = parse_srt(raw.decode("utf-8-sig"))
            if (binding["cues"] != len(cues) or binding["last_row"] - binding["first_row"] + 1 != len(cues)
                    or binding["sha256"] != checksum or binding["last_sha256"] != checksum
                    or binding["source"] != "OpenSubtitles" or binding["last_source"] != "OpenSubtitles"
                    or binding["srt_file"] != filename or binding["last_srt_file"] != filename
                    or binding["release"] != row.get("release", "") or binding["last_release"] != binding["release"]
                    or binding["manifest_ref"] != binding["last_manifest_ref"]
                    or Path(binding["manifest_ref"]).name != f"{manifest_path.name}#L{row_number}"):
                raise ValueError(f"Source track or row binding disagrees for {uid}")
            track = {key: binding[key] for key in (*TRACK_FIELDS, "first_row", "last_row")}
            track["first_vector"] = len(windows)
            for left, right, text in _windows(cues):
                windows.append((binding["first_row"] + left, binding["first_row"] + right - 1))
                passages.append("passage: " + text)
            track["last_vector"] = len(windows)
            tracks.append(track)
    if sources or not tracks:
        raise ValueError("No valid binding for one or more subtitle tracks")
    model = _encoder(model_path, device)
    embeddings = np.empty((len(windows), DIMENSION), dtype=np.float16)
    # Sorting by approximate length within SentenceTransformer batches limits padding.
    ordered = sorted(range(len(passages)), key=lambda index: len(passages[index]))
    started = time.monotonic()
    print(f"Encoding {len(windows):,} passages across {len(tracks):,} tracks ({device})", flush=True)
    for first in range(0, len(windows), 2048):
        selection = ordered[first:first + 2048]
        embeddings[selection] = model.encode([passages[i] for i in selection], batch_size=batch_size,
                                             normalize_embeddings=True, show_progress_bar=False)
        completed = min(first + 2048, len(windows))
        print(f"{completed:,}/{len(windows):,} passages in {time.monotonic() - started:.1f} s", flush=True)
    metadata = {"version": VERSION, "model": MODEL, "model_revision": MODEL_REVISION,
                "window_ms": WINDOW_MS, "overlap_ms": OVERLAP_MS, "max_tokens": MAX_TOKENS,
                "tracks": len(tracks), "windows": len(windows), "source": source,
                "passage_encode_seconds": round(time.monotonic() - started, 3)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=output_path.name, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez(temporary, metadata=json.dumps(metadata), tracks=json.dumps(tracks),
                     windows=np.asarray(windows, dtype=np.int32), embeddings=embeddings)
            temporary.flush()
            temporary_path.replace(output_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return metadata


class SceneVectorIndex:
    def __init__(self, path: str | Path, scenes_path: str | Path, model_path: str | Path):
        import numpy as np

        self.scenes_path = Path(scenes_path).resolve()
        self.model_path = Path(model_path).resolve()
        self._model = None
        self._model_lock = Lock()
        with np.load(path, allow_pickle=False) as archive:
            self.metadata = json.loads(archive["metadata"].item())
            self.tracks = json.loads(archive["tracks"].item())
            self.windows = archive["windows"]
            self._embeddings = archive["embeddings"].astype(np.float32)
        if (self.metadata.get("version") != VERSION or self.metadata.get("model_revision") != MODEL_REVISION
                or self.metadata.get("model") != MODEL or self.metadata.get("max_tokens") != MAX_TOKENS
                or self.metadata.get("tracks") != len(self.tracks)
                or self.metadata.get("windows") != len(self.windows)
                or self.windows.shape != (len(self.windows), 2)
                or self._embeddings.shape != (len(self.windows), DIMENSION)
                or not np.isfinite(self._embeddings).all()):
            raise ValueError("Invalid E5 scene index format")
        if not (self.model_path / "model.safetensors").is_file():
            raise ValueError(f"Local E5 weights not found: {self.model_path}")
        with closing(_connect(self.scenes_path)) as db:
            if self.metadata.get("source") != _build_metadata(db):
                raise ValueError("E5 scene index was built from a different FTS scene database")
            for track in self.tracks:
                first, last = track["first_row"], track["last_row"]
                rows = db.execute("SELECT uid, sha256, source, srt_file, manifest_ref, release "
                                  "FROM scenes WHERE rowid IN (?, ?)", (first, last)).fetchall()
                if len(rows) != (1 if first == last else 2) or any(
                    row[field] != track[field] for row in rows for field in TRACK_FIELDS
                ):
                    raise ValueError("E5 title or track does not match the FTS scene database")
        self._track_indices = np.empty(len(self.windows), dtype=np.int32)
        seen = set()
        previous = 0
        for track_index, track in enumerate(self.tracks):
            first, last = track["first_vector"], track["last_vector"]
            if (first != previous or not first < last <= len(self.windows) or track["uid"] in seen
                    or not re.fullmatch(r"m:[0-9]+", track["uid"])
                    or track["source"] != "OpenSubtitles"
                    or track["srt_file"] != f"{track['uid'][2:]}.ru.srt"
                    or not re.fullmatch(r"[a-f0-9]{64}", track["sha256"])):
                raise ValueError("Invalid title or track binding in E5 scene index")
            bounds = self.windows[first:last]
            if (np.any(bounds[:, 0] > bounds[:, 1]) or bounds[0, 0] != track["first_row"]
                    or bounds[-1, 1] != track["last_row"]
                    or np.any(bounds[1:, 0] <= bounds[:-1, 0])
                    or np.any(bounds[1:, 0] > bounds[:-1, 1] + 1)
                    or np.any(bounds[1:, 1] < bounds[:-1, 1])):
                raise ValueError("Invalid source window bounds in E5 scene index")
            self._track_indices[first:last] = track_index
            seen.add(track["uid"])
            previous = last
        if previous != len(self.windows):
            raise ValueError("E5 scene index contains unbound windows")

    def close(self) -> None:
        with self._model_lock:
            self._model = None

    def _encode(self, texts: list[str]):
        with self._model_lock:
            if self._model is None:
                self._model = _encoder(self.model_path, "cpu")
            return self._model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def _coarse(self, query_vector, allowed):
        import numpy as np

        count = len(self.windows) if allowed is None else len(allowed)
        vectors = self._embeddings if allowed is None else self._embeddings[allowed]
        scores = vectors @ query_vector
        for position in np.argsort(-scores, kind="stable")[:min(count, COARSE_LIMIT)]:
            window_id = position if allowed is None else allowed[position]
            track = self.tracks[self._track_indices[window_id]]
            first, last = map(int, self.windows[window_id])
            yield track, first, last, float(scores[position])

    def search(self, query: str, allowed_uids: set[str] | None = None, limit: int = 10) -> list[SceneHit]:
        import numpy as np

        terms = {stem_word(word) for word in tokens(query)}
        if limit <= 0 or not terms:
            return []
        allowed = None
        if allowed_uids is not None:
            ranges = [np.arange(track["first_vector"], track["last_vector"]) for track in self.tracks
                      if track["uid"] in allowed_uids]
            if not ranges:
                return []
            if len(ranges) < len(self.tracks):
                allowed = np.concatenate(ranges)
        query_vector = self._encode(["query: " + query.strip()])[0]
        short_windows = {}
        with closing(_connect(self.scenes_path)) as db:
            for track, first, last, score in self._coarse(query_vector, allowed):
                for row in db.execute("SELECT rowid, * FROM scenes WHERE rowid BETWEEN ? AND ?", (first, last)):
                    if row["rowid"] in short_windows:
                        continue
                    if (any(row[field] != track[field] for field in TRACK_FIELDS)
                            or not isinstance(row["start_ms"], int) or not isinstance(row["end_ms"], int)
                            or not 0 <= row["start_ms"] < row["end_ms"] or not row["text"]):
                        raise ValueError("E5 candidate has an invalid source window")
                    normalized = normalize(row["text"])
                    if not normalized or SUBTITLE_CREDITS.match(normalized):
                        continue
                    cue_ids = json.loads(row["cue_ids"])
                    if not cue_ids or not all(isinstance(cue_id, str) and cue_id for cue_id in cue_ids):
                        raise ValueError("E5 candidate has invalid subtitle cues")
                    short_windows[row["rowid"]] = (row, tuple(cue_ids), score)
        if not short_windows:
            return []
        candidates = list(short_windows.values())
        embeddings = self._encode(["passage: " + row["text"] for row, _, _ in candidates])
        similarities = embeddings @ query_vector
        # Favor direct evidence in the short excerpt, while retaining nearby context.
        scores = 0.8 * similarities + 0.2 * np.asarray([score for _, _, score in candidates])
        hits = []
        seen = set()
        for index in np.argsort(-scores, kind="stable"):
            row, cue_ids, _ = candidates[index]
            if similarities[index] < MIN_SIMILARITY or scores[index] < MIN_RANK_SCORE or row["uid"] in seen:
                continue
            excerpt = _excerpt(row["text"], terms)
            hits.append(SceneHit(row["uid"], excerpt, row["start_ms"], row["end_ms"], cue_ids,
                                 row["source"], None, row["manifest_ref"], row["srt_file"], row["release"],
                                 row["sha256"], float(scores[index]), "semantic"))
            seen.add(row["uid"])
            if len(hits) == limit:
                break
        return hits


def _excerpt(text: str, terms: set[str]) -> str:
    if len(text) <= 160:
        return text
    for match in re.finditer(r"[\w-]+", text):
        if stem_word(normalize(match[0])) in terms:
            offset = max(0, match.start() - 40)
            excerpt = text[offset:offset + 158].strip()
            return ("…" if offset else "") + excerpt + ("…" if offset + 158 < len(text) else "")
    return text[:159].rstrip() + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--db", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default="subtitles/manifest.csv")
    parser.add_argument("--srt-dir", default="subtitles")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(build_scene_vectors(args.db, args.model, args.output, args.manifest, args.srt_dir,
                                         args.batch_size, args.device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
