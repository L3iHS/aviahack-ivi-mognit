"""Search the bounded demo collection of Russian still descriptions with BGE-M3."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from zipfile import BadZipFile

import numpy as np

from eval.bge_index import DIM, MODEL, REVISION, TOKENIZER_SHA, WEIGHTS_SHA

from .bge_retrieval import SemanticReason
from .types import Item

VERSION = "stills-bge-m3-v1"
DATASET_VERSION = "visual-demo-stills-v1"
CAPTION_VERSION = "viewer-description-ru-v1"
VECTORS_NAME = "stills-bge-m3.npz"
MANIFEST_NAME = "stills-bge-m3.json"
DOCUMENT_FORMATS = ("titled", "caption")
DEFAULT_MIN_SIM = 0.56
DEFAULT_MARGIN = 0.02
_IMAGE_ID = re.compile(r"([a-z0-9_]+)_([0-9]{2})")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_MODEL = dict(model=MODEL, revision=REVISION, weights_sha256=WEIGHTS_SHA,
              tokenizer_sha256=TOKENIZER_SHA, dim=DIM, normalized=True)


class StillIndexUnavailable(ValueError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass(kw_only=True)
class StillReason(SemanticReason):
    image_id: str
    image_url: str
    source_page: str
    similarity: float
    time: None = None
    time_label: str = "Кадр подобран по описанию, время в фильме не указано."


@dataclass(frozen=True)
class Still:
    image_id: str
    uid: str
    path: str
    title: str
    year: int
    description: str
    source_page: str
    image_size: int
    image_sha256: str
    description_sha256: str

    def document(self, format: str) -> str:
        caption = f"Кадр: {self.description}"
        if format == "titled":
            return f"{self.title} ({self.year}). {caption}"
        if format == "caption":
            return caption
        raise ValueError(f"Unknown still document format: {format}")

    def vector_record(self, format: str) -> dict:
        return dict(image_id=self.image_id, uid=self.uid, image_sha256=self.image_sha256,
                    description_sha256=self.description_sha256,
                    document_sha256=_sha256(self.document(format).encode()))

    def reason(self, similarity: float) -> StillReason:
        return StillReason("still", self.description, "visual_demo:captions", self.source_page,
                           uid=self.uid, layer="still", source_file="data/visual_demo/captions.jsonl",
                           image_id=self.image_id, image_url=f"/api/stills/{self.image_id}.jpg",
                           source_page=self.source_page, similarity=similarity)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _by_image(raw: bytes) -> dict[str, dict]:
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        image_id = row["image_id"]
        if not _IMAGE_ID.fullmatch(image_id) or image_id in rows:
            raise ValueError("Invalid or duplicate still ID")
        rows[image_id] = row
    return rows


def read_corpus(data_dir: Path, items: Iterable[Item] | Mapping[str, Item]) -> tuple[list[Still], dict, list[dict]]:
    """Validate the caption and gallery bindings shared by the loader and builder."""
    catalog = {item.uid: item for item in (items.values() if isinstance(items, Mapping) else items)}
    collection = json.loads((data_dir / "collection.json").read_bytes())
    manifest_raw = (data_dir / "manifest.jsonl").read_bytes()
    caption_raw = (data_dir / "captions.jsonl").read_bytes()
    manifest, captions = _by_image(manifest_raw), _by_image(caption_raw)
    if (collection["version"] != DATASET_VERSION or collection["total_images"] != len(manifest)
            or manifest.keys() != captions.keys() or not _SHA256.fullmatch(collection["corpus_sha256"])):
        raise ValueError("Still collection and manifests do not match")
    movies = {entry["uid"]: entry for entry in collection["movies"]}
    rows, skipped = [], []
    for image_id, image in sorted(manifest.items()):
        caption = captions[image_id]
        uid = image["uid"]
        folder, number = _IMAGE_ID.fullmatch(image_id).groups()
        expected_path = f"images/{folder}/{number}.jpg"
        title, year, description = image["title"], image["year"], caption["description"]
        source = urlsplit(image["source_page"])
        movie = movies[uid]
        if (image["dataset_version"] != DATASET_VERSION or caption["caption_version"] != CAPTION_VERSION
                or caption["language"] != "ru" or not description.strip()
                or (folder, title, year) != (movie["folder"], movie["title"], movie["year"])
                or caption["uid"] != uid or image["path"] != expected_path or caption["image_path"] != expected_path
                or image["sha256"] != caption["image_sha256"] or not _SHA256.fullmatch(image["sha256"])
                or caption["description_sha256"] != _sha256(description.encode())
                or not source.netloc or source.scheme not in {"http", "https"}
                or type(image["bytes"]) is not int or image["bytes"] <= 0
                or image["timestamp_ms"] is not None or image["video_release"] is not None):
            raise ValueError(f"Invalid still provenance: {image_id}")
        item = catalog.get(uid)
        if item is None:
            skipped.append(dict(image_id=image_id, uid=uid, reason="missing_catalog_uid"))
            continue
        if item.kind != "movie" or item.title != title or item.year_from != year:
            raise ValueError(f"Still and catalog variant differ: {image_id}")
        rows.append(Still(image_id, uid, expected_path, title, year, description, image["source_page"],
                          image["bytes"], image["sha256"], caption["description_sha256"]))
    catalog_bytes = json.dumps([asdict(catalog[uid]) for uid in sorted(catalog)], ensure_ascii=False,
                               sort_keys=True, separators=(",", ":")).encode()
    identity = dict(version=VERSION, dataset_version=DATASET_VERSION, corpus_sha256=collection["corpus_sha256"],
                    caption_version=CAPTION_VERSION, catalog_sha256=_sha256(catalog_bytes),
                    manifest_sha256=_sha256(manifest_raw), captions_sha256=_sha256(caption_raw), **_MODEL)
    return rows, identity, skipped


class StillIndex:
    def __init__(self, data_dir: Path, items: Iterable[Item] | Mapping[str, Item], *, artifact_dir: Path | None = None):
        self._data_dir = Path(data_dir).resolve()
        artifacts = Path(artifact_dir) if artifact_dir is not None else self._data_dir
        try:
            metadata = json.loads((artifacts / MANIFEST_NAME).read_bytes())
            raw_vectors = (artifacts / VECTORS_NAME).read_bytes()
        except FileNotFoundError as exc:
            raise StillIndexUnavailable("unavailable:no_vectors", "Не найдены векторы кадров.") from exc
        except (OSError, ValueError) as exc:
            raise StillIndexUnavailable("unavailable:stale_vectors", "Не удалось прочитать векторы кадров.") from exc

        try:
            frames, identity, skipped = read_corpus(self._data_dir, items)
            format = metadata["document_format"]
            if (not frames or format not in DOCUMENT_FORMATS
                    or any(metadata[key] != value for key, value in identity.items())
                    or metadata["rows"] != [frame.vector_record(format) for frame in frames]
                    or metadata["skipped"] != skipped or metadata["vectors_sha256"] != _sha256(raw_vectors)):
                raise ValueError("Still vector metadata and sources do not match")
            with np.load(BytesIO(raw_vectors), allow_pickle=False) as archive:
                vectors = archive["vectors"]
                image_ids = archive["image_ids"].tolist()
            if (image_ids != [frame.image_id for frame in frames] or vectors.shape != (len(frames), DIM)
                    or vectors.dtype != np.dtype("<f4") or not np.isfinite(vectors).all()
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4, rtol=0)):
                raise ValueError("Malformed still vector rows")
        except (AttributeError, BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
            raise StillIndexUnavailable("unavailable:stale_vectors",
                                        "Векторы кадров не соответствуют каталогу или описаниям.") from exc
        vectors.flags.writeable = False
        self.metadata = metadata
        self.frames = tuple(frames)
        self._by_id = {frame.image_id: frame for frame in frames}
        self._vectors = vectors

    def _checked_image(self, image_id: str) -> tuple[Path, bytes] | None:
        frame = self._by_id.get(image_id)
        if frame is None:
            return None
        try:
            path = (self._data_dir / frame.path).resolve()
            if not path.is_relative_to(self._data_dir / "images") or not path.is_file():
                return None
            with path.open("rb") as stream:
                data = stream.read(frame.image_size + 1)
        except (OSError, RuntimeError):
            return None
        if len(data) == frame.image_size and _sha256(data) == frame.image_sha256:
            return path, data
        return None

    def image_path(self, image_id: str) -> Path | None:
        image = self._checked_image(image_id)
        return image[0] if image else None

    def image_bytes(self, image_id: str) -> bytes | None:
        """Read and validate the bytes that will be served to the viewer."""
        image = self._checked_image(image_id)
        return image[1] if image else None

    def rank(self, query_vector, eligible: Set[str] | None) -> list[tuple[float, Still]]:
        return rank_frames(self.frames, self._vectors, query_vector, eligible)


def rank_frames(frames, vectors: np.ndarray, query_vector, eligible: Set[str] | None) -> list[tuple[float, Still]]:
    positions = [pos for pos, frame in enumerate(frames) if eligible is None or frame.uid in eligible]
    if not positions:
        return []
    vector = np.asarray(query_vector, dtype=np.float32)
    if vector.shape != (vectors.shape[1],) or not np.isfinite(vector).all():
        raise ValueError("Invalid still query vector")
    norm = np.linalg.norm(vector)
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Still query vector has an invalid norm")
    similarities = (vectors[positions] @ (vector / norm)).clip(-1, 1)
    order = np.argsort(-similarities, kind="stable")
    return [(float(similarities[index]), frames[positions[index]]) for index in order]


def select(ranked: list[tuple[float, Still]], min_sim: float, margin: float) -> tuple[tuple[float, Still] | None, float | None]:
    if not ranked:
        return None, None
    score, frame = ranked[0]
    runner_up = next((other for other, still in ranked[1:] if still.uid != frame.uid), None)
    gap = score - runner_up if runner_up is not None else None
    return ((score, frame) if score >= min_sim and (gap is None or gap >= margin) else None), gap


def retrieve(index: StillIndex | None, bge_index, query: str, eligible: Set[str] | None, *,
             query_vector=None, min_sim=DEFAULT_MIN_SIM, margin=DEFAULT_MARGIN, unavailable="unavailable:no_vectors"):
    trace = dict(status="no_match", count=0, min_sim=min_sim, margin=margin, top=[], selected_uids=[])
    if index is None:
        return [], {**trace, "status": unavailable}
    if bge_index is None and query_vector is None:
        return [], {**trace, "status": "unavailable:no_model"}
    if not query.strip() or (eligible is not None and not any(frame.uid in eligible for frame in index.frames)):
        return [], trace
    try:
        vector = bge_index.encode_query(query) if query_vector is None else query_vector
        ranked = index.rank(vector, eligible)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return [], {**trace, "status": f"error:{type(exc).__name__}"}
    selected, gap = select(ranked, min_sim, margin)
    trace.update(count=len(ranked), gap=round(gap, 4) if gap is not None else None,
                 top=[dict(image_id=still.image_id, uid=still.uid, similarity=round(similarity, 4))
                      for similarity, still in ranked[:5]])
    if selected is None:
        return [], trace
    similarity, still = selected
    trace.update(status="used", selected_uids=[still.uid])
    return [(similarity, still.reason(similarity))], trace
