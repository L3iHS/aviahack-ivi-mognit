"""Find catalog synopses resembling a remembered plot, optionally using local E5."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import re
from pathlib import Path
import tempfile
from threading import Lock

import numpy as np

from .data import load_catalog
from .scene_vectors import DIMENSION, MAX_TOKENS, MODEL_REVISION, _encoder
from .text import normalize, stems
from .types import Item

VERSION = "plot-e5-v1"
LOG = logging.getLogger(__name__)


def _documents(items: Iterable[Item]) -> list[Item]:
    docs = sorted((item for item in items if item.synopsis.strip()), key=lambda item: item.uid)
    if len({item.uid for item in docs}) != len(docs):
        raise ValueError("Duplicate catalog UID")
    return docs


def _metadata(docs: list[Item]) -> dict:
    payload = [(doc.uid, doc.title, doc.synopsis) for doc in docs]
    checksum = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    return dict(version=VERSION, revision=MODEL_REVISION, max_tokens=MAX_TOKENS, catalog_sha256=checksum)


def build_index(items: Iterable[Item], output: str | Path, model_path: str | Path,
                batch_size: int = 32, device: str = "cpu") -> None:
    docs = _documents(items)
    model = _encoder(model_path, device)
    passages = [f"passage: {doc.title}. {doc.synopsis}" for doc in docs]
    embeddings = model.encode(passages, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            np.savez(tmp, embeddings=embeddings.astype(np.float16),
                     uids=np.array([doc.uid for doc in docs]), metadata=json.dumps(_metadata(docs)))
            tmp.flush()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)


@dataclass(frozen=True)
class PlotMatch:
    uid: str
    score: float
    excerpt: str
    match_kind: str


# Equivalent colloquial terms and descriptive phrases. Each group yields one
# unit, so a four-word paraphrase cannot earn four independent matches.
_EQUIVALENTS = (
    ("колясочник", "колясочница", "инвалидное кресло", "инвалидная коляска", "инвалид колясочник",
     "человек на коляске", "человек в коляске", "инвалид в коляске"),
    ("аристократ", "дворянин"),
    ("парень", "парня", "парню"),
    ("нанимает", "нанял", "нанимать", "берет на работу", "взял на работу"),
    ("богач", "богатый", "богатей", "состоятельный", "миллионер"),
    ("помощник", "ассистент"),
    ("темнокожий", "чернокожий", "негр", "негритянка"),
    ("инвалид", "человек с инвалидностью", "человек с ограниченными возможностями"),
    ("зэк", "заключенный", "арестант"),
    ("полицейский", "коп", "мент", "милиционер"),
    ("таксист", "водитель такси"),
    ("тюрьма", "тюряга"),
    ("летчик", "пилот"),
    ("подлодка", "субмарина", "подводная лодка"),
    ("пришелец", "инопланетянин"),
    ("репортер", "журналист", "корреспондент"),
    ("пес", "псы", "собака"),
    ("дтп", "авария", "автокатастрофа"),
    ("самолет", "авиалайнер"),
    ("наемный убийца", "киллер"),
    ("похитить", "похитил", "похищает", "похищение"),
    ("ограбить", "ограбил", "ограбление"),
    ("пожарный", "пожарник"),
)
_PHRASES = {tuple(stems(phrase)): group[0] for group in _EQUIVALENTS for phrase in group}
_MAX_PHRASE = max(map(len, _PHRASES))
_QUERY_FILLER = set(stems("помню запомнилось назывался название герой главный кажется там был история сюжет который"))


def _units(text: str, *, is_synopsis: bool = False) -> set[str]:
    words = stems(text)
    result = set()
    i = 0
    while i < len(words):
        for size in range(min(_MAX_PHRASE, len(words) - i), 0, -1):
            term = _PHRASES.get(tuple(words[i:i + size]))
            if term:
                result.add(term)
                i += size
                break
        else:
            result.add(words[i])
            i += 1
    # A wheelchair supports a broader disability query. The reverse would
    # introduce a specific detail that the synopsis does not establish.
    if is_synopsis and "колясочник" in result:
        result.add("инвалид")
    return result - _QUERY_FILLER


class PlotSearch:
    def __init__(self, items: Iterable[Item], *, index_path: str | Path | None = None,
                 model_path: str | Path | None = None):
        self._docs = _documents(items)
        self._terms = [_units(doc.synopsis, is_synopsis=True) for doc in self._docs]
        self._countries = [frozenset(stems(doc.country or "")) for doc in self._docs]
        self._country_terms = {word for country in self._countries for word in country}
        counts = Counter(unit for terms in self._terms for unit in terms)
        self._idf = {unit: self._weight(count) for unit, count in counts.items()}
        self._vectors = None
        self._model = None
        self._lock = Lock()
        self._model_path = model_path
        if bool(index_path) != bool(model_path):
            raise ValueError("Both plot index and local model paths are required for E5")
        if index_path is not None:
            with np.load(index_path, allow_pickle=False) as archive:
                if (json.loads(archive["metadata"].item()) != _metadata(self._docs)
                        or archive["uids"].tolist() != [doc.uid for doc in self._docs]):
                    raise ValueError("Plot index does not match the catalog or model revision")
                vectors = archive["embeddings"].astype(np.float32)
                if (vectors.shape != (len(self._docs), DIMENSION) or not np.isfinite(vectors).all()
                        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.005)):
                    raise ValueError("Invalid plot embeddings")
                self._vectors = vectors

    def _weight(self, frequency: int) -> float:
        return min(7.0, math.log1p((len(self._docs) + 1) / (frequency + 1)))

    @property
    def vector_version(self) -> str | None:
        return VERSION if self._vectors is not None else None

    def _cosines(self, query: str):
        if self._vectors is None:
            return None
        with self._lock:
            vectors = self._vectors
            if vectors is None:
                return None
            try:
                if self._model is None:
                    self._model = _encoder(self._model_path, "cpu")
                vector = self._model.encode(["query: " + query], normalize_embeddings=True,
                                            show_progress_bar=False)[0]
            except (ImportError, OSError, RuntimeError, ValueError):
                LOG.warning("Optional plot encoder failed", exc_info=True)
                self._vectors, self._model = None, None
                return None
        return vectors @ vector

    def search(self, query: str, allowed_uids: set[str] | None = None, limit: int = 10) -> list[PlotMatch]:
        units = _units(query)
        if not units or limit <= 0 or allowed_uids == set():
            return []
        rows = [i for i, doc in enumerate(self._docs) if allowed_uids is None or doc.uid in allowed_uids]
        if not rows:
            return []
        weights = {unit: self._idf.get(unit, self._weight(0)) for unit in units}
        # "Из Франции" can describe a character or a production. A matching
        # production country is a secondary cue, only with a plot anchor.
        origin_words = {word for name in re.findall(r"\bиз ([а-яa-z-]+)", normalize(query))
                        for word in stems(name)} & self._country_terms
        total = sum(weights.values())
        cosines = self._cosines(query)
        matches = []
        for i in rows:
            matched = units & self._terms[i]
            share = sum(weights[unit] for unit in matched) / total
            origin = (origin_words & self._countries[i]) - matched
            context = sum(weights[unit] for unit in origin if unit in weights) / total
            coverage = share + 0.65 * context
            # Repeated synonyms count once. Long recollections can contain
            # extra details beyond the short catalog synopsis.
            lexical = coverage * min(1., .50 + .22 * len(matched))
            cosine = float(cosines[i]) if cosines is not None else 0.
            if (len(matched) >= 2 and share >= .33) or (matched and coverage >= .70):
                score = min(1., lexical + max(0., cosine - .80))
                kind = "lexical"
            elif cosines is not None and cosine >= .86:
                score = min(.90, .38 + (cosine - .86) * 5 + .18 * share)
                kind = "semantic"
            else:
                continue
            doc = self._docs[i]
            matches.append(PlotMatch(doc.uid, score, doc.synopsis, kind))
        matches.sort(key=lambda hit: (-hit.score, hit.uid))
        return matches[:limit]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/ivi.db")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build_index(load_catalog(args.db), args.output, args.model, device=args.device)
