"""Bounded cross-encoder scoring of the final RRF candidates."""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Callable, Mapping, Protocol

from .fusion import Fused, RRF_K, rrf_fuse

MODEL = "BAAI/bge-reranker-v2-m3"
MODEL_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MODEL_HASHES = {
    "config.json": "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a",
    "model.safetensors": "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
    "tokenizer.json": "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15",
    "tokenizer_config.json": "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4",
}
DEFAULT_WEIGHTS = {"first_stage": 1.0, "rerank_plot": 1.0, "rerank_scene": 1.0}
KINDS = ("plot", "scene")
MAX_QUERY_TOKENS = 64
DEFAULT_TOP = 8
DEFAULT_DOC_TOKENS = 128
DEFAULT_BATCH = 4
DEFAULT_TIMEOUT_S = 0.9
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")
_WORDS = re.compile(r"[\w]+(?:-[\w]+)*")
_BOUND_YEAR = re.compile(r"\b(?:(?:вышедш\w+|снят\w+|выпущенн\w+)\s+(?:в\s+)?|"
                         r"(?:(?:не\s+(?:позже|раньше|старше)|до|после|с|от)\s+))"
                         r"[12]\d{3}(?:\s*[-–—]\s*[12]\d{3})?(?:\s*(?:год[ауе]?|г\.?))?\b", re.I)
_YEAR_LITERAL = re.compile(r"(?:не\s+|в\s+)?[12]\d{3}(?:\s*[-–—]\s*[12]\d{3}|-х)?(?:\s+год\w*)?", re.I)
_BOUND_RATING = re.compile(r"\b(?:рейтинг\w*|оценк[аиуе])(?:\s+(?:иви|критиков|зрителей))?"
                           r"(?:\s+(?:не\s+)?(?:от|до|выше|ниже|меньше|больше|не\s+ниже))?\s+"
                           r"\d+(?:[,.]\d+)?%?", re.I)
_BOUND_AGE = re.compile(r"\b(?:для\s+(?:детей|реб[её]нка)|(?:не\s+(?:выше|старше|больше)\s+|до\s+|без\s+)?"
                        r"(?:0|6|12|16|18)\s*\+)", re.I)
_BOUND_TOP = re.compile(r"\bтоп[\s-]*\d+\b", re.I)
_FORMAT = re.compile(r"\b(?:фильм\w*|кино|сериал\w*|мультфильм\w*|мультсериал\w*|шоу)\b", re.I)
_INTRO = re.compile(r"^(?:(?:хочу\s+(?:посмотреть\s+)?|посоветуй\s+|подбери\s+|найди\s+|только\s+|"
                    r"(?:помню\s+)?(?:сцену|сцена|момент)\s*[,.:–—-]?\s*(?=где\b)))+", re.I)
_TRAILING_CONNECTOR = re.compile(r"(?:[\s,.;:–—-]+\b(?:и|или|но|зато|а))+$", re.I)
_AWARD_NAME = (r"оскар\w*|эмми|бафт\w*|bafta|сезар\w*|золот\w* глобус\w*|золот\w* пальмов\w* ветв\w*|"
               r"(?:кино)?преми\w*|наград\w*")
_AWARD_CLAIM = re.compile(
    r"(?:^|\b(?:фильм\w*|сериал\w*|лент\w*|картин\w*|кино) )(?:котор\w* )?"
    r"(?P<claim>(?:получи(?:вш\w*|л\w*)|удостоенн\w*|отмеченн\w*|выигра(?:вш\w*|л\w*)|номинированн\w*|"
    r"лауреат\w*|обладател\w*|номинант\w*|победител\w*) (?:на )?(?:(?:кино)?преми\w* )?"
    rf"(?P<award>{_AWARD_NAME})|оскароносн\w*)\b")


class Scorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@dataclass(frozen=True)
class RerankConfig:
    top: int = DEFAULT_TOP
    min_pool: int = 4
    max_doc_tokens: int = DEFAULT_DOC_TOKENS
    batch_size: int = DEFAULT_BATCH
    timeout_s: float = DEFAULT_TIMEOUT_S
    cache_size: int = 4096
    k: int = RRF_K
    weights: Mapping[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    def with_rank(self, rank_cfg) -> RerankConfig:
        weights = getattr(rank_cfg, "rrf_weights", {})
        return replace(self, k=getattr(rank_cfg, "rrf_k", RRF_K),
                       weights={name: weights.get(name, default) for name, default in DEFAULT_WEIGHTS.items()})


@dataclass(frozen=True)
class RerankSettings:
    mode: str = "auto"
    path: Path | None = None
    device: str = "cpu"
    config: RerankConfig = field(default_factory=RerankConfig)
    warning: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RerankSettings:
        env = os.environ if env is None else env
        mode = env.get("IVI_RERANK", "auto").strip().lower()
        if mode == "off":
            return cls(mode="off")
        try:
            device = env.get("IVI_RERANK_DEVICE", "cpu").strip().lower()
            path = env.get("IVI_RERANK_MODEL", "").strip()
            top = int(env.get("IVI_RERANK_TOP", str(DEFAULT_TOP)))
            doc_tokens = int(env.get("IVI_RERANK_DOC_TOKENS", str(DEFAULT_DOC_TOKENS)))
            batch = int(env.get("IVI_RERANK_BATCH", str(DEFAULT_BATCH)))
            timeout = float(env.get("IVI_RERANK_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
            if (mode not in {"on", "auto"} or device not in {"cpu", "mps", "cuda"}
                    or not 1 <= top <= 100 or not 32 <= doc_tokens <= 512
                    or not 1 <= batch <= 32 or not 0 < timeout <= 20):
                raise ValueError
        except ValueError:
            return cls(mode="off", warning="invalid_configuration")
        return cls(mode, Path(path) if path else None, device,
                   RerankConfig(top=top, max_doc_tokens=doc_tokens, batch_size=batch, timeout_s=timeout))

    def manifest(self, rank_cfg) -> dict:
        config = self.config.with_rank(rank_cfg)
        return {"mode": self.mode, "device": self.device, "top": config.top, "min_pool": config.min_pool,
                "max_doc_tokens": config.max_doc_tokens, "batch_size": config.batch_size,
                "timeout_s": config.timeout_s, "k": config.k, "weights": dict(config.weights)}


class CrossEncoderScorer:
    """The offline torch model returns logits, not calibrated probabilities."""

    def __init__(self, model_path: Path, *, device: str = "cpu", batch_size: int = DEFAULT_BATCH,
                 max_doc_tokens: int = DEFAULT_DOC_TOKENS):
        from sentence_transformers import CrossEncoder
        from torch.nn import Identity

        self._encoder = CrossEncoder(str(model_path), device=device, local_files_only=True,
                                     max_length=MAX_QUERY_TOKENS + max_doc_tokens + 4,
                                     activation_fn=Identity(), model_kwargs={"use_safetensors": True})
        self._batch_size = batch_size
        self._max_doc_tokens = max_doc_tokens
        self._model_lock = Lock()

    def _truncate(self, value: str, limit: int, *, document: bool = False) -> str:
        tokenizer = self._encoder.tokenizer
        tokens = tokenizer(value, add_special_tokens=False, truncation=True, max_length=limit + 1,
                           return_offsets_mapping=True)["offset_mapping"]
        if len(tokens) <= limit:
            return value
        prefix = value[:tokens[limit - 1][1]].rstrip()
        if document:
            # The first sentence holds the catalogue fields. Avoid falling back
            # to that sentence alone when a longer synopsis starts just after it.
            ends = [match.start() for match in _SENTENCE.finditer(prefix) if match.start() >= len(prefix) // 2]
            if ends:
                return prefix[:ends[-1]].rstrip()
        return prefix

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        with self._model_lock:
            texts = [(self._truncate(query, MAX_QUERY_TOKENS),
                      self._truncate(document, self._max_doc_tokens, document=True)) for query, document in pairs]
            return [float(score) for score in self._encoder.predict(
                texts, batch_size=self._batch_size, show_progress_bar=False)]


@dataclass
class RerankOutcome:
    order: list[Fused]
    status: str
    trace: dict


def load_configured(settings: RerankSettings) -> Reranker:
    from ..deployment import rerank_model_record

    artifact = rerank_model_record(settings.path)
    return Reranker(settings, artifact=artifact)


class Reranker:
    """A cache and one exclusive scoring slot shared by requests to a model."""

    def __init__(self, settings: RerankSettings | None = None, *, artifact: dict | None = None,
                 scorer: Scorer | None = None, loader: Callable[[], Scorer] | None = None):
        self.settings = settings or RerankSettings(mode="on")
        self.version = (artifact or {}).get("revision") or MODEL_REVISION
        self._scorer = scorer
        self._loader = loader
        self._failure = None
        if scorer is None and loader is None:
            if (artifact or {}).get("status") == "present":
                self._loader = self._load
            elif self.settings.mode != "off" and (self.settings.path is not None or self.settings.mode == "on"):
                self._failure = ("unavailable:load_failed" if (artifact or {}).get("status") == "invalid"
                                 else "unavailable:no_model")
        self._slot = Lock()
        self._cache_lock = Lock()
        self._cache: OrderedDict[tuple[str, str, str], float] = OrderedDict()

    @property
    def active(self) -> bool:
        return self.settings.mode != "off" and (self._scorer is not None or self._loader is not None
                                                or self._failure is not None)

    def _load(self) -> Scorer:
        cfg = self.settings.config
        return CrossEncoderScorer(self.settings.path, device=self.settings.device, batch_size=cfg.batch_size,
                                  max_doc_tokens=cfg.max_doc_tokens)

    def health(self) -> dict:
        if not self.active:
            state = "off"
        elif self._failure:
            state = "unavailable"
        else:
            state = "ready" if self._scorer is not None else "loading"
        result = {"rerank": state, "rerank_model": MODEL if self.active else None}
        if warning := self.settings.warning or self._failure:
            result["rerank_warning"] = warning
        return result

    def _ensure_model(self) -> None:
        if self._scorer is None and self._loader is not None and not self._failure:
            try:
                self._scorer = self._loader()
            except Exception:
                self._failure = "unavailable:load_failed"

    def prepare(self) -> None:
        if self._loader is None or self._scorer is not None or self._failure or not self._slot.acquire(False):
            return

        def warm() -> None:
            try:
                self._ensure_model()
            finally:
                self._slot.release()

        self._start_worker(warm)

    def _start_worker(self, target: Callable[[], None]) -> bool:
        try:
            Thread(target=target, name="reranker", daemon=True).start()
        except RuntimeError:
            self._slot.release()
            return False
        return True

    def _cache_key(self, pair: tuple[str, str]) -> tuple[str, str, str]:
        query, document = pair
        return self.version, hashlib.sha256(query.encode()).hexdigest(), hashlib.sha256(document.encode()).hexdigest()

    def evaluate(self, pairs: list[tuple[str, str]], cfg: RerankConfig,
                 deadline: float) -> tuple[dict[tuple[str, str], float], str | None, int]:
        if self._failure:
            return {}, self._failure, 0
        if perf_counter() >= deadline:
            return {}, "timeout", 0
        keys = {pair: self._cache_key(pair) for pair in pairs}
        values = {}
        with self._cache_lock:
            for pair, key in keys.items():
                if key in self._cache:
                    values[pair] = self._cache[key]
                    self._cache.move_to_end(key)
        cache_hits = len(values)
        missing = [pair for pair in keys if pair not in values]
        if not missing:
            return values, None, cache_hits
        if not self._slot.acquire(False):
            return {}, "busy", cache_hits

        done = Event()
        results_lock = Lock()
        error = None

        def calculate() -> None:
            nonlocal error
            try:
                self._ensure_model()
                if self._failure or self._scorer is None:
                    error = self._failure or "unavailable:no_model"
                    return
                for start in range(0, len(missing), cfg.batch_size):
                    if perf_counter() >= deadline:
                        break
                    batch = missing[start:start + cfg.batch_size]
                    scores = [float(score) for score in self._scorer.score(batch)]
                    if len(scores) != len(batch) or not all(math.isfinite(score) for score in scores):
                        raise ValueError("Invalid reranker scores")
                    if perf_counter() >= deadline:
                        break
                    completed = dict(zip(batch, scores))
                    with results_lock:
                        values.update(completed)
                    with self._cache_lock:
                        for pair, score in completed.items():
                            key = keys[pair]
                            self._cache[key] = score
                            self._cache.move_to_end(key)
                        while len(self._cache) > cfg.cache_size:
                            self._cache.popitem(last=False)
            except Exception as exc:
                error = f"error:{type(exc).__name__}"
            finally:
                self._slot.release()
                done.set()

        if not self._start_worker(calculate):
            return {}, "error:RuntimeError", cache_hits
        done.wait(max(0.0, deadline - perf_counter()))
        with results_lock:
            completed = values.copy()
        status = error or ("timeout" if len(completed) < len(keys) else None)
        return completed, status, cache_hits

    def rank(self, fused: list[Fused], *, query_texts: dict[str, str],
             documents: Callable[[str, str], str | None], rank_cfg, deadline: float,
             skip: str | None = None, protected: set[str] | None = None) -> RerankOutcome:
        return rerank_fused(fused, query_texts=query_texts, documents=documents, scorer=self,
                            cfg=self.settings.config.with_rank(rank_cfg), deadline=deadline,
                            skip=skip, protected=protected)


def _sigmoid(score: float) -> float:
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    value = math.exp(score)
    return value / (1.0 + value)


def rerank_fused(fused: list[Fused], *, query_texts: dict[str, str],
                 documents: Callable[[str, str], str | None], scorer: Scorer | Reranker,
                 cfg: RerankConfig, deadline: float,
                 skip: str | None = None, protected: set[str] | None = None) -> RerankOutcome:
    """Score the eligible head and add RRF votes. Positions outside the scored head are immutable."""
    started = perf_counter()
    deadline = min(deadline, started + cfg.timeout_s)
    runtime = scorer if isinstance(scorer, Reranker) else Reranker(scorer=scorer)
    queries = {kind: query_texts[kind].strip() for kind in KINDS if query_texts.get(kind, "").strip()}
    limit = min(cfg.top, len(fused))
    start = max((i + 1 for i, item in enumerate(fused[:limit]) if item.uid in (protected or ())), default=0)
    pool = fused[start:limit]
    trace = {"model": MODEL, "version": runtime.version, "pool": len(pool), "scored": 0,
             "weights": {name: cfg.weights.get(name, weight) for name, weight in DEFAULT_WEIGHTS.items()},
             "top": {"before": [{"uid": item.uid, "rrf_rank": i} for i, item in enumerate(pool, start + 1)],
                     "after": []}}

    def finish(status: str, order: list[Fused] = fused) -> RerankOutcome:
        trace["status"] = status
        trace["ms"] = round((perf_counter() - started) * 1000, 3)
        return RerankOutcome(order, status, trace)

    if skip:
        return finish(skip)
    if not queries:
        return finish("skipped:no_text")
    if len(pool) < cfg.min_pool:
        return finish("skipped:exact_match" if start else "skipped:small_pool")
    if runtime._failure:
        return finish(runtime._failure)
    if perf_counter() >= deadline:
        return finish("timeout")

    by_uid = {}
    try:
        for item in pool:
            if perf_counter() >= deadline:
                return finish("timeout")
            pairs = []
            for kind, query in queries.items():
                if document := documents(item.uid, kind):
                    pairs.append((kind, (query, document)))
            by_uid[item.uid] = pairs
    except Exception as exc:
        return finish(f"error:{type(exc).__name__}")
    all_pairs = [pair for pairs in by_uid.values() for _, pair in pairs]
    if sum(bool(pairs) for pairs in by_uid.values()) < cfg.min_pool:
        return finish("skipped:small_pool")

    trace.update({f"{kind}_text": query for kind, query in queries.items()})
    values, failure, trace["cache_hits"] = runtime.evaluate(all_pairs, cfg, deadline)
    if failure and failure != "timeout":
        return finish(failure)

    head = []
    scored = 0
    logs = {kind: {} for kind in queries}
    for item in pool:
        pairs = by_uid[item.uid]
        if any(pair not in values for _, pair in pairs):
            break
        head.append(item)
        scored += bool(pairs)
        for kind, pair in pairs:
            logs[kind][item.uid] = values[pair]
    trace["scored"] = scored
    if scored < cfg.min_pool:
        return finish("timeout")

    positions = {item.uid: i for i, item in enumerate(head, 1)}
    first = {item.uid: item for item in head}
    sources = {f"rerank_{kind}": sorted(scores, key=lambda uid: (-round(scores[uid], 4), positions[uid], uid))
               for kind, scores in logs.items() if scores and trace["weights"][f"rerank_{kind}"] > 0}
    if not sources or trace["weights"]["first_stage"] <= 0:
        return finish("skipped:no_text")
    lists = {"first_stage": list(positions), **sources}
    combined = rrf_fuse(lists, trace["weights"], k=cfg.k)
    combined.sort(key=lambda item: (-item.score, positions[item.uid], item.uid))
    labels = {"first_stage": "rerank.first_stage", "rerank_plot": "rerank.plot", "rerank_scene": "rerank.scene"}
    out = [Fused(item.uid, item.score, {**first[item.uid].parts, **{labels[k]: v for k, v in item.parts.items()}},
                 {**first[item.uid].ranks, **{labels[k]: v for k, v in item.ranks.items()}}) for item in combined]
    trace["partial"] = len(head) < len(pool)
    trace["lists"] = {key: len(value) for key, value in lists.items()}
    trace["top"]["after"] = [{"uid": item.uid, "rrf_rank": positions[item.uid] + start, "final_rank": position,
                             **{kind: {"logit": round(scores[item.uid], 4),
                                       "probability": round(_sigmoid(scores[item.uid]), 6),
                                       "rank": item.ranks[f"rerank.{kind}"]}
                                for kind, scores in logs.items() if item.uid in scores and f"rerank.{kind}" in item.ranks}}
                            for position, item in enumerate(out, start + 1)]
    return finish("used", [*fused[:start], *out, *fused[start + len(head):]])


def plot_document(item, facts=()) -> str | None:
    content = " ".join(text.strip() for text in (item.synopsis, *facts) if text and text.strip())
    if not content:
        return None
    fields = [str(item.year_from) if item.year_from else "", ", ".join(item.genres), item.country or ""]
    identity = ", ".join(value for value in fields if value)
    return f"{item.title}{f' ({identity})' if identity else ''}. {content}"


def scene_document(uid: str, reasons) -> str | None:
    for reason in reasons:
        if (reason.kind == "scene" and getattr(reason, "uid", None) == uid
                and getattr(reason, "manifest_ref", None) and getattr(reason, "end_ms", 0) > getattr(reason, "start_ms", 0)):
            return reason.text.removeprefix("Похожий фрагмент реплик. ").removeprefix("Похожая по смыслу реплика. ")
    return None


@lru_cache(maxsize=1)
def _genre_subjects() -> set[tuple[str, ...]]:
    from ..data import CANONICAL_GENRES
    from ..text import stems

    # Restrict aliases to labels people use as genres. A doctor or a lover is still a plot subject.
    return {tuple(stems(label)) for label in (*CANONICAL_GENRES, "война", "мистика", "экшен", "хоррор")}


def has_catalogue_qualifier(constraints) -> bool:
    return bool(constraints.genres_all or constraints.genres_any or constraints.countries_any or constraints.tags_all
                or constraints.year_min is not None or constraints.year_max is not None)


def plot_subject(text: str, *, source: str, catalogue_selection: bool, query: str = "") -> str:
    """Only independent plot evidence can vote in the second RRF."""
    from ..text import normalize, stems

    terms = tuple(stems(text))
    if catalogue_selection and terms in _genre_subjects():
        from ..query import parse_query

        # A planner may abbreviate a detailed plot in its search terms. The
        # viewer's source span must also reduce to just a genre.
        plan = parse_query(source)
        if not plan.not_terms and tuple(stems(plan.semantic_text)) in ((), terms):
            return ""
    # Read the full utterance when the call quotes it. This distinguishes prizes
    # won by a film from a story about a character who wins the same prize.
    utterance = normalize(query)
    source = normalize(source)
    claim = _AWARD_CLAIM.search(utterance if source in utterance else source)
    if claim:
        if set(terms) <= set(stems(claim["claim"])):
            return ""
        normalized = normalize(text)
        remainder = normalized
        for part in (claim["claim"], claim["award"]):
            if part:
                remainder = re.sub(r"\b" + re.escape(part) + r"\b", " ", remainder)
        if remainder != normalized:
            return " ".join(remainder.split())
    return text


def positive_text(text: str, *, exclusions=(), filters=(), formats=False, expressions=()) -> str:
    """Remove identified filter phrases without discarding standalone plot numbers."""
    from ..text import stems
    from ..viewer_intent import detect_viewer_intent

    intent = detect_viewer_intent(text)
    for span in reversed(intent.spans):
        if span.role in {"plot_exclusion", "situation", "effect", "tone_exclusion", "viewing_goal"}:
            text = text[:span.start] + " " * (span.end - span.start) + text[span.end:]
    for expression in expressions:
        if expression:
            text = re.sub(r"(?<!\w)" + re.escape(expression.strip()) + r"(?!\w)", " ", text, flags=re.I)
    excluded = set(exclusions)
    filtered = {word for value in filters for word in stems(value)}
    removed = excluded | filtered

    def remove_word(match: re.Match) -> str:
        words = stems(match[0], drop_stop=False)
        return " " if words and words[0] in removed else match[0]

    if formats:
        text = _FORMAT.sub(" ", text)
    text = _WORDS.sub(remove_word, text).strip(" ,.;:…–—-")
    text = _INTRO.sub("", text)
    text = _TRAILING_CONNECTOR.sub("", text)
    return " ".join(text.strip(" ,.;:…–—-").split())


def catalogue_expressions(source: str, *, years=(), rating=False, age=False, duration=False, top=False) -> list[str]:
    from ..session_search import LONG_EVENING, TIME, TIME_APPROX, TIME_POSTFIX

    fields = ((_BOUND_RATING, rating), (_BOUND_AGE, age), (_BOUND_TOP, top),
              (TIME, duration), (TIME_POSTFIX, duration), (TIME_APPROX, duration), (LONG_EVENING, duration))
    expressions = [match[0].strip() for pattern, enabled in fields if enabled for match in pattern.finditer(source)]
    bounds = {value + offset for value in years if value is not None for offset in (-1, 0, 1)}
    if bounds:
        # A nearby year cap can sit next to a different year in a plot description.
        matches = [*_BOUND_YEAR.finditer(source), _YEAR_LITERAL.fullmatch(source.strip(" ,.!?"))]
        expressions.extend(match[0].strip() for match in matches if match and
                           {int(value) for value in re.findall(r"\b[12]\d{3}\b", match[0])} <= bounds)
    return expressions


def planner_texts(calls, query: str = "") -> dict[str, str]:
    from ..arc_search import arc_matches, requested_arcs
    from ..text import normalize, stems

    segments: dict[str, dict[str, str]] = {kind: {} for kind in KINDS}
    exclusions, filters, expressions = set(), [], []
    formats = False
    catalogue_selection = False
    for call in calls:
        if call.tool == "catalog_filter":
            catalogue_selection |= call.required and has_catalogue_qualifier(call)
            filters.extend((*call.genres_all, *call.genres_any, *call.genres_not, *call.categories_any,
                            *call.tags_all, *call.tags_not, *call.countries_any, *call.countries_not))
            expressions.extend(catalogue_expressions(
                call.source, years=(call.year_min, call.year_max, *(year for pair in call.excluded_year_ranges for year in pair)),
                age=call.age_max is not None, rating=call.rating_min is not None or call.rating_max is not None,
                duration=call.min_minutes is not None or call.max_minutes is not None, top=call.top_n is not None))
            formats |= bool(call.kinds or call.categories_any)
        elif call.tool in ("catalog_text", "plot_dense"):
            exclusions.update(word for term in call.exclude_terms for word in stems(term))
        elif call.tool == "tone_profile":
            if call.situation:
                expressions.append(call.situation)
            requests = requested_arcs((call,))
            if requests:
                expressions.extend(match.group() for field, value, match in arc_matches(call.source)
                                   if requests.get(field) == value)
    for call in calls:
        if call.tool in ("catalog_text", "plot_dense"):
            kind, text = "plot", call.query
        elif call.tool == "scene_dense":
            kind, text = "scene", call.description
        else:
            continue
        text = positive_text(text, exclusions=exclusions, filters=filters, formats=formats, expressions=expressions)
        if kind == "plot":
            text = plot_subject(text, source=call.source, query=query,
                                catalogue_selection=catalogue_selection and not exclusions)
        if text:
            segments[kind].setdefault(normalize(text), text)
    return {kind: ". ".join(values.values()) for kind, values in segments.items() if values}
