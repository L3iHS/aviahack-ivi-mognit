"""Эмоциональная дуга по репликам. Модель нужна только для офлайн-сборки."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import random
import re
from statistics import mean

from .emotion_model import LABELS, MAX_TOKENS, MODEL_REPO, MODEL_REVISION, WEIGHTS_SHA256
from .mood import ROOT, _catalog_hash
from .scene_search import parse_srt
from .scene_vectors import SUBTITLE_CREDITS
from .text import normalize
from .types import Item

VERSION = "emotion-arc-v1"
EMOTION_ARC_PATH = ROOT / "data/emotion_arcs.jsonl"
SUBTITLE_MANIFEST_PATH = ROOT / "subtitles/manifest.csv"
SHAPE_TEMPLATES = {
    "rags_to_riches": (-1, 1), "riches_to_rags": (1, -1),
    "man_in_hole": (1, -1, 1), "icarus": (-1, 1, -1),
    "cinderella": (-1, 1, -1, 1), "oedipus": (1, -1, 1, -1),
}
SHAPE_DESCRIPTIONS = {
    "rags_to_riches": "Постепенный подъём", "riches_to_rags": "Постепенный спад",
    "man_in_hole": "Спад и подъём", "icarus": "Подъём и спад",
    "cinderella": "Подъём в начале, спад в середине, подъём к финалу",
    "oedipus": "Спад в начале, подъём в середине, спад к финалу",
    "unclear": "По репликам устойчивая форма не определилась",
}
_OPPOSITE_SHAPES = {"rags_to_riches": "riches_to_rags", "riches_to_rags": "rags_to_riches",
                    "man_in_hole": "icarus", "icarus": "man_in_hole", "cinderella": "oedipus", "oedipus": "cinderella"}
CAVEATS = ("Построено по эмоциональной окраске реплик. Музыка, изображение и сцены без слов не учитываются.",)
_TRACK_CREDITS = re.compile(r"^(?:русские субтитры на\b|перевод\s*:)", re.I)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MODEL_PREFIX = f"{MODEL_REPO}@{MODEL_REVISION}:sha256:"
Cue = tuple[str, int, int, str]
TokenCounts = Callable[[Sequence[str]], Sequence[int]]


@dataclass(frozen=True)
class ArcParams:
    max_cues: int = 6
    max_ms: int = 30_000
    max_gap_ms: int = 20_000
    points: int = 20
    smoothing_radius: int = 1
    valence: str = "mean_positive_minus_mean_negative"

    def as_record(self):
        params = asdict(self)
        params["window"] = {key: params.pop(key) for key in ("max_cues", "max_ms", "max_gap_ms")}
        params["window"]["max_tokens"] = MAX_TOKENS
        params["intensity"] = "1-neutral"
        params["smoothing"] = "moving_average_on_supported_bins"
        params["thresholds"] = {
            "sparse_windows_lt": 2, "shape_min_supported_share": 0.6, "shape_min_range": 0.06,
            "shape_min_fit": 0.65, "shape_min_margin": 0.10, "shape_null_p_max": 0.05,
            "ending_start": 0.85, "ending_min_supported": 2, "ending_min_difference": 0.035,
            "middle_range": [0.35, 0.65], "middle_min_supported": 3,
            "opening_end": 0.25, "opening_min_supported": 3, "opening_rest_min_supported": 5,
            "opening_min_intensity_difference": 0.04, "opening_min_relative_density_difference": 0.15,
            "dark_valence_max": -0.10,
        }
        return params


@dataclass(frozen=True)
class TrackBinding:
    file: str
    manifest_row: int
    release: str
    url: str
    imdb_id: str
    match: str
    sha256: str = ""


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    text: str
    cue_ids: tuple[str, ...]


@dataclass(frozen=True)
class ArcMatch:
    field: str
    value: str
    direction: int
    reason: str


def track_bindings(path: Path, uids: set[str]) -> dict[str, TrackBinding]:
    """Связь с полной русской дорожкой из каталожного манифеста."""
    tracks, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        required = {"status", "subtitle_source", "ivi_id", "srt_file", "release", "source_url", "imdb_id", "match"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Invalid subtitle manifest columns")
        for number, row in enumerate(reader, 2):
            uid = f"m:{row['ivi_id']}"
            if uid not in uids or row["status"] != "saved" or row["subtitle_source"] != "OpenSubtitles":
                continue
            if uid in seen:
                tracks.pop(uid, None)
                continue
            seen.add(uid)
            if row["srt_file"] != f"{row['ivi_id']}.ru.srt" or not row["release"]:
                continue
            tracks[uid] = TrackBinding(row["srt_file"], number, row["release"], row["source_url"],
                                       row["imdb_id"], row["match"], row.get("sha256") or "")
    return tracks


def read_track(path: Path, expected_sha: str, excluded: Sequence[str] = ()) -> tuple[list[Cue], dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Subtitle checksum mismatch: {path.name}")
    parsed, invalid = parse_srt(raw.decode("utf-8-sig"))
    rejected = set(excluded)
    if not rejected.issubset(cue[0] for cue in parsed):
        raise ValueError(f"Unknown non-dialogue cue in {path.name}")
    cues = [cue for cue in parsed if cue[0] not in rejected and not _TRACK_CREDITS.match(cue[3])
            and not SUBTITLE_CREDITS.match(normalize(cue[3]))]
    if not cues:
        raise ValueError(f"No usable dialogue: {path.name}")
    return cues, {"first_cue_ms": cues[0][1], "last_cue_ms": max(cue[2] for cue in cues),
                  "valid_cues": len(cues), "invalid_blocks": invalid, "discarded_non_dialogue": len(parsed) - len(cues)}


def _window(cues: Sequence[Cue]) -> Window:
    return Window(cues[0][1], max(cue[2] for cue in cues), " ".join(cue[3] for cue in cues),
                  tuple(cue[0] for cue in cues))


def _split_words(cue: Cue, token_counts: TokenCounts) -> list[Window]:
    """Одиночная длинная реплика сохраняет интервал при разбиении текста."""
    words = cue[3].split()
    result = []
    while words:
        lo, hi = 0, len(words)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if token_counts([" ".join(words[:mid])])[0] <= MAX_TOKENS:
                lo = mid
            else:
                hi = mid - 1
        if not lo:
            raise ValueError(f"Cannot fit a single subtitle word in the token budget: {cue[0]}")
        result.append(_window([(cue[0], cue[1], cue[2], " ".join(words[:lo]))]))
        words = words[lo:]
    return result


def dialogue_windows(cues: Sequence[Cue], params: ArcParams, token_counts: TokenCounts) -> list[Window]:
    """Непересекающиеся группы реплик по времени, числу реплик и токенам."""
    groups, group = [], []
    last_end = 0
    for cue in cues:
        if group and (len(group) >= params.max_cues or cue[1] - last_end > params.max_gap_ms
                      or cue[2] - group[0][1] > params.max_ms):
            groups.append(group)
            group = []
        last_end = max(last_end, cue[2]) if group else cue[2]
        group.append(cue)
    if group:
        groups.append(group)
    candidates = [_window(group) for group in groups]
    result = []
    for group, window, count in zip(groups, candidates, token_counts([row.text for row in candidates]), strict=True):
        if count <= MAX_TOKENS:
            result.append(window)
            continue
        while group:
            prefixes = [_window(group[:length]) for length in range(1, len(group) + 1)]
            counts = token_counts([row.text for row in prefixes])
            fits = [idx for idx, count in enumerate(counts) if count <= MAX_TOKENS]
            if not fits:
                result.extend(_split_words(group[0], token_counts))
                group = group[1:]
                continue
            end = fits[-1]
            result.append(prefixes[end])
            group = group[end + 1:]
    return result


def _coverage(cues: Sequence[Cue], start: int, end: int) -> float:
    covered, last_end = 0, start
    for _, cue_start, cue_end, _ in cues:
        if cue_start >= end:
            break
        next_end = min(cue_end, end)
        covered += max(0, next_end - max(cue_start, last_end))
        last_end = max(last_end, next_end)
    return covered / (end - start)


def _template_value(anchors, fraction):
    left = min(len(anchors) - 2, int(fraction * (len(anchors) - 1)))
    f = fraction * (len(anchors) - 1) - left
    return anchors[left] + f * (anchors[left + 1] - anchors[left])


def window_valence(scores, formula):
    positive = (scores[1], scores[3])
    negative = (scores[2], *scores[4:])
    if formula == "max_positive_minus_max_negative":
        return max(positive) - max(negative)
    return mean(positive) - mean(negative)


def _correlation(a, b):
    avg_a, avg_b = mean(a), mean(b)
    left = [x - avg_a for x in a]
    right = [y - avg_b for y in b]
    length = (sum(x*x for x in left) * sum(y*y for y in right)) ** 0.5
    return max(-1.0, min(1.0, sum(x*y for x, y in zip(left, right, strict=True)) / length)) if length else 0.0


def _shape(curve, size, thresholds):
    if len(curve) < max(2, ceil(size * thresholds["shape_min_supported_share"])):
        return {"code": "unclear", "fit": None, "runner_up": None}
    fractions = [(index + 0.5) / size for index in curve]
    values = list(curve.values())
    ranked = sorted(((_correlation(values, [_template_value(anchors, f) for f in fractions]), code)
                     for code, anchors in SHAPE_TEMPLATES.items()), reverse=True)
    (fit, best), (second_fit, second) = ranked[:2]
    clear = (max(values) - min(values) >= thresholds["shape_min_range"] and fit >= thresholds["shape_min_fit"]
             and fit - second_fit >= thresholds["shape_min_margin"])
    return {"code": best if clear else "unclear", "best": best, "fit": fit,
            "runner_up": {"code": second, "fit": second_fit}}


class ArcAnalysis:
    """Общие интервалы и веса для основной кривой и нулевого контроля."""

    def __init__(self, track: Sequence[Cue], windows: Sequence[Window], params: ArcParams):
        self.params = params
        self.thresholds = params.as_record()["thresholds"]
        start, end = track[0][1], max(cue[2] for cue in track)
        duration = end - start
        if duration < params.points:
            raise ValueError("The subtitle track is too short to divide into time bins")
        self.edges = [start + (duration * i + params.points - 1) // params.points for i in range(params.points + 1)]
        self.coverage = [_coverage(track, a, b) for a, b in zip(self.edges, self.edges[1:])]
        self.groups: list[list[int]] = [[] for _ in range(params.points)]
        for index, window in enumerate(windows):
            center = (window.start + window.end) // 2
            self.groups[min(params.points - 1, (center - start) * params.points // duration)].append(index)
        self.weights = [len(window.text) for window in windows]

    def _smooth(self, raw):
        radius = self.params.smoothing_radius
        smoothed = {i: mean(raw[j] for j in range(i - radius, i + radius + 1) if j in raw) for i in raw}
        center = mean(smoothed.values()) if smoothed else 0.0
        return {i: valence - center for i, valence in smoothed.items()}

    def _means(self, columns, order):
        for group in self.groups:
            indices = [order[index] for index in group]
            weight = sum(self.weights[i] for i in indices)
            yield tuple(sum(values[i] * self.weights[i] for i in indices) / weight
                        for values in columns) if weight else None

    def _valences(self, scores):
        return [window_valence(row, self.params.valence) for row in scores]

    def check_shape(self, scores, observed_fit, *, repetitions=100, seed=50045):
        order = list(range(len(self.weights)))
        rng = random.Random(seed)
        exceed = 0
        valence = self._valences(scores)
        for _ in range(repetitions):
            rng.shuffle(order)
            raw = {i: row[0] for i, row in enumerate(self._means((valence,), order))
                   if len(self.groups[i]) >= self.thresholds["sparse_windows_lt"]}
            fit = _shape(self._smooth(raw), self.params.points, self.thresholds)["fit"]
            exceed += fit is not None and fit >= observed_fit
        return {"repetitions": repetitions, "seed": seed, "at_least_observed": exceed,
                "p": (exceed + 1) / (repetitions + 1)}

    def describe(self, scores):
        size = self.params.points
        thresholds = self.thresholds
        points = []
        raw = {}
        columns = (self._valences(scores), *zip(*scores, strict=True))
        for i, row in enumerate(self._means(columns, range(len(scores)))):
            counts = len(self.groups[i])
            sparse = counts < thresholds["sparse_windows_lt"]
            valence, labels = (row[0], row[1:]) if row is not None else (None, None)
            if not sparse:
                raw[i] = valence
            points.append({"i": i, "range_ms": self.edges[i:i + 2], "windows": counts, "coverage": self.coverage[i],
                           "sparse": sparse, "valence": valence, "intensity": 1 - labels[0] if labels else None,
                           "labels_mean": dict(zip(LABELS, labels, strict=True)) if labels else None})
        curve = self._smooth(raw)
        known = sorted(curve)
        for point in points:
            i = point["i"]
            if not known:
                point["valence_smooth"] = None
                continue
            left = max((j for j in known if j <= i), default=known[0])
            right = min((j for j in known if j >= i), default=known[-1])
            frac = (i - left) / (right - left) if left != right else 0
            point["valence_smooth"] = curve[left] + frac * (curve[right] - curve[left])
        regions = {i: (i + 0.5) / size for i in known}
        ending, lift = _ending(curve, regions, thresholds)
        return {"points": points, "shape": _shape(curve, size, thresholds), "ending": ending,
                "opening": _opening(points, regions, thresholds), "ending_lift": lift,
                "dark_share": mean(valence <= thresholds["dark_valence_max"] for valence in raw.values()) if raw else None}


def _ending(curve, regions, thresholds):
    end = [curve[i] for i, f in regions.items() if f >= thresholds["ending_start"]]
    lo, hi = thresholds["middle_range"]
    middle = [curve[i] for i, f in regions.items() if lo <= f <= hi]
    late = [curve[i] for i, f in regions.items() if f >= 0.5]
    if len(end) < thresholds["ending_min_supported"] or len(middle) < thresholds["middle_min_supported"]:
        return {"class": "unknown", "delta": None}, None
    delta = mean(end) - mean(middle)
    threshold = thresholds["ending_min_difference"]
    if mean(end) >= threshold and delta >= threshold:
        outcome = "bright"
    elif mean(end) <= -threshold and delta <= -threshold:
        outcome = "heavy"
    else:
        outcome = "mixed"
    return {"class": outcome, "delta": delta, "vs_whole": mean(end)}, mean(end) - min(late)


def _opening(points, regions, thresholds):
    start = [points[i] for i, f in regions.items() if f < thresholds["opening_end"]]
    rest = [points[i] for i, f in regions.items() if f >= thresholds["opening_end"]]
    if len(start) < thresholds["opening_min_supported"] or len(rest) < thresholds["opening_rest_min_supported"]:
        return {"class": "unknown"}
    lift = mean(row["intensity"] for row in rest) - mean(row["intensity"] for row in start)
    density = mean(row["coverage"] for row in rest)
    density_lift = density - mean(row["coverage"] for row in start)
    opening = "unknown"
    for direction, outcome in ((1, "slow"), (-1, "fast")):
        if (direction * lift >= thresholds["opening_min_intensity_difference"]
                and direction * density_lift >= density * thresholds["opening_min_relative_density_difference"]):
            opening = outcome
    return {"class": opening, "intensity_lift": lift, "coverage_lift": density_lift}


def _number(value, low, high):
    return type(value) in (float, int) and low <= value <= high and isfinite(value)


def _valid_arc(record):
    model = record["model"]
    if (model["weights_sha256"] != WEIGHTS_SHA256 or model["labels"] != list(LABELS)
            or not model["id"].startswith(_MODEL_PREFIX) or not _SHA256.fullmatch(model["id"][len(_MODEL_PREFIX):])):
        return False
    shape, points = record["shape"], record["points"]
    runner = shape["runner_up"]
    return (len(points) == record["params"]["points"] == ArcParams().points
            and all(point["i"] == i and type(point["sparse"]) is bool and _number(point["valence_smooth"], -2, 2)
                    for i, point in enumerate(points))
            and sum(not point["sparse"] for point in points) >= 2
            and shape["code"] in SHAPE_DESCRIPTIONS
            and (shape["fit"] is None or _number(shape["fit"], -1, 1))
            and (runner is None or runner["code"] in SHAPE_TEMPLATES and _number(runner["fit"], -1, 1))
            and record["ending"]["class"] in ("bright", "mixed", "heavy", "unknown")
            and record["opening"]["class"] in ("slow", "fast", "unknown"))


class EmotionArcIndex:
    def __init__(self):
        self._records = {}
        self._issues = Counter()
        self.sha256 = None

    @classmethod
    def load(cls, catalog: Iterable[Item], path: str | Path | None = EMOTION_ARC_PATH, *,
             manifest_path: str | Path = SUBTITLE_MANIFEST_PATH, srt_dir: str | Path | None = None):
        index = cls()
        if path is None or not Path(path).is_file():
            index._issues["artifact_missing"] += 1
            return index
        try:
            raw = Path(path).read_bytes()
            lines = raw.decode("utf-8").splitlines()
        except (OSError, UnicodeError):
            index._issues["artifact_unreadable"] += 1
            return index
        index.sha256 = hashlib.sha256(raw).hexdigest()
        items = {item.uid: item for item in catalog}
        records, seen = {}, set()
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                uid = record["uid"]
                if uid in seen:
                    records.pop(uid, None)
                    index._issues["duplicate_uid"] += 1
                    continue
                seen.add(uid)
                if record["version"] != VERSION:
                    index._issues["version_mismatch"] += 1
                elif uid not in items or _catalog_hash(items[uid]) != record["catalog_sha256"]:
                    index._issues["catalog_mismatch"] += 1
                elif _valid_arc(record):
                    records[uid] = record
                else:
                    index._issues["invalid_record"] += 1
            except (KeyError, AttributeError, RecursionError, TypeError, ValueError):
                index._issues["invalid_record"] += 1
        if not records:
            if not index._issues:
                index._issues["artifact_empty"] += 1
            return index
        try:
            manifest_path = Path(manifest_path)
            bindings = track_bindings(manifest_path, set(records))
        except (OSError, csv.Error, UnicodeError, ValueError):
            index._issues["manifest_unavailable"] += 1
            return index
        directory = Path(srt_dir) if srt_dir is not None else manifest_path.parent
        for uid, record in records.items():
            binding = bindings.get(uid)
            try:
                track = record["track"]
                if (binding is None or any(track[key] != getattr(binding, key)
                                           for key in ("file", "release", "imdb_id", "match"))
                        or not _SHA256.fullmatch(track["sha256"])
                        or binding.sha256 and track["sha256"] != binding.sha256):
                    index._issues["track_mismatch"] += 1
                    continue
                with (directory / binding.file).open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if digest != track["sha256"]:
                    index._issues["track_mismatch"] += 1
                    continue
            except OSError:
                index._issues["track_unavailable"] += 1
                continue
            except (KeyError, TypeError):
                index._issues["invalid_record"] += 1
                continue
            index._records[uid] = record
        return index

    @property
    def status(self):
        return "ready" if self._records else "unavailable"

    def health(self):
        return {"status": self.status, "version": VERSION, "records": len(self._records),
                "sha256": self.sha256, "issues": dict(self._issues)}

    def public(self, uid: str) -> dict | None:
        record = self._records.get(uid)
        if record is None:
            return None
        shape = record["shape"]
        runner = shape["runner_up"]
        return {"shape": {"code": shape["code"], "fit": shape["fit"],
                          "runner_up": {"code": runner["code"], "fit": runner["fit"]} if runner else None},
                "points": [{"valence_smooth": point["valence_smooth"], "sparse": point["sparse"]}
                           for point in record["points"]],
                "caveats": list(CAVEATS), "description": SHAPE_DESCRIPTIONS[shape["code"]]}

    def known(self, uid: str, field: str) -> bool:
        record = self._records.get(uid)
        if record is None:
            return False
        if field == "arc_shape":
            return record["shape"]["code"] != "unclear"
        return field in ("arc_opening", "arc_ending") and record[field[4:]]["class"] != "unknown"

    def match(self, uid: str, *, arc_ending: str | None = None, arc_opening: str | None = None,
              arc_shape: str | None = None) -> ArcMatch | None:
        record = self._records.get(uid)
        if record is None:
            return None
        ending, opening, shape = record["ending"]["class"], record["opening"]["class"], record["shape"]["code"]
        if arc_ending in ("bright", "not_heavy"):
            if ending == "heavy":
                return ArcMatch("arc_ending", arc_ending, -1, "По репликам финал тяжелее середины.")
            if ending == "bright":
                return ArcMatch("arc_ending", arc_ending, 1, "По репликам финал заметно светлее середины.")
            if ending == "mixed" and arc_ending == "not_heavy":
                return ArcMatch("arc_ending", arc_ending, 1, "По репликам эмоциональная окраска финала смешанная.")
        if arc_opening == "slow_then_gripping":
            if opening == "slow":
                return ArcMatch("arc_opening", arc_opening, 1, "По репликам начало спокойнее, затем интенсивность растёт.")
            if opening == "fast":
                return ArcMatch("arc_opening", arc_opening, -1, "По репликам начало интенсивнее остальной дорожки.")
        if arc_shape in SHAPE_TEMPLATES:
            if shape == arc_shape:
                return ArcMatch("arc_shape", arc_shape, 1, f"Форма по репликам: {SHAPE_DESCRIPTIONS[shape].lower()}.")
            if shape == _OPPOSITE_SHAPES[arc_shape]:
                return ArcMatch("arc_shape", arc_shape, -1, f"Форма по репликам: {SHAPE_DESCRIPTIONS[shape].lower()}.")
        return None
