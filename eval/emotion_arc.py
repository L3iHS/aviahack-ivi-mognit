"""Офлайн-сборка дуг, проверка устойчивости и слепая сверка."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

from ivi_agent.data import load_catalog
from ivi_agent.emotion_arc import (
    ArcAnalysis, ArcParams, CAVEATS, EMOTION_ARC_PATH, EmotionArcIndex, ROOT,
    SUBTITLE_MANIFEST_PATH, VERSION, dialogue_windows, read_track, track_bindings, window_valence,
)
from ivi_agent.emotion_model import LABELS, RussianEmotionClassifier, WEIGHTS_SHA256
from ivi_agent.mood import _catalog_hash

TRACKS = ROOT / "eval/emotion_arc_tracks.json"
EXPECTATIONS = ROOT / "eval/emotion_arc_expectations.json"
PARAMS = ArcParams()
SEED = 50045


def _atomic_write(path: Path, text: str, *, mode=0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            temporary.chmod(mode)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _as_columns(scored, expected):
    if len(scored) != expected or any(set(row) != set(LABELS) for row in scored):
        raise ValueError("Invalid CEDR-M7 batch or labels")
    values = [tuple(row[label] for label in LABELS) for row in scored]
    if any(not 0 <= score <= 1 for row in values for score in row):
        raise ValueError("Invalid CEDR-M7 confidence")
    return values


def _sample_windows(windows, scores):
    choices = sorted(random.Random(SEED).sample(range(len(windows)), min(10, len(windows))))
    return [{"n": i + 1, "cue_ids": list(windows[i].cue_ids), "start_ms": windows[i].start,
             "end_ms": windows[i].end, "text": windows[i].text, "predicted": LABELS[max(
                 range(len(LABELS)), key=scores[i].__getitem__)], "scores": dict(zip(LABELS, scores[i], strict=True))}
            for i in choices]


def _strong_windows(windows, scores, params):
    final_fraction = params.as_record()["thresholds"]["ending_start"]
    final_start = windows[0].start + final_fraction * (max(window.end for window in windows) - windows[0].start)
    valence = [window_valence(row, params.valence) for row in scores]
    order = sorted(range(len(windows)), key=lambda i: abs(valence[i]) * len(windows[i].text), reverse=True)
    ending = [i for i in order if (windows[i].start + windows[i].end) / 2 >= final_start]

    def entries(indices):
        return [{"n": i + 1, "cue_ids": list(windows[i].cue_ids), "text": windows[i].text,
                 "valence": valence[i], "weight_chars": len(windows[i].text)} for i in indices[:4]]

    return {"whole": entries(order), "ending": entries(ending), "ending_start": final_fraction}


def _stability(variants, section, key, observed):
    counts = Counter(variant[section] for variant in variants)
    return {"agree": counts[observed[section][key]], "total": len(variants), "classes": dict(counts)}


def analyze(cues, scorer, token_counts):
    window_cache, score_seconds = {}, {}
    for count in (PARAMS.max_cues, 3, 10):
        started = perf_counter()
        windows = dialogue_windows(cues, replace(PARAMS, max_cues=count), token_counts)
        scores = _as_columns(scorer([window.text for window in windows]), len(windows))
        window_cache[count] = windows, scores
        score_seconds[str(count)] = perf_counter() - started

    windows, scores = window_cache[PARAMS.max_cues]
    analysis = ArcAnalysis(cues, windows, PARAMS)
    record = analysis.describe(scores)
    observed = {section: dict(record[section]) for section in ("shape", "ending", "opening")}
    variants = []
    valence_formulas = (PARAMS.valence, "max_positive_minus_max_negative")
    for size, count, formula, radius in product((16, 20, 24), (3, 6, 10), valence_formulas, (1, 2)):
        changed = replace(PARAMS, max_cues=count, points=size, valence=formula, smoothing_radius=radius)
        alt_windows, alt_scores = window_cache[count]
        variant = ArcAnalysis(cues, alt_windows, changed).describe(alt_scores)
        variants.append({"points": size, "max_cues": count, "valence": formula, "smoothing_radius": radius,
                         "shape": variant["shape"]["code"], "fit": variant["shape"]["fit"],
                         "ending": variant["ending"]["class"], "opening": variant["opening"]["class"]})
    null = analysis.check_shape(scores, record["shape"]["fit"], seed=SEED) if record["shape"]["fit"] is not None else None
    if null and null["p"] > analysis.thresholds["shape_null_p_max"]:
        record["shape"]["code"] = "unclear"
    for section, key, abstain in (("shape", "code", "unclear"), ("ending", "class", "unknown"),
                                   ("opening", "class", "unknown")):
        stability = _stability(variants, section, key, observed)
        record[section]["stability"] = stability
        if 2 * stability["agree"] <= stability["total"]:
            record[section][key] = abstain
    record["shape"]["null_control"] = null
    return record, {
        "windows": len(windows), "windows_by_max_cues": {str(key): len(value[0]) for key, value in window_cache.items()},
        "window_and_scoring_seconds": score_seconds, "observed_before_controls": observed,
        "sensitivity": variants, "manual_review_sample": _sample_windows(windows, scores),
        "mismatch_inspection": _strong_windows(windows, scores, PARAMS),
    }


def _compare(expectations, uid, arc):
    values = {"shape": arc["shape"]["code"], "ending": arc["ending"]["class"],
              "slow_opening": {"slow": True, "fast": False}.get(arc["opening"]["class"])}
    comparisons = []
    for reviewer in expectations:
        film = next(entry for entry in reviewer["films"] if entry["uid"] == uid)
        matches = {key: film[key] == value for key, value in values.items()}
        comparisons.append({"reviewer": reviewer["reviewer"], "reviewer_type": reviewer["reviewer_type"],
                            "expected": {key: film[key] for key in values}, "equal": matches})
    return {"published": values, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, default=TRACKS)
    parser.add_argument("--manifest", type=Path, default=SUBTITLE_MANIFEST_PATH)
    parser.add_argument("--srt-dir", type=Path)
    parser.add_argument("--uid", action="append", help="Выбор UID из закреплённого набора дорожек")
    parser.add_argument("--expectations", type=Path, default=EXPECTATIONS)
    parser.add_argument("--output", type=Path, default=EMOTION_ARC_PATH)
    parser.add_argument("--report", type=Path, required=True, help="Локальный отчёт с окнами субтитров для проверки")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.report.resolve() == args.output.resolve():
        parser.error("--report and --output must be different files")

    lock_raw = args.tracks.read_bytes()
    lock = json.loads(lock_raw)
    expectations_raw = args.expectations.read_bytes()
    expectation_file = json.loads(expectations_raw)
    expectations = [{"reviewer": row.get("reviewer") or row["annotator"], "films": row["films"],
                     "reviewer_type": row.get("reviewer_type", "agent")}
                    for row in expectation_file["annotations"]]
    selected = set(args.uid or (row["uid"] for row in lock["tracks"]))
    tracks = {row["uid"]: row for row in lock["tracks"] if row["uid"] in selected}
    bindings = track_bindings(args.manifest, selected)
    items = {item.uid: item for item in load_catalog() if item.uid in selected}
    if selected != tracks.keys() or selected != bindings.keys() or selected != items.keys():
        parser.error("Each UID must have one reviewed track, manifest row and catalogue item")
    if len({r["reviewer"] for r in expectations}) < 2:
        parser.error("There must be two independently identified expectations before inference")
    if any(not selected.issubset(film["uid"] for film in r["films"]) for r in expectations):
        parser.error("Every reviewer must cover the selected titles")

    # Путь модели локальный. Один и тот же токенизатор проверяет бюджеты и запускает классификатор.
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    started = perf_counter()
    classifier = RussianEmotionClassifier(args.model)
    load_seconds = perf_counter() - started

    def token_counts(texts):
        if not texts:
            return []
        return classifier._tokenizer(list(texts), truncation=False, return_length=True)["length"]

    report = {"version": VERSION, "tracks_sha256": hashlib.sha256(lock_raw).hexdigest(),
              "expectations_sha256": hashlib.sha256(expectations_raw).hexdigest(),
              "expectations_types": sorted({r["reviewer_type"] for r in expectations}),
              "model": classifier.model_id, "parameters": PARAMS.as_record(), "seed": SEED,
              "python": platform.python_version(), "platform": platform.platform(), "threads": torch.get_num_threads(),
              "torch": torch.__version__, "transformers": transformers.__version__, "model_load_seconds": load_seconds,
              "films": []}
    records = []
    start = perf_counter()
    srt_dir = args.srt_dir or args.manifest.parent
    for uid in sorted(selected):
        started = perf_counter()
        binding, locked = bindings[uid], tracks[uid]
        if (any(locked[key] != getattr(binding, key) for key in ("file", "release", "imdb_id", "match"))
                or binding.sha256 and locked["sha256"] != binding.sha256):
            parser.error(f"Track binding changed: {uid}")
        cues, coverage = read_track(srt_dir / binding.file, locked["sha256"], locked["non_dialogue_cue_ids"])
        if coverage["valid_cues"] + coverage["discarded_non_dialogue"] != locked["manifest_cues"]:
            parser.error(f"Reviewed cue count changed: {uid}")
        arc, details = analyze(cues, classifier, token_counts)
        track = {**asdict(binding), **coverage, "sha256": locked["sha256"], "non_dialogue_cue_ids": locked["non_dialogue_cue_ids"]}
        records.append({"uid": uid, "version": VERSION, "catalog_sha256": _catalog_hash(items[uid]), "track": track,
                        "model": {"id": classifier.model_id, "labels": list(LABELS), "weights_sha256": WEIGHTS_SHA256},
                        "params": PARAMS.as_record(), "windows": details["windows"], "caveats": list(CAVEATS), **arc})
        report["films"].append({"uid": uid, "track": track, "seconds": perf_counter() - started,
                                "supported_points": sum(not point["sparse"] for point in arc["points"]),
                                "shape": arc["shape"], "ending": arc["ending"], "opening": arc["opening"],
                                "expectations": _compare(expectations, uid, arc), **details})
    report["build_seconds"] = perf_counter() - start
    raw = "".join(_json(record) + "\n" for record in records)
    _atomic_write(args.output, raw, mode=0o644)
    started = perf_counter()
    index = EmotionArcIndex.load(items.values(), args.output, manifest_path=args.manifest, srt_dir=srt_dir)
    report["load_seconds"] = perf_counter() - started
    report["artifact"] = index.health()
    if report["artifact"]["records"] != len(records):
        raise SystemExit(f"Runtime loader rejected the artifact: {index.health()}")
    _atomic_write(args.report, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(_json({"artifact": index.health(), "build_seconds": report["build_seconds"],
                 "load_seconds": report["load_seconds"], "threads": report["threads"],
                 "films": [{"uid": row["uid"], "windows": row["windows"], **row["expectations"]["published"]}
                           for row in report["films"]]}))


if __name__ == "__main__":
    main()
