"""Build the small still index and calibrate it on the frozen demo benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import batched
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from eval import bge_index as bge
from ivi_agent.data import load_catalog
from ivi_agent import stills

CASES_SHA256 = "edb71a39b8e80368e1ec42aa02303a4ffd4f6874520239533d4189c22134263c"
SIMILARITIES = tuple(value / 100 for value in range(50, 96))
MARGINS = tuple(value / 100 for value in range(21))
BATCH_SIZE = 8


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _document_vectors(frames, model, tokenizer, format: str) -> np.ndarray:
    ids = [tokenizer(frame.document(format), truncation=True, max_length=256)["input_ids"] for frame in frames]
    if not ids:
        raise ValueError("Still corpus has no catalog-bound images")
    return np.concatenate([bge.embed(model, batch, dtype="<f4") for batch in batched(ids, BATCH_SIZE)])


def _write_index(output: Path, corpus, vectors: np.ndarray, format: str, device: str, seconds: float) -> None:
    frames, identity, skipped = corpus
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        package = Path(temp)
        array = package / stills.VECTORS_NAME
        np.savez(array, vectors=vectors, image_ids=[frame.image_id for frame in frames])
        metadata = {**identity, "document_format": format, "vectors_sha256": bge.file_sha256(array),
                    "rows": [frame.vector_record(format) for frame in frames], "skipped": skipped,
                    "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "device": device, "seconds": round(seconds, 4)}
        _json(package / stills.MANIFEST_NAME, metadata)
        array.replace(output / stills.VECTORS_NAME)
        (package / stills.MANIFEST_NAME).replace(output / stills.MANIFEST_NAME)


def build(args, catalog, model, tokenizer) -> None:
    corpus = stills.read_corpus(args.data, catalog)
    start = perf_counter()
    vectors = _document_vectors(corpus[0], model, tokenizer, args.format)
    _write_index(args.output, corpus, vectors, args.format, args.device, perf_counter() - start)
    loaded = stills.StillIndex(args.data, catalog, artifact_dir=args.output)
    print(json.dumps({key: loaded.metadata[key] for key in ("version", "document_format", "vectors_sha256", "seconds")},
                     ensure_ascii=False))


def load_cases(path: Path, split: str) -> list[dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CASES_SHA256:
        raise ValueError("Unexpected checksum for the frozen stills benchmark")
    rows = [json.loads(line) for line in raw.splitlines()]
    return [row for row in rows if row["split"] == split]


def _queries(cases: list[dict], model, tokenizer) -> dict[str, np.ndarray]:
    encoding = [(row["id"], row.get("scene_query", row["query"]))
                for row in cases if row["kind"] != "exact_quote"]
    result = {}
    for batch in batched(encoding, BATCH_SIZE):
        labels, texts = zip(*batch)
        result.update(zip(labels, bge.encode_queries(model, tokenizer, texts), strict=True))
    return result


def _rank_cases(index: stills.StillIndex, cases, vectors) -> list[tuple[dict, list]]:
    rows = []
    for case in cases:
        allowed = set(case["allowed_uids"]) if "allowed_uids" in case else None
        ranking = index.rank(vectors[case["id"]], allowed) if case["id"] in vectors else []
        rows.append((case, ranking))
    return rows


def _gates(ranked, min_sim: float, margin: float):
    for case, ranking in ranked:
        winner, gap = stills.select(ranking, min_sim, margin)
        yield case, winner, gap


def _evaluate(ranked, min_sim: float, margin: float) -> dict:
    groups = {case["kind"]: Counter() for case, _ in ranked}
    false_positives, missed = [], []
    for case, winner, gap in _gates(ranked, min_sim, margin):
        counts = groups[case["kind"]]
        uid = case["expected_uid"]
        if uid is None:
            counts["negative"] += 1
            if winner:
                score, frame = winner
                counts["false_positive"] += 1
                false_positives.append(dict(id=case["id"], kind=case["kind"], uid=frame.uid, image_id=frame.image_id,
                                            similarity=round(score, 4), gap=round(gap, 4) if gap is not None else None))
            continue
        counts["positive"] += 1
        if winner and winner[1].uid == uid:
            counts["matched_uid"] += 1
            counts["matched_image"] += winner[1].image_id == case["expected_image_id"]
        else:
            counts["wrong_uid"] += winner is not None
            missed.append(dict(id=case["id"], expected_uid=uid, selected_uid=winner[1].uid if winner else None))
    totals = sum(groups.values(), Counter())
    positives, negatives = totals["positive"], totals["negative"]
    return {"counts": dict(totals), "by_kind": {key: dict(value) for key, value in groups.items()},
            "recall_at_3": totals["matched_uid"] / positives, "recall_at_5": totals["matched_uid"] / positives,
            "false_positive_rate": totals["false_positive"] / negatives, "false_positives": false_positives,
            "missed_positive_cases": missed}


def _calibrate(ranked) -> tuple[tuple, float, float]:
    choices = []
    for min_sim in SIMILARITIES:
        for margin in MARGINS:
            uid_hits, frame_hits, wrong_uid = 0, 0, 0
            for case, winner, _ in _gates(ranked, min_sim, margin):
                if winner is None:
                    continue
                uid = case["expected_uid"]
                if uid is None:
                    break
                frame = winner[1]
                uid_hits += frame.uid == uid
                frame_hits += frame.image_id == case["expected_image_id"]
                wrong_uid += frame.uid != uid
            else:
                choices.append(((uid_hits, -wrong_uid, frame_hits, min_sim, margin), min_sim, margin))
    if not choices:
        raise ValueError("No threshold with zero false positives on dev")
    return max(choices)


def calibrate(args, catalog, model, tokenizer) -> None:
    cases = load_cases(args.cases, "dev")
    queries = _queries(cases, model, tokenizer)
    corpus = stills.read_corpus(args.data, catalog)
    per_format, fitted = {}, []
    with TemporaryDirectory() as temp:
        for format in stills.DOCUMENT_FORMATS:
            start = perf_counter()
            vectors = _document_vectors(corpus[0], model, tokenizer, format)
            seconds = perf_counter() - start
            folder = Path(temp) / format
            _write_index(folder, corpus, vectors, format, args.device, seconds)
            index = stills.StillIndex(args.data, catalog, artifact_dir=folder)
            rankings = _rank_cases(index, cases, queries)
            quality, min_sim, margin = _calibrate(rankings)
            per_format[format] = {"min_sim": min_sim, "margin": margin, **_evaluate(rankings, min_sim, margin)}
            fitted.append((quality[:3], format == "titled", format, vectors, seconds))
    _, _, format, vectors, seconds = max(fitted, key=lambda fit: fit[:2])
    replay = _document_vectors(corpus[0], model, tokenizer, format)
    min_cosine = float(np.einsum("ij,ij->i", vectors, replay).clip(-1, 1).min())
    if min_cosine < 0.9999:
        raise ValueError("Still vectors were not reproducible within the planned cosine tolerance")
    _write_index(args.output, corpus, vectors, format, args.device, seconds)
    index = stills.StillIndex(args.data, catalog, artifact_dir=args.output)
    chosen = {key: per_format[format][key] for key in ("min_sim", "margin")}
    report = {"split": "dev", "n": len(cases), "cases_sha256": CASES_SHA256,
              "model": bge.MODEL, "revision": bge.REVISION, "device": args.device, "threads": args.threads,
              "corpus_sha256": index.metadata["corpus_sha256"], "vectors_sha256": index.metadata["vectors_sha256"],
              "dataset_version": index.metadata["dataset_version"], "document_format": format, **chosen,
              "vectors": len(index.frames), "min_cpu_repeat_cosine": min_cosine, "encode_seconds": round(seconds, 4),
              "tuning": "zero dev false positives, maximize matched UID, minimize wrong UID, maximize matched frame; "
                        "higher thresholds break ties within each document format", "formats": per_format}
    _json(args.result, report)
    print(json.dumps({"file": str(args.result), "format": format, **chosen,
                      "recall_at_3": per_format[format]["recall_at_3"], "min_repeat_cosine": min_cosine}))


def validate(args, catalog, model, tokenizer) -> None:
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    index = stills.StillIndex(args.data, catalog, artifact_dir=args.output)
    if (calibration["split"] != "dev" or calibration["cases_sha256"] != CASES_SHA256
            or calibration["vectors_sha256"] != index.metadata["vectors_sha256"]):
        raise ValueError("Holdout validation requires a matching dev calibration")
    cases = load_cases(args.cases, "holdout")
    queries = _queries(cases, model, tokenizer)
    rankings = _rank_cases(index, cases, queries)
    parameters = {key: calibration[key] for key in ("document_format", "min_sim", "margin", "corpus_sha256",
                                                    "vectors_sha256", "cases_sha256", "model", "revision")}
    report = {"split": "holdout", "n": len(cases), "device": args.device, "threads": args.threads, **parameters,
              **_evaluate(rankings, parameters["min_sim"], parameters["margin"])}
    _json(args.result, report)
    print(json.dumps({"file": str(args.result), "recall_at_3": report["recall_at_3"],
                      "false_positives": report["false_positives"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "calibrate", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, default=Path("data/visual_demo"))
        command.add_argument("--catalog", type=Path, default=Path("data/ivi.db"))
        command.add_argument("--output", type=Path, default=Path("data/visual_demo"))
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
        command.add_argument("--threads", type=int, default=2)
        if name != "build":
            command.add_argument("--cases", type=Path, default=Path("eval/stills_cases.jsonl"))
            command.add_argument("--result", type=Path, required=True)
    commands.choices["build"].add_argument("--format", choices=stills.DOCUMENT_FORMATS, default="titled")
    commands.choices["validate"].add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    tokenizer = bge.tokenizer_at(args.model)
    model = bge.load_model(args.model, args.device, args.threads)
    catalog = load_catalog(str(args.catalog))
    {"build": build, "calibrate": calibrate, "validate": validate}[args.command](args, catalog, model, tokenizer)


if __name__ == "__main__":
    main()
