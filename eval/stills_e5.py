"""Compare local E5 with BGE-M3 on the frozen stills benchmark only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from eval import stills as benchmark
from ivi_agent import scene_vectors, stills
from ivi_agent.data import load_catalog


def read_bge(path: Path, split: str) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["split"] != split or report["cases_sha256"] != benchmark.CASES_SHA256:
        raise ValueError("BGE report does not match the frozen stills benchmark")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    dev = read_bge(args.calibration, "dev")
    holdout = read_bge(args.holdout, "holdout")
    if dev["vectors_sha256"] != holdout["vectors_sha256"]:
        raise ValueError("BGE calibration and holdout use different vectors")
    format = dev["document_format"]
    frames, identity, _ = stills.read_corpus(Path("data/visual_demo"), load_catalog())
    model = scene_vectors._encoder(args.model, "cpu")
    torch.set_num_threads(args.threads)

    def encode(texts):
        return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
                            batch_size=benchmark.BATCH_SIZE)

    start = perf_counter()
    vectors = encode([f"passage: {frame.document(format)}" for frame in frames])
    seconds = perf_counter() - start
    cases = Path("eval/stills_cases.jsonl")
    reports = {}
    for split in ("dev", "holdout"):
        rows = benchmark.load_cases(cases, split)
        queried = [row for row in rows if row["kind"] != "exact_quote"]
        encoded = encode([f"query: {row.get('scene_query', row['query'])}" for row in queried])
        queries = {row["id"]: vector for row, vector in zip(queried, encoded, strict=True)}
        rankings = []
        for case in rows:
            allowed = set(case["allowed_uids"]) if "allowed_uids" in case else None
            ranking = stills.rank_frames(frames, vectors, queries[case["id"]], allowed) if case["id"] in queries else []
            rankings.append((case, ranking))
        if split == "dev":
            _, minimum, margin = benchmark._calibrate(rankings)
        reports[split] = benchmark._evaluate(rankings, minimum, margin)
    report = {
        "model": scene_vectors.MODEL, "revision": scene_vectors.MODEL_REVISION,
        "weights_sha256": scene_vectors.WEIGHTS_SHA256, "device": "cpu", "threads": args.threads,
        "document_format": format, "documents": len(frames), "encode_seconds": round(seconds, 4),
        "cases_sha256": benchmark.CASES_SHA256, "corpus_sha256": identity["corpus_sha256"],
        "min_sim": minimum, "margin": margin, **reports,
        "bge_m3": {"dev": dev["formats"][format]["counts"], "holdout": holdout["counts"]},
    }
    benchmark._json(args.result, report)
    print(json.dumps({"file": str(args.result), "dev": report["dev"]["counts"],
                      "holdout": report["holdout"]["counts"]}))


if __name__ == "__main__":
    main()
