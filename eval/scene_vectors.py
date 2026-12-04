"""Small diagnostic, not a held-out benchmark. Dependencies are optional.

HF_HOME=/private/tmp/ivi-e5-hf /private/tmp/ivi-e5-env/bin/python -m eval.scene_vectors \
  --db /private/tmp/ivi-scenes-fts5-v1.db --out /private/tmp/ivi-scene-vectors.json

Install sentence-transformers and snowballstemmer in a temporary environment.
Only this script is versioned; weights, embeddings and sampled index stay in /tmp.
Queries were authored from real source windows before observing retrieval results.
No claim of exhaustive relevance: Recall@K means retrieval of the one annotated
source interval (overlap); title-hit@K can include another scene of that title.
"""

from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sqlite3
import tempfile
import time

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
# Intentionally meaning-preserving paraphrases, not visual claims from subtitles.
CASES = [
    (
        149515,
        "Герой объясняет по телефону, что находится в сибирском городе между рейсами",
    ),
    (
        36445,
        "Рассказывают о немецкой атаке на крепость в Бресте с очень тяжёлым авиаснарядом",
    ),
    (
        46408,
        "В машине спрятано взрывное устройство с таймером, его велят вынести на улицу",
    ),
    (
        27128,
        "Спецслужбы отчитались об удачном спасении пленников, обменяв одного преступника",
    ),
    (11863, "Женщину по имени Батори собираются предать земле по христианскому обряду"),
    (
        38171,
        "Мужчину по дороге в ЗАГС останавливают шуткой о сходстве одежды жениха и скорбящего",
    ),
    (
        44069,
        "Зачитывают обвинения в краже имущества и причастности к гибели сотрудника милиции",
    ),
    (9538, "Человеку показывают снимки погибшего, чтобы он вспомнил произошедшее"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--model-path", help="Optional local snapshot of the pinned official revision"
    )
    p.add_argument("--sample-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20261205)
    a = p.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from ivi_agent.scene_search import SceneIndex, _terms, _concepts

    torch.set_num_threads(4)
    source = sqlite3.connect(Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    total = source.execute("select count(*) from scenes").fetchone()[0]
    ids = sorted(
        set(random.Random(a.seed).sample(range(1, total + 1), a.sample_size))
        | {r for r, q in CASES}
    )
    rows = [
        dict(
            source.execute("select rowid,* from scenes where rowid=?", (i,)).fetchone()
        )
        for i in ids
    ]
    metadata = json.loads(
        source.execute("select value from metadata where key='build'").fetchone()[0]
    )
    source.close()
    with tempfile.TemporaryDirectory(prefix="ivi-vector-eval-") as tmp:
        subset = Path(tmp) / "sample.db"
        db = sqlite3.connect(subset)
        db.execute(
            "create table scenes(uid,text,start_ms,end_ms,cue_ids,source,source_url,manifest_ref,srt_file,release,sha256,normalized)"
        )
        db.execute("create virtual table scene_fts using fts5(stems,concepts)")
        db.execute("create table metadata(key primary key,value)")
        for r in rows:
            db.execute(
                "insert into scenes values (?,?,?,?,?,?,?,?,?,?,?,?)",
                tuple(v for k, v in r.items() if k != "rowid"),
            )
            db.execute(
                "insert into scene_fts values (?,?)",
                (_terms(r["text"]), _concepts(r["text"])),
            )
        db.execute("insert into metadata values ('build',?)", (json.dumps(metadata),))
        db.commit()
        db.close()
        start = time.perf_counter()
        model = SentenceTransformer(
            a.model_path or MODEL,
            revision=REVISION,
            device="cpu",
            trust_remote_code=False,
        )
        load = time.perf_counter() - start
        start = time.perf_counter()
        emb = model.encode(
            ["passage: " + r["text"] for r in rows],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        encode = time.perf_counter() - start
        per = []
        indexes = {"fts5_sample": SceneIndex(subset), "fts5_full": SceneIndex(a.db)}
        for anchor_id, query in CASES:
            anchor = next(r for r in rows if r["rowid"] == anchor_id)
            rankings = {}
            timing = {}
            for name, index in indexes.items():
                start = time.perf_counter()
                hits = index.search(query, limit=10)
                timing[name] = (time.perf_counter() - start) * 1000
                rankings[name] = [
                    {"uid": h.uid, "start_ms": h.start_ms, "end_ms": h.end_ms}
                    for h in hits
                ]
            start = time.perf_counter()
            q = model.encode(
                ["query: " + query], normalize_embeddings=True, show_progress_bar=False
            )
            scores = emb @ q[0]
            order = np.argsort(-scores, kind="stable")[:10]
            timing["e5_sample"] = (time.perf_counter() - start) * 1000
            rankings["e5_sample"] = [
                {k: rows[int(i)][k] for k in ("rowid", "uid", "start_ms", "end_ms")}
                for i in order
            ]
            metrics = {}
            for name, hits in rankings.items():
                metrics[name] = {}
                for k in (1, 3, 10):
                    metrics[name][f"title_hit@{k}"] = int(
                        any(h["uid"] == anchor["uid"] for h in hits[:k])
                    )
                    metrics[name][f"anchor_recall@{k}"] = int(
                        any(
                            h["uid"] == anchor["uid"]
                            and h["start_ms"] < anchor["end_ms"]
                            and h["end_ms"] > anchor["start_ms"]
                            for h in hits[:k]
                        )
                    )
            per.append(
                {
                    "query": query,
                    "anchor": {
                        k: anchor[k]
                        for k in (
                            "rowid",
                            "uid",
                            "start_ms",
                            "end_ms",
                            "cue_ids",
                            "manifest_ref",
                            "sha256",
                        )
                    },
                    "anchor_excerpt": anchor["text"][:160],
                    "timing_ms": timing,
                    "rankings": rankings,
                    "metrics": metrics,
                }
            )
        controls = []
        for anchor_id, _ in CASES:
            anchor = next(r for r in rows if r["rowid"] == anchor_id)
            hits = indexes["fts5_full"].search(anchor["text"], limit=10)
            rank = next(
                (
                    i + 1
                    for i, h in enumerate(hits)
                    if h.uid == anchor["uid"]
                    and h.start_ms < anchor["end_ms"]
                    and h.end_ms > anchor["start_ms"]
                ),
                None,
            )
            controls.append(
                {"anchor_rowid": anchor_id, "overlapping_source_rank": rank}
            )
        for index in indexes.values():
            index.close()
    result = {
        "model": MODEL,
        "revision": REVISION,
        "local_model_path": a.model_path,
        "source_metadata": metadata,
        "source_windows": total,
        "sample_windows": len(rows),
        "sample_titles": len({r["uid"] for r in rows}),
        "seed": a.seed,
        "sample_rowids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "sample_rowids": ids,
        "sample_text_sha256": hashlib.sha256(
            json.dumps([r["text"] for r in rows], ensure_ascii=False).encode()
        ).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "torch_threads": 4,
        "packages": {
            n: importlib.metadata.version(n)
            for n in (
                "torch",
                "numpy",
                "sentence-transformers",
                "transformers",
                "snowballstemmer",
            )
        },
        "model_load_seconds_including_download": load,
        "passage_encode_seconds": encode,
        "embedding_bytes": emb.nbytes,
        "fts5_full_exact_controls": controls,
        "per_query": per,
    }
    result["summary"] = {
        name: {
            metric: sum(x["metrics"][name][metric] for x in per) / len(per)
            for metric in per[0]["metrics"][name]
        }
        for name in per[0]["metrics"]
    }
    result["latency_ms"] = {
        name: {
            "mean": float(np.mean([x["timing_ms"][name] for x in per])),
            "p95": float(np.percentile([x["timing_ms"][name] for x in per], 95)),
        }
        for name in per[0]["timing_ms"]
    }
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "sample_windows",
                    "sample_titles",
                    "model_load_seconds_including_download",
                    "passage_encode_seconds",
                    "summary",
                    "latency_ms",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
