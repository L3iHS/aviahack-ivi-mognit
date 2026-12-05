"""Compare local E5 and small Qwen on the existing Russian plot diagnostic."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sqlite3

import numpy as np

from eval.compare_plot_texts import DESCRIPTIONS, longer_description, plain_text, read_cases
from eval.index_budget import clean, file_sha256
from ivi_agent.data import DEFAULT_DB, load_catalog
from ivi_agent.plot_search import _documents
from ivi_agent.scene_search import parse_srt
from ivi_agent.scene_vectors import MAX_TOKENS, MODEL, MODEL_REVISION, _encoder, _windows
from ivi_agent.text import stems


QWEN = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_HASH = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
QWEN_QUERY = "Instruct: Given a plot description in Russian, retrieve movie descriptions that match the described events.\nQuery:"
QWEN_FULL_PILOT_TOKENS = 1024
POOL_SIZE = 96
HARD_PER_CASE = 8
BATCH_SIZE = 8
TOKENIZERS = (
    ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "", 8192,
     "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"),
    ("ai-forever/FRIDA", "850455b605544a944739b25f81ddf812b6e3d0d5", "search_document: ", 512,
     "fad60ebecad875f146cac79ab7774047b9896a050bd6a1ed4362bfbdb0ffb503"),
)


def get_pool(cases):
    descriptions_hash = hashlib.sha256()
    candidates = {}
    for item in _documents(load_catalog()):
        if item.kind != "movie":
            continue
        synopsis = plain_text(item.synopsis)
        path = DESCRIPTIONS / item.kind / f"{item.id}.md"
        status, description = longer_description(item, synopsis, path, descriptions_hash)
        if status == "longer":
            candidates[item.uid] = (f"{item.title}. {synopsis}", f"{item.title}. {description}")
    terms = {uid: set(stems(short)) for uid, (short, _) in candidates.items()}
    counts = Counter(term for words in terms.values() for term in words)
    weights = {term: math.log1p(len(terms) / count) for term, count in counts.items()}

    selected = {uid for _, uid, _, _ in cases}
    for _, _, query, _ in cases:
        query_words = set(stems(query))
        scored = [(math.fsum(weights[term] for term in sorted(query_words & words)), uid)
                  for uid, words in terms.items()]
        top = sorted(scored, key=lambda row: (-row[0], row[1]))[:HARD_PER_CASE]
        selected.update(uid for _, uid in top)
    remainder = sorted(candidates.keys() - selected,
                       key=lambda uid: hashlib.sha256(f"ivi-plot-probe-v1:{uid}".encode()).digest())
    selected.update(remainder[:POOL_SIZE - len(selected)])
    return {uid: candidates[uid] for uid in sorted(selected)}, descriptions_hash.hexdigest()


def run_model(model, pool, cases, query_prefix, document_prefix):
    uids = list(pool)
    options = dict(batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False)
    query_vectors = model.encode([query_prefix + query for _, _, query, _ in cases], **options)
    ranks, token_lengths = {}, {}
    for index, name in enumerate(("synopsis", "description")):
        documents = [document_prefix + texts[index] for texts in pool.values()]
        tokens = model.tokenizer(documents, return_attention_mask=False, truncation=False, verbose=False)
        lengths = [len(ids) for ids in tokens["input_ids"]]
        token_lengths[name] = {"max": max(lengths), "truncated": sum(n > model.max_seq_length for n in lengths)}
        vectors = model.encode(documents, **options)
        orders = np.argsort(-(query_vectors @ vectors.T), axis=1, kind="stable")
        ranks[name] = {case_id: orders[row].tolist().index(uids.index(uid)) + 1
                       for row, (case_id, uid, _, _) in enumerate(cases)}
    return {"dimensions": model.get_embedding_dimension(), "max_tokens": model.max_seq_length,
            "query_prefix": query_prefix, "document_prefix": document_prefix, "token_lengths": token_lengths,
            "ranks": ranks,
            "metrics": {name: {"hits_at_1": sum(rank == 1 for rank in group.values()),
                               "hits_at_3": sum(rank <= 3 for rank in group.values()),
                               "mrr": round(math.fsum(1 / rank for rank in group.values()) / len(cases), 6)}
                        for name, group in ranks.items()}}


def load_qwen(qwen_path):
    from sentence_transformers import SentenceTransformer

    with (qwen_path / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != QWEN_HASH:
            raise ValueError(f"Local Qwen weights do not match {QWEN_REVISION}")
    qwen = SentenceTransformer(str(qwen_path.resolve()), device="cpu", trust_remote_code=False,
                               local_files_only=True, model_kwargs={"dtype": "float32"})
    qwen.tokenizer.padding_side = "left"
    return qwen


def compare(e5_path, qwen_path, pool, cases):
    e5 = _encoder(e5_path, "cpu")
    e5_results = run_model(e5, pool, cases, "query: ", "passage: ")
    del e5
    qwen = load_qwen(qwen_path)
    qwen.max_seq_length = MAX_TOKENS
    qwen_results = run_model(qwen, pool, cases, QWEN_QUERY, "")
    qwen.max_seq_length = QWEN_FULL_PILOT_TOKENS
    qwen_full = run_model(qwen, pool, cases, QWEN_QUERY, "")
    return {MODEL: {"revision": MODEL_REVISION, **e5_results},
            QWEN: {"revision": QWEN_REVISION, **qwen_results, "longer_context": qwen_full}}


def token_coverage(scenes_db, tokenizer_paths, pool):
    from transformers import AutoTokenizer

    with sqlite3.connect(scenes_db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        tracks = db.execute("select uid, min(srt_file) from scenes group by uid order by uid").fetchall()
    windows = []
    for _, filename in tracks:
        cues, _ = parse_srt((Path("subtitles") / filename).read_text(encoding="utf-8-sig"))
        windows.extend(text for _, _, raw in _windows(cues) if (text := clean(raw)))
    layers = {"scenes": windows, "pilot_synopses": [parts[0] for parts in pool.values()],
              "pilot_descriptions": [parts[1] for parts in pool.values()]}
    models = {}
    for (name, revision, prefix, limit, checksum), path in zip(TOKENIZERS, tokenizer_paths, strict=True):
        if file_sha256(path / "tokenizer.json") != checksum:
            raise ValueError(f"Local tokenizer does not match {name} revision {revision}")
        for filename in ("config.json", "tokenizer_config.json", "special_tokens_map.json"):
            if not (path / filename).is_file():
                raise ValueError(f"Missing {name} tokenizer configuration: {filename}")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        counts = {}
        for layer, documents in layers.items():
            lengths = []
            for left in range(0, len(documents), 256):
                batch = [prefix + document for document in documents[left:left + 256]]
                encoded = tokenizer(batch, add_special_tokens=True, truncation=False,
                                    return_attention_mask=False, verbose=False)
                lengths.extend(map(len, encoded["input_ids"]))
            counts[layer] = {"documents": len(documents), "model_input_tokens": sum(lengths),
                             "max_tokens": max(lengths), "above_context": sum(n > limit for n in lengths)}
        models[name] = {"revision": revision, "tokenizer_sha256": checksum,
                        "document_prefix": prefix, "context_tokens": limit, "counts": counts}
    return {"scene_db_sha256": file_sha256(scenes_db), "subtitle_manifest_sha256": file_sha256(Path("subtitles/manifest.csv")),
            "tracks": len(tracks), "models": models}


def report(pool, cases, descriptions_hash):
    return {
        "runtime": {"python": platform.python_version(), "platform": platform.machine(), "device": "cpu",
                    "batch_size": BATCH_SIZE, "threads": 4,
                    **{package: importlib.metadata.version(package)
                       for package in ("torch", "numpy", "transformers", "sentence-transformers")}},
        "catalog_sha256": hashlib.sha256(Path(DEFAULT_DB).read_bytes()).hexdigest(),
        "description_files_sha256": descriptions_hash,
        "pool": {"size": len(pool), "movie_uids": list(pool),
                 "method": "Known targets, top 8 per query by shared weighted synopsis stems, then fill by seeded UID hash. Only films with a verified longer editorial description."},
        "cases": [{"id": case_id, "uid": uid, "query": query, "source": source}
                  for case_id, uid, query, source in cases],
        "limit": "Four diagnostic queries for three films, enriched by construction. The ranked pilot covers plot only. Scene counts measure input tokens only.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e5", type=Path)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--scenes-db", type=Path)
    parser.add_argument("--bge-tokenizer", type=Path)
    parser.add_argument("--frida-tokenizer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.e5) != bool(args.qwen):
        parser.error("--e5 and --qwen are both required for the plot comparison")
    coverage_args = (args.scenes_db, args.bge_tokenizer, args.frida_tokenizer)
    if any(coverage_args) and not all(coverage_args):
        parser.error("--scenes-db, --bge-tokenizer and --frida-tokenizer are required for coverage")
    if not (args.e5 or args.scenes_db):
        parser.error("select the plot comparison, token coverage, or both")
    cases = read_cases()
    pool, descriptions_hash = get_pool(cases)
    results = report(pool, cases, descriptions_hash)
    if args.e5:
        results["models"] = compare(args.e5, args.qwen, pool, cases)
    if args.scenes_db:
        results["token_coverage"] = token_coverage(args.scenes_db, coverage_args[1:], pool)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
