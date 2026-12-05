"""Compare local E5 retrieval on catalogue synopses and fetched Ivi descriptions."""

import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from ivi_agent.data import DEFAULT_DB, load_catalog
from ivi_agent.plot_search import _documents
from ivi_agent.scene_vectors import MAX_TOKENS, MODEL, MODEL_REVISION, _encoder


DESCRIPTIONS = Path("data/ivi_scrape/description")
MVP_CASES = Path("eval/mvp_cases.jsonl")
RIDDICK_CASES = [
    ("R1", "m:103352", "хочу фильм, где человека оставили на верную смерть на безлюдном небесном теле, "
                       "но он отбился от зверей и решил поквитаться с теми, кто его преследует"),
    ("R2", "m:103352", "хочу фильм, где выживший на безлюдной планете использует преследующих "
                       "его наёмных бойцов ради возмездия"),
]


class TextExtractor(HTMLParser):
    block_tags = {"p", "div", "ul", "ol", "li"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in self.block_tags or tag == "br":
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.block_tags:
            self.parts.append(" ")


def plain_text(text):
    extractor = TextExtractor()
    extractor.feed(re.sub(r"\\[rn]", " ", text))
    extractor.close()
    return " ".join("".join(extractor.parts).split())


def title_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())


def longer_description(item, synopsis, path, digest):
    if not path.is_file():
        return "missing", ""
    raw = path.read_bytes()
    digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(raw).digest())
    _, header, body = raw.decode("utf-8").split("---\n", 2)
    metadata = dict(line.split(": ", 1) for line in header.splitlines() if ": " in line)
    if (metadata["id"] != str(item.id) or metadata["kind"] != item.kind
            or title_key(json.loads(metadata["title"])) != title_key(item.title)):
        return "identity_mismatch", ""
    _, body = body.split("## description\n\n", 1)
    content, _ = body.split("\n\n## synopsis\n\n", 1)
    description = plain_text(content)
    if metadata.get("empty") == "true" or not description:
        return "empty", ""
    if len(description) <= len(synopsis):
        return "not_longer", ""
    return "longer", description


def read_cases():
    existing = {case["id"]: case for case in map(json.loads, MVP_CASES.read_text(encoding="utf-8").splitlines())}
    cases = [(case_id, uid, query, "Riddick retrieval diagnostic") for case_id, uid, query in RIDDICK_CASES]
    for case_id in ("D05", "H03"):
        case = existing[case_id]
        target, = case["targets"]
        if not any(item["source"] == "catalog:synopsis" for item in target["grounds"]):
            raise ValueError(f"Expected a synopsis-grounded case: {case_id}")
        cases.append((case_id, target["uid"], case["query"], f"{MVP_CASES}#{case_id}"))
    return cases


def metrics(comparisons, pool, representation):
    ranks = [row["ranks"][pool][representation] for row in comparisons]
    return {
        "queries": len(ranks),
        "hits_at_1": sum(rank == 1 for rank in ranks),
        "hits_at_10": sum(rank <= 10 for rank in ranks),
        "mean_reciprocal_rank": round(sum(1 / rank for rank in ranks) / len(ranks), 6),
    }


def compare(model_path):
    docs = _documents(load_catalog())
    model = _encoder(model_path, "cpu")
    uids = {item.uid: i for i, item in enumerate(docs)}
    coverage = Counter()
    by_kind = Counter()
    normalized_synopses = 0
    digests = hashlib.sha256()
    short_texts, long_texts, changed = [], [], []
    sources = {}
    for i, item in enumerate(docs):
        synopsis = plain_text(item.synopsis)
        normalized_synopses += synopsis != item.synopsis
        short_texts.append(f"passage: {item.title}. {synopsis}")
        path = DESCRIPTIONS / item.kind / f"{item.id}.md"
        status, description = longer_description(item, synopsis, path, digests)
        coverage[status] += 1
        if status == "longer":
            changed.append(i)
            long_texts.append(f"passage: {item.title}. {description}")
            sources[item.uid] = path
            by_kind[item.kind] += 1

    lengths = []
    for start in range(0, len(long_texts), 256):
        batch = model.tokenizer(long_texts[start:start + 256], truncation=False, verbose=False)
        lengths.extend(map(len, batch["input_ids"]))

    short_vectors = model.encode(short_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    long_vectors = short_vectors.copy()
    long_vectors[changed] = model.encode(long_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    cases = read_cases()
    query_vectors = model.encode([f"query: {query}" for _, _, query, _ in cases], batch_size=32,
                                 normalize_embeddings=True, show_progress_bar=False)
    movies = np.array([item.kind == "movie" for item in docs])
    paired = np.zeros(len(docs), dtype=bool)
    paired[changed] = True
    pools = {"all": np.arange(len(docs)), "movies": np.flatnonzero(movies),
             "paired": np.flatnonzero(paired), "paired_movies": np.flatnonzero(paired & movies)}

    comparisons = []
    for (case_id, uid, query, query_source), vector in zip(cases, query_vectors, strict=True):
        target = uids[uid]
        if uid not in sources:
            raise ValueError(f"No matching longer description for {uid}")
        before, after = short_vectors @ vector, long_vectors @ vector
        ranks = {}
        for name, pool in pools.items():
            row = []
            for scores in (before, after):
                # Stable sort breaks ties by UID because _documents sorts candidates by UID.
                order = pool[np.argsort(-scores[pool], kind="stable")]
                row.append(int(np.flatnonzero(order == target)[0]) + 1)
            ranks[name] = dict(zip(("synopsis", "description"), row, strict=True))
        description_index = changed.index(target)
        comparisons.append({
            "id": case_id, "query": query, "query_source": query_source, "uid": uid, "title": docs[target].title,
            "description_source": f"{sources[uid]}#description", "description_tokens": lengths[description_index],
            "cosine": {"synopsis": round(float(before[target]), 6), "description": round(float(after[target]), 6)},
            "ranks": ranks,
        })

    report = {
        "model": {"id": MODEL, "revision": MODEL_REVISION, "device": "cpu", "max_tokens": MAX_TOKENS},
        "catalog_sha256": hashlib.sha256(Path(DEFAULT_DB).read_bytes()).hexdigest(),
        "description_files_sha256": digests.hexdigest(),
        "method": {
            "pool": "All catalogue UIDs with a nonempty original synopsis, ordered by UID.",
            "synopsis": "passage: {title}. {catalogue synopsis}",
            "description": "passage: {title}. {Ivi description}; fallback to synopsis unless the description "
                           "is longer after text normalization and kind, id and normalized title match.",
            "normalization": "Remove HTML markup and normalize whitespace and literal CR/LF escapes in both texts.",
            "query": "query: {original query}",
            "ranking": "Cosine from normalized embeddings, then UID for ties. The movies pool filters only kind. "
                       "The paired pools include only UIDs represented by two different texts.",
        },
        "coverage": dict(coverage), "longer_by_kind": dict(by_kind), "pool_sizes": {k: len(v) for k, v in pools.items()},
        "normalized_synopses": int(normalized_synopses), "descriptions_truncated": sum(n > MAX_TOKENS for n in lengths),
        "comparisons": comparisons,
        "metrics": {pool: {rep: metrics(comparisons, pool, rep) for rep in ("synopsis", "description")}
                    for pool in ("all", "movies")},
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to the project's local E5 model snapshot")
    parser.add_argument("--output", type=Path, help="Write the JSON report here, or print to stdout if omitted")
    args = parser.parse_args()
    report = json.dumps(compare(args.model), ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
