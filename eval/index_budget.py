"""Read-only local corpus budget; downloads no data. Tokenizer snapshots must be local.
Run: python -m eval.index_budget --tokenizers /private/tmp/ivi-budget-tokenizers \
 --scenes-db /private/tmp/ivi-scenes-fts5-v1.db --output eval/results/index-budget.json
Dependencies: transformers, PyYAML. No model weights, paid API, or catalog upload.
"""

from __future__ import annotations
import argparse
import collections
import datetime
import hashlib
import html
import importlib.metadata
import json
import pathlib
import re
import sqlite3
import subprocess
import sys
from ivi_agent.data import load_catalog
from ivi_agent.scene_search import parse_srt
from ivi_agent.scene_vectors import _windows

META = (
    "orig_title",
    "release_date",
    "year",
    "years",
    "duration_minutes",
    "kp_rating",
    "imdb_rating",
    "ivi_rating_10",
    "ivi_rating_10_count",
    "restrict",
    "has_awards",
    "beerkas_tones",
    "shields",
    "seasons_count",
    "total_contents",
)


def clean(s):
    s = re.sub(r"<[^>]+>", " ", html.unescape(str(s)))
    s = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def read_markdown(source_path):
    import yaml

    text = source_path.read_text()
    parts = text.split("\n---\n", 1)
    return yaml.safe_load(parts[0].removeprefix("---\n")), (
        parts[1] if len(parts) > 1 else ""
    )


def count_contextual_subtitles(tokenizer, contextual_tracks, rows):
    """Count official document framing for ordered non-overlapping subtitle chunks."""
    separator = "<|chunk_sep|>"
    separator_size = len(
        tokenizer(separator, add_special_tokens=False, split_special_tokens=True)[
            "input_ids"
        ]
    )
    group_sizes = []
    chunk_sizes = []
    chunk_counts = []
    for uid, chunks in contextual_tracks.items():
        lengths = [
            len(ids)
            for ids in tokenizer(
                chunks, add_special_tokens=False, return_attention_mask=False
            )["input_ids"]
        ]
        chunk_sizes.extend(lengths)
        pending = []
        estimated_tokens = 8
        for chunk, length in zip(chunks, lengths):
            if pending and estimated_tokens + separator_size + length > 32768 - 512:
                framed = "[D] " + separator.join(pending)
                group_sizes.append(
                    len(tokenizer(framed, split_special_tokens=True)["input_ids"])
                )
                chunk_counts.append(len(pending))
                pending = []
                estimated_tokens = 8
            pending.append(chunk)
            estimated_tokens += separator_size + length
        if pending:
            framed = "[D] " + separator.join(pending)
            group_sizes.append(
                len(tokenizer(framed, split_special_tokens=True)["input_ids"])
            )
            chunk_counts.append(len(pending))
    if max(group_sizes) > 32768 - 512:
        raise RuntimeError("Contextual group exceeded reserved limit")
    scene_row = next(row for row in rows if row["layer"] == "subtitle_window")
    contextual = {
        "method": "Sort cues by (start, end, source index); non-overlapping 60-second bins anchored to first cue in each bin. Each cue appears once. Pack ordered chunks of a single UID to 32256 tokens using 512-token reserve; tokenize exact [D] prefix and chunk separators. No provider API call.",
        "subtitle_tracks": len(contextual_tracks),
        "subtitle_vectors": sum(chunk_counts),
        "subtitle_context_groups": len(group_sizes),
        "subtitle_raw_chunk_tokens": sum(chunk_sizes),
        "subtitle_framed_group_tokens": sum(group_sizes),
        "max_chunk_tokens": max(chunk_sizes),
        "max_group_tokens": max(group_sizes),
        "max_chunks_per_group": max(chunk_counts),
        "whole_index_vectors": sum(row["vectors"] for row in rows)
        - scene_row["vectors"]
        + sum(chunk_counts),
        "whole_index_framed_tokens": sum(row["model_input_tokens"] for row in rows)
        - scene_row["model_input_tokens"]
        + sum(group_sizes),
        "caveat": "Contextual document input and chunk-preserving output shape through RouterAI are untested; local official tokenizer framing estimate, not a quoted invoice. Sorting repairs ordering only for this alternative; main scenario uses existing _windows unchanged.",
    }
    return contextual


def file_sha256(path):
    """Hash large indexes without loading their entire contents into memory."""
    with pathlib.Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def logical_input_path(path, root, scenes_db):
    """Use a fixed role key for the scene index regardless of its host path."""
    path = pathlib.Path(path).resolve()
    if path == pathlib.Path(scenes_db).resolve():
        return "scene_index/scenes.db"
    return path.relative_to(pathlib.Path(root).resolve()).as_posix()


def verified_input_manifest(initial_hashes, root, scenes_db):
    """Second and final content read: verify hashes, then sort by logical key."""
    manifest = []
    for path, initial_hash in initial_hashes.items():
        if file_sha256(path) != initial_hash:
            raise RuntimeError(
                "Corpus changed while counting; rerun against a stable snapshot."
            )
        manifest.append(
            {"path": logical_input_path(path, root, scenes_db), "sha256": initial_hash}
        )
    return sorted(manifest, key=lambda record: record["path"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--tokenizers", required=True)
    parser.add_argument("--scenes-db", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    documents = []
    initial_hashes = {}
    skipped = []
    coverage = collections.Counter()
    episode_inventory = collections.Counter()
    roles = collections.defaultdict(lambda: collections.defaultdict(set))
    seen = set()

    def track_input(source_path):
        source_path = pathlib.Path(source_path).resolve()
        initial_hashes[source_path] = file_sha256(source_path)

    def add_document(uid, layer, text):
        text = clean(text)
        if text and (layer == "subtitle_window" or (uid, layer, text) not in seen):
            documents.append((uid, layer, text))
            seen.add((uid, layer, text))

    track_input(root / "data/ivi.db")
    items = {item.uid: item for item in load_catalog(str(root / "data/ivi.db"))}
    for item in items.values():
        add_document(
            item.uid,
            "short_card",
            "\n".join(
                [
                    item.title,
                    item.kind,
                    f"Годы: {item.year_from}–{item.year_to}",
                    "Жанры: " + ", ".join(item.genres),
                    "Метки: " + ", ".join(item.tags),
                    "Категории: " + ", ".join(item.categories),
                    f"Страна: {item.country}; возраст: {item.age}; рейтинг Иви: {item.rating}",
                    item.synopsis,
                ]
            ),
        )
    scrape = root / "data/ivi_scrape"
    for layer in ["description", "meta", "cast", "episodes", "awards"]:
        for source_path in sorted((scrape / layer).rglob("*.md")):
            track_input(source_path)
            metadata, body = read_markdown(source_path)
            uid = ("m:" if metadata["kind"] == "movie" else "c:") + str(metadata["id"])
            if uid not in items:
                skipped.append(str(source_path.relative_to(root)))
                continue
            coverage[f"{layer}/{metadata['kind']}"] += 1
            title = items[uid].title
            if layer == "description":
                sections = re.split(r"(?m)^## ", body)
                sections = {
                    s.split("\n", 1)[0].strip(): s.split("\n", 1)[1]
                    for s in sections
                    if "\n" in s
                }
                description = re.sub(
                    r"(?is)<p>\s*(?:смотри(?:те)?|смотреть)\b[^<]*</p>",
                    "",
                    sections.get("description", ""),
                )
                text = clean(description)
                for season_part in re.split(
                    r"(?m)^### ", sections.get("seasons_description", "")
                )[1:]:
                    season_name, _, season_body = season_part.partition("\n")
                    if clean(season_body):
                        add_document(
                            uid,
                            "season_description",
                            title + "\n" + season_name.strip() + "\n" + season_body,
                        )
                short = clean(sections.get("synopsis", ""))
                if short and text.startswith(short):
                    text = text[len(short) :].strip()
                if text:
                    add_document(uid, "long_description", title + "\n" + text)
            elif layer == "meta":
                add_document(
                    uid,
                    "metadata",
                    title
                    + "\n"
                    + "\n".join(
                        k + ": " + json.dumps(metadata[k], ensure_ascii=False)
                        for k in META
                        if k in metadata
                    ),
                )
                for name in metadata.get("artists", []):
                    roles[uid]["Актёры"].add((name, ""))
            elif layer == "cast":
                role = ""
                for line in body.splitlines():
                    if line.startswith(("## ", "### ")):
                        role = line.lstrip("# ").strip()
                    if line.startswith("| ") and not line.startswith("| Имя"):
                        columns = [v.strip() for v in line.strip("|").split("|")]
                        if columns and not re.fullmatch(r"[-: ]+", columns[0]):
                            roles[uid][role].add(tuple(columns[:2]))
            elif layer == "awards":
                award_lines = [
                    re.sub(r"; id персон на Иви:.*$", "", line)
                    for line in body.splitlines()
                    if not line.startswith("# ")
                ]
                add_document(uid, "awards", title + "\n" + "\n".join(award_lines))
            else:
                season = ""
                heading = ""
                lines = []

                def flush():
                    if heading:
                        section_kind = (
                            "season" if heading == "Описание сезона" else "episode"
                        )
                        episode_inventory[section_kind + "_sections"] += 1
                        prose = clean(
                            " ".join(
                                line
                                for line in lines
                                if not line.startswith("Длительность:")
                            )
                        )
                        if prose:
                            episode_inventory[section_kind + "_with_prose"] += 1
                    if heading and (
                        heading != "Описание сезона" or clean(" ".join(lines))
                    ):
                        add_document(
                            uid,
                            (
                                "season_description"
                                if heading == "Описание сезона"
                                else "episode_text"
                            ),
                            title
                            + "\n"
                            + season
                            + "\n"
                            + ("" if heading == "Описание сезона" else heading)
                            + "\n"
                            + "\n".join(lines),
                        )

                for line in body.splitlines():
                    if line.startswith("## "):
                        flush()
                        season = line[3:]
                        heading = "Описание сезона"
                        lines = []
                    elif line.startswith("### "):
                        flush()
                        heading = line[4:]
                        lines = []
                    elif line.startswith("- id эпизода"):
                        duration = re.search(r", (.*)$", line)
                        if duration:
                            lines.append("Длительность: " + duration[1])
                    elif not line.startswith("# "):
                        lines.append(line)
                flush()
    for filename in ["cast.wikidata.jsonl", "credits.ivi.jsonl"]:
        source_path = root / "data" / filename
        track_input(source_path)
        for line in source_path.open():
            record = json.loads(line)
            uid = record["uid"]
            if uid not in items:
                continue
            for role, key in [("Актёры", "cast"), ("Дубляж", "dub_cast")]:
                for person in record.get(key, []):
                    roles[uid][role].add(
                        (
                            person.get("name", person.get("name_ru", "")),
                            person.get("name_en", ""),
                        )
                    )
            if record.get("runtime_minutes"):
                add_document(
                    uid,
                    "verified_runtime",
                    items[uid].title
                    + "\nДлительность: "
                    + str(record["runtime_minutes"])
                    + " мин",
                )
    for uid, people in roles.items():
        lines = []
        for role, names in sorted(people.items()):
            # Merge a Russian-only alias with its identical Russian+English pair.
            ru_with_en = {ru for ru, en in names if en}
            display = sorted(
                {
                    ru + (" / " + en if en and en != ru else "")
                    for ru, en in names
                    if ru and (en or ru not in ru_with_en)
                }
            )
            if display:
                lines.append(role + ": " + ", ".join(display))
        add_document(uid, "people", items[uid].title + "\n" + "\n".join(lines))
    for filename in ["story_facts.jsonl", "mood_profiles.jsonl", "enriched.jsonl"]:
        source_path = root / "data" / filename
        track_input(source_path)
        for line in source_path.open():
            record = json.loads(line)
            uid = record["uid"]
            if uid not in items:
                continue
            if filename == "story_facts.jsonl":
                obj = record["text"]
                layer = "story_fact"
            elif filename == "mood_profiles.jsonl":
                obj = {k: record[k] for k in ["tones", "concepts"] if record.get(k)}
                sub = record.get("subtitle") or {}
                obj.update(
                    {
                        "subtitle_" + k: sub[k]
                        for k in ["tones", "signals", "bins"]
                        if sub.get(k)
                    }
                )
                layer = "inferred_mood"
            else:
                extras = record.get("extras", {})
                obj = {
                    k: extras[k]
                    for k in ["audience", "decade", "era", "flags", "format", "mood"]
                    if extras.get(k)
                }
                obj["concept_evidence"] = record.get("concepts", {})
                layer = "inferred_enrichment"
            add_document(
                uid,
                layer,
                items[uid].title
                + "\n"
                + (
                    obj
                    if isinstance(obj, str)
                    else "Вычисленные признаки: " + json.dumps(obj, ensure_ascii=False)
                ),
            )
    db = sqlite3.connect(
        pathlib.Path(args.scenes_db).resolve().as_uri() + "?mode=ro", uri=True
    )
    track_input(args.scenes_db)
    tracks = dict(db.execute("select uid,min(srt_file) from scenes group by uid"))
    track_input(root / "subtitles/manifest.csv")
    track_stats = []
    contextual_tracks = {}
    for uid, filename in sorted(tracks.items()):
        source_path = root / "subtitles" / filename
        track_input(source_path)
        cues, bad = parse_srt(source_path.read_text(encoding="utf-8-sig"))
        windows = list(_windows(cues))
        chronological_cues = sorted(cues, key=lambda cue: (cue[1], cue[2], cue[0]))
        chunks = []
        current_cues = []
        chunk_start = None
        for cue in chronological_cues:
            if chunk_start is not None and cue[1] >= chunk_start + 60_000:
                chunk_text = clean(" ".join(current_cues))
                if chunk_text:
                    chunks.append(chunk_text)
                current_cues = []
                chunk_start = None
            if chunk_start is None:
                chunk_start = cue[1]
            current_cues.append(cue[3])
        chunk_text = clean(" ".join(current_cues))
        if chunk_text:
            chunks.append(chunk_text)
        contextual_tracks[uid] = chunks
        for left, right, text in windows:
            add_document(uid, "subtitle_window", text)
        track_stats.append(
            {"uid": uid, "cues": len(cues), "windows": len(windows), "bad_blocks": bad}
        )
    from transformers import AutoTokenizer

    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "runtime": {
            "python": sys.version,
            "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"),
            "PyYAML": importlib.metadata.version("PyYAML"),
        },
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "representation": "Local snapshot v2: awards including prize/year/category/win-nomination text, excluding person IDs; description season prose merged with episode season prose by exact text; short cards; additional long description after exact synopsis prefix removal; allowlisted metadata; bilingual people grouped by role; season/episode title, duration and text; verified runtimes; story facts; inferred mood/enrichment labelled; raw 60s/12s overlapping scene windows. No URLs, person IDs, poster/trailer payloads or timestamps.",
        "metadata_allowlist": META,
        "dedup": "Exact (uid, layer, cleaned text) except scene windows: all windows including identical text are retained to preserve their separate timing/binding. People dedup by role + exact bilingual names, suppress identical Russian-only alias; no cross-title or cross-layer semantic dedup.",
        "catalog_counts": dict(
            collections.Counter(item.kind for item in items.values())
        ),
        "tracks": len(tracks),
        "track_cues": sum(track["cues"] for track in track_stats),
        "scene_windows": sum(track["windows"] for track in track_stats),
        "skipped_unbound_scrape_files": skipped,
        "scrape_files_included": dict(coverage),
        "episode_inventory": dict(episode_inventory),
        "models": {},
        "assumptions": [
            "Counts describe one explicit representation of the current local snapshot, not all IVI content or all possible embeddings.",
            "One embedding per independent text chunk; text only, no images or trailer frames. No paid calls and no text uploads.",
            "Scene windows are existing 60-second windows with 12-second overlap, no token truncation. Timestamp anomalies in source can make windows unusually long.",
            "Main totals use independent chunks. A separate contextual subtitle scenario sorts cues chronologically, forms non-overlapping 60s chunks and packs same-UID ordered chunks below 32k with 512-token reserve. It substitutes only the subtitle layer; other layers stay singleton. This is a local framing estimate, not provider billing.",
            "API usage can differ due to provider tokenization/framing. Batch limits, nested-input support, query mode forwarding and throughput have not been tested with RouterAI.",
            "No hardware timing or API timing is claimed. Wall time lower bound is max(60*T/TPM, 60*requests/RPM, requests*latency/concurrency); add transfer, retries and writes.",
        ],
        "pricing_scenarios": {
            "checked_date": "2026-12-05 11:35 Europe/Moscow",
            "Qwen3-Embedding-8B": {
                "rub_per_million_input": [1.0839166, 4.3356664],
                "source": "https://routerai.ru/api/v1/models/qwen/qwen3-embedding-8b/endpoints",
            },
            "pplx-embed-v2-context-0.6b": {
                "rub_per_million_input": [2.1678332],
                "source": "https://routerai.ru/api/v1/models/perplexity/pplx-embed-v2-context-0.6b/endpoints",
            },
            "note": "Scenario rates from read-only GET of official RouterAI model endpoints at recorded time; pricing.prompt is rubles per token, multiplied by 1,000,000 here. FX/provider can change. Qwen cheapest providers and SiliconFlow fallback shown; no paid API usage.",
        },
        "reproduction": {
            "dependencies": "Python 3.14; transformers, tokenizers and PyYAML versions recorded in runtime. No model weights or remote code execution.",
            "tokenizer_download": "Read public HF /api/models/{repo} to resolve sha, then GET tokenizer.json, tokenizer_config.json, config.json at pinned revision into a temporary directory, plus revision.txt. Model repo IDs below.",
            "repositories": [
                "Qwen/Qwen3-Embedding-8B",
                "perplexity-ai/pplx-embed-v2-context-0.6b",
            ],
            "command": "python -m eval.index_budget --root /path/to/aviahack-26 --tokenizers /temporary/tokenizer-directories --scenes-db /path/to/scenes.db --output eval/results/index-budget.json",
            "scene_database": "Build per README using local subtitles and manifest; source binding is the 700 OpenSubtitles uid rows in scenes table.",
        },
    }
    for name in ["Qwen3-Embedding-8B", "pplx-embed-v2-context-0.6b"]:
        path = pathlib.Path(args.tokenizers) / name
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        groups = collections.defaultdict(list)
        for uid, layer, text in documents:
            groups[(items[uid].kind, layer)].append(text)
        rows = []
        for (kind, layer), texts in sorted(groups.items()):
            raw = []
            wrapped = []
            for first in range(0, len(texts), 256):
                batch = texts[first : first + 256]
                raw.extend(
                    map(
                        len,
                        tokenizer(
                            batch, add_special_tokens=False, return_attention_mask=False
                        )["input_ids"],
                    )
                )
                batch = [("[D] " + s) if name.startswith("pplx") else s for s in batch]
                wrapped.extend(
                    map(
                        len,
                        tokenizer(
                            batch,
                            add_special_tokens=True,
                            split_special_tokens=True,
                            return_attention_mask=False,
                        )["input_ids"],
                    )
                )
            rows.append(
                {
                    "kind": kind,
                    "layer": layer,
                    "vectors": len(texts),
                    "unique_titles": len(
                        {
                            uid
                            for uid, doc_layer, _ in documents
                            if doc_layer == layer and items[uid].kind == kind
                        }
                    ),
                    "raw_tokens": sum(raw),
                    "model_input_tokens": sum(wrapped),
                    "max_raw_tokens": max(raw),
                    "max_model_input_tokens": max(wrapped),
                }
            )
        contextual = None
        if name.startswith("pplx"):
            contextual = count_contextual_subtitles(tokenizer, contextual_tracks, rows)
        report["models"][name] = {
            "contextual_subtitle_scenario": contextual,
            "revision": (path / "revision.txt").read_text(),
            "tokenizer_sha256": hashlib.sha256(
                (path / "tokenizer.json").read_bytes()
            ).hexdigest(),
            "framing": (
                "singleton [D] prefix with split_special_tokens=True, no truncation"
                if name.startswith("pplx")
                else "document encoding with add_special_tokens=True (one EOS), no instruction or truncation"
            ),
            "groups": rows,
            "total_vectors": sum(record["vectors"] for record in rows),
            "raw_tokens": sum(record["raw_tokens"] for record in rows),
            "model_input_tokens": sum(record["model_input_tokens"] for record in rows),
        }
    manifest = verified_input_manifest(initial_hashes, root, args.scenes_db)
    report["snapshot"] = {
        "files": len(manifest),
        "manifest_sha256": hashlib.sha256(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
        "key_files": [
            record
            for record in manifest
            if record["path"]
            in ["data/ivi.db", "subtitles/manifest.csv", "scene_index/scenes.db"]
        ],
        "source_code_sha256": {
            f: hashlib.sha256((root / f).read_bytes()).hexdigest()
            for f in [
                "eval/index_budget.py",
                "ivi_agent/scene_vectors.py",
                "ivi_agent/scene_search.py",
                "ivi_agent/data.py",
            ]
        },
    }
    for name, result in report["models"].items():
        rates = report["pricing_scenarios"][name]["rub_per_million_input"]
        if result["contextual_subtitle_scenario"]:
            contextual = result["contextual_subtitle_scenario"]
            contextual["whole_index_scenario_cost_rub"] = [
                round(contextual["whole_index_framed_tokens"] * rate / 1_000_000, 4)
                for rate in rates
            ]
        result["scenario_cost_rub"] = [
            round(result["model_input_tokens"] * rate / 1_000_000, 4) for rate in rates
        ]
    pathlib.Path(args.output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report["models"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
