"""Export original titles from the existing Иви metadata, without network calls.

Run from the repository root: python -m scripts.ivi_scrape.export_original_titles
"""
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ivi_agent.data import DEFAULT_DB, load_catalog, scrape_header


DATA = Path(DEFAULT_DB).parent
FIELDS = {"kind", "id", "title", "orig_title", "source_url"}


def export_original_titles(items, metadata_dir: Path, output: Path) -> Counter:
    counts = Counter()
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        candidate = Path(temp_dir) / output.name
        with candidate.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(("uid", "title", "original_title", "source_url"))
            for item in sorted(items, key=lambda it: it.uid):
                source = metadata_dir / item.kind / f"{item.id}.md"
                if not source.is_file():
                    counts["missing_metadata"] += 1
                    continue
                header = scrape_header(source, FIELDS)
                identity = (header["kind"], header["id"], json.loads(header["title"]))
                if identity != (item.kind, str(item.id), item.title):
                    counts["identity_mismatch"] += 1
                    continue
                original = json.loads(header.get("orig_title", "null"))
                if not isinstance(original, str) or not original.strip():
                    counts["missing_original_title"] += 1
                    continue
                url = json.loads(header["source_url"])
                writer.writerow((item.uid, item.title, original.strip(), url))
                counts[item.kind] += 1
        if not (counts["movie"] or counts["series"]):
            raise ValueError(f"No original titles found in {metadata_dir}")
        candidate.replace(output)
    return counts


if __name__ == "__main__":
    print(dict(export_original_titles(load_catalog(), DATA / "ivi_scrape/meta",
                                      DATA / "ivi_original_titles.csv")))
