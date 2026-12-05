"""Package the actor section and movie runtimes of the bound Ivi cards."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import load_catalog, scrape_header
from .ivi_scrape import SCRAPE_DIR, _source_url

PACKAGED = SCRAPE_DIR.parent / "cast_runtime.ivi.jsonl.gz"


def _cast(item, path):
    if not path.is_file():
        return []
    header = scrape_header(path, {"kind", "id", "title"})
    if (header["kind"] != item.kind or header["id"] != str(item.id)
            or json.loads(header["title"]) not in {item.title, f"{item.title} ({item.year_from})"}):
        raise ValueError(f"{path}: cast identity mismatch for {item.uid}")
    actors = []
    active = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            active = line == "## Актёры"
        elif active and line.startswith("|"):
            fields = [cell.strip() for cell in line.strip("|").split("|")]
            if len(fields) == 5 and fields[2].isdecimal() and fields[0]:
                actors.append([int(fields[2]), fields[0], fields[1]] if fields[1] else [int(fields[2]), fields[0]])
    return actors


def export(items, root, output, role_reviews=PACKAGED.parent / "cast_role_reviews.jsonl"):
    reviews = {}
    for line in role_reviews.read_text(encoding="utf-8").splitlines():
        review = json.loads(line)
        if not (review["role"] == "narrator" and review["source_url"].startswith("https://")
                and review["source_label"] and review["person_id"].startswith("Q")):
            raise ValueError(f"Invalid role review for {review['uid']}")
        reviews.setdefault(review["uid"], []).append(review)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / output.name
        with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
            for item in sorted(items, key=lambda it: it.uid):
                relative = Path(item.kind) / f"{item.id}.md"
                meta = root / "meta" / relative
                url = _source_url(meta, item)
                value = scrape_header(meta, {"duration_minutes"}).get("duration_minutes", "")
                minutes = int(value) if item.kind == "movie" and value.isdecimal() and int(value) > 0 else None
                row = [item.uid, item.title, url, minutes, _cast(item, root / "cast" / relative)]
                if reviewed := reviews.pop(item.uid, []):
                    if any((r["title"], r["year"]) != (item.title, item.year_from) for r in reviewed):
                        raise ValueError(f"Role review identity mismatch for {item.uid}")
                    row.append(reviewed)
                zipped.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        if reviews:
            raise ValueError(f"Unknown role review UIDs: {sorted(reviews)}")
        path.replace(output)


if __name__ == "__main__":
    export(load_catalog(), SCRAPE_DIR, PACKAGED)
