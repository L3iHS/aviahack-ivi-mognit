"""Чтение снимка Иви (data/ivi_scrape): полное описание, плашки и теги-рубрики карточки.

Данные берутся из локальных файлов, сеть не используется. Ключ тайтла тот же, что в каталоге:
`m:<id>` для фильма, `c:<id>` для сериала.
"""
from __future__ import annotations

import gzip
import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import load_catalog, scrape_header

INPUTS_FILE = "mood_ivi_inputs.jsonl.gz"
SCRAPE_DIR = Path(__file__).resolve().parent.parent / "data" / "ivi_scrape"
_KIND_DIR = {"m": "movie", "c": "series"}
_TAG = re.compile(r"<[^>]+>")
_SECTION = re.compile(r"^## (\w+)\s*$", re.M)


@dataclass(frozen=True)
class IviMeta:
    description: str = ""          # полное описание без HTML
    synopsis: str = ""
    shields: tuple[str, ...] = ()  # плашки карточки: «простой сюжет», «посмотреть за раз»...
    tones: tuple[str, ...] = ()    # beerkas_tones: теги-рубрики Иви

    source_url: str = ""

    @property
    def text(self) -> str:
        return self.description or self.synopsis


def _clean(text: str) -> str:
    text = _TAG.sub(" ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _sections(raw: str) -> dict[str, str]:
    parts = _SECTION.split(raw.split("\n---\n", 1)[-1] if raw.startswith("---") else raw)
    return {parts[i]: _clean(parts[i + 1]) for i in range(1, len(parts) - 1, 2)}


def _front_list(raw: str, key: str) -> tuple[str, ...]:
    match = re.search(rf"^{key}: (\[.*\])\s*$", raw, re.M)
    if not match:
        return ()
    try:
        return tuple(str(x).strip().lower() for x in json.loads(match.group(1)))
    except ValueError:
        return ()


def _valid_source_url(url, item):
    if not isinstance(url, str) or not re.fullmatch(r"https://www\.ivi\.ru/watch/[^/?#\s]+", url):
        return False
    return not url.rsplit("/", 1)[-1].isdecimal() or url == item.url


def _source_url(path, item):
    header = scrape_header(path, {"kind", "id", "title", "source_url"})
    title = json.loads(header.get("title", "null"))
    url = json.loads(header.get("source_url", "null"))
    titles = {item.title, f"{item.title} ({item.year_from})"} if item.year_from else {item.title}
    if (header.get("kind") != item.kind or header.get("id") != str(item.id) or title not in titles
            or not _valid_source_url(url, item)):
        raise ValueError(f"{path}: source identity mismatch for {item.uid}")
    return url


def _read_card(desc_file, meta_file, url=""):
    sections = _sections(desc_file.read_text(encoding="utf-8")) if desc_file.is_file() else {}
    meta_raw = meta_file.read_text(encoding="utf-8") if meta_file.is_file() else ""
    return IviMeta(sections.get("description", ""), sections.get("synopsis", ""),
                   _front_list(meta_raw, "shields"), _front_list(meta_raw, "beerkas_tones"), url)


def load_meta(uids, root=SCRAPE_DIR):
    """Read the scraped fields for a list of UIDs, including non-catalogue samples."""
    out = {}
    root = Path(root)
    for uid in uids:
        prefix, _, number = uid.partition(":")
        if prefix in _KIND_DIR and number.isdigit():
            path = Path(_KIND_DIR[prefix]) / f"{number}.md"
            meta = _read_card(root / "description" / path, root / "meta" / path)
            if meta.text or meta.shields or meta.tones:
                out[uid] = meta
    return out


def read_scrape(items, root):
    """Read only the four mood inputs after checking both source identities."""
    out = {}
    for item in items:
        desc_file = root / "description" / item.kind / f"{item.id}.md"
        meta_file = root / "meta" / item.kind / f"{item.id}.md"
        urls = {_source_url(path, item) for path in (desc_file, meta_file) if path.is_file()}
        if len(urls) > 1:
            raise ValueError(f"{item.uid}: description and metadata source URLs disagree")
        meta = _read_card(desc_file, meta_file, next(iter(urls), ""))
        if meta.text or meta.shields or meta.tones:
            out[item.uid] = meta
    return out


def write_mood_inputs(items, root, output):
    """Export a deterministic, compressed projection of the two source files per UID."""
    items = {item.uid: item for item in items}
    inputs = read_scrape(items.values(), root)
    if not inputs:
        raise ValueError(f"No mood source cards in {root}")
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / output.name
        with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=9, mtime=0) as zipped:
            for uid, meta in sorted(inputs.items()):
                row = json.dumps({"uid": uid, "title": items[uid].title, **asdict(meta)}, ensure_ascii=False, separators=(",", ":"))
                zipped.write((row + "\n").encode())
        path.replace(output)
    return len(inputs)


def load_mood_inputs(items, data_dir=SCRAPE_DIR.parent, *, audit=False):
    """Read the same packaged inputs in development and production; audit against raw sources."""
    items = list(items)
    scrape = data_dir / "ivi_scrape"
    has_raw = (scrape / "meta").is_dir() or (scrape / "description").is_dir()
    path = data_dir / INPUTS_FILE
    if not path.is_file():
        return read_scrape(items, scrape) if has_raw else {}
    wanted = {item.uid: item for item in items}
    compact = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            row = json.loads(line)
            uid = row.get("uid") if isinstance(row, dict) else None
            if not isinstance(uid, str) or not re.fullmatch(r"[mc]:[1-9]\d*", uid):
                raise ValueError(f"{path.name}:{i}: invalid UID")
            if uid not in wanted:
                if audit:
                    raise ValueError(f"{path.name}:{i}: unknown UID {uid}")
                continue
            item = wanted[uid]
            if (uid in compact or row.get("title") != item.title or not _valid_source_url(row.get("source_url"), item)
                    or not all(isinstance(row.get(k), str) for k in ("description", "synopsis"))
                    or not all(isinstance(row.get(k), list) and all(isinstance(t, str) for t in row[k])
                               for k in ("shields", "tones"))):
                raise ValueError(f"{path.name}:{i}: invalid or duplicate input for {uid}")
            compact[uid] = IviMeta(row["description"], row["synopsis"], tuple(row["shields"]),
                                   tuple(row["tones"]), row["source_url"])
    if audit and has_raw:
        raw = read_scrape(items, scrape)
        for uid in sorted(raw.keys() | compact.keys()):
            if raw.get(uid) != compact.get(uid):
                raise ValueError(f"{path.name}: {uid}: inputs disagree with Ivi source cards")
    return compact


if __name__ == "__main__":
    print(write_mood_inputs(load_catalog(), SCRAPE_DIR, SCRAPE_DIR.parent / INPUTS_FILE))
