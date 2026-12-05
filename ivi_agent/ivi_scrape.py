"""Чтение снимка Иви (data/ivi_scrape): полное описание, плашки и теги-рубрики карточки.

Данные берутся из локальных файлов, сеть не используется. Ключ тайтла тот же, что в каталоге:
`m:<id>` для фильма, `c:<id>` для сериала.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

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


def load_meta(uids, root: Path = SCRAPE_DIR) -> dict[str, IviMeta]:
    """Метаданные для переданных uid. Тайтлы без файлов пропускаются."""
    out: dict[str, IviMeta] = {}
    root = Path(root)
    for uid in uids:
        prefix, _, number = uid.partition(":")
        kind = _KIND_DIR.get(prefix)
        if not kind or not number.isdigit():
            continue
        desc_file = root / "description" / kind / f"{number}.md"
        meta_file = root / "meta" / kind / f"{number}.md"
        sections = _sections(desc_file.read_text(encoding="utf-8")) if desc_file.is_file() else {}
        meta_raw = meta_file.read_text(encoding="utf-8") if meta_file.is_file() else ""
        meta = IviMeta(sections.get("description", ""), sections.get("synopsis", ""),
                       _front_list(meta_raw, "shields"), _front_list(meta_raw, "beerkas_tones"))
        if meta.text or meta.shields or meta.tones:
            out[uid] = meta
    return out
