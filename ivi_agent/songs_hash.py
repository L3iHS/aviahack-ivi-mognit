"""Хэш-индекс строк песен: нормализация и шинглы без хранения читаемого текста.

Один и тот же код используют сборка индекса (scripts/build_song_index.py) и поиск по цитате,
поэтому алгоритм зафиксирован в HASH_ALGO: при любом изменении правил версию нужно поднять
и пересобрать data/film_songs.jsonl.
"""
from __future__ import annotations

import hashlib
import re

from ivi_agent.text import normalize as _text_normalize
from ivi_agent.text import stem_word

HASH_ALGO = "sha256-16:stem-v1"
HASH_ALGO_DESCRIPTION = (
    "text.normalize (нижний регистр, ё->е, пунктуация->пробел); дефисы и апострофы внутри слова "
    "удаляются (о-о -> оо); все слова сохраняются, включая стоп-слова; распевки (о, э, оо, аа, "
    "ой, эй, ах, ох, ла-ла, на-на, ля-ля) отбрасываются; text.stem_word на каждое слово; "
    "шинглы: 2- и 3-граммы подряд идущих стемов по сплошной последовательности всей песни "
    "(через границы строк); шингл = стемы через пробел; хэш = sha256(utf-8).hexdigest()[:16]; "
    "списки отсортированы, без повторов"
)
HASH_HEX_LEN = 16

_INTERJECTION = re.compile(r"^(?:о+|э+|а{2,}|у{2,}|ой|эй|ах|ох|(?:ла){2,}|(?:на){2,}|(?:ля){2,})$")


def normalize(text: str) -> list[str]:
    """Стемы слов текста по порядку; распевки выброшены, стоп-слова сохранены."""
    flat = _text_normalize(text).replace("-", "").replace("'", "")
    return [stem_word(w) for w in flat.split() if not _INTERJECTION.match(w)]


def hash_shingle(shingle: str) -> str:
    return hashlib.sha256(shingle.encode("utf-8")).hexdigest()[:HASH_HEX_LEN]


def _grams(toks: list[str], n: int) -> list[str]:
    return sorted({hash_shingle(" ".join(toks[i:i + n])) for i in range(len(toks) - n + 1)})


def shingles(tokens: list[str]) -> tuple[list[str], list[str]]:
    """(bigrams, trigrams): отсортированные уникальные hex-хэши 2- и 3-грамм стемов."""
    return _grams(tokens, 2), _grams(tokens, 3)


def query_hashes(query: str) -> tuple[set[str], set[str]]:
    """Хэши 2- и 3-грамм запроса тем же алгоритмом."""
    b, t = shingles(normalize(query))
    return set(b), set(t)
