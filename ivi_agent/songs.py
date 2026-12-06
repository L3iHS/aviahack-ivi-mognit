"""Поиск фильма по цитате из песни, которая в нём звучит (T-0048).

Индекс `data/film_songs.jsonl` хранит метаданные песни (название, исполнитель, сцена, источники) и хэши
2- и 3-грамм стемов текста (`songs_hash`). Читаемого текста в индексе нет, поэтому карточка показывает
цитату пользователя, название, исполнителя и сцену. Если пользователь сам положил тексты в
`data/song_lyrics/<id>.md` (шапка до `---`) или `<id>.txt`, поиск выравнивает цитату по полному тексту
(нечёткое сравнение слов) и показывает совпавшую строку — это основной режим; хэши остаются запасным.

Нет файла индекса или модуля хэшей — штатный режим «песен нет»: `SongIndex.status` объясняет причину,
поиск возвращает пустой результат.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from .text import STOPWORDS, bounded_osa_distance, normalize as text_normalize

normalize_text = text_normalize
from .types import Reason

try:  # модуль хэшей пишет сборка данных; без него работает только поиск по названиям песен
    from . import songs_hash
except ImportError:  # pragma: no cover - проверяется отдельным тестом через monkeypatch
    songs_hash = None

LOG = logging.getLogger(__name__)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PATH = DATA_DIR / "film_songs.jsonl"
DEFAULT_LYRICS_DIR = DATA_DIR / "song_lyrics"
PATH_ENV = "IVI_SONGS_PATH"
LYRICS_ENV = "IVI_SONG_LYRICS_DIR"
DEFAULT_VECTORS = DATA_DIR / "film_songs.vectors.npz"
VECTORS_ENV = "IVI_SONG_VECTORS"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,120}")

# Пороги подобраны на тестовых формулировках (tests/test_songs.py), см. docs/ARCHITECTURE.md#поиск-по-песням.
# Решение опирается на покрытие запроса n-граммами песни и редкость совпавших слов в каталоге: обычные слова
# запросов («фильм», «любовь», «дом») весят мало, поэтому общие фразы не перехватываются.
MIN_SPAN_COVERAGE = 0.6    # доля совпавших слов внутри найденного окна запроса
STRONG_TOKENS = 4          # без признака песни: не меньше 4 совпавших слов…
RARE_TOKENS = 3            # …или 3, если слова редкие (сумма редкости не ниже RARE_INFO)
STRONG_INFO = 2.0          # сумма редкости совпавших слов без признака песни
RARE_INFO = 2.4
CUE_TOKENS = 3             # с явным признаком песни («пели», «песня») достаточно трёх слов
CUE_INFO = 1.3
WEAK_INFO = 1.2            # слабое совпадение: песня идёт в обычную выдачу как один из источников
STRONG_CONFIDENCE = 0.5
CUE_CONFIDENCE = 0.4
STOP_RARITY = 0.1          # служебные слова почти не добавляют уверенности
DEFAULT_RARITY = 0.6       # без каталога
STRENGTH_SCALE = 7.0
MAX_GAP = 2                # пропущенных биграмм подряд внутри отрезка (одно ослышанное слово рвёт две)
# Необязательный слой BGE-M3: только когда хэши дали слабое совпадение или есть явный признак песни.
VECTOR_DIM = 1024
VECTOR_MIN = 0.80          # косинус без слова «песня»
VECTOR_CUE_MIN = 0.72      # косинус при явном признаке песни
VECTOR_MARGIN = 0.04       # отрыв лучшей песни от второй
VECTOR_FLOOR = 0.55        # ниже этого косинус не добавляет уверенности
VECTOR_CONFIDENCE = 0.45
VECTOR_MIN_WORDS = 3

SONG_CUE = re.compile(
    r"\b(?:песн\w*|пес[её]н\w*|песенк\w*|пел(?:ось|ась|и|а)?|спел\w*|поют|по[её]т(?:ся)?|распева\w*|"
    r"напева\w*|припев\w*|куплет\w*|саундтрек\w*|трек\w*|композици\w*)\b", re.I)
# Начало цитаты после разговорной рамки: «там пелось …», «играла песня …», «песня про …».
ANCHOR = re.compile(
    r"\b(?:песн\w*|песенк\w*|пел(?:ось|ась|и|а)?|спел\w*|поют|по[её]т(?:ся)?|звуч\w*|игра(?:ла|ло|ли|ет|ют|л)\b|"
    r"припев\w*|строчк\w*|строк\w*)"
    r"(?:\s+(?:песн\w*|про|о|об|что(?:-|\s)?то|что|где|такие|такая|такое|так|там|типа|вроде|как|со\s+словами|словами|слова|"
    r"в\s+конце|в\s+начале|в\s+финале|за\s+кадром|из\s+(?:этого\s+)?(?:фильм|кино|сериал)\w*))*\s*[:—–-]?\s*", re.I)
QUOTE_MARKS = re.compile(r'[«»„“”"]')
QUOTED = re.compile(r'«([^»]+)»|„([^“]+)“|“([^”]+)”|"([^"]+)"')
SUFFIX = re.compile(
    r"[\s,.;:!?—–-]*(?:(?:а\s+)?что\s+за\s+(?:фильм|кино|сериал)\w*|из\s+какого\s+(?:фильма|кино|сериала)|"
    r"в\s+каком\s+(?:фильме|кино|сериале)|как\s+называ\w+\s+(?:этот\s+)?(?:фильм|сериал)|откуда\s+(?:это|песня))"
    r"[^\n]*$", re.I)
PREFIX = re.compile(
    r"^(?:(?:не\s+помню|забыл[аи]?)\s+(?:как\s+называ\w+\s+)?(?:этот\s+)?(?:фильм|кино|сериал)?\w*\s*[,.]?\s*"
    r"(?:но\s+)?|что\s+за\s+(?:фильм|кино|сериал)\w*\s*[,.]?\s*(?:где|там)?\s*|"
    r"(?:в|из)\s+как(?:ом|ого)\s+(?:фильм|кино|сериал)\w*\s*|фильм\s+про\s+\w+\s*[,.—–-]+\s*)+", re.I)
TAIL = re.compile(
    r"\s*[,.;!?]\s*(?=(?:(?:но|а|и|только|причём|причем)\s+)?(?:не\s+(?:старше|новее|раньше|позже|ранее|позднее)|"
    r"до\s+\d|после\s+\d|с\s+\d|в\s+\d{4}|старше|новее|только|без|снят\w*|вышедш\w*|фильм\w*\s+(?:до|после|не)|"
    r"сериал\w*)\b)", re.I)
FRAME_NOISE = re.compile(
    r"\b(?:не\s+помню(?:\s+как\s+называ\w+)?|забыл[аи]?|но\s+там|там|что\s+за|в\s+каком|из\s+какого|"
    r"как\s+называ\w+|откуда)\b|" + SONG_CUE.pattern + r"|\b(?:звуч\w*|игра(?:ла|ло|ли|ет|ют|л)\b|слова\w*|строчк\w*)\b",
    re.I)
_FOLD = (("ться", "тся"), ("ъ", ""), ("ь", ""), ("о", "а"), ("е", "и"), ("ё", "и"))
_DOUBLE = re.compile(r"(.)\1+")


@dataclass(frozen=True)
class Song:
    id: str
    uid: str
    film: str
    year: int | None
    title: str
    aliases: tuple[str, ...]
    artist: str
    author: str | None
    scene: str | None
    popularity_rank: int
    sources: tuple[str, ...]
    verified: bool
    note: str | None
    bigrams: frozenset[str] = frozenset()
    trigrams: frozenset[str] = frozenset()
    n_tokens: int = 0
    names: tuple[tuple[str, ...], ...] = ()          # стемы названия и вариантов названия
    lyrics: tuple[str, ...] = ()                     # строки полного текста, только из data/song_lyrics
    words: tuple[tuple[str, str, int], ...] = ()     # (стем, поверхностная форма, номер строки)
    lyrics_source: str = ""                          # ссылка на источник текста из шапки .md

    @property
    def searchable(self) -> bool:
        return bool(self.n_tokens and self.bigrams) or bool(self.words)


@dataclass(frozen=True)
class SongMatch:
    song: Song
    kind: str               # "lyric" | "title"
    confidence: float
    quote: str              # слова пользователя, совпавшие с песней
    covered: int = 0        # совпавших слов цитаты
    content: int = 0        # из них значимых
    span: int = 0           # длина отрезка цитаты
    line: str = ""          # совпавшая строка (только при полном тексте)
    method: str = "hash"    # "hash" | "lyrics" | "title" | "vector"
    info: float = 0.0       # сумма редкости совпавших слов
    window: tuple[int, int] = (0, 0)  # номера слов окна в исходном тексте
    text: str = ""          # текст, в котором искали (выделенная цитата или весь запрос)

    def trace(self) -> dict:
        return {"song_id": self.song.id, "uid": self.song.uid, "kind": self.kind, "method": self.method,
                "confidence": round(self.confidence, 3), "covered": self.covered, "content": self.content,
                "span": self.span, "info": round(self.info, 3)}


@dataclass(frozen=True)
class SongQuery:
    fragment: str           # предполагаемая цитата
    rest: str               # текст вне цитаты (условия каталога)
    cue: bool               # есть явный признак песни


@dataclass
class SongSearch:
    query: SongQuery
    matches: list[SongMatch] = field(default_factory=list)
    status: str = "none"    # "match" — уверенно; "weak" — только как источник обычной выдачи; "none"
    candidates: list[dict] = field(default_factory=list)
    rest: str = ""          # текст вне найденного окна: условия каталога

    def trace(self) -> dict:
        return {"status": self.status, "fragment": self.query.fragment, "cue": self.query.cue, "rest": self.rest,
                "matches": [match.trace() for match in self.matches[:5]], "candidates": self.candidates[:5]}


@dataclass
class SongReason(Reason):
    song_id: str = ""
    song_title: str = ""
    artist: str = ""
    quote: str = ""
    matched_line: str = ""
    scene: str = ""
    verified: bool = True
    confidence: float = 0.0
    match_kind: str = "lyric"
    uid: str = ""
    lyrics_source: str = ""


def song_reason(match: SongMatch) -> SongReason:
    song = match.song
    head = f"Песня «{song.title}»" + (f" ({song.artist})" if song.artist else "")
    if match.kind == "title":
        what = "совпало название песни"
    elif match.line:
        what = f"совпала строка «{match.line}»"
    else:
        what = f"совпала ваша цитата «{match.quote}»"
    text = f"{head} — {what}"
    if song.scene:
        text += f"; звучит в фильме: {song.scene.rstrip('. ')}"
    text += "."
    if not song.verified:
        text += " Связь песни с фильмом пока не подтверждена источниками."
    return SongReason("song", text, f"song:{song.id}", song.sources[0] if song.sources else None,
                      song_id=song.id, song_title=song.title, artist=song.artist, quote=match.quote,
                      matched_line=match.line, scene=song.scene or "", verified=song.verified,
                      confidence=round(match.confidence, 3), match_kind=match.kind, uid=song.uid,
                      lyrics_source=song.lyrics_source if match.line else "")


# ------------------------------------------------------------------ нормализация
def _stems(text: str) -> list[str]:
    return songs_hash.normalize(text) if songs_hash is not None else text_normalize(text).split()


def _surface(word: str) -> str:
    return text_normalize(word).replace("-", "").replace("'", "")


def _fold(word: str) -> str:
    for old, new in _FOLD:
        word = word.replace(old, new)
    return _DOUBLE.sub(r"\1", word)


def _similar(first: tuple[str, str], second: tuple[str, str]) -> float:
    """1.0 — тот же стем, 0.75 — ослышка или опечатка, 0 — разные слова."""
    if first[0] == second[0]:
        return 1.0
    a, b = first[1], second[1]
    if len(a) >= 4 and len(b) >= 4:
        limit = 2 if min(len(a), len(b)) >= 8 else 1
        if bounded_osa_distance(a, b, limit) <= limit or (_fold(a) == _fold(b)):
            return 0.75
    return 0.0


def _words(text: str) -> list[tuple[str, str, int]]:
    """(стем, поверхностная форма, номер исходного слова) — та же нормализация, что у индекса."""
    out = []
    for index, word in enumerate(text.split()):
        for stem in _stems(word):
            out.append((stem, _surface(word), index))
    return out


def _content(surface: str) -> bool:
    return bool(surface) and surface not in STOPWORDS and not surface.isdigit()


# ------------------------------------------------------------------ рамка запроса
def split_song_query(query: str) -> SongQuery:
    """Выделяет предполагаемую цитату из разговорной рамки и хвост условий каталога."""
    text = " ".join(query.split())
    cue = bool(SONG_CUE.search(text))
    quoted = [(match, next(group for group in match.groups() if group is not None)) for match in QUOTED.finditer(text)]
    if quoted:
        match, fragment = max(quoted, key=lambda pair: len(pair[1]))
        outside = f"{text[:match.start()]} {text[match.end():]}"
        return SongQuery(fragment.strip(), _clean_rest(outside), cue)
    body, *tails = TAIL.split(text, maxsplit=1)
    tail = " ".join(tails)
    head = ""
    anchor = ANCHOR.search(body)
    while anchor and len(_stems(body[anchor.end():])) >= 1:
        head, body = head + body[:anchor.end()], body[anchor.end():]
        # «песня там пели: …» — несколько признаков подряд относятся к рамке.
        anchor = ANCHOR.match(body)
    body, suffix = _strip_suffix(body)
    prefix = PREFIX.match(body)
    if prefix and prefix.end() < len(body):
        head, body = head + " " + body[:prefix.end()], body[prefix.end():]
    fragment = body.strip(" ,.;:!?—–-\"'")
    return SongQuery(fragment, _clean_rest(" ".join((head, suffix, tail))), cue)


def _strip_suffix(text: str) -> tuple[str, str]:
    match = SUFFIX.search(text)
    if match and match.start() > 0:
        return text[:match.start()], text[match.start():]
    return text, ""


def _clean_rest(text: str) -> str:
    text = FRAME_NOISE.sub(" ", text)
    return " ".join(text.split()).strip(" ,.;:!?—–-")


# ------------------------------------------------------------------ индекс
class SongIndex:
    """Песни из фильмов каталога. Только чтение после загрузки, безопасен для потоков."""

    def __init__(self, songs: Iterable[Song] = (), *, status: str = "empty", path: Path | None = None,
                 skipped: list[tuple[str, str]] | None = None, version: str | None = None,
                 vectors: "SongVectors | None" = None, rarity: dict[str, float] | None = None):
        self.songs = list(songs)
        self.vectors = vectors
        self.rarity = rarity or {}
        self.status = status
        self.path = path
        self.skipped = skipped or []
        self.version = version

    def __bool__(self) -> bool:
        return bool(self.songs)

    @classmethod
    def load(cls, path: Path | str | None = None, items: Iterable | None = None, *,
             lyrics_dir: Path | str | None = None, vectors_path: Path | str | None = None) -> "SongIndex":
        path = Path(path or os.environ.get(PATH_ENV) or DEFAULT_PATH)
        lyrics = Path(lyrics_dir or os.environ.get(LYRICS_ENV) or DEFAULT_LYRICS_DIR)
        if not path.is_file():
            return cls(status="missing", path=path)
        catalogue = {item.uid: item for item in items} if items is not None else None
        algo = getattr(songs_hash, "HASH_ALGO", None)
        songs, skipped, seen = [], [], set()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            LOG.warning("Could not read song index %s", path, exc_info=True)
            return cls(status="unavailable", path=path)
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                song_id, uid, title = row["id"], row["uid"], row["title"]
                if not (isinstance(song_id, str) and SAFE_ID.fullmatch(song_id) and isinstance(uid, str)
                        and isinstance(title, str) and title.strip()):
                    raise ValueError("bad id, uid or title")
            except (ValueError, KeyError, TypeError):
                skipped.append((f"line:{number}", "invalid_row"))
                continue
            if song_id in seen:
                skipped.append((song_id, "duplicate_id"))
                continue
            item = catalogue.get(uid) if catalogue is not None else None
            if catalogue is not None and item is None:
                skipped.append((song_id, "uid_not_in_catalog"))
                continue
            year = row.get("year")
            if item is not None and isinstance(year, int) and item.year_from and abs(item.year_from - year) > 1:
                skipped.append((song_id, "year_mismatch"))
                continue
            seen.add(song_id)
            bigrams = trigrams = frozenset()
            n_tokens = 0
            if row.get("hash_algo") == algo and algo is not None:
                bigrams = frozenset(row.get("bigrams") or ())
                trigrams = frozenset(row.get("trigrams") or ())
                n_tokens = int(row.get("n_tokens") or 0)
            elif row.get("bigrams"):
                skipped.append((song_id, "hash_algo_mismatch"))
            text_lines, words, lyrics_source = _read_lyrics(lyrics, song_id)
            if words and not n_tokens and songs_hash is not None:
                # Полный текст пользователя заменяет пустой хэш-индекс той же нормализацией.
                bigrams, trigrams = map(frozenset, songs_hash.shingles([stem for stem, _, _ in words]))
                n_tokens = len(words)
            aliases = tuple(str(alias) for alias in row.get("aliases") or () if str(alias).strip())
            names = tuple(dict.fromkeys(tuple(_stems(name)) for name in (title, *aliases) if _stems(name)))
            songs.append(Song(
                song_id, uid, str(row.get("film") or (item.title if item else "")), year if isinstance(year, int) else None,
                title.strip(), aliases, str(row.get("artist") or ""), row.get("author"), row.get("scene"),
                int(row.get("popularity_rank") or 999), tuple(str(url) for url in row.get("sources") or ()),
                bool(row.get("verified")), row.get("note"), bigrams, trigrams, n_tokens, names, text_lines, words,
                lyrics_source))
        for song_id, reason in skipped:
            LOG.info("Song %s skipped: %s", song_id, reason)
        version = f"{algo or 'titles-only'}:{len(songs)}"
        vectors = SongVectors.load(vectors_path, {song.id for song in songs}) if songs else None
        if vectors is not None:
            version += f"+vectors:{vectors.version}"
        rarity = _catalogue_rarity(items) if songs and items is not None else {}
        return cls(songs, status="ok" if songs else "empty", path=path, skipped=skipped, version=version,
                   vectors=vectors, rarity=rarity)

    def health(self) -> dict:
        return {"status": self.status, "songs": len(self.songs),
                "with_lyrics_index": sum(1 for song in self.songs if song.searchable),
                "with_full_text": sum(1 for song in self.songs if song.words), "skipped": len(self.skipped),
                "vectors": len(self.vectors.song_ids) if self.vectors is not None else 0,
                "version": self.version}

    # -------------------------------------------------------------- поиск
    def search(self, query: str, *, cue: bool | None = None, encoder=None) -> SongSearch:
        """Ищет песню в запросе: в выделенной цитате и в окне максимального покрытия всего запроса.

        encoder — объект с `encode_query(text)` (BgeIndex сервера); без него слой векторов не используется."""
        parsed = split_song_query(query)
        if cue is not None:
            parsed = SongQuery(parsed.fragment, parsed.rest, cue or parsed.cue)
        result = SongSearch(parsed, rest=parsed.rest)
        if not self.songs or not parsed.fragment:
            return result
        # Рамку отделяет само покрытие: окно ищется и во всём запросе, не только в выделенной правилами цитате.
        flat = " ".join(QUOTE_MARKS.sub(" ", query).split())
        texts = [(parsed.fragment, _words(parsed.fragment))]
        if normalize_text(flat) != normalize_text(parsed.fragment):
            texts.append((flat, _words(flat)))
        words = texts[0][1]
        if not words:
            return result
        accepted, weak = [], []
        for song in self.songs:
            best = self._title_match(song, parsed, words)
            for text, text_words in texts:
                for match in (self._lyric_match(song, text_words, text), self._full_text_match(song, text_words, text)):
                    if match is None:
                        continue
                    # Полный текст при равной уверенности предпочтительнее: он показывает совпавшую строку.
                    if best is None or _rank(match, parsed.cue) > _rank(best, parsed.cue) or (
                            _rank(match, parsed.cue) == _rank(best, parsed.cue) and match.method == "lyrics"
                            and best.method != "title" and match.confidence >= best.confidence):
                        best = match
            if best is None:
                continue
            verdict = _verdict(best, parsed.cue)
            result.candidates.append({**best.trace(), "verdict": verdict})
            if verdict == "accept":
                accepted.append(best)
            elif verdict == "weak":
                weak.append(best)
        if not accepted and encoder is not None and self.vectors is not None:
            hashed = {candidate["song_id"]: candidate for candidate in result.candidates}
            if (len(words) >= VECTOR_MIN_WORDS
                    and (parsed.cue or any(candidate["covered"] >= 2 for candidate in hashed.values()))):
                match = self._vector_match(parsed, words, encoder, hashed, result)
                if match is not None:
                    accepted.append(match)
        order = lambda match: (-match.confidence, match.song.popularity_rank, match.song.id)  # noqa: E731
        if accepted:
            accepted.sort(key=order)
            top = accepted[0].confidence
            # Близкие по силе совпадения разных песен остаются, слабые на фоне явного — нет.
            result.matches = [match for match in accepted if match.confidence >= top - 0.25]
            result.status = "match"
        elif weak:
            result.matches = sorted(weak, key=order)
            result.status = "weak"
        top = result.matches[0] if result.matches else None
        if top is not None and top.kind == "lyric" and top.text:
            # Всё вне окна совпадения — рамка вопроса и условия каталога.
            first, last = top.window
            outside = " ".join(top.text.split()[:first] + top.text.split()[last + 1:])
            result.rest = _clean_rest(outside if top.text == flat else f"{parsed.rest} {outside}")
        return result

    def _vector_match(self, parsed: SongQuery, words, encoder, hashed: dict, result: SongSearch) -> SongMatch | None:
        """Смысловая близость цитаты к строкам песен (перефраз, ослышки), объединённая с хэш-оценкой."""
        try:
            vector = encoder.encode_query(parsed.fragment)
        except (AttributeError, OSError, RuntimeError, ValueError):
            LOG.warning("BGE encoding unavailable for songs", exc_info=True)
            return None
        scores = self.vectors.scores(vector)
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda pair: -pair[1])
        (song_id, similarity), second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
        song = next((song for song in self.songs if song.id == song_id), None)
        prior = hashed.get(song_id, {})
        hash_confidence = float(prior.get("confidence", 0.0))
        vector_score = max(0.0, min(1.0, (similarity - VECTOR_FLOOR) / (1 - VECTOR_FLOOR)))
        confidence = max(hash_confidence, 0.6 * vector_score + 0.4 * hash_confidence)
        minimum = VECTOR_CUE_MIN if parsed.cue else VECTOR_MIN
        verdict = ("accept" if song is not None and similarity >= minimum and similarity - second >= VECTOR_MARGIN
                   and confidence >= VECTOR_CONFIDENCE else "reject")
        result.candidates.append({"song_id": song_id, "method": "vector", "similarity": round(similarity, 4),
                                  "margin": round(similarity - second, 4), "confidence": round(confidence, 3),
                                  "verdict": verdict})
        if verdict != "accept":
            return None
        return SongMatch(song, "lyric", confidence, parsed.fragment.strip(" ,.;:!?—–-"),
                         covered=int(prior.get("covered", 0)), span=len(words), method="vector")

    @staticmethod
    def _title_match(song: Song, parsed: SongQuery, words) -> SongMatch | None:
        stems = [stem for stem, _, _ in words]
        for name in song.names:
            if len(name) > len(stems):
                continue
            starts = [i for i in range(len(stems) - len(name) + 1) if tuple(stems[i:i + len(name)]) == name]
            if not starts:
                continue
            whole = len(name) == len(stems)
            at_start = starts[0] == 0
            if not parsed.cue and (len(name) < 2 or not at_start or len(name) / len(stems) < 0.25):
                continue
            if parsed.cue and len(name) == 1 and not whole:
                continue
            confidence = 0.9 if whole else (0.75 if parsed.cue else 0.65)
            first = words[starts[0]][2]
            last = words[starts[0] + len(name) - 1][2]
            quote = " ".join(parsed.fragment.split()[first:last + 1]).strip(" ,.;:!?—–-")
            return SongMatch(song, "title", confidence, quote, covered=len(name), span=len(name), method="title")
        return None

    def _lyric_match(self, song: Song, words, fragment: str) -> SongMatch | None:
        if songs_hash is None or not (song.n_tokens and song.bigrams) or len(words) < 2:
            return None
        stems = [stem for stem, _, _ in words]
        bigram_hits = [songs_hash.hash_shingle(" ".join(stems[i:i + 2])) in song.bigrams for i in range(len(stems) - 1)]
        trigram_hits = [songs_hash.hash_shingle(" ".join(stems[i:i + 3])) in song.trigrams for i in range(len(stems) - 2)]
        best = None
        runs = _runs(bigram_hits)
        if len(runs) > 1:
            # Несколько отрезков одной песни (например, «где то» против «где-то») складываются.
            covered = {i for pos, hit in enumerate(bigram_hits) if hit for i in (pos, pos + 1)}
            best = _scored(self.rarity, song, words, fragment, covered, min(covered), max(covered), sum(trigram_hits), "hash")
        for start, end in runs:
            covered = {i for pos in range(start, end + 1) if bigram_hits[pos] for i in (pos, pos + 1)}
            span = end - start + 2
            triples = sum(trigram_hits[pos] for pos in range(start, end))
            candidate = _scored(self.rarity, song, words, fragment, covered, start, start + span - 1, triples, "hash")
            if best is None or (candidate.covered, candidate.confidence) > (best.covered, best.confidence):
                best = candidate
        return best

    def _full_text_match(self, song: Song, words, fragment: str) -> SongMatch | None:
        """Локальное выравнивание цитаты по полному тексту: допускает ослышки, пропуски и лишние слова."""
        if not song.words or len(words) < 2:
            return None
        query = [(stem, surface) for stem, surface, _ in words]
        target = [(stem, surface) for stem, surface, _ in song.words]
        rows, cols = len(query) + 1, len(target) + 1
        score = [[0.0] * cols for _ in range(rows)]
        back: dict[tuple[int, int], tuple[int, int, bool]] = {}
        best, best_at = 0.0, (0, 0)
        for i in range(1, rows):
            for j in range(1, cols):
                similarity = _similar(query[i - 1], target[j - 1])
                options = [(0.0, None)]
                if similarity:
                    options.append((score[i - 1][j - 1] + 2 * similarity, (i - 1, j - 1, True)))
                else:
                    options.append((score[i - 1][j - 1] - 1.0, (i - 1, j - 1, False)))
                options.append((score[i - 1][j] - 1.0, (i - 1, j, False)))
                options.append((score[i][j - 1] - 0.75, (i, j - 1, False)))
                value, step = max(options, key=lambda option: option[0])
                score[i][j] = value
                if step is not None and value > 0:
                    back[i, j] = step
                if value > best:
                    best, best_at = value, (i, j)
        if best <= 0:
            return None
        covered, matched_lines = set(), set()
        i, j = best_at
        exact_run = longest = 0
        while (i, j) in back and score[i][j] > 0:
            pi, pj, matched = back[i, j]
            if matched and (pi, pj) == (i - 1, j - 1):
                covered.add(i - 1)
                matched_lines.add(song.words[j - 1][2])
                exact_run = exact_run + 1 if query[i - 1][0] == target[j - 1][0] else 0
                longest = max(longest, exact_run)
            else:
                exact_run = 0
            i, j = pi, pj
        if len(covered) < 2:
            return None
        match = _scored(self.rarity, song, words, fragment, covered, min(covered), max(covered), max(0, longest - 2), "lyrics")
        lines = sorted(matched_lines)
        shown = " / ".join(song.lyrics[n].strip() for n in lines[:2] if 0 <= n < len(song.lyrics))
        return replace(match, line=shown, method="lyrics")


class SongVectors:
    """Эмбеддинги строк и пар строк песен BGE-M3 (`film_songs.vectors.npz`), без текста строк."""

    def __init__(self, song_ids, vectors, version: str = ""):
        import numpy as np

        self.song_ids = np.asarray(song_ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.version = version

    @classmethod
    def load(cls, path: Path | str | None, known: set[str]) -> "SongVectors | None":
        path = Path(path or os.environ.get(VECTORS_ENV) or DEFAULT_VECTORS)
        if not path.is_file():
            return None
        try:
            import numpy as np

            with np.load(path, allow_pickle=False) as data:
                ids = np.asarray(data["song_ids"]).astype(str)
                vectors = np.asarray(data["vectors"], dtype=np.float32)
                model = str(data["model"]) if "model" in data.files else ""
                algo = str(data["hash_algo"]) if "hash_algo" in data.files else ""
        except (OSError, KeyError, ValueError):
            LOG.warning("Could not load song vectors %s", path, exc_info=True)
            return None
        if (vectors.ndim != 2 or vectors.shape[1] != VECTOR_DIM or len(ids) != len(vectors)
                or not np.isfinite(vectors).all()):
            LOG.warning("Song vectors %s have an unexpected shape %s", path, vectors.shape)
            return None
        keep = np.isin(ids, sorted(known))
        if not keep.any():
            return None
        norms = np.linalg.norm(vectors[keep], axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return cls(ids[keep], vectors[keep] / norms, ":".join(filter(None, (model, algo))) or "unversioned")

    def scores(self, vector) -> dict[str, float]:
        """Лучший косинус по каждой песне."""
        import numpy as np

        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.shape != (VECTOR_DIM,) or not np.isfinite(query).all():
            return {}
        norm = float(np.linalg.norm(query))
        if not norm:
            return {}
        sims = self.vectors @ (query / norm)
        best: dict[str, float] = {}
        for song_id, value in zip(self.song_ids.tolist(), sims.tolist()):
            if value > best.get(song_id, -1.0):
                best[song_id] = value
        return best


def _runs(hits: list[bool]) -> list[tuple[int, int]]:
    """Отрезки совпавших биграмм, внутри которых не больше MAX_GAP пропусков подряд."""
    runs, start, last = [], None, None
    for pos, hit in enumerate(hits):
        if not hit:
            continue
        if start is None or pos - last - 1 > MAX_GAP:
            if start is not None:
                runs.append((start, last))
            start = pos
        last = pos
    if start is not None:
        runs.append((start, last))
    return runs


def _scored(rarity: dict[str, float], song: Song, words, fragment: str, covered: set[int], first: int, last: int,
            bonus: int, method: str) -> SongMatch:
    span = last - first + 1
    content = sum(1 for i in covered if _content(words[i][1]))
    coverage = len(covered) / span if span else 0.0
    confidence = coverage * min(1.0, (len(covered) + bonus) / STRENGTH_SCALE)
    info = sum(_rarity(rarity, *words[i][:2]) for i in covered)
    window = (words[first][2], words[last][2])
    quote = " ".join(fragment.split()[window[0]:window[1] + 1]).strip(" ,.;:!?—–-")
    return SongMatch(song, "lyric", confidence, quote, len(covered), content, span, method=method, info=info,
                     window=window, text=fragment)


def _rarity(rarity: dict[str, float], stem: str, surface: str) -> float:
    if not _content(surface):
        return STOP_RARITY
    return rarity.get(stem, 1.0) if rarity else DEFAULT_RARITY


def _catalogue_rarity(items) -> dict[str, float]:
    """Нормированный IDF стемов по названиям и описаниям каталога: 1 — слова нет в каталоге, ~0,3 — частое слово."""
    from collections import Counter

    documents = Counter()
    count = 0
    for item in items:
        count += 1
        documents.update({stem for word in f"{item.title} {item.synopsis}".split() for stem in _stems(word)})
    scale = math.log(count + 1) or 1.0
    return {stem: math.log((count + 1) / (df + 1)) / scale for stem, df in documents.items()}


def _rank(match: SongMatch, cue: bool) -> tuple[int, float, int]:
    return ({"accept": 2, "weak": 1}.get(_verdict(match, cue), 0), match.confidence, match.covered)


def _verdict(match: SongMatch, cue: bool) -> str:
    """accept — уверенное совпадение; weak — песня только дополняет обычную выдачу; reject — не песня."""
    if match.kind == "title":
        return "accept"
    if match.method == "vector":
        return "accept"
    coverage = match.covered / match.span if match.span else 0.0
    if coverage < MIN_SPAN_COVERAGE or match.covered < 2:
        return "reject"
    if cue:
        strong = match.covered >= CUE_TOKENS and match.info >= CUE_INFO and match.confidence >= CUE_CONFIDENCE
    else:
        strong = (match.confidence >= STRONG_CONFIDENCE and match.info >= STRONG_INFO
                  and (match.covered >= STRONG_TOKENS or (match.covered >= RARE_TOKENS and match.info >= RARE_INFO)))
    if strong:
        return "accept"
    return "weak" if match.covered >= 3 and match.info >= WEAK_INFO and match.content >= 1 else "reject"


def _read_lyrics(directory: Path, song_id: str) -> tuple[tuple[str, ...], tuple[tuple[str, str, int], ...], str]:
    """Полный текст из `<id>.md` (служебная шапка до строки `---` отрезается) или `<id>.txt`.

    Возвращает строки текста, слова с номерами строк и ссылку из строки «Источник:» шапки."""
    for suffix in (".md", ".txt"):
        path = directory / f"{song_id}{suffix}"
        if path.is_file():
            break
    else:
        return (), (), ""
    try:
        raw = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        LOG.warning("Could not read lyrics for %s", song_id, exc_info=True)
        return (), (), ""
    source = ""
    if suffix == ".md":
        divider = next((i for i, line in enumerate(raw) if line.strip() == "---"), None)
        header, raw = (raw[:divider], raw[divider + 1:]) if divider is not None else ([], raw)
        for line in header:
            key, _, value = line.partition(":")
            if key.strip().lower() == "источник" and value.strip().startswith(("https://", "http://")):
                source = value.strip()
    lines = tuple(line.strip() for line in raw if line.strip() and not line.lstrip().startswith("#"))
    words = []
    for number, line in enumerate(lines):
        for word in line.split():
            for stem in _stems(word):
                words.append((stem, _surface(word), number))
    return lines, tuple(words), source
