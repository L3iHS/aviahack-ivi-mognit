"""Поиск фильма по цитате из песни, которая в нём звучит (T-0048).

Индекс `data/film_songs.jsonl` хранит метаданные песни (название, исполнитель, сцена, источники) и хэши
2- и 3-грамм стемов текста (`songs_hash`). Читаемого текста в индексе нет, поэтому карточка показывает
цитату пользователя, название, исполнителя и сцену. Если пользователь сам положил тексты в
`data/song_lyrics/<id>.txt`, поиск дополнительно выравнивает цитату по полному тексту (нечёткое
сравнение слов) и показывает совпавшую строку.

Нет файла индекса или модуля хэшей — штатный режим «песен нет»: `SongIndex.status` объясняет причину,
поиск возвращает пустой результат.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .text import STOPWORDS, bounded_osa_distance, normalize as text_normalize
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
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,120}")

# Пороги подобраны на тестовых формулировках (tests/test_songs.py), см. docs/ARCHITECTURE.md#поиск-по-песням.
STRONG_TOKENS = 4          # без слова «песня» нужно не меньше 4 совпавших слов подряд (с допуском ослышки)
CUE_TOKENS = 3             # с явным признаком песни достаточно трёх
MIN_CONTENT = 2            # из них значимых (не служебных) слов
CUE_MIN_CONTENT = 1
MIN_SPAN_COVERAGE = 0.6    # доля совпавших слов внутри найденного отрезка цитаты
MIN_FRAGMENT_COVERAGE = 0.6  # без признака песни отрезок должен занимать большую часть цитаты
STRONG_CONFIDENCE = 0.55
CUE_CONFIDENCE = 0.4
STRENGTH_SCALE = 7.0
MAX_GAP = 2                # пропущенных биграмм подряд внутри отрезка (одно ослышанное слово рвёт две)

SONG_CUE = re.compile(
    r"\b(?:песн\w*|пес[её]н\w*|песенк\w*|пел(?:ось|ась|и|а)?|спел\w*|поют|по[её]т(?:ся)?|распева\w*|"
    r"напева\w*|припев\w*|куплет\w*|саундтрек\w*|трек\w*|композици\w*)\b", re.I)
# Начало цитаты после разговорной рамки: «там пелось …», «играла песня …», «песня про …».
ANCHOR = re.compile(
    r"\b(?:песн\w*|песенк\w*|пел(?:ось|ась|и|а)?|спел\w*|поют|по[её]т(?:ся)?|звуч\w*|игра(?:ла|л|ет|ли)|"
    r"припев\w*|строчк\w*|строк\w*)"
    r"(?:\s+(?:песн\w*|про|о|об|что(?:-|\s)?то|что|где|такие|такая|такое|так|там|типа|вроде|как|со\s+словами|словами|слова|"
    r"в\s+конце|в\s+начале|в\s+финале|за\s+кадром|из\s+(?:этого\s+)?(?:фильм|кино|сериал)\w*))*\s*[:—–-]?\s*", re.I)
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
    r"как\s+называ\w+|откуда)\b|" + SONG_CUE.pattern + r"|\b(?:звуч\w*|игра(?:ла|л|ет|ли)|слова\w*|строчк\w*)\b",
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
    method: str = "hash"    # "hash" | "lyrics" | "title"

    def trace(self) -> dict:
        return {"song_id": self.song.id, "uid": self.song.uid, "kind": self.kind, "method": self.method,
                "confidence": round(self.confidence, 3), "covered": self.covered, "content": self.content,
                "span": self.span}


@dataclass(frozen=True)
class SongQuery:
    fragment: str           # предполагаемая цитата
    rest: str               # текст вне цитаты (условия каталога)
    cue: bool               # есть явный признак песни


@dataclass
class SongSearch:
    query: SongQuery
    matches: list[SongMatch] = field(default_factory=list)
    status: str = "none"    # "match" | "ambiguous" | "none"
    candidates: list[dict] = field(default_factory=list)

    def trace(self) -> dict:
        return {"status": self.status, "fragment": self.query.fragment, "cue": self.query.cue,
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
                      confidence=round(match.confidence, 3), match_kind=match.kind, uid=song.uid)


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
    if anchor and len(_stems(body[anchor.end():])) >= 1:
        head, body = body[:anchor.end()], body[anchor.end():]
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
                 skipped: list[tuple[str, str]] | None = None, version: str | None = None):
        self.songs = list(songs)
        self.status = status
        self.path = path
        self.skipped = skipped or []
        self.version = version

    def __bool__(self) -> bool:
        return bool(self.songs)

    @classmethod
    def load(cls, path: Path | str | None = None, items: Iterable | None = None, *,
             lyrics_dir: Path | str | None = None) -> "SongIndex":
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
            text_lines, words = _read_lyrics(lyrics, song_id)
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
                bool(row.get("verified")), row.get("note"), bigrams, trigrams, n_tokens, names, text_lines, words))
        for song_id, reason in skipped:
            LOG.info("Song %s skipped: %s", song_id, reason)
        version = f"{algo or 'titles-only'}:{len(songs)}"
        return cls(songs, status="ok" if songs else "empty", path=path, skipped=skipped, version=version)

    def health(self) -> dict:
        return {"status": self.status, "songs": len(self.songs),
                "with_lyrics_index": sum(1 for song in self.songs if song.searchable),
                "with_full_text": sum(1 for song in self.songs if song.words), "skipped": len(self.skipped),
                "version": self.version}

    # -------------------------------------------------------------- поиск
    def search(self, query: str, *, cue: bool | None = None) -> SongSearch:
        parsed = split_song_query(query)
        if cue is not None:
            parsed = SongQuery(parsed.fragment, parsed.rest, cue or parsed.cue)
        result = SongSearch(parsed)
        if not self.songs or not parsed.fragment:
            return result
        words = _words(parsed.fragment)
        if not words:
            return result
        accepted, weak = [], []
        for song in self.songs:
            best = self._title_match(song, parsed, words)
            for match in (self._lyric_match(song, words, parsed.fragment),
                          self._full_text_match(song, words, parsed.fragment)):
                # Полный текст при равной уверенности предпочтительнее: он показывает совпавшую строку.
                if match is not None and (best is None or match.confidence >= best.confidence
                                          and (match.method == "lyrics" or match.confidence > best.confidence)):
                    best = match
            if best is None:
                continue
            verdict = _verdict(best, parsed.cue, len(words))
            result.candidates.append({**best.trace(), "verdict": verdict})
            if verdict == "accept":
                accepted.append(best)
            elif verdict == "weak":
                weak.append(best)
        accepted.sort(key=lambda match: (-match.confidence, match.song.popularity_rank, match.song.id))
        if accepted:
            top = accepted[0].confidence
            # Близкие по силе совпадения разных песен остаются, слабые на фоне явного — нет.
            result.matches = [match for match in accepted if match.confidence >= top - 0.25]
            result.status = "match"
        elif weak and parsed.cue:
            result.status = "ambiguous"
            result.matches = sorted(weak, key=lambda match: (-match.confidence, match.song.popularity_rank))
        return result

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

    @staticmethod
    def _lyric_match(song: Song, words, fragment: str) -> SongMatch | None:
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
            best = _scored(song, words, fragment, covered, min(covered), max(covered), sum(trigram_hits), "hash")
        for start, end in runs:
            covered = {i for pos in range(start, end + 1) if bigram_hits[pos] for i in (pos, pos + 1)}
            span = end - start + 2
            triples = sum(trigram_hits[pos] for pos in range(start, end))
            candidate = _scored(song, words, fragment, covered, start, start + span - 1, triples, "hash")
            if best is None or (candidate.covered, candidate.confidence) > (best.covered, best.confidence):
                best = candidate
        return best

    @staticmethod
    def _full_text_match(song: Song, words, fragment: str) -> SongMatch | None:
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
        match = _scored(song, words, fragment, covered, min(covered), max(covered), max(0, longest - 2), "lyrics")
        lines = sorted(matched_lines)
        shown = " / ".join(song.lyrics[n].strip() for n in lines[:2] if 0 <= n < len(song.lyrics))
        return SongMatch(song, match.kind, match.confidence, match.quote, match.covered, match.content,
                         match.span, shown, "lyrics")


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


def _scored(song: Song, words, fragment: str, covered: set[int], first: int, last: int, bonus: int,
            method: str) -> SongMatch:
    span = last - first + 1
    content = sum(1 for i in covered if _content(words[i][1]))
    coverage = len(covered) / span if span else 0.0
    confidence = coverage * min(1.0, (len(covered) + bonus) / STRENGTH_SCALE)
    quote = " ".join(fragment.split()[words[first][2]:words[last][2] + 1]).strip(" ,.;:!?—–-")
    return SongMatch(song, "lyric", confidence, quote, len(covered), content, span, method=method)


def _verdict(match: SongMatch, cue: bool, n_words: int) -> str:
    if match.kind == "title":
        return "accept"
    strong = (match.covered >= STRONG_TOKENS and match.content >= MIN_CONTENT
              and match.span and match.covered / match.span >= MIN_SPAN_COVERAGE
              and match.confidence >= STRONG_CONFIDENCE and match.span / n_words >= MIN_FRAGMENT_COVERAGE)
    if strong:
        return "accept"
    if cue and (match.covered >= CUE_TOKENS and match.content >= CUE_MIN_CONTENT
                and match.covered / match.span >= MIN_SPAN_COVERAGE and match.confidence >= CUE_CONFIDENCE):
        return "accept"
    # Короткая цитата целиком из двух-трёх слов: просим вспомнить ещё слова, а не угадываем.
    if cue and match.covered >= 2 and match.content >= 1 and match.covered == n_words:
        return "weak"
    return "reject"


def _read_lyrics(directory: Path, song_id: str) -> tuple[tuple[str, ...], tuple[tuple[str, str, int], ...]]:
    path = directory / f"{song_id}.txt"
    if not path.is_file():
        return (), ()
    try:
        lines = tuple(line for line in path.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        LOG.warning("Could not read lyrics for %s", song_id, exc_info=True)
        return (), ()
    words = []
    for number, line in enumerate(lines):
        for word in line.split():
            for stem in _stems(word):
                words.append((stem, _surface(word), number))
    return lines, tuple(words)
