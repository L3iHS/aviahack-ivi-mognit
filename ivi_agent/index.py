"""Поисковый индекс каталога: дешёвые фильтры по полям + дорогой смысловой поиск.

Математика и выбор гиперпараметров описаны в docs/SEARCH.md. Кратко:

* ``filter(c)`` — булевы маски по жанрам/меткам/категориям/стране/виду + векторные сравнения
  по годам/возрасту/рейтингу (numpy, ~0.1 мс). Год сериала: пересечение отрезка
  [year_from, year_to] с запрошенным [year_min, year_max].
* ``semantic(plan, cand)`` — BM25F по полям (название, сюжет, жанры/метки, extras обогащения)
  на стемах + расширение запроса лексиконом + биграммы + исправление опечаток символьными
  3-граммами + LSA (randomized truncated SVD по TF-IDF) + совпадение понятий лексикона/обогащения
  + похожесть на название; отрицания исключают позиции; покрытие обязательных понятий запроса
  даёт абсолютную меру «запрос действительно про это».

Модуль детерминирован (фиксированный seed SVD, стабильные сортировки). Только stdlib + numpy.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Optional

import numpy as np

from . import lexicon
from .text import STOPWORDS, char_ngrams, normalize, stem_word
from .text import tokens as _tokens
from .data import normalize_country
from .rating_prior import rating_percentiles
from .types import Constraints, Item, QueryPlan

# ---------------------------------------------------------------- настройки


@dataclass
class IndexConfig:
    """Параметры построения индекса (меняются только с перестроением)."""
    # BM25F: вес поля и нормализация длины (b) по полю
    field_weights: dict[str, float] = field(default_factory=lambda: {
        "title": 2.0, "synopsis": 1.0, "labels": 0.8, "extra": 0.7})
    field_b: dict[str, float] = field(default_factory=lambda: {
        "title": 0.3, "synopsis": 0.75, "labels": 0.0, "extra": 0.75})
    k1: float = 1.2
    # LSA
    lsa_dim: int = 128
    lsa_min_df: int = 2
    lsa_max_df_ratio: float = 0.25
    lsa_power_iters: int = 4
    lsa_oversample: int = 24
    seed: int = 20261204


@dataclass
class SemanticConfig:
    """Параметры смыслового запроса (меняются без перестроения; тюнятся через RankConfig)."""
    # линейное слияние абсолютных компонент (все в [0, ~1])
    w_bm25: float = 0.26
    w_exact: float = 0.08
    w_bigram: float = 0.06
    w_lsa: float = 0.10
    w_concept: float = 0.20
    w_title: float = 0.10
    w_coverage: float = 0.20
    # расширение запроса и опечатки
    expansion_factor: float = 1.0        # множитель к весам lexicon.expand_query (0.6 * weight)
    prefix_expand_min_len: int = 5       # стем расширения длиной >= N добавляет словарные стемы с этим префиксом
    prefix_expand_max: int = 12          # не больше N словарных стемов на один префикс
    fuzzy_min_dice: float = 0.3          # префильтр кандидатов-исправлений по Дайсу символьных 3-грамм
    fuzzy_weight: float = 0.85           # вес исправленного слова относительно исходного
    backoff_min_len: int = 4             # усечённый стем (зомбак -> зомб) не короче N
    backoff_max_cut: int = 2             # и короче исходного не более чем на N букв
    # покрытие
    soft_group_weight: float = 0.0       # вклад «мягких» групп (настроение) в coverage
    soft_bm25_weight: float = 0.3        # вклад мягкой группы в BM25 относительно обязательной
    soft_concept_weight: float = 0.25    # вклад мягкого понятия в concept-компоненту
    genre_concept_credit: float = 0.5    # понятие подтверждено только жанром каталога, не текстом
    generic_df_ratio: float = 0.02       # слово без понятия с df > ratio*N — «мягкое», если в запросе есть понятия
    title_full_match: float = 0.72       # похожесть на название, при которой запрос считается покрытым
    # отрицания
    not_mode: str = "exclude"            # "exclude" | "penalty"
    not_penalty: float = 0.5


# понятия «настроения»/формата: удовлетворяются мягко и не обязательны для покрытия
SOFT_CONCEPTS: frozenset[str] = frozenset({
    "horror_mood", "thriller_mood", "mystery_mood", "comedy_mood", "black_comedy", "relaxing",
    "feelgood", "tearjerker", "dark_mood", "dynamic_action", "romantic_mood", "family_viewing",
    "manly", "christmas_mood",
})

# понятие лексикона -> канонические жанры каталога, которые его подтверждают
CONCEPT_GENRES: dict[str, tuple[str, ...]] = {
    "comedy_mood": ("Комедии",), "black_comedy": ("Комедии",), "horror_mood": ("Ужасы",),
    "thriller_mood": ("Триллеры",), "romantic_mood": ("Мелодрамы",), "love": ("Мелодрамы",),
    "detective": ("Детективы",), "lawbreakers": ("Криминал",), "war": ("Военные",),
    "historical": ("Исторические",), "biography": ("Биография",), "documentary": ("Документальные",),
    "sport": ("Спорт",), "western": ("Вестерн",), "fairytale": ("Сказки",), "mysticism": ("Мистические",),
    "disaster": ("Катастрофы",), "scifi": ("Фантастика",), "fantasy_magic": ("Фэнтези",),
    "animals": ("Про животных",), "travel": ("Путешествия",), "doctors": ("Медицинские",),
    "musicians": ("Музыкальные", "Мюзикл"), "family_viewing": ("Семейные",), "dynamic_action": ("Боевики",),
    "adventure": ("Приключения",), "true_story": ("Биография", "Тру-крайм"), "shows": ("Реальное ТВ", "Ток-шоу"),
}

# разговорный «шум» запроса, не входящий в text.STOPWORDS: не участвует ни в BM25, ни в покрытии
QUERY_NOISE: frozenset[str] = frozenset(stem_word(w) for w in """
че чё шо кинцо кинчик фильмец фильмик сериальчик сериальчики мультик мультики мульт мульты
годный годное годные крутой крутое крутые классный классное прикольный прикольное лучший лучшие
топ популярный популярные новый новые новое старый старые свежий свежие недавний какойнибудь
смотрибельное смотрибельный зацепить зацепило понравится советую посоветовать
герой героя герои героиня героини главный главная главные персонаж персонажи часть части
мелких мелким мелкоты малышей малышам
""".split())

# поля обогащения, индексируемые в BM25 (поле "extra"); остальные extras — служебные
EXTRA_INDEXED_FIELDS: tuple[str, ...] = ("mood", "audience", "decade", "era", "franchise_key")

# маркеры not_terms, исключающие по полю каталога, а не по тексту: "cat:Мультфильмы"
LABEL_NEG_PREFIXES: dict[str, str] = {"cat": "category", "genre": "genre", "tag": "tag"}
_LABEL_NEG_RU = {"category": "категория", "genre": "жанр", "tag": "метка"}

NEGATORS = frozenset({"без", "не", "кроме", "нет", "никаких", "никакой", "минус", "исключая"})
NEG_SCOPE_END = frozenset({"а", "но", "зато", "однако", "только", "лишь"})
NEG_TOPIC_RESTART = frozenset({"про", "о", "об", "где", "чтобы", "с"})
_FIELDS = ("title", "synopsis", "labels", "extra")
_FIELD_BIT = {f: 1 << i for i, f in enumerate(_FIELDS)}


def _split_hyphens(words: list[str]) -> list[str]:
    out: list[str] = []
    for w in words:
        if "-" in w:
            out.extend(p for p in w.split("-") if p)
        else:
            out.append(w)
    return out


def _words(s: str) -> list[str]:
    """Нормализованные слова без стоп-слов, дефисные составные разбиты на части."""
    return [w for w in _split_hyphens(_tokens(s)) if w not in STOPWORDS]


def _grams(word: str) -> set[str]:
    return set(char_ngrams(word, 3))


_MODIFIER_ENDINGS = (
    "ный", "ная", "ное", "ные", "ных", "ную", "ным", "ными", "ного", "ному",
    "ский", "ская", "ское", "ские", "ских", "скую", "ского", "цкий", "цкая", "цкие",
    "вший", "вшая", "вшее", "вшие", "вших", "ющий", "ющая", "ющее", "ющие", "ющих",
    "ащий", "ащая", "ащие", "ящий", "ящая", "ящие", "емый", "имый", "тый", "тая", "тое", "тые",
)


def _is_modifier(word: str) -> bool:
    """Грубый признак прилагательного/причастия по окончанию (без морфологического анализатора)."""
    return len(word) > 4 and word.endswith(_MODIFIER_ENDINGS)


_LOWER_WORD = re.compile(r"(?<![A-Za-zА-Яа-яЁё])[a-zа-яё][a-zа-яё]+")
_CAP_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*")


def _entities(raw: str) -> set[str]:
    """Слова с заглавной буквы не в начале запроса (или первое, если за ним тоже заглавное) —
    вероятные имена собственные. Возвращает нормализованные формы."""
    ws = _CAP_WORD.findall(raw or "")
    out: set[str] = set()
    for i, w in enumerate(ws):
        if not w[:1].isupper() or w.isupper() and len(w) <= 4:      # аббревиатуры (США, СССР) — не имена
            continue
        if i == 0 and not (len(ws) > 1 and ws[1][:1].isupper()):
            continue
        for part in normalize(w).split("-"):
            if part:
                out.add(part)
    return out


_UNSUP_NAME = re.compile(r"акт[её]р|режисс|\bимен|\bстуди", re.I)
_UNSUP_GAP = re.compile(r"длительн|сери[йия]|сезон|наград|рейтинг", re.I)


def unsupported_names(plan: QueryPlan) -> set[str]:
    """Слова имён/студий, которые парсер пометил как UNSUPPORTED: ищутся только буквально
    (без исправления опечаток и усечения: «пиксар» не должен стать «Твин Пикс»)."""
    out: set[str] = set()
    for r in list(getattr(plan, "unparsed", []) or []) + list(getattr(plan, "reasons", []) or []):
        r = str(r)
        if not r.startswith("UNSUPPORTED"):
            continue
        body = r.split(":", 1)[1].strip()
        if _UNSUP_GAP.search(body.split(" (")[0].split(" --")[0]) or not _UNSUP_NAME.search(body):
            continue
        m = re.search(r"«([^»]+)»", body)
        lab = m.group(1) if m else body.split(" (")[0].split(" --")[0]
        for w in normalize(lab).replace("-", " ").split():
            if len(w) > 2:
                out.add(w)
    return out


def _osa(a: str, b: str, limit: int) -> int:
    """Расстояние Дамерау–Левенштейна (optimal string alignment) с ранним выходом > limit."""
    la, lb = len(a), len(b)
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[lb]


# ---------------------------------------------------------------- результат запроса


@dataclass
class QueryGroup:
    """Одно понятие запроса: слово (с исправлениями/усечениями) или понятие лексикона."""
    label: str                      # что показать пользователю: слово запроса или имя понятия
    kind: str                       # "word" | "concept"
    hard: bool                      # обязательно для покрытия
    stems: tuple[str, ...] = ()     # стемы, засчитываемые как совпадение (точно, любое поле)
    concept: Optional[str] = None
    note: str = ""                  # «исправлено: космас -> космос» и т.п.
    terms: dict[str, float] = field(default_factory=dict)   # стем -> вес в запросе BM25/LSA
    orig: tuple[str, ...] = ()      # стемы слов самого запроса (для бонуса буквального совпадения)
    words: tuple[str, ...] = ()     # слова запроса, из которых построена группа
    entity: bool = False            # имя собственное (Гарри Поттер): засчитывается только буквально
    n_docs: int = -1                # сколько позиций всего каталога содержат группу (заполняет semantic)

    @property
    def display(self) -> str:
        """Как показать группу пользователю: словами запроса («профессию»), иначе меткой понятия."""
        if self.kind == "concept" and self.words and not self.entity:
            return " ".join(self.words)
        return self.label


@dataclass
class QueryAnalysis:
    text: str
    groups: list[QueryGroup]
    neg_groups: list[QueryGroup]
    weights: dict[str, float]               # объединённый взвешенный запрос (стем -> вес) для LSA/объяснений
    bigrams: list[str]
    corrections: dict[str, str]
    concepts: list[str]

    def hard_groups(self) -> list[QueryGroup]:
        return [g for g in self.groups if g.hard]


@dataclass
class SemanticResult:
    """Результат смыслового поиска по кандидатам, отсортированный по ``score`` (убыв.).

    Параллельные массивы длины n: ``idx`` (индексы в ``SearchIndex.items``), ``score``,
    ``coverage`` и компоненты ``parts[name]``. Позиции, исключённые отрицаниями, сюда не входят
    (их число — ``n_excluded``). ``matched(j)`` / ``score_parts(j)`` — объяснение j-й позиции.
    """
    idx: np.ndarray
    score: np.ndarray
    coverage: np.ndarray
    parts: dict[str, np.ndarray]
    query: QueryAnalysis
    n_scored: int
    n_excluded: int
    timings_ms: dict[str, float]
    _index: Any = field(repr=False, default=None)
    _sat: Optional[np.ndarray] = field(repr=False, default=None)   # (n, n_groups) bool

    def __len__(self) -> int:
        return int(self.idx.size)

    def position(self, doc: int) -> int:
        """Позиция документа в результате или -1."""
        w = np.nonzero(self.idx == doc)[0]
        return int(w[0]) if w.size else -1

    def score_parts(self, j: int) -> dict[str, float]:
        d = {k: round(float(v[j]), 4) for k, v in self.parts.items()}
        d["coverage"] = round(float(self.coverage[j]), 4)
        d["semantic"] = round(float(self.score[j]), 4)
        return d

    def missing_groups(self, j: int) -> list[str]:
        """Обязательные группы запроса, не найденные у j-й позиции (как их назвал пользователь)."""
        if self._sat is None:
            return []
        return [g.display for g, ok in zip(self.query.groups, self._sat[j]) if g.hard and not ok]

    def evidence(self, j: int) -> dict[str, Any]:
        """Структурированное объяснение: слова по полям, понятия с фрагментами-доказательствами."""
        return self._index._evidence(int(self.idx[j]), self.query)

    def matched(self, j: int) -> list[str]:
        """Плоский список совпадений «поле:слово» / «concept:id=фрагмент» для Hit.matched_terms."""
        ev = self.evidence(j)
        out = []
        for f in ("title", "synopsis", "labels", "extra"):
            out.extend(f"{f}:{w}" for w in ev["fields"].get(f, []))
        out.extend(f"concept:{cid}={frag}" for cid, frag in ev["concepts"].items())
        return out


# ---------------------------------------------------------------- разреженные матрицы (numpy)


class _CSR:
    """Минимальная CSR-матрица на numpy для randomized SVD (scipy не используется)."""

    def __init__(self, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, shape: tuple[int, int]):
        order = np.lexsort((cols, rows))
        self.rows, self.cols, self.vals = rows[order], cols[order], vals[order].astype(np.float64)
        self.shape = shape
        self.indptr = np.zeros(shape[0] + 1, dtype=np.int64)
        np.add.at(self.indptr, self.rows + 1, 1)
        self.indptr = np.cumsum(self.indptr)
        corder = np.lexsort((rows[order], cols[order]))
        self.c_rows, self.c_cols, self.c_vals = self.rows[corder], self.cols[corder], self.vals[corder]
        self.c_ptr = np.zeros(shape[1] + 1, dtype=np.int64)
        np.add.at(self.c_ptr, self.c_cols + 1, 1)
        self.c_ptr = np.cumsum(self.c_ptr)

    @staticmethod
    def _segsum(prod: np.ndarray, ptr: np.ndarray, n: int) -> np.ndarray:
        out = np.zeros((n, prod.shape[1]))
        nz = np.nonzero(ptr[1:] > ptr[:-1])[0]
        if nz.size:
            out[nz] = np.add.reduceat(prod, ptr[nz], axis=0)
        return out

    def dot(self, m: np.ndarray) -> np.ndarray:          # X @ M
        return self._segsum(self.vals[:, None] * m[self.cols], self.indptr, self.shape[0])

    def tdot(self, m: np.ndarray) -> np.ndarray:         # X.T @ M
        return self._segsum(self.c_vals[:, None] * m[self.c_rows], self.c_ptr, self.shape[1])


def randomized_svd(x: _CSR, k: int, oversample: int, power_iters: int, seed: int):
    """Halko–Martinsson–Tropp: X ≈ U diag(s) Vt, k компонент."""
    rng = np.random.default_rng(seed)
    n, v = x.shape
    l = min(k + oversample, min(n, v))
    q, _ = np.linalg.qr(x.dot(rng.standard_normal((v, l))))
    for _ in range(power_iters):
        z, _ = np.linalg.qr(x.tdot(q))
        q, _ = np.linalg.qr(x.dot(z))
    b = x.tdot(q).T                                       # (l, v) = Q^T X
    ub, s, vt = np.linalg.svd(b, full_matrices=False)
    u = q @ ub
    k = min(k, s.size)
    # детерминированный знак компонент
    sign = np.sign(vt[:k, :][np.arange(k), np.abs(vt[:k, :]).argmax(axis=1)])
    sign[sign == 0] = 1.0
    return u[:, :k] * sign, s[:k], vt[:k] * sign[:, None]


# ---------------------------------------------------------------- индекс


class SearchIndex:
    def __init__(self, items: list[Item], enrichment: Optional[dict] = None,
                 config: Optional[IndexConfig] = None):
        t0 = time.perf_counter()
        self.items = list(items)
        self.cfg = config or IndexConfig()
        self.N = len(self.items)
        self.uid_pos = {it.uid: i for i, it in enumerate(self.items)}
        self.build_ms: dict[str, float] = {}
        self._build_filters()
        t1 = time.perf_counter()
        self._build_concepts(enrichment)
        t2 = time.perf_counter()
        self._build_text()
        t3 = time.perf_counter()
        self._build_lsa()
        t4 = time.perf_counter()
        self._build_quality()
        self.build_ms = {"filters": (t1 - t0) * 1e3, "concepts": (t2 - t1) * 1e3,
                         "text": (t3 - t2) * 1e3, "lsa": (t4 - t3) * 1e3,
                         "total": (time.perf_counter() - t0) * 1e3}

    # ------------------------------------------------------------ фильтры
    def _build_filters(self) -> None:
        N = self.N
        nan = np.nan

        def arr(get):
            return np.array([nan if get(it) is None else float(get(it)) for it in self.items])

        self.year_from = arr(lambda it: it.year_from)
        self.year_to = arr(lambda it: it.year_to)
        self.age = arr(lambda it: it.age)
        self.rating = arr(lambda it: it.rating)
        self.kind_arr = np.array([it.kind for it in self.items])
        self.country_arr = np.array([it.country or "" for it in self.items])
        self.genre_masks: dict[str, np.ndarray] = {}
        self.tag_masks: dict[str, np.ndarray] = {}
        self.category_masks: dict[str, np.ndarray] = {}
        for i, it in enumerate(self.items):
            for g in it.genres:
                self.genre_masks.setdefault(g, np.zeros(N, bool))[i] = True
            for t in it.tags:
                self.tag_masks.setdefault(t, np.zeros(N, bool))[i] = True
            for c in it.categories:
                self.category_masks.setdefault(c, np.zeros(N, bool))[i] = True
        self._lower_maps = {
            "genre": {k.lower(): k for k in self.genre_masks},
            "tag": {k.lower(): k for k in self.tag_masks},
            "category": {k.lower(): k for k in self.category_masks},
            "country": {k.lower(): k for k in set(self.country_arr.tolist()) if k},
        }

    def _mask_of(self, kind: str, value: str) -> np.ndarray:
        store = {"genre": self.genre_masks, "tag": self.tag_masks,
                 "category": self.category_masks}[kind]
        key = self._lower_maps[kind].get(str(value).strip().lower())
        if key is None:
            return np.zeros(self.N, bool)
        return store[key]

    def _country_mask(self, value: str) -> np.ndarray:
        canon = normalize_country(value) or ""
        key = self._lower_maps["country"].get(canon.lower())
        if key is None:
            return np.zeros(self.N, bool)
        return self.country_arr == key

    def constraint_masks(self, c: Constraints) -> dict[str, np.ndarray]:
        """Маска по каждому заданному условию отдельно (для filter() и диагностики пустых ответов)."""
        N = self.N
        m: dict[str, np.ndarray] = {}
        if c.kinds:
            m["kinds"] = np.isin(self.kind_arr, list(c.kinds))
        if c.genres_all:
            x = np.ones(N, bool)
            for g in c.genres_all:
                x &= self._mask_of("genre", g)
            m["genres_all"] = x
        if c.genres_any:
            x = np.zeros(N, bool)
            for g in c.genres_any:
                x |= self._mask_of("genre", g)
            m["genres_any"] = x
        if c.genres_not:
            x = np.ones(N, bool)
            for g in c.genres_not:
                x &= ~self._mask_of("genre", g)
            m["genres_not"] = x
        if c.tags_all:
            x = np.ones(N, bool)
            for t in c.tags_all:
                x &= self._mask_of("tag", t)
            m["tags_all"] = x
        if c.tags_not:
            x = np.ones(N, bool)
            for t in c.tags_not:
                x &= ~self._mask_of("tag", t)
            m["tags_not"] = x
        if c.countries_any:
            x = np.zeros(N, bool)
            for k in c.countries_any:
                x |= self._country_mask(k)
            m["countries_any"] = x
        if c.countries_not:
            x = np.ones(N, bool)
            for k in c.countries_not:
                x &= ~self._country_mask(k)
            m["countries_not"] = x
        if c.categories_any:
            x = np.zeros(N, bool)
            for k in c.categories_any:
                x |= self._mask_of("category", k)
            m["categories_any"] = x
        if c.year_min is not None or c.year_max is not None:
            # пересечение отрезков: [year_from, year_to] ∩ [year_min, year_max] != ∅; год неизвестен -> нет
            lo = -np.inf if c.year_min is None else float(c.year_min)
            hi = np.inf if c.year_max is None else float(c.year_max)
            with np.errstate(invalid="ignore"):
                m["years"] = (self.year_from <= hi) & (self.year_to >= lo)
        if c.year_ranges_not:
            allowed = np.isfinite(self.year_from) & np.isfinite(self.year_to)
            for lo, hi in c.year_ranges_not:
                allowed &= (self.year_to < lo) | (self.year_from > hi)
            m["year_ranges_not"] = allowed
        if c.age_max is not None:
            with np.errstate(invalid="ignore"):
                m["age_max"] = self.age <= float(c.age_max)     # NaN (неизвестно) -> исключено
        if c.rating_min is not None:
            with np.errstate(invalid="ignore"):
                m["rating_min"] = self.rating >= float(c.rating_min) - 1e-9
        if getattr(c, "rating_max", None) is not None:
            with np.errstate(invalid="ignore"):
                m["rating_max"] = self.rating <= float(c.rating_max) + 1e-9     # NaN (нет рейтинга) -> исключено
        return m

    def filter_mask(self, c: Constraints) -> np.ndarray:
        x = np.ones(self.N, bool)
        for v in self.constraint_masks(c).values():
            x &= v
        return x

    def filter(self, c: Constraints) -> np.ndarray:
        """Индексы позиций (по возрастанию), удовлетворяющих всем жёстким условиям."""
        return np.nonzero(self.filter_mask(c))[0]

    def filter_diagnostics(self, c: Constraints) -> dict[str, int]:
        """Сколько позиций нашлось бы, если снять ровно одно условие (для честного пустого ответа)."""
        masks = self.constraint_masks(c)
        out: dict[str, int] = {}
        for name in masks:
            x = np.ones(self.N, bool)
            for k, v in masks.items():
                if k != name:
                    x &= v
            out[name] = int(x.sum())
        return out

    # ------------------------------------------------------------ понятия
    def _build_concepts(self, enrichment: Optional[dict]) -> None:
        self.doc_concepts: list[dict[str, tuple[str, str]]] = []   # cid -> (source, фрагмент)
        for it in self.items:
            d: dict[str, tuple[str, str]] = {}
            for cid, ev in lexicon.find_concepts(it.synopsis or ""):
                d.setdefault(cid, ("catalog:synopsis", ev))
            for cid, ev in lexicon.find_concepts(it.title or ""):
                d.setdefault(cid, ("catalog:title", ev))
            e = (enrichment or {}).get(it.uid)
            if e is not None:
                concepts = e.get("concepts") if isinstance(e, dict) else getattr(e, "concepts", None)
                for cid, ev in (concepts or {}).items():
                    d.setdefault(str(cid), ("enrich:concepts", str(ev)))
            self.doc_concepts.append(d)
        self.concept_masks: dict[str, np.ndarray] = {}
        self.concept_title_only: dict[str, np.ndarray] = {}     # понятие найдено только в названии
        for i, d in enumerate(self.doc_concepts):
            for cid, (src, _) in d.items():
                self.concept_masks.setdefault(cid, np.zeros(self.N, bool))[i] = True
                if src == "catalog:title":
                    self.concept_title_only.setdefault(cid, np.zeros(self.N, bool))[i] = True
        self.extras: list[str] = []
        for it in self.items:
            e = (enrichment or {}).get(it.uid)
            ex = (e.get("extras") if isinstance(e, dict) else getattr(e, "extras", None)) if e is not None else None
            vals = []
            # в BM25 идут только содержательные поля обогащения; служебные (format_basis, *_rules,
            # synopsis_len, related, flags…) давали ложные совпадения вида «в обогащении: «лет»»
            for key in EXTRA_INDEXED_FIELDS:
                v = (ex or {}).get(key)
                if not v:
                    continue
                vals.extend(str(x) for x in v) if isinstance(v, (list, tuple)) else vals.append(str(v))
            self.extras.append(" ".join(vals))

    def _concept_genre_mask(self, cid: str) -> np.ndarray:
        """Документы, где понятие подтверждено жанром каталога (слабее, чем текстом)."""
        m = np.zeros(self.N, bool)
        for g in CONCEPT_GENRES.get(cid, ()):
            if g in self.genre_masks:
                m |= self.genre_masks[g]
        return m

    # ------------------------------------------------------------ текст: BM25F, биграммы, 3-граммы
    def _field_texts(self, i: int) -> dict[str, str]:
        it = self.items[i]
        return {"title": it.title or "", "synopsis": it.synopsis or "",
                "labels": " ".join(it.genres + it.tags + it.categories), "extra": self.extras[i]}

    def _build_text(self) -> None:
        cfg = self.cfg
        N = self.N
        vocab: dict[str, int] = {}
        self.surface_to_stem: dict[str, str] = {}
        per_field_tf: dict[str, list[dict[int, int]]] = {f: [] for f in _FIELDS}
        lens = {f: np.zeros(N) for f in _FIELDS}
        bigram_docs: dict[str, set[int]] = {}
        self.lower_words: set[str] = set()
        self.doc_tokens: list[dict[str, list[tuple[str, str]]]] = []
        for i in range(N):
            texts = self._field_texts(i)
            dtoks: dict[str, list[tuple[str, str]]] = {}
            for f in _FIELDS:
                words = _words(texts[f])
                seq = []
                tf: dict[int, int] = {}
                for w in words:
                    s = stem_word(w)
                    self.surface_to_stem.setdefault(w, s)
                    tid = vocab.setdefault(s, len(vocab))
                    tf[tid] = tf.get(tid, 0) + 1
                    seq.append((s, w))
                per_field_tf[f].append(tf)
                lens[f][i] = len(words)
                dtoks[f] = seq
                if f in ("title", "synopsis"):
                    for a, b in zip(seq, seq[1:]):
                        bigram_docs.setdefault(a[0] + " " + b[0], set()).add(i)
            self.doc_tokens.append(dtoks)
            # слова, встречающиеся в каталоге со строчной буквы (не только как имя собственное):
            # исправлять опечатку разрешено только в них («концовкой» не должна стать «Донцовой»)
            for f in ("title", "synopsis"):
                for m in _LOWER_WORD.finditer(texts[f]):
                    self.lower_words.add(normalize(m.group()))
        self.vocab = vocab
        V = len(vocab)
        avg = {f: max(lens[f].mean(), 1e-9) for f in _FIELDS}
        # BM25F: tf~ = Σ_f w_f * tf_f / (1 - b_f + b_f * len_f / avglen_f)
        acc: dict[tuple[int, int], list] = {}
        for f in _FIELDS:
            wf, bf = cfg.field_weights[f], cfg.field_b[f]
            norm = 1.0 - bf + bf * lens[f] / avg[f]
            bit = _FIELD_BIT[f]
            for i, tf in enumerate(per_field_tf[f]):
                for tid, c in tf.items():
                    key = (tid, i)
                    v = acc.get(key)
                    if v is None:
                        acc[key] = [wf * c / norm[i], bit]
                    else:
                        v[0] += wf * c / norm[i]
                        v[1] |= bit
        keys = np.array(list(acc.keys()), dtype=np.int64).reshape(-1, 2)
        vals = np.array([v[0] for v in acc.values()])
        bits = np.array([v[1] for v in acc.values()], dtype=np.uint8)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        self.p_term = keys[order, 0]
        self.p_doc = keys[order, 1]
        self.p_tfw = vals[order]
        self.p_bits = bits[order]
        self.p_ptr = np.searchsorted(self.p_term, np.arange(V + 1))
        self.df = np.diff(self.p_ptr).astype(np.float64)
        self.idf = np.log(1.0 + (N - self.df + 0.5) / (self.df + 0.5))
        self.idf_unknown = math.log(1.0 + (N + 0.5) / 0.5)
        self.stems_sorted = sorted(vocab)          # для префиксного расширения
        # биграммы
        self.bigram_docs = {k: np.array(sorted(v), dtype=np.int64) for k, v in bigram_docs.items()}
        # символьные 3-граммы словаря (исправление опечаток): поверхностные слова каталога + триггеры лексикона
        fuzzy_words = set(self.surface_to_stem)
        self.trigger_words: set[str] = set()
        for c in lexicon.CONCEPTS.values():
            for t in c.triggers:
                for w in _words(t):
                    self.trigger_words.add(w)
        fuzzy_words |= self.trigger_words
        self.fz_words = sorted(fuzzy_words)
        self.fz_grams = [_grams(w) for w in self.fz_words]
        gram_idx: dict[str, list[int]] = {}
        for j, gs in enumerate(self.fz_grams):
            for g in gs:
                gram_idx.setdefault(g, []).append(j)
        self.fz_index = {g: np.array(v, dtype=np.int64) for g, v in gram_idx.items()}
        self.fz_size = np.array([len(g) for g in self.fz_grams], dtype=np.float64)
        # 3-граммы названий
        t_idx: dict[str, list[int]] = {}
        self.title_gram_n = np.zeros(N)
        for i, it in enumerate(self.items):
            gs = set(char_ngrams(" ".join(_words(it.title or "")), 3))
            self.title_gram_n[i] = len(gs)
            for g in gs:
                t_idx.setdefault(g, []).append(i)
        self.title_index = {g: np.array(v, dtype=np.int64) for g, v in t_idx.items()}

    # ------------------------------------------------------------ LSA
    def _build_lsa(self) -> None:
        cfg = self.cfg
        N = self.N
        keep = (self.df >= cfg.lsa_min_df) & (self.df <= cfg.lsa_max_df_ratio * N)
        col = -np.ones(len(self.vocab), dtype=np.int64)
        col[keep] = np.arange(int(keep.sum()))
        self.lsa_col = col
        sel = col[self.p_term] >= 0
        rows, cols = self.p_doc[sel], col[self.p_term[sel]]
        # TF-IDF с сублинейным tf (по взвешенному BM25F-tf~) и L2-нормировкой строк
        w = (1.0 + np.log1p(self.p_tfw[sel])) * self.idf[self.p_term[sel]]
        rn = np.zeros(N)
        np.add.at(rn, rows, w * w)
        w = w / np.sqrt(np.maximum(rn[rows], 1e-12))
        k = min(cfg.lsa_dim, N - 1, int(keep.sum()) - 1)
        if k < 1 or rows.size == 0:                      # крошечный корпус: LSA отключён
            self.lsa_s = np.zeros(0)
            self.lsa_vt = np.zeros((0, int(keep.sum())))
            self.lsa_docs = np.zeros((N, 0))
            self.lsa_energy = 0.0
            return
        x = _CSR(rows, cols, w, (N, int(keep.sum())))
        u, s, vt = randomized_svd(x, k, cfg.lsa_oversample, cfg.lsa_power_iters, cfg.seed)
        self.lsa_s = s
        self.lsa_vt = vt                                      # (k, V_lsa)
        d = u * s
        self.lsa_docs = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        # доля «энергии» TF-IDF (строки L2-нормированы, ||X||_F^2 = число непустых строк), объяснённая k компонентами
        self.lsa_energy = float((s ** 2).sum() / max(float((w * w).sum()), 1e-12))

    # ------------------------------------------------------------ качество (для rank)
    @cached_property
    def bayesian_rating_pct(self) -> np.ndarray:
        return rating_percentiles(self.items, self.rating_pct)

    def _build_quality(self) -> None:
        N = self.N

        def pct(a: np.ndarray, fill: float) -> np.ndarray:
            a = np.where(np.isnan(a), fill, a)
            order = np.argsort(a, kind="stable")
            r = np.empty(N)
            # средний ранг для одинаковых значений
            sa = a[order]
            _, first, counts = np.unique(sa, return_index=True, return_counts=True)
            ranks = first + (counts - 1) / 2.0
            r[order] = np.repeat(ranks, counts)
            return r / max(N - 1, 1)

        self.rating_pct = pct(self.rating, np.nanmin(self.rating) if N else 0.0)
        self.recency_pct = pct(self.year_from, np.nanmin(self.year_from) if N else 0.0)
        self.has_text = np.array([bool(it.synopsis) for it in self.items])
        self.has_poster = np.array([bool(it.poster) for it in self.items])

    # ------------------------------------------------------------ разбор запроса
    def _fuzzy(self, word: str, scfg: "SemanticConfig") -> list[tuple[str, int]]:
        """Кандидаты исправления опечатки: префильтр по символьным 3-граммам (коэффициент Дайса),
        затем одна правка или две внутренние правки для слов от 8 букв."""
        gs = _grams(word)
        if not gs:
            return []
        cnt = np.zeros(len(self.fz_words))
        for g in gs:
            ix = self.fz_index.get(g)
            if ix is not None:
                cnt[ix] += 1
        dice = 2 * cnt / (len(gs) + self.fz_size)
        cand = np.nonzero(dice >= scfg.fuzzy_min_dice)[0]
        max_d = 1 if len(word) < 8 else 2
        res = []
        for j in cand:
            w = self.fz_words[j]
            if abs(len(w) - len(word)) > max_d:
                continue
            if w not in self.lower_words and w not in self.trigger_words:
                continue        # встречается только с заглавной — имя собственное, не исправление
            d = _osa(word, w, max_d)
            if d == 2 and (word[:2] != w[:2] or word[-2:] != w[-2:]):
                continue
            if d <= max_d:
                df = self._stem_df(self.surface_to_stem.get(w, stem_word(w)))
                res.append((d, -df, w))
        res.sort()
        return [(w, d) for d, _, w in res[:3]]

    def _prefix_stems(self, prefix: str, limit: int) -> list[str]:
        import bisect
        out = []
        j = bisect.bisect_left(self.stems_sorted, prefix)
        while j < len(self.stems_sorted) and self.stems_sorted[j].startswith(prefix) and len(out) < limit:
            out.append(self.stems_sorted[j])
            j += 1
        return out

    def _stem_df(self, s: str) -> float:
        t = self.vocab.get(s)
        return 0.0 if t is None else float(self.df[t])

    def _resolve_word(self, w: str, scfg: SemanticConfig) -> tuple[list[tuple[str, float]], str, str]:
        """Слово запроса -> [(стем, вес)], исправленное слово, пояснение."""
        s = stem_word(w)
        if s in self.vocab:
            return [(s, 1.0)], w, ""
        if w in self.trigger_words:
            return [(s, 1.0)], w, ""        # понятие лексикона сработает само
        # опечатка: ближайшие слова словаря каталога/лексикона по символьным 3-граммам + OSA
        fz = self._fuzzy(w, scfg)
        if fz:
            best = fz[0][0]
            out: list[tuple[str, float]] = []
            for cw, d in fz:
                if d > fz[0][1]:
                    break
                cs = self.surface_to_stem.get(cw, stem_word(cw))
                if all(cs != x for x, _ in out):
                    out.append((cs, scfg.fuzzy_weight))
            return out, best, f"{w} -> {best}"
        # разговорный суффикс: зомбак -> зомб (самый длинный известный префикс стема)
        lo = max(scfg.backoff_min_len, len(s) - scfg.backoff_max_cut)
        for L in range(len(s) - 1, lo - 1, -1):
            if s[:L] in self.vocab:
                return [(s[:L], scfg.fuzzy_weight)], w, f"{w} ~ {s[:L]}*"
        return [(s, 1.0)], w, ""

    def analyze(self, plan: QueryPlan, scfg: Optional[SemanticConfig] = None) -> QueryAnalysis:
        scfg = scfg or SemanticConfig()
        text = plan.semantic_text if plan.semantic_text and plan.semantic_text.strip() else plan.raw
        raw_words = _split_hyphens(_tokens(text, drop_stop=False))
        entities = _entities(plan.raw or "") | _entities(plan.semantic_text or "") | unsupported_names(plan)
        pos_words: list[str] = []
        neg_words: list[str] = []
        # область отрицания: от «без/не/кроме…» до «а/но/зато» или до «про/о» после отрицаемого слова
        # («без войны и крови» — оба отрицаются; «без космоса про роботов» — роботы положительны)
        negating = False
        neg_seen = False
        for w in raw_words:
            if w in NEGATORS:
                negating, neg_seen = True, False
                continue
            if w in NEG_SCOPE_END or (w in NEG_TOPIC_RESTART and neg_seen):
                negating = False
                continue
            if w in STOPWORDS:
                continue
            if negating:
                neg_words.append(w)
                neg_seen = True
            else:
                pos_words.append(w)
        # исправления опечаток
        resolved: list[list[tuple[str, float]]] = []
        corrected: list[str] = []
        corrections: dict[str, str] = {}
        notes: list[str] = []
        for w in pos_words:
            # имена собственные не «исправляем» (Ди Каприо -> капли, Нолана -> ролана)
            r, cw, note = ([(stem_word(w), 1.0)], w, "") if w in entities else self._resolve_word(w, scfg)
            resolved.append(r)
            corrected.append(cw)
            notes.append(note)
            if note:
                corrections[w] = cw if "->" in note else r[0][0] + "*"
        seq = [stem_word(w) for w in corrected]
        spans = lexicon._scan(seq, "q") if seq else []
        # расширение запроса лексиконом: стем -> вес (0.6 * weight понятия), приписываем понятию
        expansion = lexicon.expand_query(seq)
        groups: list[QueryGroup] = []
        consumed: set[int] = set()
        concepts: list[str] = []
        # понятие, чей фрагмент запроса строго внутри фрагмента другого понятия («путешествия» внутри
        # «путешествия во времени»), уточняет его и становится мягким
        def _inside(a: int, b: int) -> bool:
            return any(a2 <= a and b <= b2 and (b2 - a2) > (b - a) for _, a2, b2 in spans)

        for cid, a, b in spans:
            consumed.update(range(a, b))
            # стемы короче 3 букв («бо» из «бои») совпадают со случайными словами («боясь») — только понятие
            orig = {s: w for i in range(a, b) for s, w in resolved[i] if len(s) >= 3}
            weak = all(seq[i] in QUERY_NOISE for i in range(a, b))      # «герой» -> не тема «героизм»
            if cid in concepts:
                g = next(g for g in groups if g.concept == cid)
                for s, w in orig.items():
                    g.terms[s] = max(g.terms.get(s, 0.0), w)
                g.orig = tuple(dict.fromkeys(g.orig + tuple(orig)))
                g.words = tuple(dict.fromkeys(g.words + tuple(corrected[a:b])))
                continue
            concepts.append(cid)
            ent = any(corrected[i] in entities for i in range(a, b))
            groups.append(QueryGroup(label=(" ".join(corrected[a:b]) if ent else lexicon.concept_name(cid)),
                                     kind="concept", entity=ent, words=tuple(corrected[a:b]),
                                     hard=ent or (cid not in SOFT_CONCEPTS and not weak and not _inside(a, b)),
                                     concept=cid, orig=tuple(orig),
                                     stems=tuple(orig) if ent else
                                     tuple(dict.fromkeys(list(orig) + list(lexicon.concept_stems(cid)))),
                                     terms=dict(orig) if ent else self._concept_terms(cid, orig, expansion, scfg),
                                     note=", ".join(n for n in notes[a:b] if n)))
        word_groups: list[QueryGroup] = []
        for i, w in enumerate(pos_words):
            if i in consumed or len(w) <= 2:
                continue
            st = tuple(dict.fromkeys(s for s, _ in resolved[i]))
            noise = st[0] in QUERY_NOISE or stem_word(w) in QUERY_NOISE
            word_groups.append(QueryGroup(label=corrected[i], kind="word", hard=not noise, stems=st,
                                          note=notes[i], orig=st, words=(w,), entity=w in entities,
                                          terms={} if noise else dict(resolved[i])))
        # слова-модификаторы (прилагательные/причастия) и частотные слова мягкие, если в запросе есть
        # более специфичная обязательная группа (понятие или редкое существительное)
        def _generic(g: QueryGroup) -> bool:
            return max(self._stem_df(x) for x in g.stems) > scfg.generic_df_ratio * self.N

        anchors = [g for g in groups if g.hard] + [g for g in word_groups if g.hard and not _is_modifier(g.label)
                                                   and not _generic(g)]
        if anchors:
            for g in word_groups:
                if g.hard and g not in anchors and (_is_modifier(g.label) or _generic(g)):
                    g.hard = False
        groups += word_groups
        # обязательные термины плана: понятие лексикона или стем
        # обязательные термины плана: если термин уже покрыт группой разбора — решение о «мягкости»
        # остаётся за разбором (настроение, модификаторы, частотные слова); иначе — новая обязательная группа
        for t in plan.must_terms:
            t = str(t).strip().lower()
            if not t:
                continue
            ts = stem_word(t) if " " not in t else t
            if any(g.concept == t or ts in g.stems or t in g.words or ts in g.orig
                   or any(w.startswith(t) or stem_word(w) == ts for w in g.words) for g in groups):
                continue
            g = self._term_group(t, scfg)
            groups.append(g)
            if g.concept and g.concept not in concepts:
                concepts.append(g.concept)
        # отрицания: из текста и из плана
        neg_groups: list[QueryGroup] = []
        nseq = [stem_word(w) for w in neg_words]
        ncons: set[int] = set()
        for cid, a, b in (lexicon._scan(nseq, "q") if nseq else []):
            ncons.update(range(a, b))
            if all(g.concept != cid for g in neg_groups):
                neg_groups.append(self._term_group(cid, scfg))
        for i, w in enumerate(neg_words):
            if i not in ncons and len(w) > 2:
                neg_groups.append(QueryGroup(label=w, kind="word", hard=True, stems=(nseq[i],)))
        for g in self.not_term_groups(plan, scfg):
            if any(x.label == g.label or (g.concept and x.concept == g.concept)
                   or (g.kind == "word" and set(g.stems) & set(x.stems)) for x in neg_groups):
                continue
            neg_groups.append(g)
        weights: dict[str, float] = {}
        for g in groups:
            for s, w in g.terms.items():
                weights[s] = max(weights.get(s, 0.0), w)
        bigrams = [f"{a} {b}" for a, b in zip(seq, seq[1:])
                   if a not in QUERY_NOISE and b not in QUERY_NOISE]
        return QueryAnalysis(text=text, groups=groups, neg_groups=neg_groups, weights=weights,
                             bigrams=bigrams, corrections=corrections, concepts=concepts)

    def _concept_terms(self, cid: str, orig: dict[str, float], expansion: Optional[dict[str, float]],
                       scfg: SemanticConfig) -> dict[str, float]:
        """Термы понятия для BM25: слова запроса (вес 1) + лексика понятия (0.6*weight),
        стемы расширения длиной >= prefix_expand_min_len дополняются словарными стемами с тем же префиксом."""
        ew = lexicon.CONCEPTS[cid].weight * lexicon.EXPANSION_FACTOR
        terms: dict[str, float] = {}
        for s in lexicon.concept_stems(cid):
            w = min((expansion or {}).get(s, ew), ew) * scfg.expansion_factor
            targets = [s] if s in self.vocab else []
            if len(s) >= scfg.prefix_expand_min_len:
                targets += [p for p in self._prefix_stems(s, scfg.prefix_expand_max) if p != s]
            for t in targets:
                terms[t] = max(terms.get(t, 0.0), w)
        for s, w in orig.items():
            terms[s] = max(terms.get(s, 0.0), w)
        return terms

    def _term_group(self, t: str, scfg: SemanticConfig) -> QueryGroup:
        """Группа из термина плана (must_terms/not_terms): id понятия, слово или стем."""
        if t in lexicon.CONCEPTS:
            return QueryGroup(label=lexicon.concept_name(t), kind="concept", hard=True, concept=t,
                              stems=tuple(lexicon.concept_stems(t)),
                              terms=self._concept_terms(t, {}, None, scfg))
        ws = _words(t)
        seq = [stem_word(w) for w in ws] or [t]
        found = lexicon._scan(seq, "q") or lexicon._scan(seq, "syn")
        if found:
            cid = found[0][0]
            orig = {s: 1.0 for s in seq}
            return QueryGroup(label=t, kind="concept", hard=True, concept=cid, orig=tuple(seq),
                              stems=tuple(dict.fromkeys(seq + list(lexicon.concept_stems(cid)))),
                              terms=self._concept_terms(cid, orig, None, scfg))
        st = tuple(dict.fromkeys(seq + ([t] if t not in seq and " " not in t else [])))
        return QueryGroup(label=t, kind="word", hard=True, stems=st, orig=st, terms={s: 1.0 for s in st})

    def label_neg_group(self, t: str) -> Optional[QueryGroup]:
        """not_terms-маркер вида 'cat:Мультфильмы' / 'genre:Ужасы' / 'tag:Аниме' -> группа-исключение
        по полю каталога (None, если это не маркер)."""
        pre, sep, val = str(t).partition(":")
        kind = LABEL_NEG_PREFIXES.get(pre.strip().lower()) if sep else None
        if not kind or not val.strip():
            return None
        val = val.strip()
        return QueryGroup(label=f"{_LABEL_NEG_RU[kind]} «{val}»", kind="label", hard=True,
                          words=(kind, val))

    def not_term_groups(self, plan: QueryPlan, scfg: Optional[SemanticConfig] = None) -> list[QueryGroup]:
        """Группы отрицания ТОЛЬКО из plan.not_terms (разбор отрицаний — дело парсера запроса)."""
        scfg = scfg or SemanticConfig()
        out: list[QueryGroup] = []
        seen: set[str] = set()
        for t in plan.not_terms or ():
            t = str(t).strip()
            if not t or t in seen:
                continue
            seen.add(t)
            g = self.label_neg_group(t) or self._term_group(t, scfg)
            if any(x.label == g.label or (g.concept and x.concept == g.concept) for x in out):
                continue
            out.append(g)
        return out

    def exclusion_mask(self, plan: QueryPlan, cfg: Optional[SemanticConfig] = None) -> tuple[np.ndarray, list[str]]:
        """Дешёвое исключение по отрицаниям плана — только ``plan.not_terms`` (сырой текст запроса
        здесь НЕ разбирается: область «не …» определяет парсер). Маркеры 'cat:…'/'genre:…'/'tag:…'
        исключают по маске поля каталога, остальные термины — по инвертированному индексу и маскам
        понятий, без BM25/LSA. Используется filter-стратегией."""
        m = np.zeros(self.N, bool)
        groups = self.not_term_groups(plan, cfg)
        for g in groups:
            m |= self._group_mask(g)
        return m, [g.label for g in groups]

    # ------------------------------------------------------------ векторные примитивы
    def _postings(self, s: str):
        t = self.vocab.get(s)
        if t is None:
            return None
        a, b = self.p_ptr[t], self.p_ptr[t + 1]
        return t, slice(a, b)

    def _stems_mask(self, stems, skip_title: bool = False) -> np.ndarray:
        """Документы, содержащие любой из стемов (в любом поле; skip_title — не только в названии)."""
        m = np.zeros(self.N, bool)
        for s in stems:
            p = self._postings(s)
            if p is not None:
                d = self.p_doc[p[1]]
                if skip_title:
                    d = d[(self.p_bits[p[1]] & ~np.uint8(_FIELD_BIT["title"])) != 0]
                m[d] = True
        return m

    def _group_masks(self, g: QueryGroup) -> tuple[np.ndarray, np.ndarray]:
        """(совпадение по тексту, совпадение только по жанру). Для понятия текстом считается:
        понятие найдено лексиконом/обогащением, однословная лексика понятия, либо ВСЕ слова
        исходной фразы запроса (одного слова из «подводные лодки» мало)."""
        if g.kind == "label":
            return self._mask_of(g.words[0], g.words[1]).copy(), np.zeros(self.N, bool)
        if not g.concept:
            return self._stems_mask(g.stems), np.zeros(self.N, bool)
        if g.entity:
            ph = np.ones(self.N, bool) if g.orig else np.zeros(self.N, bool)
            for s in g.orig:
                ph &= self._stems_mask((s,))
            return ph, np.zeros(self.N, bool)
        m = self.concept_masks.get(g.concept)
        m = np.zeros(self.N, bool) if m is None else m.copy()
        # понятие только в коротком (часто метафорическом) названии («Цифры») — слабое свидетельство,
        # как подтверждение жанром: засчитывается в покрытие, но с половинным вкладом в concept
        t_only = self.concept_title_only.get(g.concept, np.zeros(self.N, bool))
        strong = (m & ~t_only) | self._stems_mask(lexicon.concept_stems(g.concept), skip_title=True)
        if g.orig:
            ph = np.ones(self.N, bool)
            for s in g.orig:
                ph &= self._stems_mask((s,))
            strong |= ph
        weak = t_only | self._stems_mask(lexicon.concept_stems(g.concept)) | self._concept_genre_mask(g.concept)
        return strong, weak & ~strong

    def _group_mask(self, g: QueryGroup) -> np.ndarray:
        a, b = self._group_masks(g)
        return a | b

    def _title_sim(self, q: QueryAnalysis) -> np.ndarray:
        words = [w for w in _words(q.text) if stem_word(w) not in QUERY_NOISE]
        gs = set(char_ngrams(" ".join(words), 3))
        cnt = np.zeros(self.N)
        if not gs:
            return cnt
        for g in gs:
            ix = self.title_index.get(g)
            if ix is not None:
                cnt[ix] += 1
        return 2 * cnt / (len(gs) + np.maximum(self.title_gram_n, 1))

    # ------------------------------------------------------------ смысловой поиск
    def semantic(self, plan: QueryPlan, cand: Optional[np.ndarray] = None,
                 cfg: Optional[SemanticConfig] = None) -> SemanticResult:
        scfg = cfg or SemanticConfig()
        tm: dict[str, float] = {}
        t0 = time.perf_counter()
        q = self.analyze(plan, scfg)
        tm["analyze"] = (time.perf_counter() - t0) * 1e3
        N = self.N
        k1 = self.cfg.k1
        # --- BM25F
        t1 = time.perf_counter()
        # BM25F по группам: внутри группы (слово + исправления / понятие + его лексика) берём максимум
        # вклада стема (синонимы не складываются), группы суммируются; нормировка — идеальный балл
        # Σ_g imp_g * max_s w_s*idf_s, поэтому bm25 ∈ [0, 1) и сравним между запросами.
        bm = np.zeros(N)
        norm = 0.0
        for g in q.groups:
            if not g.terms:
                continue
            imp = 1.0 if g.hard else scfg.soft_bm25_weight
            gb = np.zeros(N)
            best = 0.0
            for s, w in g.terms.items():
                t = self.vocab.get(s)
                best = max(best, w * (self.idf[t] if t is not None else self.idf_unknown))
                if t is None:
                    continue
                sl = slice(self.p_ptr[t], self.p_ptr[t + 1])
                tf = self.p_tfw[sl]
                d = self.p_doc[sl]
                gb[d] = np.maximum(gb[d], w * self.idf[t] * tf / (k1 + tf))
            bm += imp * gb
            norm += imp * best
        bm_n = bm / norm if norm > 0 else bm
        # --- биграммы
        bg = np.zeros(N)
        bg_norm = 0.0
        for b in q.bigrams:
            a_, b_ = b.split(" ")
            w = (self.idf[self.vocab[a_]] if a_ in self.vocab else self.idf_unknown) + \
                (self.idf[self.vocab[b_]] if b_ in self.vocab else self.idf_unknown)
            bg_norm += w
            ix = self.bigram_docs.get(b)
            if ix is not None:
                bg[ix] += w
        if bg_norm > 0:
            bg /= bg_norm
        tm["bm25f"] = (time.perf_counter() - t1) * 1e3
        # --- LSA
        t2 = time.perf_counter()
        qv = np.zeros(self.lsa_vt.shape[1])
        for s, w in q.weights.items():
            t = self.vocab.get(s)
            if t is not None and self.lsa_col[t] >= 0:
                qv[self.lsa_col[t]] += w * self.idf[t]
        if np.any(qv) and self.lsa_vt.shape[0]:
            qz = self.lsa_vt @ qv
            nq = np.linalg.norm(qz)
            lsa = self.lsa_docs @ (qz / nq) if nq > 0 else np.zeros(N)
        else:
            lsa = np.zeros(N)
        lsa = np.clip(lsa, 0.0, 1.0)
        tm["lsa"] = (time.perf_counter() - t2) * 1e3
        # --- понятия, покрытие, название
        t3 = time.perf_counter()
        title = self._title_sim(q)
        n_g = len(q.groups)
        sat = np.zeros((N, n_g), bool)
        exact = np.zeros(N)
        ex_norm = 0.0
        sat_genre = np.zeros((N, n_g), bool)
        for j, g in enumerate(q.groups):
            sat[:, j], sat_genre[:, j] = self._group_masks(g)
            sat[:, j] |= sat_genre[:, j]
            g.n_docs = int(sat[:, j].sum())
            if g.orig and g.terms:
                imp = 1.0 if g.hard else scfg.soft_bm25_weight
                exact += imp * self._stems_mask(g.orig)
                ex_norm += imp
        if ex_norm > 0:
            exact /= ex_norm
        cw = np.array([(1.0 if g.hard else scfg.soft_concept_weight) for g in q.groups if g.concept])
        cidx = [j for j, g in enumerate(q.groups) if g.concept]
        if cidx:
            credit = sat[:, cidx] * 1.0 - sat_genre[:, cidx] * (1.0 - scfg.genre_concept_credit)
            conc = (credit * cw).sum(axis=1) / cw.sum()
        else:
            conc = np.zeros(N)
        hard = np.array([g.hard for g in q.groups], bool)
        gw = np.where(hard, 1.0, scfg.soft_group_weight) if n_g else np.zeros(0)
        if n_g and gw.sum() > 0:
            cov = (sat * gw).sum(axis=1) / gw.sum()
        elif n_g:
            cov = sat.mean(axis=1)              # только мягкие группы: доля совпавших
        else:
            cov = np.zeros(N)
        # почти полное совпадение с названием засчитывает покрытие (запрос — это название), но НЕ
        # отмечает группы найденными: непокрытые слова («…меняет профессию») остаются в оговорке
        full_title = title >= scfg.title_full_match
        cov = np.where(full_title, 1.0, cov)
        # --- отрицания
        excl = np.zeros(N, bool)
        for g in q.neg_groups:
            excl |= self._group_mask(g)
        tm["concepts"] = (time.perf_counter() - t3) * 1e3
        parts = {"bm25": bm_n, "exact": exact, "bigram": bg, "lsa": lsa, "concept": conc, "title": title}
        score = (scfg.w_bm25 * bm_n + scfg.w_exact * exact + scfg.w_bigram * bg + scfg.w_lsa * lsa
                 + scfg.w_concept * conc
                 + scfg.w_title * title + scfg.w_coverage * cov)
        if scfg.not_mode == "penalty":
            score = score - scfg.not_penalty * excl
            excl = np.zeros(N, bool)
        # --- кандидаты
        cand = np.arange(N) if cand is None else np.asarray(cand, dtype=np.int64)
        n_scored = int(cand.size)
        keep = cand[~excl[cand]]
        order = np.lexsort((keep, -score[keep]))          # стабильно: балл убыв., затем индекс
        idx = keep[order]
        tm["total"] = (time.perf_counter() - t0) * 1e3
        return SemanticResult(idx=idx, score=score[idx], coverage=cov[idx],
                              parts={k: v[idx] for k, v in parts.items()}, query=q,
                              n_scored=n_scored, n_excluded=n_scored - int(keep.size),
                              timings_ms={k: round(v, 3) for k, v in tm.items()},
                              _index=self, _sat=sat[idx])

    # ------------------------------------------------------------ объяснения
    def _evidence(self, doc: int, q: QueryAnalysis) -> dict[str, Any]:
        want: set[str] = set(q.weights)
        for g in q.groups:
            want.update(g.stems)
        fields: dict[str, list[str]] = {}
        for f, seq in self.doc_tokens[doc].items():
            ws = []
            for s, w in seq:
                if s in want and w not in ws and s not in QUERY_NOISE:
                    ws.append(w)
            if ws:
                fields[f] = ws
        concepts: dict[str, str] = {}
        dc = self.doc_concepts[doc]
        genres = set(self.items[doc].genres)
        for g in q.groups:
            if not g.concept:
                continue
            if g.concept in dc:
                concepts[g.concept] = dc[g.concept][1]
            else:
                hit = [x for x in CONCEPT_GENRES.get(g.concept, ()) if x in genres]
                if hit:
                    concepts[g.concept] = "жанр: " + hit[0]
        sources = {cid: dc[cid][0] for cid in concepts if cid in dc}
        return {"fields": fields, "concepts": concepts, "concept_sources": sources}

    # ------------------------------------------------------------ сервис
    def neighbors_lsa(self, doc: int, cand: np.ndarray) -> np.ndarray:
        """Косинусная близость LSA-векторов doc и кандидатов (для MMR)."""
        return self.lsa_docs[cand] @ self.lsa_docs[doc]


_TITLE_CLEAN = re.compile(r"\s+")


def title_key(title: str) -> str:
    return _TITLE_CLEAN.sub(" ", normalize(title or "")).strip()
