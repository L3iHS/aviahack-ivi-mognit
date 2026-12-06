"""Общие признаки в реплике зрителя: ситуация вместо сюжета, расплывчатое пожелание, тема против сцены.

Модуль не знает ни одного названия, жанра или темы фильмов. Он различает типы фраз по их форме: что
зритель делает прямо сейчас («сидим», «еду», «жду»), с кем и где он находится, просит ли он «что-нибудь»
вообще или называет тему после слов «про», «о», «где». Правила используют `validate.py`
(`situation_as_plot`, `vague_wish`, `thematic_scene_dense`) и `loop.py` (потерянные темы после нулевой выдачи).
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from ..text import STOPWORDS, stems, tokens

# Слова, после которых зритель называет то, что хочет видеть в фильме. Без них фраза — не тема.
_TOPIC_MARK = re.compile(
    r"(?<!\w)(?:про|о|об|обо|где|когда|сюжет\w*|истори\w*|фильм\w*\s+(?:про|о|об)|сериал\w*\s+(?:про|о|об)|"
    r"чтобы|в\s+котор\w+|как)(?!\w)")
_SELF = re.compile(r"(?<!\w)(?:я|мы|мне|нам|меня|нас|мой|моя|моё|наш\w*)(?!\w)")
# Глагол первого лица в начале фразы: «сидим», «пьём», «еду», «жду», «лежу», «варю».
_FIRST_PERSON = re.compile(r"^(?:(?:я|мы|вот|сейчас|сегодня|тут|пока|а|и)\s+)*\w{2,}(?:юсь|усь|емся|имся|ем|ём|им|ю|у)(?!\w)")
# Сопровождающие: «с друзьями», «со мной и детьми». Слово в творительном падеже сразу после «с».
_COMPANY = re.compile(r"^(?:и\s+)?со?\s+\w+(?:ами|ями|ой|ей|ом|ем|ём|ью|ими|ыми)(?!\w)")
# Время и место, где зритель находится: «после смены», «в дороге», «дома», «вечером».
_CIRCUMSTANCE = re.compile(r"^(?:после|перед|во\s+время|по\s+дороге|в\s+дороге|в\s+пробке|дома|на\s+работе|на\s+даче|"
                           r"вечером|утром|ночью|днем|по\s+вечерам|на\s+выходных)(?!\w)")
_SCENE_WORDS = re.compile(r"(?<!\w)(?:сцен\w*|кадр\w*|эпизод\w*|момент\w*|показыва\w*|помню|видел\w*|где|когда|как)(?!\w)")
_VAGUE = frozenset({"интересн", "хорош", "нормальн", "как", "какой", "нибуд", "либо", "угодн", "посмотр", "глянут",
                    "включ", "включит", "фильм", "кино", "сериал", "что", "чего", "то", "нибудь", "найд", "порекомендова",
                    "посовету", "подбер", "подобра", "хочет", "хоч", "бы", "вечер", "сегодн"})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.casefold().replace("ё", "е"))).strip()


def has_topic_mark(text: str) -> bool:
    return bool(_TOPIC_MARK.search(_norm(text)))


def is_viewer_situation(source: str) -> bool:
    """Фраза описывает обстановку зрителя, а не содержание фильма.

    Признаки: нет слов-указателей темы («про», «о», «где»), а в начале стоит глагол первого лица («сидим с друзьями
    и пьём пиво», «еду в такси», «жду самолёт») или местоимение первого лица, либо фраза целиком — спутник
    («с друзьями», «с детьми»). Тема с указателем («про гонки и такси») ситуацией не считается."""
    text = _norm(source)
    if not text or _TOPIC_MARK.search(text):
        return False
    if _SELF.search(text) or _COMPANY.search(text) or _CIRCUMSTANCE.search(text):
        return True
    return len(text.split()) >= 2 and bool(_FIRST_PERSON.search(text))


def is_vague_wish(text: str) -> bool:
    """Фраза не называет предмета: «что-нибудь интересное», «что-то посмотреть», «подбери фильм»."""
    if has_topic_mark(text):
        return False
    words = [w for w in tokens(text, drop_stop=False) if w]
    if not words:
        return True
    content = [w for w in words if w not in STOPWORDS and not any(w.startswith(v) for v in _VAGUE)]
    return not content


def is_thematic_scene(source: str, description: str = "") -> bool:
    """scene_dense, у которого в основании названа тема фильма («про собак и поезд»), а не сцена или кадр."""
    text = _norm(source)
    return bool(re.match(r"(?:про|о|об|обо)\s", text)) and not _SCENE_WORDS.search(text + " " + _norm(description))


def topic_words(queries: Iterable[str]) -> dict[str, str]:
    """Содержательные основы слов в запросах: основа → слово зрителя (первое встреченное)."""
    found: dict[str, str] = {}
    for query in queries:
        for word in tokens(query):
            for stem in stems(word):
                found.setdefault(stem, word)
    return found


def lost_topic_words(previous: Sequence[str], current: Sequence[str]) -> list[str]:
    """Слова тем из прошлого хода, чьих основ нет ни в одном запросе нового хода."""
    kept = set(topic_words(current))
    return [word for stem, word in topic_words(previous).items() if stem not in kept]
