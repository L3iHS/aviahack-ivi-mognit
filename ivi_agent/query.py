"""Детерминированный разбор пользовательского запроса в QueryPlan (правила и словари, без ML).

Пайплайн (подробности и таблица решений роутера: docs/QUERY.md):
  1. подготовка: нижний регистр, ё->е, знаки препинания -> граница «qqbnd», «16+» -> «16plus»;
  2. числовые конструкции: топ N, рейтинг, годы/десятилетия, возраст (потребляют токены);
  3. словарные сущности: жанры, страны, форматы, метки, сортировка (точно / по префиксу / нечётко);
  4. сканирование слева направо с областью действия отрицаний («без», «кроме», «не про»);
  5. остаток -> semantic_text, понятия лексикона -> must_terms;
  6. роутер: filter / semantic / hybrid + человекочитаемая трассировка reasons.

РЕЗЕРВНЫЙ ПУТЬ (T-0040): регулярные выражения разбора реплики в этом модуле дублируют планировщик LLM
(ivi_agent/planner) и используются, если планировщик выключен или недоступен (docs/QUERY.md).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .data import CANONICAL_GENRES, GENRE_ALIASES, TAG_VALUES, load_catalog
from .lexicon import EN_WORDS, concept_name, find_concepts, is_en_word, translate_en
from .text import STOPWORDS, normalize, normalize_numbers, stem_word, strip_invisible
from .types import Constraints, QueryPlan

# Последний год «живого» каталога (в данных встречаются анонсы до 2029, но полноценные релизы по 2026).
CATALOG_LATEST_YEAR = 2026
NEW_YEARS_WINDOW = 2            # «новинки» = последние 2 года каталога
OLD_YEAR_MAX = 1995             # «старое/классика»
HIGH_RATING = 8.0
LOW_RATING = 6.0                # «низкооценённые» -> rating_max
GOOD_RATING = 7.5
AGE_STEPS = (0, 6, 12, 16, 18)  # допустимые значения возраста в каталоге

BND = "qqbnd"                   # граница клаузы (запятая, точка и т.п.)
FUZZY_REAL_WORD_FREQ = 3        # слово с такой частотой в корпусе -- настоящее, «исправлять» его нельзя

# ---------------------------------------------------------------------------- словари
# Спецификация триггера: "корень*N" -- префикс с хвостом не длиннее N (по умолчанию 6);
# "=слово" -- точная форма. Нечёткое сопоставление применяется к корням длиной >= 5.
_GENRE_SPECS: dict[str, list[str]] = {
    "Комедии": ["комед*6", "юмористическ*5", "ситком*3", "комик*0"],
    "Драмы": ["драм*2", "=драмой", "=драме", "=драмах", "драматическ*5"],
    "Боевики": ["боевик*5", "=экшн", "=экшен", "=экшон", "=action"],
    "Мелодрамы": ["мелодрам*5"],
    "Детективы": ["детектив*5"],
    "Триллеры": ["триллер*4"],
    "Ужасы": ["=ужасы", "=ужасов", "=ужасам", "=ужасами", "=ужасах", "ужастик*5", "хоррор*5", "хорор*4"],
    "Фантастика": ["фантастик*4", "фантастическ*5", "=sci-fi", "=scifi", "=сайфай", "=сай-фай", "=sci", "научно-фантастическ*5"],
    "Фэнтези": ["=фэнтези", "=фентези", "=фэнтэзи", "=фентэзи", "=фантези"],
    "Приключения": ["приключен*5"],
    "Криминал": ["криминал*6"],
    "Исторические": ["историческ*5"],
    "Военные": ["военн*5"],
    "Семейные": ["семейн*5"],
    "Биография": ["биограф*6", "=байопик", "=байопики"],
    "Мюзикл": ["мюзикл*3"],
    "Музыкальные": ["музыкальн*5"],
    "Документальные": ["документальн*5", "документалк*3", "докфильм*3", "=док", "=доки", "=докум"],
    "Спорт": ["=спорт", "спортивн*5"],
    "Мистические": ["мистическ*5", "мистик*3"],
    "Катастрофы": ["катастроф*5", "фильм-катастроф*5", "фильмы-катастроф*5"],
    "Вестерн": ["вестерн*4"],
    "Фильм-нуар": ["нуар*2", "фильм-нуар*2"],
    "Артхаус": ["артхаус*3", "арт-хаус*3"],
    "Тру-крайм": ["тру-крайм*2", "=трукрайм", "=труткрайм"],
    "Медицинские": ["медицинск*5"],
    "Сказки": ["сказк*4"],
    "Путешествия": ["путешеств*5"],
    "Духовные": ["духовн*5"],
    "Развивающие": ["развивающ*4"],
    "Познавательные": ["познавательн*5", "научпоп*3", "научно-популярн*5", "научно-познавательн*5"],
    "Развлекательные": ["развлекательн*5"],
    "Реальное ТВ": ["=реалити", "реалити-шоу*3"],
    "Ток-шоу": ["ток-шоу*3", "=токшоу"],
    "Лайфстайл": ["лайфстайл*3", "=лайфстил"],
}

# формы из GENRE_ALIASES, которые в разговорной речи означают не жанр
_ALIAS_EXCLUDE = {"история", "музыка", "романтика", "духовное", "для всей семьи"}

# страна (как в каталоге) -> (префиксы прилагательных, точные формы существительных/сокращений)
_COUNTRY_SPECS: dict[str, tuple[list[str], list[str]]] = {
    "Россия": (["российск*4", "русск*4", "отечественн*4", "=наши", "=наше", "=наших", "=наша", "=наш"],
               ["россии", "рф", "руси"]),
    "США": (["американск*4", "голливудск*4"], ["сша", "америки", "usa", "голливуда"]),
    "Великобритания": (["британск*4", "английск*4", "англицк*4"], ["англии", "британии", "великобритании", "uk"]),
    "Франция": (["французск*4", "француз*6"], ["франции"]),
    "Южная Корея": (["корейск*4", "южнокорейск*4"], ["кореи"]),
    "Япония": (["японск*4"], ["японии"]),
    "Китай": (["китайск*4"], ["китая", "кнр"]),
    "Турция": (["турецк*4"], ["турции"]),
    "Германия": (["немецк*4", "германск*4"], ["германии"]),
    "Италия": (["итальянск*4"], ["италии"]),
    "Испания": (["испанск*4"], ["испании"]),
    "Индия": (["индийск*4", "болливудск*4"], ["индии", "болливуда"]),
    "Канада": (["канадск*4"], ["канады"]),
    "Австралия": (["австралийск*4"], ["австралии"]),
    "Мексика": (["мексиканск*4"], ["мексики"]),
    "Беларусь": (["белорусск*4"], ["беларуси", "белоруссии"]),
    "Украина": (["украинск*4"], ["украины"]),
    "Казахстан": (["казахск*4", "казахстанск*4"], ["казахстана"]),
    "Бразилия": (["бразильск*4"], ["бразилии"]),
    "Ирландия": (["ирландск*4"], ["ирландии"]),
    "Швеция": (["шведск*4"], ["швеции"]),
    "Нидерланды": (["голландск*4", "нидерландск*4"], ["голландии", "нидерландов"]),
    "Норвегия": (["норвежск*4"], ["норвегии"]),
    "Кыргызстан": (["киргизск*4", "кыргызск*4"], ["киргизии", "кыргызстана"]),
    "Чехия": (["чешск*4"], ["чехии"]),
    "Узбекистан": (["узбекск*4"], ["узбекистана"]),
    "Дания": (["датск*4"], ["дании"]),
    "Израиль": (["израильск*4"], ["израиля"]),
    "Новая Зеландия": (["новозеландск*4"], []),
    "Бельгия": (["бельгийск*4"], ["бельгии"]),
    "Гонконг": (["гонконгск*4"], ["гонконга"]),
    "Таиланд": (["тайск*3", "таиландск*4"], ["таиланда"]),
    "Колумбия": (["колумбийск*4"], ["колумбии"]),
    "Малайзия": (["малайзийск*4"], ["малайзии"]),
    "Аргентина": (["аргентинск*4"], ["аргентины"]),
    "ЮАР": (["южноафриканск*4"], ["юар"]),
    "Австрия": (["австрийск*4"], ["австрии"]),
    "Польша": (["польск*4"], ["польши"]),
    "Венгрия": (["венгерск*4"], ["венгрии"]),
    "Финляндия": (["финск*4"], ["финляндии"]),
    "Молдова": (["молдавск*4"], ["молдовы"]),
    "Сербия": (["сербск*4"], ["сербии"]),
    "Греция": (["греческ*4"], ["греции"]),
    "Швейцария": (["швейцарск*4"], ["швейцарии"]),
    "Иран": (["иранск*4"], ["ирана"]),
    "Португалия": (["португальск*4"], ["португалии"]),
    "Болгария": (["болгарск*4"], ["болгарии"]),
    "Румыния": (["румынск*4"], ["румынии"]),
    "Армения": (["армянск*4"], ["армении"]),
    "Тайвань": (["тайваньск*4"], ["тайваня"]),
    "СССР": (["советск*4", "=ссср", "=совок"], ["ссср"]),
}

# групповые прилагательные -> набор стран
_COUNTRY_GROUPS: dict[str, tuple[list[str], list[str]]] = {
    "азиатские": (["азиатск*4"], ["Южная Корея", "Китай", "Япония", "Таиланд", "Тайвань", "Гонконг", "Индия", "Малайзия"]),
    "скандинавские": (["скандинавск*4"], ["Швеция", "Норвегия", "Дания", "Финляндия", "Исландия"]),
    "европейские": (["европейск*4"], ["Франция", "Германия", "Италия", "Испания", "Великобритания", "Швеция",
                                       "Норвегия", "Дания", "Польша", "Чехия", "Бельгия", "Нидерланды", "Ирландия"]),
}

_NUM_WORDS = {"один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
              "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10}
_AGE_PREFIXES = dict(zip(("одно", "двух", "трех", "четырех", "пяти", "шести", "семи", "восьми",
                          "девяти", "десяти", "одиннадцати", "двенадцати", "тринадцати",
                          "четырнадцати", "пятнадцати", "шестнадцати", "семнадцати"), range(1, 18)))
_DECADE_WORDS = {
    "нулевые": (2000, 2009), "нулевых": (2000, 2009), "двухтысячные": (2000, 2009), "двухтысячных": (2000, 2009),
    "девяностые": (1990, 1999), "девяностых": (1990, 1999), "девяностое": (1990, 1999),
    "восьмидесятые": (1980, 1989), "восьмидесятых": (1980, 1989),
    "семидесятые": (1970, 1979), "семидесятых": (1970, 1979),
    "шестидесятые": (1960, 1969), "шестидесятых": (1960, 1969),
    "пятидесятые": (1950, 1959), "пятидесятых": (1950, 1959),
}

_NOISE_RAW = """
хороший хорошее хорошие хорошую хорошая хорошего хороших классный классное классные классную прикольный прикольное
прикольные годный годное годные норм нормальный нормальное нормальные отличный отличное отличные жанр жанра жанре жанры
подобный подобное подобные такое такие вариант варианты вариантов штук штуки подборка подборку подборки список
фильмец фильмчик фильмы сериальчик картинка лента ленту видео контент плз знаю знает помню помнит смотрю смотрел смотрела
глянем поглядеть посмотрим посмотрю показать подсказать посоветовать подобрать найти искать выбрать давай давайте
слишком сильно особо сам самому самим что-то какое ищу чтонибудь пойдет подойдет подойдёт одновременно сразу нить
""".split()
NOISE: frozenset[str] = frozenset(w.replace("ё", "е") for w in _NOISE_RAW)

_NEG_MARKERS = {"без", "кроме", "исключая", "исключив", "помимо", "минус"}
# Повелительные формы: «исключи военный жанр», «уберите 2022 год». Сравнение по основе стеммера, поэтому
# «исключительно» (= только) отрицанием не считается.
_NEG_VERB_STEMS = {"исключ", "убер", "убра"}


def _neg_marker(w: str) -> bool:
    return w in _NEG_MARKERS or (w.isalpha() and stem_word(w) in _NEG_VERB_STEMS)
_NEG_NEUTRAL_VERBS = {"хочу", "хочется", "хотим", "хотел", "хотела", "смотреть", "люблю", "надо", "нужно", "нужен",
                      "нужна", "нужны", "показывай", "давай", "ищу"}
_NEG_DEGREE = {"очень", "слишком", "сильно", "особо", "особенно", "совсем", "чересчур", "так", "только", "просто",
               "менее", "более", "намного", "то"}
_NEG_JOINERS = {"и", "или", "ни", "да", "про", "о", "об", "а", "также", BND}
_NEG_TERMINATORS = {"но", "зато", "хочу", "хочется", "давай", "лучше", "чтобы", "где", "когда", "для", "с", "со",
                    "на", "в", "во", "из", "по", "ради", "хотел", "хотела", "нужно", "нужен", "нужна", "нужны"}
_OR_WORDS = {"или", "либо"}

# Фразы-ролей/людей, для которых в каталоге нет полей
# РЕЗЕРВНЫЙ ПУТЬ (T-0040): используется, если планировщик LLM недоступен
_ROLE_RE = re.compile(
    r"(режисс[её]р\w*|актер\w*|актёр\w*|актрис\w*|сценарист\w*|композитор\w*|продюсер\w*|оператор\w*|"
    r"в\s+главной\s+роли|в\s+главных\s+ролях|с\s+участием|в\s+ролях|от\s+режисс[её]ра|"
    r"студи[июяи]\s+[A-ZА-ЯЁ]\w+)", re.IGNORECASE)
_CAP_WORD = r"[A-ZА-ЯЁ][a-zа-яё]+(?:-[A-ZА-ЯЁ]?[a-zа-яё]+)?"
_CAP_PHRASE_RE = re.compile(rf"{_CAP_WORD}(?:\s+{_CAP_WORD}){{0,2}}")
# имя только после «с/со/от/снял/играет/сыграл»; после слов «фильм/сериал» заглавное слово -- чаще название
_NAME_AFTER_RE = re.compile(
    rf"(?:\b[сС]о?\s+|\b[Оо]т\s+|\b(?:снял\w*|снима\w*|играет|играют|сыграл\w*|роль\s+играет)\s+)"
    rf"({_CAP_WORD}(?:\s+{_CAP_WORD}){{0,2}})")
_TITLE_CHAIN_RE = re.compile(r"[A-ZА-ЯЁ]\w*\s+(?:из|и|в|во|на|для|о|об|про|без|над|под|с|со|к|от)\s+$")
_KNOWN_CAPS = {"новый", "новым", "новогодний", "новогодние", "рождество", "рождественский", "хэллоуин", "хеллоуин",
               "день", "дня", "года", "год", "москва", "москве", "москвы", "петербург", "петербурге", "париж", "париже",
               "нью-йорк", "сибирь", "сибири", "лондон", "лондоне", "россия", "россии", "сша", "ссср", "ивии", "иви"}
UNSUPPORTED_NAMES = "имена/студии отсутствуют в каталоге"
# студии и бренды, которых нет среди полей каталога (даже строчными буквами)
_BRANDS = {"пиксар", "pixar", "дисней", "диснея", "диснеевские", "диснеевский", "disney", "марвел", "marvel", "дримворкс",
           "dreamworks", "нетфликс", "netflix", "hbo", "амедиатека", "warner", "уорнер", "ghibli", "гибли", "студия-гибли",
           "союзмультфильм", "мосфильм", "ленфильм", "кинопоиск", "paramount", "парамаунт", "dc", "а24", "a24"}

# ---------------------------------------------------------------------------- словарь корпуса
@lru_cache(maxsize=1)
def _vocab() -> Optional[tuple[Counter, Counter]]:
    """(слова, стемы) из названий и синопсисов каталога -> частоты; None, если БД недоступна."""
    path = Path(__file__).resolve().parent.parent / "data" / "ivi.db"
    if not path.exists():
        return None
    try:
        items = load_catalog(str(path))
    except Exception:  # noqa: BLE001 -- словарь корпуса необязателен
        return None
    words: Counter = Counter()
    stems_: Counter = Counter()
    for it in items:
        for w in normalize(f"{it.title} {it.synopsis}").split():
            words[w] += 1
    for w, k in words.items():
        stems_[stem_word(w)] += k
    return words, stems_


def _corpus_freq(w: str) -> Optional[int]:
    """Частота слова (или его стема) в корпусе; None -- словарь недоступен."""
    v = _vocab()
    if v is None:
        return None
    return max(v[0].get(w, 0), v[1].get(stem_word(w), 0))


def _real_word(w: str) -> bool:
    """Слово встречается в корпусе достаточно часто -> это не опечатка."""
    v = _vocab()
    return v is not None and v[0].get(w, 0) >= FUZZY_REAL_WORD_FREQ


# ---------------------------------------------------------------------------- нечёткое сравнение
def _osa(a: str, b: str) -> int:
    """Расстояние Дамерау-Левенштейна (OSA): вставка/удаление/замена/перестановка соседних."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 3:
        return 9
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


# слова, которые нельзя «чинить» нечётким сравнением (близкие к триггерам настоящие слова)
_FUZZY_STOP = {"комета", "кометы", "комету", "комик", "комики", "комика", "мистер", "мистера", "мистеру", "мистеры",
               "военкомат", "драка", "драки", "драку", "драма", "драмы", "семейка", "семейки", "приключая",
               "тайна", "тайны", "тайну", "истории", "историю", "чешуя", "чешую", "русло", "руслан", "руслана",
               "русалка", "русалку", "русалки", "детство", "детства", "детстве", "нашей", "нашем", "нашу",
               "нашел", "нашла", "нашли", "боевых", "голливуд", "голливуде", "корень", "корнем", "корона", "короны",
               "корону", "корова", "коровы", "корабль", "корабли", "японка", "японку", "японец", "советую", "детектор", "детекторы",
               "советуй", "советы", "совет", "ребенок", "ребенка", "ребенку", "спортсмен", "спортсмена",
               "спортсмены", "спортом", "спорте", "спорта", "спортивный", "фильмы", "фильма", "фильмов", "фильмом"}

_COUNTRY_ADJECTIVE_ENDINGS = {
    "ая", "яя", "ую", "юю", "ые", "ие", "ое", "ее", "ый", "ий", "ой", "ым", "им", "ых", "их", "ою", "ею", "ей",
    "ого", "его", "ому", "ему", "ом", "ем", "ыми", "ими",
}

# Настроение -> жанры: МЯГКИЕ предпочтения (plan.soft_genres), не жёсткие фильтры.
# (название для reasons, префиксы слов запроса (без ё), жанры по убыванию уместности)
_MOODS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("уютное", ("уютн", "тепл", "душевн", "домашн", "ламповы"), ("Мелодрамы", "Семейные", "Комедии")),
    ("страшное", ("страшн", "жутк", "жуть", "пугающ", "пугат", "мурашк", "кошмарн"), ("Ужасы", "Триллеры")),
    ("смешное", ("смешн", "посмеят", "поржат", "ржач", "угарн", "весел", "похохота", "хохот"), ("Комедии",)),
    ("трогательное", ("плака", "поплака", "слез", "трогательн", "прослез", "рыда"), ("Драмы", "Мелодрамы")),
    ("захватывающее", ("захватыва", "адреналин", "напряженн", "динамичн"), ("Боевики", "Триллеры")),
    ("лёгкое", ("расслаб", "легк", "ненапряж", "отдохн", "непринужд"), ("Комедии", "Мелодрамы", "Семейные")),
    ("интеллектуальное", ("интеллектуальн", "поду", "умн", "философск"), ("Драмы", "Детективы", "Фантастика")),
    ("романтичное", ("романтичн", "романтическ"), ("Мелодрамы",)),
    ("загадочное", ("загадочн", "таинственн", "загадк"), ("Детективы", "Мистические", "Триллеры")),
    ("вдохновляющее", ("вдохновля", "мотивиру"), ("Драмы", "Биография", "Спорт")),
]
_MILD_SCARY = ("Мистические", "Триллеры", "Детективы")     # «страшное, но не слишком»

Ent = tuple  # ("genre","Комедии") | ("country","Франция") | ("countries",(…)) | ("tag",..) | ("cat",..) | ("kind",..) | ...


class _Matcher:
    def __init__(self) -> None:
        self.exact: dict[str, Ent] = {}
        self.prefix: list[tuple[str, int, Ent]] = []

    def add(self, spec: str, ent: Ent) -> None:
        if spec.startswith("="):
            w = normalize(spec[1:]) if " " in spec else spec[1:].lower().replace("ё", "е")
            self.exact.setdefault(w, ent)
            return
        m = re.match(r"^(.*?)\*(\d+)?$", spec)
        if not m:
            self.exact.setdefault(spec.lower().replace("ё", "е"), ent)
            return
        p = m.group(1).lower().replace("ё", "е")
        self.prefix.append((p, int(m.group(2)) if m.group(2) else 6, ent))

    def finalize(self) -> None:
        self.prefix.sort(key=lambda x: -len(x[0]))

    def _derived_adjective(self, w: str) -> Optional[Ent]:
        """«приключенческий» -> основа «приключен» жанра «Приключения»: прилагательное на -ческ-/-еск-
        от названия жанра или метки в любом роде, числе и падеже (основа по стеммеру проекта)."""
        if not w.isalpha():
            return None
        stem = stem_word(w)
        for suffix in ("ическ", "ческ", "еск"):
            base = stem[:-len(suffix)]
            if stem.endswith(suffix) and len(base) >= 5:
                for p, ms, ent in self.prefix:
                    if ent[0] in ("genre", "tag") and base.startswith(p) and len(base) - len(p) <= ms:
                        return ent
        return None

    def match(self, w: str) -> Optional[tuple[Ent, str]]:
        """-> (сущность, способ) где способ: exact | prefix | fuzzy; None если нет."""
        if w in self.exact:
            return self.exact[w], "exact"
        for p, ms, ent in self.prefix:
            if w.startswith(p) and len(w) - len(p) <= ms:
                return ent, "prefix"
        if derived := self._derived_adjective(w):
            return derived, "prefix"
        if (len(w) >= 5 and w.isalpha() and re.search(r"[а-я]", w) and w not in STOPWORDS and w not in _FUZZY_STOP
                and not _real_word(w)):
            best: Optional[tuple[int, int, Ent]] = None
            for p, ms, ent in self.prefix:
                # The shared adjective suffix adds no evidence for a particular country.
                root = p.removesuffix("ск") if ent[0] == "country" else p
                if len(root) < 5 or "-" in p:
                    continue
                thr = 1 if len(p) < 8 else 2
                for L in (len(p) - 1, len(p), len(p) + 1):
                    if L < 4 or L > len(w) or len(w) - L > ms + 1:
                        continue
                    if ent[0] == "country" and w[L:].removeprefix("ск") not in _COUNTRY_ADJECTIVE_ENDINGS:
                        continue
                    d = _osa(w[:L], p)
                    if 0 < d <= thr and w[0] == p[0] or (0 < d <= thr and len(p) >= 7):
                        cand = (d, -len(p), ent)
                        if best is None or cand[:2] < best[:2]:
                            best = cand
            for f, ent in self.exact.items():
                if len(f) >= 7 and f.isalpha() and abs(len(f) - len(w)) <= 1 and _osa(w, f) == 1:
                    cand = (1, -len(f), ent)
                    if best is None or cand[:2] < best[:2]:
                        best = cand
            if best:
                return best[2], "fuzzy"
        return None


def _build_matcher() -> _Matcher:
    m = _Matcher()
    for genre, specs in _GENRE_SPECS.items():
        if genre not in CANONICAL_GENRES:  # согласованность с data.py
            raise ValueError(f"неизвестный жанр в query.py: {genre}")
        for s in specs:
            m.add(s, ("genre", genre))
    # однословные формы из data.py (канонические + алиасы), напр. «Комедия», «Боевик», «Юмористические»
    for key, canon in list(GENRE_ALIASES.items()):
        k = normalize(key)
        if " " in k or k in _ALIAS_EXCLUDE or k in ("путешествия",):
            continue
        m.add("=" + k, ("genre", canon))
    for country, (adjs, nouns) in _COUNTRY_SPECS.items():
        for s in adjs:
            m.add(s, ("country", country))
        for n in nouns:
            m.add("=" + n, ("countryn", country))   # существительные: только после «из»/самостоятельные сокращения
    for gname, (adjs, members) in _COUNTRY_GROUPS.items():
        for s in adjs:
            m.add(s, ("countries", tuple(members)))
    # форматы, метки, категории
    for s in ("фильм*4", "кинофильм*3"):
        m.add(s, ("kind", "movie"))
    for s in ("сериал*4", "многосерийн*4", "мини-сериал*3", "минисериал*3", "теленовелл*3", "телесериал*3"):
        m.add(s, ("kind", "series"))
    for s in ("мультфильм*4", "мультик*3", "мультяшн*3", "=мульт", "=мульты", "мультипликацион*3"):
        m.add(s, ("cat", "Мультфильмы"))
    for s in ("мультсериал*3", "аниме-сериал*3"):
        m.add(s, ("multi", (("cat", "Мультфильмы"), ("kind", "series"))))
    for s in ("=шоу", "телешоу*2"):
        m.add(s, ("cat", "Шоу"))
    for s in ("=аниме", "=anime", "=анимэ"):
        m.add(s, ("tag", "Аниме"))
    for s in ("дорам*3", "=дорама", "=k-drama", "=kdrama"):
        m.add(s, ("tag", "Дорамы"))
    for s in ("латино*3", "латиноамериканск*4"):
        m.add(s, ("tag", "Латино"))
    m.add("экранизац*4", ("tag", "Экранизации"))
    m.add("комикс*3", ("tag", "По комиксам"))
    m.add("полнометражн*4", ("tag", "Полнометражные"))
    m.add("короткометражк*3", ("tag", "Короткометражки"))
    m.add("короткометражн*4", ("tag", "Короткометражки"))
    m.add("зарубежн*4", ("tag", "Зарубежные"))
    m.add("иностранн*4", ("tag", "Зарубежные"))
    # возраст
    for s in ("детск*3", "=детям", "=малышам", "=малышей", "=дошкольникам", "=детишкам"):
        m.add(s, ("age", 6))
    # ромком
    for s in ("=ромком", "=ромкомы", "=ромкома", "=ромкомов"):
        m.add(s, ("multi", (("genre", "Комедии"), ("genre", "Мелодрамы"))))
    # качество/свежесть/сортировка
    for s in ("лучш*3", "=топ", "=топы", "=топовые", "=топовый", "=топового", "хит*4", "шедевр*4", "популярн*4",
              "=топчик", "=лучшее"):
        m.add(s, ("sort", "rating"))
    for s in ("высокорейтингов*3", "высокооцен*6", "=рейтинговые", "=рейтинговый"):
        m.add(s, ("rating_min", HIGH_RATING))
    for s in ("низкорейтингов*3", "низкооцен*6", "=слабые"):
        m.add(s, ("rating_max", LOW_RATING))
    for s in ("новинк*3", "свеж*5", "недавн*4", "=новье", "=новенькое", "=новое", "=последние", "=современные"):
        m.add(s, ("recent", None))
    for s in ("=старое", "=старые", "=старый", "=старая", "старинн*4", "классик*3", "классическ*4", "=ретро",
              "винтаж*3", "олдскул*3", "=старенькое", "=старенькие"):
        m.add(s, ("old", None))
    m.finalize()
    return m


_M = _build_matcher()
_TAGS_OK = set(TAG_VALUES)
assert {"Аниме", "Дорамы", "Латино", "Экранизации", "По комиксам", "Полнометражные", "Короткометражки",
        "Зарубежные"} <= _TAGS_OK

_FOR_KIDS_PAIRS = {("для", "детей"), ("для", "ребенка"), ("для", "ребенку"), ("для", "малышей"),
                   ("для", "малыша"), ("для", "малышам"), ("для", "детишек"), ("для", "деток"),
                   ("для", "дошкольников"), ("с", "малышом"), ("для", "самых")}


# ---------------------------------------------------------------------------- токены
@dataclass
class _Tok:
    t: str
    src: int
    used: bool = False
    name: bool = False       # часть имени (актёр/режиссёр) -> UNSUPPORTED


_RANGE_DASH = re.compile(r"(?<!\d)(\d{4})\s*[\u2010-\u2015\u2212\-]\s*(\d{4})(?!\d)")


def _prep(raw: str) -> tuple[list[str], list[str]]:
    """-> (слова, пометки EN->RU). Диапазоны с длинным тире нормализуются ДО text.normalize."""
    s = normalize_numbers(strip_invisible(raw).lower().replace("ё", "е"))
    s = _RANGE_DASH.sub(r"\1-\2", s)
    s = re.sub(r"\s*/\s*", " или ", s)
    s = re.sub(r"(\d)[.,](\d)", r"\1dot\2", s)
    s = re.sub(r"(\d+)\s*\+", r"\1plus ", s)
    s = re.sub(r"[,;.!?()\[\]:\\\n]+", f" {BND} ", s)
    words = normalize(s).split()
    notes: list[str] = []
    if any(is_en_word(w) for w in words):
        words, notes = translate_en(words)
    return words, notes


def _split_tokens(words: list[str]) -> list[_Tok]:
    out: list[_Tok] = []
    for i, w in enumerate(words):
        if "-" in w and not re.match(r"^\d", w) and not _M.match(w) and not re.match(r"^топ-\d+$", w):
            parts = [p for p in w.split("-") if p]
            for p in parts:
                out.append(_Tok(p, i))
        else:
            out.append(_Tok(w, i))
    return out


def _num(w: str) -> Optional[float]:
    m = re.match(r"^(\d+)(?:dot(\d+))?$", w)
    if m:
        return float(m.group(1) + ("." + m.group(2) if m.group(2) else ""))
    return None


def _year(w: str) -> Optional[int]:
    if re.match(r"^(?:19|20)\d\d$", w):
        return int(w)
    return None


def _decade(w: str) -> Optional[tuple[int, int]]:
    if w in _DECADE_WORDS:
        return _DECADE_WORDS[w]
    m = re.match(r"^(\d{4})-?(?:х|е|ые|ых|ми)$", w)
    if m and int(m.group(1)) % 10 == 0:
        a = int(m.group(1))
        return a, a + 9
    m = re.match(r"^(\d{2})-?(?:х|е|ые|ых|ми)$", w)
    if m:
        yy = int(m.group(1))
        if yy % 10 == 0:
            a = (2000 if yy <= 10 else 1900) + yy
            return a, a + 9
    return None


def _lower_age(n: int) -> int:
    """«без N+» -> максимально допустимый возраст из набора каталога строго меньше N."""
    lower = [a for a in AGE_STEPS if a < n]
    return lower[-1] if lower else 0


# ---------------------------------------------------------------------------- неподдерживаемые атрибуты
_UNS_PRE = {"до", "от", "около", "на", "за", "длиной", "не", "более", "менее", "больше", "меньше", "максимум",
            "минимум", "примерно", "всего", "чуть", "где-то", "хотя", "бы"}
_UNS_MESSAGES = {
    "duration": ("длительность", "в каталоге нет данных о длительности"),
    "episodes": ("число серий/сезонов", "в каталоге нет данных о числе серий и сезонов"),
    "votes": ("число голосов/просмотров", "в каталоге нет данных о числе голосов и просмотров"),
}
_DUR_ADJ = re.compile(r"^(коротк(?!омет)\w*|коротеньк\w*|длинн\w*|долг(?:ий|ие|ое|ая|ую|их)|продолжительн\w*|"
                      r"хронометраж\w*|длительност\w*|длиной|метраж\w*)$")
_VOTE_WORD = re.compile(r"^(голос\w*|просмотр\w*|отзыв\w*|оценок|лайк\w*)$")


def _mark_unsupported_attrs(toks: list["_Tok"], st: "_State", use) -> None:
    """Длительность, число серий/сезонов, голоса/просмотры: в каталоге этих полей нет.
    Слова помечаются использованными (не попадают в semantic_text), фраза -> unparsed и reasons."""
    n = len(toks)
    found: dict[str, list[str]] = {}

    def flag(kind: str, idxs: list[int]) -> None:
        idxs = sorted(set(idxs))
        found.setdefault(kind, []).append(" ".join(toks[i].t.replace("dot", ".") for i in idxs))
        use(*idxs)

    def pre(i: int) -> list[int]:
        out = []
        j = i - 1
        while j >= 0 and not toks[j].used and toks[j].t in _UNS_PRE and len(out) < 3:
            out.append(j)
            j -= 1
        return out

    for i in range(n):
        if toks[i].used:
            continue
        w = toks[i].t
        v = _num(w)
        isnum = v is not None or w in _NUM_WORDS or w in ("полтора", "пару", "пара", "пол")
        nx = toks[i + 1].t if i + 1 < n and not toks[i + 1].used else ""
        if re.match(r"^\d+-?(минутн\w*|часов\w*)$", w):
            flag("duration", [i] + pre(i))
        elif re.match(r"^\d+-?(серийн\w*|сезонн\w*)$", w):
            flag("episodes", [i] + pre(i))
        elif isnum and re.match(r"^(минут\w*|мин|час\w*)$", nx):
            small = (v is not None and v <= 6) or w in _NUM_WORDS or w in ("полтора", "пару", "пара")
            if nx.startswith(("мин",)) or pre(i) or (small and nx.startswith("час")):
                flag("duration", [i, i + 1] + pre(i))
        elif isnum and re.match(r"^(сер(?:ий|ии|ия|ию|иям)|сезон\w*|эпизод\w*)$", nx):
            flag("episodes", [i, i + 1] + pre(i))
        elif w in ("серий", "серии", "сезонов", "эпизодов") and i > 0 and toks[i - 1].t in (
                "много", "мало", "немного", "коротких", "короткие", "длинных", "длинные", "небольшое", "огромное"):
            flag("episodes", [i - 1, i])
        elif _DUR_ADJ.match(w):
            near_series = any(0 <= k < n and toks[k].t.startswith(("сериал", "мультсериал", "телесериал"))
                              for k in range(i - 2, i + 3))
            flag("episodes" if near_series and not w.startswith(("коротк", "коротеньк")) else "duration", [i])
        elif w == "по" and i + 1 < n:
            for k in range(i + 1, min(n, i + 4)):
                if toks[k].used:
                    break
                if _VOTE_WORD.match(toks[k].t):
                    flag("votes", list(range(i, k + 1)))
                    break
        elif re.match(r"^(голосов|голоса|голосам|проголосовавш\w*)$", w):
            flag("votes", [i])
    for kind, phrases in found.items():
        label, why = _UNS_MESSAGES[kind]
        ph = ", ".join(dict.fromkeys(phrases))
        st.unparsed.append(f"UNSUPPORTED: {label} ({ph})")
        st.unsupported.append(f"UNSUPPORTED: {label} («{ph}») -- {why}; условие не применено")


# ---------------------------------------------------------------------------- основной разбор
class _State:
    def __init__(self) -> None:
        self.c = Constraints()
        self.notes: list[str] = []        # трассировка найденных условий
        self.unparsed: list[str] = []
        self.unsupported: list[str] = []
        self.not_terms: list[str] = []
        self.top_n: Optional[int] = None
        self.sort_rating = False
        self.sort_year: Optional[str] = None
        self.genre_seq: list[tuple[int, str, bool]] = []   # (позиция токена, жанр, «или» с предыдущим)
        self.matched_filters: list[str] = []
        self.weak_only_kind = True
        self.recent = False
        self.old = False
        self.abs_year = False             # явный год/десятилетие/диапазон в запросе
        self.explicit_min = False
        self.explicit_max = False
        self.name_terms: list[str] = []

    def note(self, s: str) -> None:
        self.notes.append(s)


def _is_kids_pair(prev: str, cur: str) -> bool:
    return (prev, cur) in _FOR_KIDS_PAIRS


def _sentence_start(raw: str, pos: int) -> bool:
    pre = raw[:pos].rstrip(" \t«\"“„(-")
    return not pre or pre[-1] in ".!?\n"


def _detect_names(raw: str) -> tuple[list[str], list[str]]:
    """UNSUPPORTED-упоминания: -> (фразы-имена как в запросе, слова-роли).

    Имя -- заглавная фраза после «с/от/режиссёр/актёр/снял/играет»; либо фраза из двух и более заглавных слов
    (не названия из корпуса); либо латинское слово с заглавной буквы (бренд/студия) не в начале предложения;
    либо заглавное слово не в начале предложения, которого нет ни в словаре запросов, ни в корпусе каталога.
    «Игра престолов» именем не считается: «Игра» -- слово из названий корпуса."""
    names: list[str] = []
    roles: list[str] = []
    if not raw or raw.isupper():
        return names, roles

    def add(phrase: str) -> None:
        phrase = phrase.strip()
        if phrase and phrase not in names:
            names.append(phrase)

    for m in re.finditer(r"[\w\-]+", raw):
        if normalize(m.group()) in _BRANDS:
            add(m.group())
    for m in _ROLE_RE.finditer(raw):
        roles.append(m.group(1).strip())
        tail = raw[m.end():]
        mm = re.match(r"\s*(" + _CAP_PHRASE_RE.pattern + ")", tail)
        if mm:
            add(mm.group(1))
    for m in _NAME_AFTER_RE.finditer(raw):
        phrase = m.group(1)
        if m.start(1) == 0:
            continue
        words = [normalize(w) for w in phrase.split()]
        if all(_known_word(w) for w in words):
            continue
        add(phrase)
    for m in _CAP_PHRASE_RE.finditer(raw):
        phrase = m.group(0)
        words = [normalize(w) for w in phrase.split()]
        if all(_known_word(w, True) for w in words):
            continue
        first = _sentence_start(raw, m.start())
        latin = bool(re.match(r"[A-Za-z]", phrase))
        if len(words) >= 2:
            if not first or latin or not any(_known_word(w, True) for w in words):
                add(phrase)
            continue
        if first or _TITLE_CHAIN_RE.search(raw[:m.start()]):
            continue
        if latin:
            if words[0] not in EN_WORDS:
                add(phrase)
            continue
        if _corpus_freq(words[0]) == 0:        # заглавное, не в начале, нет в корпусе -> вероятное имя
            add(phrase)
    return names, roles


def _known_word(w: str, corpus: bool = False) -> bool:
    if not w:
        return True
    if w in _KNOWN_CAPS or w in STOPWORDS or w in NOISE or w in EN_WORDS:
        return True
    if _M.match(w) is not None:
        return True
    if find_concepts(w, "q"):
        return True
    if corpus:
        f = _corpus_freq(w)
        return f is not None and f >= 3
    return False


def genre_conflicts(c: Constraints) -> list[str]:
    conflicts = [f"CONFLICT: жанр «{genre}» одновременно запрошен и исключён"
                 for genre in sorted(c.genres_all & c.genres_not)]
    conflicts.extend(f"CONFLICT: жанр «{genre}» одновременно в «или» и в исключениях"
                     for genre in sorted(c.genres_any & c.genres_not))
    return conflicts


def parse_query(raw: str) -> QueryPlan:
    raw = raw or ""
    st = _State()
    c = st.c
    raw = strip_invisible(raw)
    words, en_notes = _prep(raw)
    toks = _split_tokens(words)
    n = len(toks)

    # ---- UNSUPPORTED: люди/студии
    names, roles = _detect_names(raw)
    name_words = [normalize(w) for ph in names for w in ph.split()]
    for ph in names:
        pw = [normalize(w) for w in ph.split()]
        for i in range(n):
            if [t.t for t in toks[i:i + len(pw)]] == pw:
                for t in toks[i:i + len(pw)]:
                    t.used = True
                    t.name = True
    for i, t in enumerate(toks):
        if re.match(r"^(режисс[её]р\w*|актер\w*|актрис\w*|сценарист\w*|композитор\w*|продюсер\w*|оператор\w*)$", t.t):
            t.used = True
    if roles or names:
        label = ", ".join(names) if names else ", ".join(roles)
        st.unparsed.append(f"UNSUPPORTED: {label} ({UNSUPPORTED_NAMES})")
        st.unsupported.append(
            "UNSUPPORTED: " + (f"«{label}»" if names else f"упоминание роли «{label}»") +
            f" -- {UNSUPPORTED_NAMES} (нет данных об актёрах, режиссёрах и студиях); условие не применено")
    st.name_terms = sorted({w for w in name_words if w})

    def free(i: int) -> bool:
        return 0 <= i < n and not toks[i].used

    def use(*idx: int) -> None:
        for i in idx:
            if 0 <= i < n:
                toks[i].used = True

    # ---- UNSUPPORTED: длительность, число серий, голоса
    _mark_unsupported_attrs(toks, st, use)

    # ---- 1. числовые конструкции
    # топ N / N лучших / N фильмов
    for i in range(n):
        if not free(i):
            continue
        t = toks[i].t
        m = re.match(r"^топ-?(\d+)$", t)
        if m:
            st.top_n = int(m.group(1))
            st.sort_rating = True
            use(i)
            continue
        if t == "топ" and free(i + 1) and (_num(toks[i + 1].t) or toks[i + 1].t in _NUM_WORDS):
            v = _num(toks[i + 1].t)
            st.top_n = int(v) if v is not None else _NUM_WORDS[toks[i + 1].t]
            st.sort_rating = True
            use(i, i + 1)
            continue
        v = _num(t)
        wv = _NUM_WORDS.get(t)
        if (v is not None and v == int(v) and 1 <= v <= 50) or wv:
            nxt = toks[i + 1].t if i + 1 < n else ""
            if re.match(r"^(лучш|фильм|сериал|мультфильм|вариант|штук|картин|рекомендац|кино|самы)", nxt):
                if not (nxt.startswith("фильм") and v is not None and v > 30):
                    st.top_n = int(v) if v is not None else wv
                    use(i)
    # рейтинг
    _MIN_W = {"выше", "больше", "от", "более", "свыше", "минимум", "плюс", "лучше"}
    _MAX_W = {"ниже", "меньше", "менее", "до", "хуже", "максимум"}
    point_units = {"балл", "балла", "баллов"}
    _FILL_W = {"не", "хотя", "бы", "как", "минимальный", "минимальная", "оценка", "рейтинг", "по", "шкале", "из",
               "быть", "был", "чем", "иви"}
    i = 0
    while i < n:
        t = toks[i].t
        if toks[i].used or not re.match(r"^(рейтинг\w*|оценк\w*|оценок)$", t):
            i += 1
            continue
        # «рейтинг 18+» / «без рейтинга 16+» -- возрастной рейтинг, не оценка: разберёт блок возраста
        if i + 1 < n and re.match(r"^(0|12|16|18)plus$", toks[i + 1].t):
            i += 1
            continue
        mode: Optional[str] = None
        exclusive = False
        ok = False
        k = i + 1
        while k < n and k <= i + 5 and not toks[k].used:
            w = toks[k].t
            neg_prev = k > i + 1 and toks[k - 1].t == "не"
            if w in _MAX_W:
                mode = "min" if neg_prev else "max"
                exclusive = not neg_prev and w in {"ниже", "меньше", "менее", "хуже"}
                k += 1
                continue
            if w in _MIN_W:
                higher = w in {"выше", "больше", "более", "свыше", "лучше"}
                mode = "max" if neg_prev and higher else "min"
                exclusive = not neg_prev and higher
                k += 1
                continue
            v = _num(w)
            has_plus = False
            if v is None and re.match(r"^(\d+(?:dot\d+)?)plus$", w):
                v, has_plus = _num(w[:-4]), True
            if v is not None and 0 <= v <= 10:
                # «9 и выше / 6 и ниже»: хвост поглощается
                end = k + 1 if free(k + 1) and toks[k + 1].t in point_units else k
                tail = toks[end + 1].t if free(end + 1) else ""
                tail2 = toks[end + 2].t if free(end + 2) else ""
                if tail in ("и", "или", "а") and tail2 in (_MIN_W | _MAX_W | {"выше", "ниже"}):
                    mode = "max" if tail2 in _MAX_W else "min"
                    exclusive = False
                    end += 2
                elif tail in _MIN_W | _MAX_W and not has_plus:
                    if tail in ("выше", "больше", "более", "плюс", "лучше"):
                        mode = "min"
                        end += 1
                    elif tail in ("ниже", "меньше", "менее", "хуже"):
                        mode = "max"
                        end += 1
                if has_plus:
                    mode = "min"
                    exclusive = False
                if mode == "max":
                    c.constrain_rating(maximum=v, exclusive=exclusive)
                    st.note(f"Рейтинг {'<' if exclusive else '≤'} {v:g} (поле rating, rating_max)")
                else:
                    c.constrain_rating(minimum=v, exclusive=exclusive)
                    st.sort_rating = True
                    st.note(f"Рейтинг {'>' if exclusive else '≥'} {v:g} (поле rating)")
                use(i, *range(i + 1, end + 1))
                mode = None
                ok = True
                k = end + 1
                # «от 7 до 9»: второе число задаёт верхнюю границу
                if (free(k) and toks[k].t == "до" and free(k + 1)
                        and (v2 := _num(toks[k + 1].t)) is not None and 0 <= v2 <= 10):
                    c.constrain_rating(maximum=v2)
                    st.note(f"Рейтинг ≤ {v2:g} (поле rating, rating_max)")
                    use(k, k + 1)
                    k += 2
                    if free(k) and toks[k].t in point_units:
                        use(k)
                        k += 1
                break
            if w in _FILL_W:
                k += 1
                continue
            break
        if ok:
            i = k
            continue
        # качественная оценка соседних слов
        lo, hi = max(0, i - 3), min(n, i + 4)
        val = None
        for k in range(lo, hi):
            w = toks[k].t
            if toks[k].used and k != i:
                continue
            if re.match(r"^(высок|отличн|максимальн|наивысш|топов|лучш|рекордн|самы)", w):
                val = max(val or 0, HIGH_RATING) if not w.startswith("самы") else val
                if not w.startswith("самы"):
                    use(k)
            elif re.match(r"^(хорош|достойн|приличн|годн|неплох)", w):
                val = max(val or 0, GOOD_RATING)
                use(k)
        use(i)
        st.sort_rating = True
        if val:
            c.constrain_rating(minimum=val)
            st.note(f"Высокий рейтинг: rating ≥ {val:g} и сортировка по рейтингу (поле rating)")
        else:
            st.note("Упоминание рейтинга: сортировка по рейтингу (поле rating)")
        i += 1

    # годы и десятилетия
    def skip_year_word(j: int) -> int:
        if j < n and not toks[j].used and toks[j].t in ("года", "году", "год", "г", "годов", "годы", "годах", "годе", "включительно"):
            toks[j].used = True
            return j + 1
        return j

    _UP = {"позже", "позднее", "новее", "выше", "больше", "свежее", "позднее", "позже"}
    _DOWN = {"раньше", "ранее", "старше", "ниже", "меньше", "древнее", "старее"}
    _THEME_PREV = {"про", "о", "об", "эпохи", "эпоху", "эпоха", "времена", "времен", "духе", "ностальгия", "ностальгию",
                   "ностальгии", "сеттинг", "сеттинге", "атмосфера", "атмосферу"}
    abs_specs: list[tuple[int, int]] = []     # явные годы/десятилетия/диапазоны -> объединение
    cmp_min: Optional[int] = None
    cmp_max: Optional[int] = None
    next_excluded = -1

    def cmp_lo(v: int) -> None:
        nonlocal cmp_min
        cmp_min = v if cmp_min is None else max(cmp_min, v)

    def cmp_hi(v: int) -> None:
        nonlocal cmp_max
        cmp_max = v if cmp_max is None else min(cmp_max, v)

    i = 0
    while i < n:
        if toks[i].used:
            i += 1
            continue
        t = toks[i].t
        mr = re.match(r"^((?:19|20)\d\d)-((?:19|20)\d\d)$", t)
        y = _year(t)
        dec = _decade(t)
        if not mr and y is None and dec is None:
            i += 1
            continue
        lo, hi = sorted(map(int, mr.groups())) if mr else ((y, y) if y is not None else dec)
        p1 = toks[i - 1].t if i > 0 and not toks[i - 1].used else ""
        p2 = toks[i - 2].t if i > 1 and not toks[i - 2].used else ""
        negative_prefix = 1 if p1 == "не" or _neg_marker(p1) or i == next_excluded else 0
        if (p2 == "не" or _neg_marker(p2)) and p1 in {"в", "из", "с", "от"}:
            negative_prefix = 2
        if negative_prefix:
            end = i
            if free(i + 1) and toks[i + 1].t in {"по", "до"} and free(i + 2):
                last_year = _year(toks[i + 2].t)
                if last_year is not None:
                    lo, hi = sorted((lo, last_year))
                    end += 2
            c.year_ranges_not.add((lo, hi))
            use(*range(i - negative_prefix, end + 1))
            i = skip_year_word(end + 1)
            if free(i) and toks[i].t in {"и", "или", "ни"}:
                next_excluded = i + 1
            continue
        if mr:
            abs_specs.append((lo, hi))
            use(i)
            i = skip_year_word(i + 1)
            continue
        # «про 90-е» / «в стиле 90-х»: сеттинг сюжета, а не год выпуска -> остаётся в тексте (понятие nineties)
        if y is None and (p1 in _THEME_PREV or (p2 == "в" and p1 == "стиле")):
            st.note(f"«{t}» после «{p1}» -- тема/эпоха сюжета, а не год выпуска: остаётся в смысловом тексте")
            i += 1
            continue
        used_prev = 0
        mn: Optional[int] = None
        mx: Optional[int] = None
        absolute = False
        if p1 in ("до", "раньше", "ранее", "старше"):
            # «от 2010 до 2020» -- включительно
            incl = p1 == "до" and i >= 2 and toks[i - 2].used and _year(toks[i - 2].t) is not None
            mx = hi if incl else lo - 1
            used_prev = 1
            if p2 == "не":
                mn, mx, used_prev = lo, None, 2
        elif p1 == "по":
            mx = hi
            used_prev = 1
        elif p1 in ("после", "позже", "позднее", "новее", "свыше"):
            mn = hi + 1 if (y is not None or dec) else lo
            used_prev = 1
            if p2 == "не":
                mn, mx, used_prev = None, hi, 2
        elif p1 in ("с", "от", "начиная"):
            mn = lo
            used_prev = 1
        elif p1 in ("в", "за", "на"):
            absolute = True
            used_prev = 1
        else:
            absolute = True
        use(i)
        j = skip_year_word(i + 1)
        # «2010 года и позже», «90-х и новее»: хвост сравнения поглощается
        k = j
        if k < n and not toks[k].used and toks[k].t in ("и", "или", "а"):
            k += 1
        if k < n and not toks[k].used and toks[k].t in (_UP | _DOWN) and mn is None and mx is None:
            if toks[k].t in _UP:
                mn, absolute = lo, False
            else:
                mx, absolute = hi, False
            use(*range(j, k + 1))
        if p2 == "не" and p1 in ("раньше", "ранее", "старше"):
            mn, mx, used_prev, absolute = lo, None, 2, False
        if absolute:
            abs_specs.append((lo, hi))
        if mn is not None:
            cmp_lo(mn)
        if mx is not None:
            cmp_hi(mx)
        if used_prev:
            use(i - 1)
            if used_prev == 2:
                use(i - 2)
        i += 1
    if abs_specs:
        lo_all = min(a_ for a_, _ in abs_specs)
        hi_all = max(b_ for _, b_ in abs_specs)
        c.year_min = lo_all if cmp_min is None else max(lo_all, cmp_min)
        c.year_max = hi_all if cmp_max is None else min(hi_all, cmp_max)
        st.abs_year = True
        if len(abs_specs) > 1:
            st.note("Несколько периодов (" + ", ".join(f"{a_}–{b_}" for a_, b_ in abs_specs) +
                    ") объединены в охватывающий диапазон (min/max)")
    else:
        c.year_min, c.year_max = cmp_min, cmp_max
    st.explicit_min = c.year_min is not None
    st.explicit_max = c.year_max is not None
    if c.year_min is not None or c.year_max is not None:
        a = c.year_min if c.year_min is not None else "…"
        b = c.year_max if c.year_max is not None else "…"
        st.note(f"Годы: {a}–{b} (поля year_from/year_to)")

    # «самые новые», «самых старых», «новейшие»: порядок по году без окна новинок
    _ADJ = r"(?:ий|ый|ой|ая|ое|ее|ую|юю|ые|ие|ых|их|ого|его|ом|ем|ому|ему|ыми|ими|ым|им)"
    for i in range(n):
        if not free(i):
            continue
        t = toks[i].t
        pair = (t.startswith("самы") or t == "наиболее") and free(i + 1)
        word = toks[i + 1].t if pair else t
        if re.match(rf"^(?:новейш{_ADJ}|(?:нов|свеж|поздн){_ADJ})$", word) and (pair or word.startswith("новейш")):
            st.sort_year = "year_desc"
        elif re.match(rf"^(?:старейш{_ADJ}|(?:стар|ранн|давн){_ADJ})$", word) and (pair or word.startswith("старейш")):
            st.sort_year = "year_asc"
        else:
            continue
        use(i, i + 1) if pair else use(i)
        st.note(f"Сортировка по году: «{t}{' ' + word if pair else ''}» (поле year_from)")

    # «сначала новые/старые»
    for i in range(n - 1):
        if toks[i].t in ("сначала", "сперва") and free(i) and free(i + 1):
            nxt = toks[i + 1].t
            if re.match(r"^(нов|свеж)", nxt):
                st.sort_year = "year_desc"
                use(i, i + 1)
                st.note("Сортировка: сначала новые (поле year_from)")
            elif re.match(r"^(стар|давн)", nxt):
                st.sort_year = "year_asc"
                use(i, i + 1)
                st.note("Сортировка: сначала старые (поле year_from)")

    # возраст «N+»
    _AGE_CTX = {"рейтинга", "рейтинг", "возраста", "возрастного", "возрастной", "ограничения", "ограничение", "по"}
    for i in range(n):
        if not free(i):
            continue
        m = re.match(r"^(\d+)plus$", toks[i].t)
        if not m:
            continue
        v = int(m.group(1))
        j = i - 1
        while j >= 0 and toks[j].t in _AGE_CTX:
            j -= 1
        neg = j >= 0 and toks[j].t in ("без", "не", "кроме") and not toks[j].used
        if neg:
            c.age_max = _lower_age(v) if c.age_max is None else min(c.age_max, _lower_age(v))
            use(i, *range(j, i))
            st.note(f"Возраст: без {v}+ → age_max={_lower_age(v)} (поле age)")
        elif v in (0, 6, 12, 16):
            c.age_max = v if c.age_max is None else min(c.age_max, v)
            use(i)
            st.note(f"Возраст {v}+ → age_max={v} (поле age)")
        elif v == 18:
            use(i)
            st.note("«18+» не ограничивает выборку: в каталоге 18+ -- верхняя возрастная градация (age_max не задан)")
        else:
            use(i)

    # «до 6 лет», «ребёнку 4 года», «для 8-летнего»: возраст зрителя -> ближайшая градация каталога
    _AGE_HINT = ("ребен", "малыш", "дет", "дочк", "сын", "внук", "возраст", "подрост", "дошколь", "школьн", "кроха",
                 "карапуз", "до", "для", "от", "с", "лет")
    for i in range(n):
        if toks[i].used and not re.match(r"^\d", toks[i].t):
            continue
        t = toks[i].t
        compound, separator, ending = t.partition("летн")
        if separator and compound in _AGE_PREFIXES and i + 1 < n:
            family = ("ребен", "доч", "сын", "дет", "подрост", "вну", "малыш")
            before = [tok.t for tok in toks[max(0, i - 4):i]]
            audience = "для" in before[-2:] or (ending in ("ему", "ей", "им") and
                       any(word.startswith(("показ", "посовет", "подобра", "подбери")) for word in before))
            if audience and toks[i + 1].t.startswith(family):
                maximum = max(age for age in AGE_STEPS if age <= _AGE_PREFIXES[compound])
                c.age_max = maximum if c.age_max is None else min(c.age_max, maximum)
                use(i, i + 1)
                st.note(f"Возраст зрителя {_AGE_PREFIXES[compound]} → возрастная метка до {maximum}+ (поле age)")
                continue
        mm = re.match(r"^(\d+)-?(?:лет\w*|год\w*)$", t)
        if mm:
            num, span = int(mm.group(1)), 1
        else:
            v = _num(t)
            num = int(v) if v is not None and v == int(v) else _NUM_WORDS.get(t)
            nx = toks[i + 1].t if i + 1 < n else ""
            if num is None or toks[i].used or not re.match(r"^(лет|года|год|летнего|летней|летних|летний)$", nx):
                continue
            span = 2
        if not 0 <= num <= 18:
            continue
        after = toks[i + span].t if i + span < n else ""
        if after in ("назад", "спустя", "подряд", "после", "до"):
            continue
        prev = [toks[k].t for k in (i - 1, i - 2) if k >= 0]
        if not any(p.startswith(_AGE_HINT) for p in prev):
            continue
        if num >= 18:
            use(i, *(i + 1 for _ in range(span - 1)))
            continue
        step = (0 if num == 0 else 6) if num <= 6 else max(a_ for a_ in AGE_STEPS if a_ <= num)
        c.age_max = step if c.age_max is None else min(c.age_max, step)
        use(i, *(i + 1 for _ in range(span - 1)))
        st.note(f"Возраст зрителя {num} → ближайшая градация каталога age_max={step} (поле age)")

    # фразы «для детей» и т.п.
    for i in range(n - 1):
        if free(i) and free(i + 1) and _is_kids_pair(toks[i].t, toks[i + 1].t):
            neg = i > 0 and toks[i - 1].t in ("не", "без") and not toks[i - 1].used
            if neg:
                st.unparsed.append("не для детей")
                st.notes.append("NOTE: «не для детей» -- в контракте нет нижней границы возраста; условие не применено")
                use(i - 1, i, i + 1)
            else:
                c.age_max = 6 if c.age_max is None else min(c.age_max, 6)
                use(i, i + 1)
                st.note("Аудитория «для детей» → age_max=6 (поле age)")
    for i in range(n - 1):
        if free(i) and free(i + 1) and toks[i].t == "для" and toks[i + 1].t in ("взрослых", "взрослого"):
            use(i, i + 1)
            if any(t_.t == "18plus" for t_ in toks):
                st.note("«Для взрослых 18+» -- возрастное условие, а не метка «Для взрослых» (метка не применена)")
            else:
                c.tags_all.add("Для взрослых")
                st.note("Метка «Для взрослых» (поле tags)")
        if free(i) and free(i + 1) and toks[i].t == "для" and toks[i + 1].t in ("всей", "всех") and i + 2 < n and toks[i + 2].t.startswith("семь"):
            c.genres_all.add("Семейные")
            st.genre_seq.append((i, "Семейные", False))
            use(i, i + 1, i + 2)
            st.note("Жанр «Семейные» (поле genres)")

    # ---- 2. словарные сущности (+ биграммы)
    ents: dict[int, tuple[Ent, str, int]] = {}      # индекс -> (ent, how, span)
    # заглавные слова не в начале предложения -- имена/бренды: нечёткой коррекции не подлежат
    cap_mid = {normalize(m_.group()) for m_ in re.finditer(r"[A-ZА-ЯЁ][a-zа-яё]+", raw)
               if not _sentence_start(raw, m_.start())}
    for i in range(n):
        if toks[i].used:
            continue
        t = toks[i].t
        nxt = toks[i + 1].t if i + 1 < n and not toks[i + 1].used else ""
        if t in ("про", "о", "об") and nxt in ("животных", "зверей", "зверушек"):
            ents[i] = (("genre", "Про животных"), "exact", 2)
            continue
        if t == "всех" and nxt == "времен":
            toks[i].used = toks[i + 1].used = True
            continue
        if t == "реалити" and nxt == "шоу":
            ents[i] = (("genre", "Реальное ТВ"), "exact", 2)
            continue
        if t == "реальное" and nxt == "тв":
            ents[i] = (("genre", "Реальное ТВ"), "exact", 2)
            continue
        if t in ("тру", "true") and nxt == "крайм":
            ents[i] = (("genre", "Тру-крайм"), "exact", 2)
            continue
        if t == "ток" and nxt == "шоу":
            ents[i] = (("genre", "Ток-шоу"), "exact", 2)
            continue
        if t == "западные" and nxt.startswith("мультфильм"):
            ents[i] = (("tag", "Западные мультфильмы"), "exact", 2)
            continue
        if t == "российские" and nxt.startswith("мультфильм"):
            ents[i] = (("multi", (("country", "Россия"), ("cat", "Мультфильмы"))), "exact", 2)
            continue
        if t == "научная" and nxt.startswith("фантастик"):
            ents[i] = (("genre", "Фантастика"), "exact", 2)
            continue
        if t == "по" and nxt.startswith("комикс"):
            ents[i] = (("tag", "По комиксам"), "exact", 2)
            continue
        if t in ("из",) and nxt:
            mm = _M.match(nxt)
            if mm and mm[0][0] in ("countryn", "country"):
                ents[i] = (("country", mm[0][1]), mm[1], 2)
                continue
        if t in ("новые", "новая", "новый", "новое") and nxt not in ("год", "года", "году", "годом", "годе"):
            ents[i] = (("recent", None), "exact", 1)
            continue
        mm = _M.match(t)
        if mm is None:
            continue
        ent, how = mm
        if how == "fuzzy" and t in cap_mid:
            continue
        if ent[0] == "countryn":
            # существительное страны: сокращения -- всегда; «Франции» и т.п. -- только в отрицании/после «из»
            if t in ("сша", "ссср", "рф", "юар", "usa", "uk", "кнр"):
                ents[i] = (("country", ent[1]), how, 1)
            else:
                ents[i] = (("country_noun", ent[1]), how, 1)
            continue
        if ent[0] == "genre" and ent[1] == "Путешествия" and nxt == "во" and i + 2 < n and toks[i + 2].t.startswith("времен"):
            continue
        if ent[0] == "genre" and ent[1] == "Спорт" and how == "fuzzy":
            continue
        ents[i] = (ent, how, 1)

    # ---- 3. сканирование с отрицаниями
    def apply(ent: Ent, negated: bool, i: int, how: str, word: str) -> None:
        kind = ent[0]
        tag = "" if how in ("exact", "prefix") else f" (опечатка исправлена: «{word}»)"
        if kind == "genre":
            g = ent[1]
            if negated:
                c.genres_not.add(g)
                st.note(f"Исключён жанр «{g}» (genres_not){tag}")
            else:
                c.genres_all.add(g)
                st.genre_seq.append((i, g, False))
                st.note(f"Жанр «{g}» найден в поле genres каталога{tag}")
                # «романтическая комедия»
                if g == "Комедии" and i > 0 and not toks[i - 1].used and toks[i - 1].t.startswith("романтическ"):
                    c.genres_all.add("Мелодрамы")
                    toks[i - 1].used = True
                    st.note("«Романтическая комедия» → жанры «Комедии» + «Мелодрамы»")
        elif kind == "country":
            if negated:
                c.countries_not.add(ent[1])
                st.note(f"Исключена страна «{ent[1]}» (countries_not)")
            else:
                c.countries_any.add(ent[1])
                st.note(f"Страна «{ent[1]}» (поле country){tag}")
        elif kind == "countries":
            if negated:
                c.countries_not.update(ent[1])
            else:
                c.countries_any.update(ent[1])
                st.note("Группа стран: " + ", ".join(ent[1]) + " (поле country)")
        elif kind == "tag":
            if negated:
                c.tags_not.add(ent[1])
                st.note(f"Исключена метка «{ent[1]}» (tags_not)")
            else:
                c.tags_all.add(ent[1])
                st.note(f"Метка «{ent[1]}» (поле tags){tag}")
        elif kind == "cat":
            if negated:
                st.not_terms.append(f"cat:{ent[1]}")
                st.note(f"Исключена категория «{ent[1]}» → not_terms «cat:{ent[1]}» "
                        "(ранкер исключает по полю categories; в Constraints поля categories_not нет)")
            else:
                c.categories_any.add(ent[1])
                st.note(f"Категория «{ent[1]}» (поле categories){tag}")
        elif kind == "kind":
            if negated:
                other = "series" if ent[1] == "movie" else "movie"
                c.kinds.add(other)
                st.note(f"Формат: не «{ent[1]}» → kinds={{{other}}}")
            else:
                c.kinds.add(ent[1])
                st.note(f"Формат «{'фильм' if ent[1] == 'movie' else 'сериал'}» → kinds={{{ent[1]}}}{tag}")
        elif kind == "multi":
            subs = ent[1]
            if negated and any(x[0] == "cat" for x in subs):
                subs = tuple(x for x in subs if x[0] == "cat")      # «без мультсериалов» -- не формат, а категория
            for sub in subs:
                apply(sub, negated, i, how, word)
        elif kind == "rating_max":
            if not negated:
                c.constrain_rating(maximum=ent[1])
                st.note(f"Низкая оценка → rating ≤ {ent[1]:g} (поле rating, rating_max)")
        elif kind == "age":
            if not negated:
                c.age_max = 6 if c.age_max is None else min(c.age_max, 6)
                st.note("Аудитория «для детей» → age_max=6 (поле age)")
        elif kind == "sort":
            if not negated:
                st.sort_rating = True
                st.note(f"Сортировка по рейтингу («{word}», поле rating)")
        elif kind == "rating_min":
            if not negated:
                c.constrain_rating(minimum=ent[1])
                st.sort_rating = True
                st.note(f"Высокий рейтинг → rating ≥ {ent[1]:g}")
        elif kind == "recent":
            if not negated:
                st.recent = True
        elif kind == "old":
            if not negated:
                st.old = True

    neg = False
    neg_via_ne = False
    content_run = 0
    scope_items = 0
    ne_budget = 0                      # сколько понятий ещё может охватить голое «не»
    _LIST_JOIN = {"и", "или", "ни", "да"}

    def after_item(nxt_idx: int) -> None:
        """Голое «не» отрицает одно понятие (или перечисление через «и/или/ни»), дальше не протекает."""
        nonlocal neg, ne_budget
        if neg and neg_via_ne:
            ne_budget -= 1
            nxt = toks[nxt_idx].t if nxt_idx < n else ""
            if ne_budget <= 0 and nxt not in _LIST_JOIN:
                neg = False

    i = 0
    while i < n:
        tk = toks[i]
        if tk.used:
            i += 1
            continue
        w = tk.t
        if w == BND:
            tk.used = True
            if neg:
                # запятая закрывает «не»; после «без» список продолжается, пока дальше не жанр/страна/формат
                nxt_i = i + 1
                while nxt_i < n and (toks[nxt_i].used or toks[nxt_i].t == BND):
                    nxt_i += 1
                single = nxt_i < n and (nxt_i + 1 >= n or toks[nxt_i + 1].t in (BND, "и", "или", "ни"))
                if neg_via_ne or nxt_i in ents or not single or toks[nxt_i].t in _NEG_TERMINATORS:
                    neg = False
                content_run = 0
            i += 1
            continue
        # маркеры отрицания
        if _neg_marker(w):
            neg, neg_via_ne, content_run, scope_items = True, False, 0, 0
            tk.used = True
            i += 1
            continue
        if w == "не":
            j = i + 1
            while j < n and toks[j].t in _NEG_NEUTRAL_VERBS:
                j += 1
            nxt = toks[j].t if j < n else ""
            if nxt in _NEG_DEGREE or nxt in ("", BND):
                i += 1
                continue
            neg, neg_via_ne, content_run, scope_items = True, True, 0, 0
            ne_budget = 1
            tk.used = True
            for k in range(i + 1, j):
                toks[k].used = True
            i = j
            continue
        if neg and (w in _NEG_TERMINATORS or w in ("но", "зато")) and i not in ents:
            neg = False
        e = ents.get(i)
        if e is not None and e[0][0] == "country_noun":
            if neg:
                e = ((("country", e[0][1])), e[1], e[2])
                e = (e[0], e[1], e[2])
            else:
                e = None
        if e is not None:
            ent, how, span = e
            apply(ent, neg, i, how, w if span == 1 else toks[i + span - 1].t)
            for k in range(i, min(n, i + span)):
                toks[k].used = True
            content_run = 0
            scope_items += 1
            after_item(i + span)
            i += span
            continue
        if neg:
            if w in _NEG_JOINERS:
                if w in ("про", "о", "об"):
                    if neg_via_ne:
                        ne_budget = 2          # «не про вторую мировую»: до двух слов
                elif w in ("а", "также") and scope_items > 0:
                    neg = False
                elif w in _LIST_JOIN:
                    content_run = 0
                i += 1
                continue
            if w in STOPWORDS or w in NOISE:
                i += 1
                continue
            if neg_via_ne and content_run == 0:
                has_prev_about = i > 0 and toks[i - 1].t in ("про", "о", "об")
                if not has_prev_about and not find_concepts(w, "q"):
                    neg = False
                    i += 1
                    continue
            if content_run < 2:
                st.not_terms.append(stem_word(w))
                tk.used = True
                content_run += 1
                scope_items += 1 if content_run == 1 else 0
                after_item(i + 1)
            else:
                neg = False
            i += 1
            continue
        i += 1

    # цепочки «или» между жанрами и странами
    gseq = sorted(st.genre_seq)
    any_group: set[str] = set()
    for a, b in zip(gseq, gseq[1:]):
        between = [toks[k].t for k in range(a[0] + 1, b[0])]
        if any(x in _OR_WORDS for x in between) and all(x in _OR_WORDS or x == BND for x in between):
            any_group.update([a[1], b[1]])
    if any_group:
        c.genres_all -= any_group
        c.genres_any |= any_group
        st.note("Жанры через «или»: " + " | ".join(sorted(any_group)) + " (genres_any)")
    # «фильм или сериал» -- оба формата: ничего не ограничиваем
    if c.kinds == {"movie", "series"}:
        c.kinds = set()
        st.note("Формат «фильм или сериал» не сужает выборку")

    # свежесть / «старое»
    if st.recent and (st.abs_year or st.explicit_min):
        st.note("«Новинки/новые» не применены: в запросе есть явный год -- он главнее")
        st.recent = False
    if st.old and (st.abs_year or st.explicit_max):
        st.note("«Старое/классика» не применено: в запросе есть явный год -- он главнее")
        st.old = False
    if st.recent:
        ymin = CATALOG_LATEST_YEAR - NEW_YEARS_WINDOW + 1
        c.year_min = ymin if c.year_min is None else max(c.year_min, ymin)
        st.note(f"«Новинки» → последние {NEW_YEARS_WINDOW} года каталога: year_min={ymin}")
    if st.old:
        c.year_max = OLD_YEAR_MAX if c.year_max is None else min(c.year_max, OLD_YEAR_MAX)
        st.note(f"«Старое/классика» → year_max={OLD_YEAR_MAX}")
    if st.sort_rating:
        c.sort = "rating"
    elif st.sort_year:
        c.sort = st.sort_year
    elif st.recent:
        c.sort = "year_desc"

    # ---- 4. остаток
    rest: list[str] = []
    rest_name: list[str] = []
    last_src = -1
    for tk in toks:
        if tk.used and not tk.name:
            continue
        w = tk.t
        if w == BND or w in STOPWORDS or w in NOISE or len(w) < 2:
            continue
        if re.match(r"^\d+(dot\d+)?(plus)?$", w):
            if not tk.name:
                st.unparsed.append(w.replace("dot", ".").replace("plus", "+"))
            continue
        if tk.name:
            rest_name.append(w)
            continue
        rest.append(w)
    semantic_text = " ".join(rest)

    # мини-слой НАСТРОЕНИЕ -> ЖАНРЫ (мягко)
    soft: list[str] = []
    hard_g = c.genres_all | c.genres_any | c.genres_not
    for label, prefixes, genres in _MOODS:
        hit = [k for k, tk2 in enumerate(toks) if (not tk2.used and not tk2.name and tk2.t != BND
                                                   and tk2.t.startswith(prefixes)
                                                   and not tk2.t.startswith("мультфильм"))]
        if not hit:
            continue
        k = hit[0]
        softened = any(toks[j].t == "не" and j + 1 < n and toks[j + 1].t in _NEG_DEGREE
                       for j in range(max(0, k - 3), min(n, k + 5)))
        gl = list(_MILD_SCARY if (label == "страшное" and softened) else genres)
        if label == "страшное" and softened:
            c.age_max = 16 if c.age_max is None else min(c.age_max, 16)
        gl = [g for g in gl if g not in hard_g]
        if not gl:
            continue
        for g in gl:
            if g not in soft:
                soft.append(g)
        extra = "; «не слишком» → мягкий вариант, возраст ≤16" if label == "страшное" and softened else ""
        st.note(f"настроение «{label}» → жанры {', '.join(gl)} (мягкое предпочтение plan.soft_genres, не фильтр){extra}")
    fallback_used = False
    if not semantic_text and not _strong_parts(c, st) and rest_name:
        semantic_text = " ".join(rest_name)
        fallback_used = True

    # понятия лексикона из остатка -> must_terms
    must: list[str] = []
    concept_notes: list[str] = []
    for cid, ev in find_concepts(semantic_text, "q"):
        concept_notes.append(f"{concept_name(cid)} (`{cid}`)")
        if cid.endswith("_mood") or cid == "family_viewing":
            continue
        for w in ev.split():
            s = stem_word(w)
            if len(s) < 4:
                s = w
            if s not in must:
                must.append(s)
    not_terms: list[str] = []
    for s in st.not_terms:
        if s not in not_terms:
            not_terms.append(s)

    # ---- 5. конфликты
    conflicts = genre_conflicts(c)
    for g in sorted(c.countries_any & c.countries_not):
        conflicts.append(f"CONFLICT: страна «{g}» одновременно запрошена и исключена")
    for g in sorted(c.tags_all & c.tags_not):
        conflicts.append(f"CONFLICT: метка «{g}» одновременно запрошена и исключена")
    if c.year_min is not None and c.year_max is not None and c.year_min > c.year_max:
        conflicts.append(f"CONFLICT: year_min={c.year_min} больше year_max={c.year_max} -- ни одна позиция не подойдёт")
    if c.rating_min is not None and c.rating_min > 10:
        conflicts.append("CONFLICT: rating_min выше максимума шкалы 10")
    if "Для взрослых" in c.tags_all and c.age_max is not None and c.age_max <= 12:
        conflicts.append("CONFLICT: метка «Для взрослых» и ограничение по возрасту противоречат друг другу")
    for tm in must:
        if tm in not_terms:
            conflicts.append(f"CONFLICT: понятие «{tm}» одновременно обязательно и исключено")
    unsupported = st.unsupported

    # ---- 6. роутер
    strong_parts = _strong_parts(c, st)
    kind_only = (not strong_parts) and bool(c.kinds)
    sig = bool(semantic_text) and not fallback_used
    reasons: list[str] = []
    if en_notes:
        reasons.append("Английский запрос переведён по мини-словарю: " + ", ".join(en_notes))
    reasons.extend(st.notes)
    if must:
        reasons.append("Понятия лексикона в остатке запроса: " + ", ".join(concept_notes))
    elif concept_notes:
        reasons.append("Настроения лексикона в остатке: " + ", ".join(concept_notes))
    cat_marks = [t for t in not_terms if t.startswith("cat:")]
    text_terms = [t for t in not_terms if not t.startswith("cat:")]
    if text_terms:
        reasons.append("Исключения по сюжету (not_terms): " + ", ".join(text_terms) +
                       " -- лексическая проверка по синопсисам (смысл не проверяется)")
    if cat_marks:
        reasons.append("Исключаются категории (not_terms-маркеры «cat:…»): " + ", ".join(cat_marks) +
                       " -- ранкер исключает позиции с этой категорией по полю categories")
    reasons.extend(unsupported)
    reasons.extend(conflicts)

    if not words:
        strategy = "semantic"
        reasons.append("Пустой запрос: условий нет, нечего ни фильтровать, ни искать по смыслу")
        if raw.strip():
            st.unparsed.append(raw)
    elif strong_parts and not sig:
        strategy = "filter"
        extra = ""
        if not_terms:
            extra = "; исключения по сюжету проверяются дёшево, лексически"
        reasons.append("Условия «" + "; ".join(strong_parts) + "» найдены в полях каталога → смысловой поиск не нужен"
                       + extra)
    elif strong_parts and sig:
        strategy = "hybrid"
        reasons.append("Фильтры («" + "; ".join(strong_parts) + f"») сужают каталог, а остаток «{semantic_text}» "
                       "не покрывается полями → гибрид: сначала фильтры, затем смысловой поиск по кандидатам")
    elif fallback_used:
        strategy = "semantic"
        reasons.append("Фильтровых условий нет, а упомянутое имя не поддерживается каталогом; слова запроса «"
                       + semantic_text + "» оставлены для смыслового поиска по синопсисам (лучшее усилие)")
    elif kind_only and not sig:
        strategy = "filter"
        reasons.append("Запрос -- только формат контента (kinds) → выбор по полю каталога, смысловой поиск не нужен")
    elif sig:
        strategy = "semantic"
        if kind_only:
            reasons.append("Из полей каталога найден только формат (kinds) -- он лишь сужает выдачу, суть запроса в "
                           f"сюжете/настроении «{semantic_text}» → смысловой поиск")
        else:
            reasons.append(f"Фильтровых условий нет, запрос описывает сюжет/настроение «{semantic_text}» → смысловой поиск")
    elif not_terms:
        strategy = "filter"
        reasons.append("Есть только исключения по сюжету → лексическая проверка по тексту, без смыслового поиска")
    elif st.unsupported:
        strategy = "filter"
        reasons.append("Все распознанные условия запроса не поддерживаются каталогом (UNSUPPORTED) → "
                       "общая выдача без фильтров, условия не применены")
    else:
        strategy = "semantic"
        if fallback_used:
            reasons.append("Распознаваемых условий нет; для поиска оставлены слова запроса «"
                           + semantic_text + "» (лучшее усилие)")
        else:
            reasons.append("Распознаваемых условий не найдено → запрос уходит в смысловой поиск как есть")
            st.unparsed.append(raw)
            semantic_text = " ".join(w for w in words if w != BND)

    plan = QueryPlan(
        raw=raw, constraints=c, semantic_text=semantic_text if strategy != "filter" else (
            semantic_text if sig else ""),
        must_terms=must, not_terms=not_terms, strategy=strategy, reasons=reasons,
        unparsed=_dedupe(st.unparsed),
    )
    plan.soft_genres = set(soft)  # type: ignore[attr-defined]  # вне контракта: мягкие жанры по настроению
    plan.name_terms = list(st.name_terms)  # type: ignore[attr-defined]  # слова имён/брендов: их нельзя «исправлять»
    if st.top_n is not None:
        plan.top_n = st.top_n
        plan.reasons.append(f"Запрошено количество результатов: {st.top_n} (plan.top_n)")
    return plan


def _dedupe(seq: list[str]) -> list[str]:
    out: list[str] = []
    for s in seq:
        if s not in out:
            out.append(s)
    return out


def _strong_parts(c: Constraints, st: _State) -> list[str]:
    """Условия, которые решаются полями каталога, кроме одного лишь формата (kinds)."""
    parts: list[str] = []
    if c.genres_all or c.genres_any:
        parts.append("жанр " + ", ".join(sorted(c.genres_all | c.genres_any)))
    if c.genres_not:
        parts.append("без жанра " + ", ".join(sorted(c.genres_not)))
    if c.countries_any:
        parts.append("страна " + ", ".join(sorted(c.countries_any)))
    if c.countries_not:
        parts.append("без страны " + ", ".join(sorted(c.countries_not)))
    if c.tags_all:
        parts.append("метка " + ", ".join(sorted(c.tags_all)))
    if c.tags_not:
        parts.append("без метки " + ", ".join(sorted(c.tags_not)))
    if c.categories_any:
        parts.append("категория " + ", ".join(sorted(c.categories_any)))
    if c.year_min is not None or c.year_max is not None:
        parts.append(f"годы {c.year_min or '…'}–{c.year_max or '…'}")
    for lo, hi in sorted(c.year_ranges_not):
        parts.append(f"исключить годы {lo}–{hi}")
    if c.age_max is not None:
        parts.append(f"возраст ≤{c.age_max}")
    if c.rating_min is not None:
        parts.append(f"рейтинг {c.rating_min_sign}{c.rating_min:g}")
    if c.rating_max is not None:
        parts.append(f"рейтинг {c.rating_max_sign}{c.rating_max:g}")
    if c.sort:
        parts.append(f"сортировка {c.sort}")
    if c.kinds:
        parts.append("формат " + ", ".join(sorted(c.kinds))) if parts else None
    return parts
