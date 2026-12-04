"""Детерминированный разбор пользовательского запроса в QueryPlan (правила и словари, без ML).

Пайплайн (подробности и таблица решений роутера: docs/QUERY.md):
  1. подготовка: нижний регистр, ё->е, знаки препинания -> граница «qqbnd», «16+» -> «16plus»;
  2. числовые конструкции: топ N, рейтинг, годы/десятилетия, возраст (потребляют токены);
  3. словарные сущности: жанры, страны, форматы, метки, сортировка (точно / по префиксу / нечётко);
  4. сканирование слева направо с областью действия отрицаний («без», «кроме», «не про»);
  5. остаток -> semantic_text, понятия лексикона -> must_terms;
  6. роутер: filter / semantic / hybrid + человекочитаемая трассировка reasons.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .data import CANONICAL_GENRES, GENRE_ALIASES, TAG_VALUES
from .lexicon import concept_name, find_concepts
from .text import STOPWORDS, normalize, stem_word
from .types import Constraints, QueryPlan

# Последний год «живого» каталога (в данных встречаются анонсы до 2029, но полноценные релизы по 2026).
CATALOG_LATEST_YEAR = 2026
NEW_YEARS_WINDOW = 2            # «новинки» = последние 2 года каталога
OLD_YEAR_MAX = 1995             # «старое/классика»
HIGH_RATING = 8.0
GOOD_RATING = 7.5
AGE_STEPS = (0, 6, 12, 16, 18)  # допустимые значения возраста в каталоге

BND = "qqbnd"                   # граница клаузы (запятая, точка и т.п.)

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
    "Документальные": ["документальн*5", "документалк*3", "докфильм*3"],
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
    "Франция": (["француз*6"], ["франции"]),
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
слишком сильно особо сам самому самим что-то какое ищу чтонибудь пойдет подойдет подойдёт
""".split()
NOISE: frozenset[str] = frozenset(w.replace("ё", "е") for w in _NOISE_RAW)

_NEG_MARKERS = {"без", "кроме", "исключая", "исключив", "помимо", "минус"}
_NEG_NEUTRAL_VERBS = {"хочу", "хочется", "хотим", "хотел", "хотела", "смотреть", "люблю", "надо", "нужно", "нужен",
                      "нужна", "нужны", "показывай", "давай", "ищу"}
_NEG_DEGREE = {"очень", "слишком", "сильно", "особо", "особенно", "совсем", "чересчур", "так", "только", "просто",
               "менее", "более", "намного", "то"}
_NEG_JOINERS = {"и", "или", "ни", "да", "про", "о", "об", "а", "также", BND}
_NEG_TERMINATORS = {"но", "зато", "хочу", "хочется", "давай", "лучше", "чтобы", "где", "когда", "для", "с", "со",
                    "на", "в", "во", "из", "по", "ради", "хотел", "хотела", "нужно", "нужен", "нужна", "нужны"}
_OR_WORDS = {"или", "либо"}

# Фразы-ролей/людей, для которых в каталоге нет полей
_ROLE_RE = re.compile(
    r"(режисс[её]р\w*|актер\w*|актёр\w*|актрис\w*|сценарист\w*|композитор\w*|продюсер\w*|оператор\w*|"
    r"в\s+главной\s+роли|в\s+главных\s+ролях|с\s+участием|в\s+ролях|от\s+режисс[её]ра|"
    r"студи[июяи]\s+[A-ZА-ЯЁ]\w+)", re.IGNORECASE)
_CAP_WORD = r"[A-ZА-ЯЁ][a-zа-яё]+(?:-[A-ZА-ЯЁ]?[a-zа-яё]+)?"
_CAP_PHRASE_RE = re.compile(rf"{_CAP_WORD}(?:\s+{_CAP_WORD}){{0,2}}")
_NAME_AFTER_RE = re.compile(
    rf"(?:\b[сС]о?\s+|\b[Оо]т\s+|\b(?:фильм\w*|кино|сериал\w*|картин\w*|комеди\w*|боевик\w*)\s+)({_CAP_WORD}(?:\s+{_CAP_WORD}){{0,2}})")
_KNOWN_CAPS = {"новый", "новым", "новогодний", "новогодние", "рождество", "рождественский", "хэллоуин", "хеллоуин",
               "день", "дня", "года", "год", "москва", "москве", "москвы", "петербург", "петербурге", "париж", "париже",
               "нью-йорк", "сибирь", "сибири", "лондон", "лондоне", "россия", "россии", "сша", "ссср", "ивии", "иви"}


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

    def match(self, w: str) -> Optional[tuple[Ent, str]]:
        """-> (сущность, способ) где способ: exact | prefix | fuzzy; None если нет."""
        if w in self.exact:
            return self.exact[w], "exact"
        for p, ms, ent in self.prefix:
            if w.startswith(p) and len(w) - len(p) <= ms:
                return ent, "prefix"
        if len(w) >= 5 and w.isalpha() and re.search(r"[а-я]", w) and w not in STOPWORDS and w not in _FUZZY_STOP:
            best: Optional[tuple[int, int, Ent]] = None
            for p, ms, ent in self.prefix:
                if len(p) < 5 or "-" in p:
                    continue
                thr = 1 if len(p) < 8 else 2
                for L in (len(p) - 1, len(p), len(p) + 1):
                    if L < 4 or L > len(w) or len(w) - L > ms + 1:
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
    for s in ("высокорейтингов*3", "=рейтинговые", "=рейтинговый"):
        m.add(s, ("rating_min", HIGH_RATING))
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


def _prep(raw: str) -> list[str]:
    s = raw.lower().replace("ё", "е")
    s = re.sub(r"\s*/\s*", " или ", s)
    s = re.sub(r"(\d)[.,](\d)", r"\1dot\2", s)
    s = re.sub(r"(\d+)\s*\+", r"\1plus ", s)
    s = re.sub(r"[,;.!?()\[\]:\\\n]+", f" {BND} ", s)
    return normalize(s).split()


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
    if re.match(r"^(19\d\d|20[0-3]\d)$", w):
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

    def note(self, s: str) -> None:
        self.notes.append(s)


def _is_kids_pair(prev: str, cur: str) -> bool:
    return (prev, cur) in _FOR_KIDS_PAIRS


def _detect_names(raw: str) -> tuple[list[str], list[str]]:
    """UNSUPPORTED-упоминания: -> (фразы-имена как в запросе, слова-роли)."""
    names: list[str] = []
    roles: list[str] = []
    if not raw or raw.isupper():
        return names, roles
    for m in _ROLE_RE.finditer(raw):
        roles.append(m.group(1).strip())
        tail = raw[m.end():]
        mm = re.match(r"\s*(" + _CAP_PHRASE_RE.pattern + ")", tail)
        if mm:
            names.append(mm.group(1).strip())
    for m in _NAME_AFTER_RE.finditer(raw):
        phrase = m.group(1)
        # первое слово запроса не считается: «Французские комедии»
        if m.start(1) == 0:
            continue
        words = [normalize(w) for w in phrase.split()]
        if all(_known_word(w) for w in words):
            continue
        if phrase not in names:
            names.append(phrase)
    return names, roles


def _known_word(w: str) -> bool:
    if not w:
        return True
    if w in _KNOWN_CAPS or w in STOPWORDS or w in NOISE:
        return True
    if _M.match(w) is not None:
        return True
    if find_concepts(w, "q"):
        return True
    return False


def parse_query(raw: str) -> QueryPlan:
    raw = raw or ""
    st = _State()
    c = st.c
    words = _prep(raw)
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
        st.unparsed.append(label)
        st.unsupported.append(
            "UNSUPPORTED: " + (f"«{label}»" if names else f"упоминание роли «{label}»") +
            " -- в каталоге нет данных об актёрах, режиссёрах и студиях; условие не применено")

    # ---- 1. числовые конструкции
    def free(i: int) -> bool:
        return 0 <= i < n and not toks[i].used

    def use(*idx: int) -> None:
        for i in idx:
            if 0 <= i < n:
                toks[i].used = True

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
            if re.match(r"^(лучш|фильм|сериал|мультфильм|вариант|штук|картин|рекомендац|кино)", nxt):
                if not (nxt.startswith("фильм") and v is not None and v > 30):
                    st.top_n = int(v) if v is not None else wv
                    use(i)
    # рейтинг
    i = 0
    while i < n:
        t = toks[i].t
        if toks[i].used or not re.match(r"^(рейтинг\w*|оценк\w*|оценок|баллов?|баллы)$", t):
            i += 1
            continue
        j = i + 1
        qual_low = False
        ok = False
        k = i + 1
        while k < n and k <= i + 4 and not toks[k].used:
            w = toks[k].t
            if w in ("ниже", "меньше", "менее", "до") and not (k > i + 1 and toks[k - 1].t == "не"):
                qual_low = True
            v = _num(w)
            if v is None and re.match(r"^(\d+(?:dot\d+)?)plus$", w):
                v = _num(w[:-4])
            if v is not None and 4 <= v <= 10:
                if qual_low:
                    st.unparsed.append(f"рейтинг ниже {v:g}")
                    st.notes.append("NOTE: верхняя граница рейтинга в контракте отсутствует -- «ниже %g» не применено" % v)
                else:
                    c.rating_min = v
                    st.sort_rating = True
                    st.note(f"Рейтинг ≥ {v:g} (поле rating)")
                use(i, *range(i + 1, k + 1))
                ok = True
                break
            if w in ("выше", "больше", "от", "не", "ниже", "менее", "минимум", "хотя", "бы", "плюс", "более",
                     "свыше", "как", "минимальный", "минимальная", "меньше", "до", "оценка", "рейтинг", "по",
                     "шкале", "из"):
                k += 1
                continue
            break
        if ok:
            i = k + 1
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
            c.rating_min = max(c.rating_min or 0, val)
            st.note(f"Высокий рейтинг: rating ≥ {val:g} и сортировка по рейтингу (поле rating)")
        else:
            st.note("Упоминание рейтинга: сортировка по рейтингу (поле rating)")
        i += 1

    # годы и десятилетия
    def skip_year_word(j: int) -> None:
        if j < n and not toks[j].used and toks[j].t in ("года", "году", "год", "г", "годов", "годы", "годах", "годе", "включительно"):
            toks[j].used = True

    i = 0
    while i < n:
        if toks[i].used:
            i += 1
            continue
        t = toks[i].t
        mr = re.match(r"^(19\d\d|20[0-3]\d)-(19\d\d|20[0-3]\d)$", t)
        if mr:
            a, b = int(mr.group(1)), int(mr.group(2))
            c.year_min, c.year_max = min(a, b), max(a, b)
            use(i)
            skip_year_word(i + 1)
            st.note(f"Годы {c.year_min}–{c.year_max} (поля year_from/year_to)")
            i += 1
            continue
        y = _year(t)
        dec = _decade(t)
        if y is None and dec is None:
            i += 1
            continue
        lo, hi = (y, y) if y is not None else dec  # type: ignore[misc]
        p1 = toks[i - 1].t if i > 0 and not toks[i - 1].used else ""
        p2 = toks[i - 2].t if i > 1 and not toks[i - 2].used else ""
        used_prev = 0
        mn: Optional[int] = None
        mx: Optional[int] = None
        if p1 in ("до", "раньше", "ранее", "старше"):
            # «от 2010 до 2020» -- включительно
            incl = p1 == "до" and i >= 2 and toks[i - 2].used and _year(toks[i - 2].t) is not None
            mx = hi if incl else lo - 1
            used_prev = 1
            if p2 == "не" and p1 in ("раньше", "ранее", "старше"):
                mn, mx, used_prev = lo, None, 2
        elif p1 == "по":
            mx = hi
            used_prev = 1
        elif p1 in ("после", "позже", "позднее", "новее", "свыше"):
            mn = hi + 1 if (y is not None or dec) else lo
            used_prev = 1
            if p2 == "не" and p1 in ("позже", "позднее", "новее"):
                mn, mx, used_prev = None, hi, 2
        elif p1 in ("с", "от", "начиная"):
            mn = lo
            used_prev = 1
        elif p1 == "до" or p1 == "в" or p1 == "за" or p1 == "на":
            mn, mx = lo, hi
            used_prev = 1 if p1 != "до" else 0
        else:
            mn, mx = lo, hi
        # «не раньше/старше N» -> min; «не позже/новее N» -> max
        if p2 == "не" and p1 in ("раньше", "ранее", "старше"):
            mn, mx, used_prev = lo, None, 2
        if mn is not None:
            c.year_min = mn if c.year_min is None else max(c.year_min, mn)
        if mx is not None:
            c.year_max = mx if c.year_max is None else min(c.year_max, mx)
        use(i)
        if used_prev:
            use(i - 1)
            if used_prev == 2:
                use(i - 2)
        skip_year_word(i + 1)
        i += 1
    if c.year_min is not None or c.year_max is not None:
        a = c.year_min if c.year_min is not None else "…"
        b = c.year_max if c.year_max is not None else "…"
        st.note(f"Годы: {a}–{b} (поля year_from/year_to)")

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
    for i in range(n):
        if not free(i):
            continue
        m = re.match(r"^(\d+)plus$", toks[i].t)
        if not m:
            continue
        v = int(m.group(1))
        neg = i > 0 and toks[i - 1].t in ("без", "не", "кроме") and not toks[i - 1].used
        if neg:
            c.age_max = _lower_age(v)
            use(i, i - 1)
            st.note(f"Возраст: без {v}+ → age_max={c.age_max} (поле age)")
        elif v in (0, 6, 12, 16):
            c.age_max = v if c.age_max is None else min(c.age_max, v)
            use(i)
            st.note(f"Возраст {v}+ → age_max={v} (поле age)")
        elif v == 18:
            use(i)
            st.unparsed.append("18+")
            st.notes.append("NOTE: «18+» не сужает выборку (в каталоге нет нижней границы возраста) -- условие не применено")
        else:
            use(i)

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
            c.tags_all.add("Для взрослых")
            use(i, i + 1)
            st.note("Метка «Для взрослых» (поле tags)")
        if free(i) and free(i + 1) and toks[i].t == "для" and toks[i + 1].t in ("всей", "всех") and i + 2 < n and toks[i + 2].t.startswith("семь"):
            c.genres_all.add("Семейные")
            st.genre_seq.append((i, "Семейные", False))
            use(i, i + 1, i + 2)
            st.note("Жанр «Семейные» (поле genres)")

    # ---- 2. словарные сущности (+ биграммы)
    ents: dict[int, tuple[Ent, str, int]] = {}      # индекс -> (ent, how, span)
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
                st.not_terms.append(stem_word(word))
                st.note(f"Исключение «{word}» (нет поля categories_not) → проверка по тексту")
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
            for sub in ent[1]:
                apply(sub, negated, i, how, word)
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
                c.rating_min = max(c.rating_min or 0, ent[1])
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
    i = 0
    while i < n:
        tk = toks[i]
        if tk.used:
            i += 1
            continue
        w = tk.t
        if w == BND:
            tk.used = True
            i += 1
            continue
        # маркеры отрицания
        if w in _NEG_MARKERS:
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
            i += span
            continue
        if neg:
            if w in _NEG_JOINERS:
                if w in ("про", "о", "об", "а", "также") and scope_items > 0:
                    neg = False      # «не грустное про любовь»: «про» открывает новую тему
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
    conflicts: list[str] = []
    for g in sorted(c.genres_all & c.genres_not):
        conflicts.append(f"CONFLICT: жанр «{g}» одновременно запрошен и исключён")
    for g in sorted(c.genres_any & c.genres_not):
        conflicts.append(f"CONFLICT: жанр «{g}» одновременно в «или» и в исключениях")
    for g in sorted(c.countries_any & c.countries_not):
        conflicts.append(f"CONFLICT: страна «{g}» одновременно запрошена и исключена")
    for g in sorted(c.tags_all & c.tags_not):
        conflicts.append(f"CONFLICT: метка «{g}» одновременно запрошена и исключена")
    if c.year_min is not None and c.year_max is not None and c.year_min > c.year_max:
        conflicts.append(f"CONFLICT: year_min={c.year_min} больше year_max={c.year_max} -- ни одна позиция не подойдёт")
    if c.rating_min is not None and c.rating_min > 10:
        conflicts.append("CONFLICT: rating_min выше максимума шкалы 10")
    if c.age_max is not None and c.age_max <= 6 and ("Ужасы" in c.genres_all):
        conflicts.append("CONFLICT: детская аудитория (age_max ≤ 6) и жанр «Ужасы» несовместимы")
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
    reasons.extend(st.notes)
    if must:
        reasons.append("Понятия лексикона в остатке запроса: " + ", ".join(concept_notes))
    elif concept_notes:
        reasons.append("Настроения лексикона в остатке: " + ", ".join(concept_notes))
    if not_terms:
        reasons.append("Исключения по сюжету (not_terms): " + ", ".join(not_terms) + " -- проверка по тексту синопсисов")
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
    if st.top_n is not None:
        plan.top_n = st.top_n  # type: ignore[attr-defined]  # не часть контракта: количество результатов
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
    if c.age_max is not None:
        parts.append(f"возраст ≤{c.age_max}")
    if c.rating_min is not None:
        parts.append(f"рейтинг ≥{c.rating_min:g}")
    if c.sort:
        parts.append(f"сортировка {c.sort}")
    if c.kinds:
        parts.append("формат " + ", ".join(sorted(c.kinds))) if parts else None
    return parts
