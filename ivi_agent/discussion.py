"""Recognize chat requests that do not change the search selection.

РЕЗЕРВНЫЙ ПУТЬ (T-0040): регулярные выражения разбора реплики в этом модуле дублируют планировщик LLM
(ivi_agent/planner) и используются, если планировщик выключен или недоступен (docs/QUERY.md).
Вопрос о явно выбранной карточке тоже обрабатывается здесь по данным каталога.
"""

from __future__ import annotations

import re

from .text import normalize, tokens
from .types import Hit, Reason


OUT_OF_SCOPE = "Я помогаю искать фильмы и сериалы на Иви и обсуждать найденные варианты."

# РЕЗЕРВНЫЙ ПУТЬ (T-0040): используется, если планировщик LLM недоступен
_DIRECT_ADDRESS = re.compile(
    r"^(?:(?:а|ой|слушай|пожалуйста|плиз|а теперь|теперь|давай|ты|вы|можешь|можете|можно|"
    r"не мог(?:ли|ла)? бы|помоги(?:те)? мне)\s+)+"
)
_TECH_TASK = re.compile(
    r"^(?:(?:(?:(?:покажи|объясни|расскажи)\s+)?как\s+)?"
    r"(?:напиш(?:и|ите)|написать|сдела(?:й|йте|ть)|созда(?:й|йте|ть)|сгенерир\w*|"
    r"состав(?:ь|ьте|ить)|покаж(?:и|ите)|показать|дай(?:те)?|дашь|объясн(?:и|ить|ите)|"
    r"почин(?:и|ить|ите)|исправ(?:ь|ить|ьте)|помоги(?:те)?\s+написать)\s+"
    r"(?:(?:мне|пожалуйста|прост\w*|консольн\w*|пример|рабоч\w*)\s+)*"
    r"(?:код[ау]?|скрипт[ау]?|программ[ауые]|калькулятор[ау]?|функци[яию]|бота?|sql запрос|алгоритм|html|python|"
    r"(?:что-нибудь\s+)?на\s+(?:python|питоне|javascript|javascriptе|java|javaе|sql))\b"
    r"|(?:что такое|как работает|как установить)\s+(?:python|питон|javascript|sql|git|алгоритм|"
    r"программирован\w*)\b"
    r"|(?:can you |please )?(?:write|create|generate|debug|fix)\s+(?:me\s+)?(?:a\s+)?"
    r"(?:python|javascript|script|code|function|program|calculator)\b)"
)
_OTHER_TASK = re.compile(
    r"^(?:(?:реши(?:те)?|решить|вычисли(?:те)?|вычислить)\s+(?:\w+\s+)?(?:задач\w*|уравнени\w*|пример|\d)"
    r"|(?:переведи(?:те)?|перевести)\s+(?:на|текст|фразу)\b"
    r"|(?:сколько\s+будет\s+\d|(?:расскажи|расскажите)\s+анекдот\b)"
    r"|(?:(?:скажи(?:те)?|подскажи(?:те)?)\s+)?(?:какая\s+(?:сегодня\s+)?погода|"
    r"погода\s+(?:на|сегодня|завтра)|какой\s+курс\s+(?:валют|доллара|евро)|который\s+час|сколько\s+времени)\b)"
)
_MEDIA_SEARCH = re.compile(
    r"^(?:в (?:каком|какой)\b|помню\b|ищу\b|(?:найди|покажи|посоветуй|подбери)\s+"
    r"(?:\w+\s+)?(?:фильм|сериал|мультфильм|сцен|реплик|цитат)\w*\b)"
)
_ORDINAL = re.compile(r"\b(перв(?:ый|ая|ого|ую|ом|ым)|втор(?:ой|ая|ого|ую|ом|ым)|трет(?:ий|ья|ьего|ью|ьем|ьим))\b")
_NUMBERED_PAIR = re.compile(r"\b([1-9]\d?)\s+(?:и|с|со)\s+([1-9]\d?)\b")
_PAIR = re.compile(
    r"\b(?:первых (?:два|двух|две)|первые (?:два|две)|(?:два|две) первых|"
    r"оба|обе|обоих|их|они|из них|эт(?:и|их) (?:фильм\w*|сериал\w*|комеди\w*|вариант\w*|дв[ае]))\b"
)
_COMPARE = re.compile(r"\b(?:сравн(?:и|ите|ить|ение)|(?:отличи\w*|разниц\w*) между|"
                      r"чем\b.{0,75}\b(?:отлича\w*|различа\w*)|(?:какой|какая|что) из них лучше)\b")
_WHY = re.compile(r"\b(?:почему|за что)\b.{0,90}\b(?:подош\w*|подход\w*|рекоменд\w*|"
                  r"предлож\w*|порекоменд\w*|выбра\w*|в (?:эт\w+ )?(?:подборк\w*|выдач\w*)|так высоко|на \w+ месте)\b")
_RECOMMENDATION_REFERENCE = re.compile(r"\b(?:подборк\w*|выдач\w*|ты|вы|этот фильм|этот сериал|этот вариант)\b")
_DETAILS = re.compile(r"^(?:расскаж(?:и|ите|и подробнее)|что известно|о чем|про что|давай подробнее)\b")
_SELECTED_ITEM = re.compile(r"^(?:(?:этот|этот самый) )?(?:фильм|сериал|мультфильм|вариант)$")
_QUOTED_TITLE = re.compile(r'«([^»]+)»|"([^"]+)"')
_SELECTED_YEAR = re.compile(r"\b(?:какого года|в каком году|год выпуска|когда (?:вышел|вышла|вышло|вышли))\b")
_SELECTED_DURATION = re.compile(
    r"\b(?:длительность|продолжительность|хронометраж|как долго|"
    r"сколько (?:он |она )?(?:минут|часов|времени|идет|длится))\b"
)
_SELECTED_SOURCE = re.compile(r"\b(?:источник\w*|откуда (?:данные|информация|это известно)|ссылк\w*)\b")


def _asks_for_reason(text: str) -> bool:
    return bool(_WHY.search(text) and (_RECOMMENDATION_REFERENCE.search(text) or _ORDINAL.search(text) or _PAIR.search(text)))


def discussion_kind(query: str, *, has_selection: bool) -> str | None:
    """Use explicit task or discussion cues. Topic words alone can be part of a plot."""
    if query.lstrip().startswith(('«', '"', '„', '“')):
        return None
    text = _DIRECT_ADDRESS.sub("", normalize(query))
    if _TECH_TASK.match(text) or _OTHER_TASK.match(text):
        return "out_of_scope"
    if not has_selection or _MEDIA_SEARCH.match(text):
        return None
    ordinals = _ORDINAL.findall(text)
    if _COMPARE.search(text) and (ordinals or _PAIR.search(text) or _NUMBERED_PAIR.search(text)
                                  or _QUOTED_TITLE.search(query) or text.startswith("сравни")):
        return "comparison"
    if _asks_for_reason(text):
        return "explanation"
    if details := _DETAILS.match(text):
        if ordinals or _PAIR.search(text) or _SELECTED_ITEM.fullmatch(text[details.end():].strip()):
            return "details"
    if not tokens(text) and query.strip().endswith("?"):
        return "clarification"
    return None


def answer_discussion(query: str, kind: str, hits: list[Hit]) -> str:
    if kind == "clarification":
        return "Что хотите узнать об этой подборке? Могу рассказать о сюжете или сравнить фильмы."
    if not hits:
        return "В этой подборке нет карточек для обсуждения."
    text = normalize(query)
    ranks = list(dict.fromkeys(
        1 if word.startswith("перв") else 2 if word.startswith("втор") else 3
        for word in _ORDINAL.findall(text)
    ))
    if kind == "comparison":
        if numbered := _NUMBERED_PAIR.search(text):
            ranks = list(dict.fromkeys(map(int, numbered.groups())))
        if names := _QUOTED_TITLE.findall(query):
            by_title = {normalize(hit.item.title): hit.rank for hit in hits}
            requested = [normalize(left or right) for left, right in names]
            if any(title not in by_title for title in requested):
                return "В подборке нет всех названных карточек. Укажите номера двух вариантов, которые хотите сравнить."
            ranks = list(dict.fromkeys(by_title[title] for title in requested))
        if not ranks and (_PAIR.search(text) or text in {"сравни", "сравните"}):
            ranks = [1, 2]
        if len(ranks) != 2:
            return "Укажите два варианта для сравнения, например «сравни первые два»."
    if not ranks:
        ranks = [1, 2] if _PAIR.search(text) else [1]
    if max(ranks) > len(hits):
        return f"В подборке нет карточки №{max(ranks)}."

    return render_discussion([hits[rank - 1] for rank in ranks], why=kind == "explanation")


def _card_label(hit: Hit) -> str:
    title = f"«{hit.item.title}»"
    return f"{title} ({hit.item.year_from})" if hit.item.year_from else title


def answer_selected_discussion(query: str, hit: Hit, duration: Reason | None) -> tuple[str, str, tuple[dict, ...]]:
    """Answer only with facts about the card selected in the catalogue results."""
    kind = discussion_kind(query, has_selection=True)
    text = _DIRECT_ADDRESS.sub("", normalize(query))
    if kind == "out_of_scope":
        return kind, OUT_OF_SCOPE + " Подборка осталась прежней.", ()
    if kind == "comparison":
        return kind, "Чтобы сравнить карточки, снимите выбор фильма и укажите два варианта в подборке.", ()
    if kind == "explanation" or _WHY.search(text) or text in {"почему он", "почему этот фильм", "почему этот сериал"}:
        message = render_discussion([hit], why=True)
        return "explanation", message, discussion_sources("explanation", message, [hit])

    item = hit.item
    facts, sources = [], {}
    if _SELECTED_YEAR.search(text):
        if item.year_from:
            years = (f"{item.year_from}–{item.year_to}" if item.year_to and item.year_to != item.year_from
                     else str(item.year_from))
            facts.append(f"Год выпуска по Иви — {years}.")
            if item.url:
                sources[item.url] = f"«{item.title}» на Иви"
        else:
            facts.append("Иви не указывает год выпуска.")
    if _SELECTED_DURATION.search(text):
        if duration:
            facts.append(duration.text.rstrip(".") + ".")
            if duration.url:
                sources[duration.url] = f"Длительность · «{item.title}»"
        else:
            facts.append("Подтверждённой длительности в доступных данных нет.")
    if _SELECTED_SOURCE.search(text):
        if item.url:
            facts.append("Источник — карточка на Иви.")
            sources.setdefault(item.url, f"«{item.title}» на Иви")
        else:
            facts.append("В каталоге нет ссылки на эту карточку.")
    if facts:
        return "details", f"{_card_label(hit)} — {' '.join(facts)}", tuple(
            {"title": title, "url": url} for url, title in sources.items()
        )
    if kind == "details" or _DETAILS.match(text):
        message = render_discussion([hit], why=False)
        return "details", message, discussion_sources("details", message, [hit])
    return "clarification", (f"Что хотите узнать о «{item.title}»? Могу рассказать о сюжете, годе выпуска, "
                             "длительности, источнике и причине рекомендации."), ()


def render_discussion(hits: list[Hit], *, why: bool) -> str:
    lines = []
    for hit in hits:
        item = hit.item
        if why:
            evidence = [reason.text for reason in hit.reasons if reason.kind != "caveat"]
            content = ". ".join(reason.rstrip(".") for reason in evidence[:2]) or "Причина не указана в карточке."
        else:
            content = " ".join(item.synopsis.split()) or "В карточке нет описания сюжета."
            if len(content) > 400:
                content = content[:400].rsplit(" ", 1)[0].rstrip(".,;:—–-") + "…"
        lines.append(f"{_card_label(hit)} — {content}")
    intro = "По объяснениям к карточкам." if why else "По описаниям Иви."
    return "\n\n".join([intro, *lines])


def discussion_sources(kind: str, message: str, hits: list[Hit]) -> tuple[dict, ...]:
    """Link only the cards and source facts used by the local answer."""
    if kind not in {"details", "comparison", "explanation"}:
        return ()
    cited, lines = [], message.splitlines()
    for hit in hits:
        title = f"«{hit.item.title}»"
        label = _card_label(hit)
        if not any(line.startswith(label + " — ") for line in lines):
            continue
        urls = (reason.url for reason in hit.reasons
                if reason.kind != "caveat" and reason.text.rstrip(".") in message)
        if kind == "explanation":
            cited.extend({"title": title, "url": url} for url in dict.fromkeys(urls) if url)
        elif hit.item.url:
            cited.append({"title": f"{title} на Иви", "url": hit.item.url})
    return tuple(cited)
