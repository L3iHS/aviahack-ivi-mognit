"""Исполнители инструментов агента поверх существующих индексов (T-0040).

Каждый инструмент — узкая обёртка над уже работающим кодом `SessionSearch` и его индексов. Он возвращает
упорядоченный источником список UID и основания (`Reason` с источником и ссылкой) для каждого UID.
Жёсткие условия возвращаются отдельно: `mask` — множество допустимых UID, `exclude` — UID, которые нужно
убрать. Цикл (`loop.py`) пересекает маски всех жёстких вызовов и применяет их к любому источнику.

Недоступный индекс — это `status="unavailable"` с понятной причиной, а не исключение. Неожиданное
исключение выходит наружу: цикл переключается на резервный локальный разбор.

Потокобезопасность: индексы читаются без записи. `SceneIndex` и `SceneVectorIndex` держат одно
соединение SQLite на процесс, поэтому вызовы субтитров сериализуются `_scene_lock`. Кодировщики
(BGE-M3, E5) тоже вызываются по одному через `_model_lock`. Каталожные инструменты работают параллельно.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING, Any

from .. import bge_retrieval
from ..discussion import answer_discussion, discussion_kind
from ..query import _MOODS
from ..scene_search import _terms as scene_terms
from ..session_search import requires_verbatim_quote
from ..songs import song_reason
from ..text import stems
from ..types import Constraints, Hit, QueryPlan, Reason
from .fusion import rrf_fuse
from .schema import (CatalogFilter, CatalogText, DiscussSelection, ExternalRating, PersonSearch, PlotDense,
                     SceneDense, SceneExact, SongLyric, TitleLookup, ToneProfile)

if TYPE_CHECKING:
    from ..session_search import SessionSearch


def scene_supports_words(description: str, scene) -> bool:
    """Лексическое попадание в субтитры подтверждает запрос, только если в реплике есть сами слова запроса.

    FTS расширяет слова понятиями лексикона («гонки», «такси» → «водитель», «автомобиль»), и такая реплика не
    содержит ни одного слова зрителя. Для короткого запроса (до двух слов) нужны все слова, для длинного —
    не меньше двух третей. Цитаты, числа и смысловые попадания (E5, BGE) проверяются своими путями."""
    if scene.match_kind != "lexical":
        return True
    wanted = set(scene_terms(description).split())
    if not wanted:
        return True
    need = len(wanted) if len(wanted) <= 2 else math.ceil(len(wanted) * 2 / 3)
    return len(wanted & set(scene_terms(scene.text).split())) >= need


# Инструменты, которые ищут кандидатов по тексту реплики (определяют пул кандидатов).
RETRIEVAL_TOOLS = frozenset({"title_lookup", "catalog_text", "plot_dense", "scene_exact", "scene_dense", "song_lyric"})
# Жанры, которые локальный разбор связывает с настроением (`query._MOODS`, мягкое предпочтение `soft_genres`).
_TONE_MOODS = {"cozy": "уютное", "funny": "смешное", "tense": "захватывающее", "heavy": "трогательное",
               "romantic": "романтичное"}
TONE_GENRES = {tone: frozenset(genres) for tone, mood in _TONE_MOODS.items()
               for label, _, genres in _MOODS if label == mood}
NO_SELECTION ="У меня нет карточек этой подборки. Повторите поиск, чтобы обсудить варианты."
SCENES_UNAVAILABLE = "Поиск по субтитрам сейчас недоступен. Совпадения в репликах и сценах не проверены."
TEXT_LIMIT = 200


class ToolUnavailable(RuntimeError):
    """Индекс или данные для инструмента недоступны в этой сборке."""


@dataclass
class ToolContext:
    query: str
    allowed: set[str] | None = None          # маска жёстких условий первой фазы; None — весь каталог
    selection: list[Hit] = field(default_factory=list)
    subtitles_only_for: str | None = None


@dataclass
class ToolResult:
    name: str
    call_id: str
    uids: list[str] = field(default_factory=list)                 # порядок задаёт источник
    reasons: dict[str, list[Reason]] = field(default_factory=dict)
    mask: set[str] | None = None                                  # жёсткое условие: допустимые UID
    exclude: set[str] = field(default_factory=set)                # жёсткое исключение
    soft: bool = False                                            # мягкое предпочтение (только ранжирование)
    status: str = "ok"                    # ok | empty | not_found | ambiguous | unavailable | no_selection
    ms: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_trace(self, items: dict | None = None) -> dict:
        data = {"tool": self.name, "call_id": self.call_id, "status": self.status, "soft": self.soft,
                "count": len(self.uids), "candidate_uids": self.uids[:12], "ms": round(self.ms, 2)}
        if self.mask is not None:
            data["mask_size"] = len(self.mask)
        if self.exclude:
            data["excluded"] = len(self.exclude)
        if self.error:
            data["error"] = self.error
        for key in ("sublists", "note", "recovered_quote", "constraints", "stills_bge"):
            if key in self.extra:
                data[key] = self.extra[key]
        if "derived_from" in self.extra:
            data.update(derived_from=self.extra["derived_from"], preferences=self.extra.get("preferences", {}))
        return data


def constraints_of(call: CatalogFilter) -> Constraints:
    return Constraints(
        kinds=set(call.kinds), genres_all=set(call.genres_all), genres_any=set(call.genres_any),
        genres_not=set(call.genres_not), tags_all=set(call.tags_all), tags_not=set(call.tags_not),
        countries_any=set(call.countries_any), countries_not=set(call.countries_not),
        categories_any=set(call.categories_any), year_min=call.year_min, year_max=call.year_max,
        age_max=call.age_max, rating_min=call.rating_min, rating_max=call.rating_max, sort=call.sort,
        year_ranges_not={tuple(pair) for pair in call.excluded_year_ranges},
    )


def runtime_seconds(runtime: dict) -> int:
    return runtime.get("seconds", runtime["minutes"] * 60)


def duration_reason(runtime: dict) -> Reason:
    minutes, seconds = divmod(runtime_seconds(runtime), 60)
    length = f"{minutes} мин" + (f" {seconds} с" if seconds else "")
    return Reason("filter", f"Длительность — {length}", "ivi:duration", runtime["url"])


class Tools:
    """Исполнители одиннадцати инструментов `schema.ToolCall` поверх одного `SessionSearch`."""

    def __init__(self, session: SessionSearch):
        self.session = session
        self.index = session.base.index
        self._scene_lock = threading.Lock()
        self._model_lock = threading.Lock()

    # ------------------------------------------------------------------ общий вход
    def run(self, call, ctx: ToolContext) -> ToolResult:
        started = perf_counter()
        try:
            result = getattr(self, "_" + call.tool)(call, ctx)
        except ToolUnavailable as exc:
            result = ToolResult(call.tool, call.id, status="unavailable", error=str(exc))
        result.ms = (perf_counter() - started) * 1000
        return result

    def by_prior(self, uids) -> list[str]:
        """UID по убыванию сглаженного рейтинга Иви (T-0036); равенство — по UID."""
        prior = self.index.bayesian_rating_pct
        pos = self.index.uid_pos
        return sorted(uids, key=lambda uid: (-float(prior[pos[uid]]), uid))

    def soft_genre_list(self, tone: str, pool) -> list[str]:
        """Мягкий жанр настроения (как `soft_genres` у локального разбора): позиции пула с подходящим жанром по
        сглаженному рейтингу. Отдельный список в RRF, не фильтр."""
        genres = TONE_GENRES.get(tone)
        if not genres:
            return []
        items = self.session.items
        return self.by_prior(uid for uid in pool if genres.intersection(items[uid].genres))

    def _universe(self, ctx: ToolContext) -> set[str]:
        return set(self.session.items) if ctx.allowed is None else ctx.allowed

    def _excluded_by_terms(self, terms: list[str]) -> set[str]:
        """Темы, которых в сюжете быть не должно: та же лексическая проверка, что у локального разбора.
        Каждый элемент — фраза: её слова должны встретиться все вместе («Великая Отечественная война» не
        исключает любой фильм со словом «война»); элементы объединяются."""
        excluded = None
        for term in terms:
            words = list(dict.fromkeys(stems(term)))
            if not words:
                continue
            mask = None
            for word in words:
                plan = QueryPlan(term, Constraints(), "", not_terms=[word])
                part, _ = self.index.exclusion_mask(plan, self.session.cfg.semantic)
                mask = part if mask is None else mask & part
            excluded = mask if excluded is None else excluded | mask
        if excluded is None:
            return set()
        return {item.uid for item, skip in zip(self.session.base.items, excluded) if skip}

    # ------------------------------------------------------------------ каталог
    def _catalog_filter(self, call: CatalogFilter, ctx: ToolContext) -> ToolResult:
        constraints = constraints_of(call)
        mask = self.index.filter_mask(constraints)
        uids = {item.uid for item, keep in zip(self.session.base.items, mask) if keep}
        reasons: dict[str, list[Reason]] = {}
        note = ""
        if call.min_minutes is not None or call.max_minutes is not None:
            low = (call.min_minutes or 0) * 60
            high = call.max_minutes * 60 if call.max_minutes is not None else None
            timed = {uid: value for uid in uids if (value := self.session.credit.runtime(uid))}
            if not timed:
                note = "missing_duration"
            uids = {uid for uid, value in timed.items()
                    if runtime_seconds(value) >= low and (high is None or runtime_seconds(value) <= high)}
            reasons = {uid: [duration_reason(timed[uid])] for uid in uids}
        extra = {"constraints": {key: value for key, value in call.model_dump().items()
                                 if key not in {"tool", "id", "source", "required"} and value not in (None, [], False)},
                 "sort": call.sort, "top_n": call.top_n, "filter": constraints}
        if note:
            extra["note"] = note
        if call.required:
            result = ToolResult(call.tool, call.id, self.by_prior(uids), reasons, mask=uids, extra=extra)
        else:
            scoped = uids if ctx.allowed is None else uids & ctx.allowed
            result = ToolResult(call.tool, call.id, self.by_prior(scoped), reasons, soft=True, extra=extra)
        result.status = "ok" if (result.mask if call.required else result.uids) else "empty"
        return result

    def _title_lookup(self, call: TitleLookup, ctx: ToolContext) -> ToolResult:
        session = self.session
        items, _, _, key = session._title(call.title)
        if not items:
            variants = session.inflected_titles.get(tuple(stems(call.title, drop_stop=False)), ())
            if len(variants) == 1:
                key = next(iter(variants))
                items = session.by_title.get(key, [])
        partial = session.title_substring_matches(call.title) if not items and not call.exclude else {}
        if partial:
            items = [session.items[uid] for uid in partial]
        if call.year is not None:
            items = [item for item in items if item.year_from is not None
                     and item.year_from <= call.year <= (item.year_to or item.year_from)]
        found = sorted(items, key=lambda item: (item.year_from or 9999, item.uid))
        if call.exclude:
            return ToolResult(call.tool, call.id, exclude={item.uid for item in found},
                              status="ok" if found else "not_found",
                              extra={"titles": [item.title for item in found], "exclude": True})
        reasons = {item.uid: [partial[item.uid] if partial else session.title_reason(item, key)] for item in found}
        uids = [item.uid for item in found]
        if not partial and len(found) == 1:
            for uid, reason in session.related_parts.get(found[0].uid, {}).items():
                if uid not in reasons:
                    uids.append(uid)
                    reasons[uid] = [reason]
        return ToolResult(call.tool, call.id, uids, reasons, mask=set(uids),
                          status="ok" if uids else "not_found",
                          extra={"titles": [item.title for item in found], "parts": len(uids) > len(found),
                                 "title_fragment": call.title if partial else ""})

    def _person_search(self, call: PersonSearch, ctx: ToolContext) -> ToolResult:
        if call.role == "director":
            raise ToolUnavailable("В доступных данных нет режиссёров: условие не проверено.")
        credit = self.session.credit
        resolution = credit.resolve(call.name)
        if not (resolution.matches or resolution.ambiguous):
            resolution = credit.resolve("с " + call.name)
        matches = list(resolution.matches)
        if resolution.ambiguous and not matches:
            options = self.session._actor_options(resolution.ambiguous)
            choice = options.get(ctx.query.strip())
            if choice is None:
                return ToolResult(call.tool, call.id, mask=set(), status="ambiguous",
                                  extra={"clarification": {"question": "Какого актёра вы имеете в виду?",
                                                           "options": list(options)[:5]}})
            matches = [choice]
        if not matches:
            return ToolResult(call.tool, call.id, mask=set(), status="not_found",
                              extra={"note": f"«{call.name}» не найден среди актёров в доступных данных"})
        allowed = set.intersection(*(set(actor.uids) for actor in matches))
        reasons = {}
        for uid in allowed:
            reasons[uid] = [Reason("actor", f"В ролях — {evidence['name']}", evidence["source"], evidence["url"])
                            for actor in matches if (evidence := credit.evidence(uid, actor))]
        # Карточка Иви — прямое подтверждение роли; Wikidata — внешний справочник.
        ordered = sorted(self.by_prior(allowed), key=lambda uid: not any(
            reason.source == "ivi:cast" for reason in reasons[uid]))
        return ToolResult(call.tool, call.id, ordered, reasons, mask=allowed,
                          extra={"actors": matches, "names": [actor.name for actor in matches]})

    def _catalog_text(self, call: CatalogText, ctx: ToolContext) -> ToolResult:
        excluded = self._excluded_by_terms(call.exclude_terms)
        if not call.query.strip():
            return ToolResult(call.tool, call.id, exclude=excluded, status="empty",
                              extra={"note": "only_exclusion"})
        if ctx.allowed is not None and not ctx.allowed:
            return ToolResult(call.tool, call.id, exclude=excluded, status="empty")
        plan = QueryPlan(call.query, Constraints(), call.query, strategy="semantic")
        response = self.session.base.search(call.query, k=TEXT_LIMIT, plan=plan, cfg=self.session.cfg,
                                            allowed_uids=ctx.allowed)
        if response.trace.get("general_query") or response.trace.get("blank_query"):
            hits = []      # нечего искать по тексту: общий список по рейтингу — не основание
        else:
            hits = [hit for hit in response.hits if hit.item.uid not in excluded]
        reasons = {hit.item.uid: [reason for reason in hit.reasons if reason.kind != "caveat"] or hit.reasons
                   for hit in hits}
        return ToolResult(call.tool, call.id, [hit.item.uid for hit in hits], reasons, exclude=excluded,
                          status="ok" if hits else "empty")

    def _bge(self, story: str, ctx: ToolContext, layers: set[str], *, query_vector=None) -> tuple[list[tuple[str, Reason]], dict]:
        session = self.session
        if session.bge_index is None:
            return [], {"status": "disabled"}
        with self._model_lock:
            selected, trace = bge_retrieval.retrieve(
                session.bge_index, story, self._universe(ctx), session.items, session.movie_ids,
                strict_quote=False, query_vector=query_vector)
        return [(reason.uid, reason) for _, reason in selected if reason.layer in layers], trace

    def _plot_dense(self, call: PlotDense, ctx: ToolContext) -> ToolResult:
        excluded = self._excluded_by_terms(call.exclude_terms)
        session = self.session
        with self._model_lock:
            plots = session.plot.search(call.query, ctx.allowed, limit=16)
        reasons: dict[str, list[Reason]] = {}
        lexical = []
        for match in plots:
            if match.uid in excluded:
                continue
            item = session.items[match.uid]
            lexical.append(match.uid)
            reasons[match.uid] = [Reason("story", f"Похожее описание в каталоге. {match.excerpt}",
                                         "catalog:synopsis", item.url)]
        semantic, bge_trace = self._bge(call.query, ctx, {"card", "description", "season_description", "episode"})
        dense = []
        for uid, reason in semantic:
            if uid in excluded:
                continue
            dense.append(uid)
            reasons.setdefault(uid, []).append(reason)
        # Подтверждённые внешние факты о сюжете — тот же источник, что у локального поиска (`story_facts`).
        requested = set(stems(call.query))
        facts = []
        for uid, words, reason in session.story_facts:
            if (uid in excluded or uid in facts or (ctx.allowed is not None and uid not in ctx.allowed)
                    or len(requested & words) < max(2, (len(requested) + 1) // 2)):
                continue
            facts.append(uid)
            reasons.setdefault(uid, []).insert(0, reason)
        sublists = {"plot_lexical": lexical, "bge_synopses": dense, "story_facts": facts}
        uids = [fused.uid for fused in rrf_fuse({k: v for k, v in sublists.items() if v})]
        return ToolResult(call.tool, call.id, uids, reasons, exclude=excluded, status="ok" if uids else "empty",
                          extra={"sublists": {k: len(v) for k, v in sublists.items()},
                                 "bge_m3": bge_trace.get("status")})

    # ------------------------------------------------------------------ субтитры
    def _scene_reason(self, scene):
        from ..session_search import SceneReason

        text = f"Похожий фрагмент реплик. {scene.text}" if scene.match_kind == "semantic" else scene.text
        return SceneReason("scene", text, f"subtitles:{scene.source}", scene.source_url,
                           scene.start_ms, scene.end_ms, scene.time_label, scene.release,
                           scene.manifest_ref, scene.match_kind, scene.uid, scene.srt_file, scene.sha256)

    def _song_lyric(self, call: SongLyric, ctx: ToolContext) -> ToolResult:
        """Песня из фильма по цитате или названию (T-0048). Модель уже решила, что это песня, поэтому
        действуют пороги для явного признака песни."""
        songs = getattr(self.session, "songs", None)
        if not songs:
            raise ToolUnavailable("Индекс песен недоступен.")
        found = songs.search(call.quote, cue=True, encoder=getattr(self.session, "bge_index", None))
        universe = self._universe(ctx)
        uids, reasons = [], {}
        # Модель уже сочла фрагмент песней, поэтому и слабое совпадение идёт кандидатом в общий RRF.
        for match in found.matches if found.status in ("match", "weak") else ():
            uid = match.song.uid
            if uid not in self.session.items or uid not in universe:
                continue
            if uid not in reasons:
                uids.append(uid)
            reasons.setdefault(uid, []).append(song_reason(match))
        extra = {"note": found.status}
        if uids:
            first = reasons[uids[0]][0]
            extra["message"] = (f"Песня «{first.song_title}» звучит в фильме «{self.session.items[uids[0]].title}»."
                                if first.verified else
                                f"Песня «{first.song_title}» связана с фильмом «{self.session.items[uids[0]].title}», "
                                "но эта связь пока не подтверждена источниками.")
        status = "ok" if uids else "not_found"
        return ToolResult(call.tool, call.id, uids, reasons, status=status, extra=extra)

    def _scene_exact(self, call: SceneExact, ctx: ToolContext) -> ToolResult:
        scene_index = self.session.scene
        if scene_index is None:
            raise ToolUnavailable(SCENES_UNAVAILABLE)
        recovered = ""
        with self._scene_lock:
            scenes = scene_index.search(call.quote, ctx.allowed, limit=30, exact_only=True)
            if (not scenes and not requires_verbatim_quote(ctx.query, call.quote)
                    and (recovered := scene_index.recover_quote(call.quote))):
                scenes = [replace(scene, match_kind="lexical")
                          for scene in scene_index.search(recovered, ctx.allowed, limit=30, exact_only=True)]
        uids, reasons = [], {}
        for scene in scenes:
            if scene.uid not in reasons:
                uids.append(scene.uid)
                reasons[scene.uid] = [self._scene_reason(scene)]
        extra = {"recovered_quote": recovered} if recovered else {}
        extra["numeric"] = any(scene.match_kind == "numeric" for scene in scenes)
        return ToolResult(call.tool, call.id, uids, reasons, status="ok" if uids else "empty", extra=extra)

    def _scene_dense(self, call: SceneDense, ctx: ToolContext) -> ToolResult:
        session = self.session
        if session.scene is None and session.vectors is None and session.bge_index is None:
            raise ToolUnavailable(SCENES_UNAVAILABLE)
        lexical, vectors = [], []
        with self._scene_lock:
            if session.scene is not None:
                lexical = [scene for scene in session.scene.search(call.description, ctx.allowed, limit=30)
                           if scene_supports_words(call.description, scene)]
            if session.vectors is not None and len(set(stems(call.description))) >= 2:
                with self._model_lock:
                    try:
                        vectors = session.vectors.search(call.description, ctx.allowed, limit=8)
                    except (ImportError, OSError, RuntimeError, ValueError):
                        vectors = []
        reasons: dict[str, list[Reason]] = {}
        sublists: dict[str, list[str]] = {"subtitles_fts": [], "subtitles_e5": [], "bge_subtitles": []}
        for name, stream in (("subtitles_fts", lexical), ("subtitles_e5", vectors)):
            for scene in stream:
                if scene.uid not in sublists[name]:
                    sublists[name].append(scene.uid)
                    reasons.setdefault(scene.uid, []).append(self._scene_reason(scene))
        stills = session.stills
        use_stills = stills.status != "off" and ctx.subtitles_only_for != call.id
        vector = stills.query_vector(session.bge_index, call.description) if use_stills else None
        if vector is None:
            semantic, _ = self._bge(call.description, ctx, {"subtitle"})
        else:
            semantic, _ = self._bge(call.description, ctx, {"subtitle"}, query_vector=vector)
        for uid, reason in semantic:
            if uid not in sublists["bge_subtitles"]:
                sublists["bge_subtitles"].append(uid)
                reasons.setdefault(uid, []).append(reason)
        uids = [fused.uid for fused in rrf_fuse({k: v for k, v in sublists.items() if v})]
        extra = {"sublists": {k: len(v) for k, v in sublists.items()}}
        if use_stills:
            frames, trace = stills.search(session.bge_index, call.description, self._universe(ctx), query_vector=vector)
            extra.update(stills_bge=trace, scene_uids=uids.copy())
            extra["sublists"]["stills_bge"] = len(frames)
            for _, reason in frames:
                if reason.uid not in uids:
                    uids.append(reason.uid)
                reasons.setdefault(reason.uid, []).insert(0, reason)
        return ToolResult(call.tool, call.id, uids, reasons, status="ok" if uids else "empty", extra=extra)

    # ------------------------------------------------------------------ тон и оценки
    def _tone_profile(self, call: ToneProfile, ctx: ToolContext) -> ToolResult:
        session = self.session
        if call.tone is None:
            return ToolResult(call.tool, call.id, soft=True, status="ok")
        if call.excluded:
            # Исключаем только позиции с подтверждённым признаком тона: отсутствие признака не доказывает отсутствие тона.
            excluded = {uid for uid in session.items if session._tone_evidence(uid, call.tone, call.part)}
            return ToolResult(call.tool, call.id, exclude=excluded, extra={"situation": call.situation})
        matches = []
        for uid in self._universe(ctx):
            if match := session._tone_evidence(uid, call.tone, call.part):
                matches.append((uid, match))
        matches.sort(key=lambda pair: (-pair[1].score, pair[0]))
        reasons = {uid: [Reason("mood", match.text, match.source, match.url)] for uid, match in matches}
        return ToolResult(call.tool, call.id, [uid for uid, _ in matches], reasons, soft=True,
                          status="ok" if matches else "empty", extra={"situation": call.situation})

    def _external_rating(self, call: ExternalRating, ctx: ToolContext) -> ToolResult:
        ratings = self.session.rt_ratings
        if not ratings:
            raise ToolUnavailable("Оценки Rotten Tomatoes сейчас недоступны.")

        def accepts(rating) -> bool:
            if call.min_percent is None:
                return True
            values = {"critic": (rating.critic,), "audience": (rating.audience,),
                      "both": (rating.critic, rating.audience)}[call.which]
            return all(value >= call.min_percent for value in values)

        keys = {"critic": lambda r: (-r.critic, -r.audience), "audience": lambda r: (-r.audience, -r.critic),
                "both": lambda r: (-min(r.critic, r.audience), -r.critic)}[call.which]
        rated = sorted((uid for uid, rating in ratings.items() if accepts(rating)),
                       key=lambda uid: (*keys(ratings[uid]), uid))
        reasons = {uid: [ratings[uid].reason()] for uid in rated}
        hard = call.min_percent is not None
        return ToolResult(call.tool, call.id, rated, reasons, mask=set(rated) if hard else None, soft=not hard,
                          status="ok" if rated else "empty")

    # ------------------------------------------------------------------ обсуждение подборки
    def _discuss_selection(self, call: DiscussSelection, ctx: ToolContext) -> ToolResult:
        hits = list(ctx.selection)
        if not hits:
            return ToolResult(call.tool, call.id, status="no_selection",
                              extra={"answer": NO_SELECTION, "kind": None})
        by_uid = {hit.item.uid: hit for hit in hits}
        chosen = [by_uid[uid] for uid in dict.fromkeys(call.uids) if uid in by_uid]
        kind = discussion_kind(ctx.query, has_selection=True)
        if kind in (None, "out_of_scope"):
            kind = "comparison" if len(chosen) == 2 else "explanation"
        answer = answer_discussion(ctx.query, kind, hits)
        if chosen and answer.startswith(("Укажите", "В подборке нет")):
            # Номера в реплике не распознаны шаблоном; модель назвала карточки по UID из подборки.
            subset = [replace(hit, rank=position) for position, hit in enumerate(chosen, 1)]
            prompt = "сравни первые два" if kind == "comparison" and len(subset) == 2 else "расскажи о первом"
            answer = answer_discussion(prompt, kind if len(subset) == 2 else "explanation", subset)
        return ToolResult(call.tool, call.id, [hit.item.uid for hit in chosen], status="ok",
                          extra={"answer": answer, "kind": kind})
