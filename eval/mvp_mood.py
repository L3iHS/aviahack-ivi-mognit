"""Small manual tone diagnostic. Run with python -m eval.mvp_mood --scenes INDEX."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from ivi_agent.agent import Agent
from ivi_agent.mood import PROFILES_PATH, VERSION, MoodIndex, detect_mood
from ivi_agent.session_search import SessionSearch


# Editorial judgments based on reading Ivi catalogue synopsis/genres, written
# by a coding agent without using MoodIndex output. None denotes a mixed signal
# or an insufficient synopsis. False means the requested tone is a poor fit.
LABELS = {
    "tense": {
        "m:126968": (True, "Похищение отца используется для давления на героя."),
        "m:145096": (True, "Опасный босс угрожает братьям, угон нужен для спасения."),
        "m:573916": (True, "Друзья предотвращают теракт в Париже после угона истребителя."),
        "m:98347": (True, "Персонажи захвачены из мести, их жизни зависят от спасения."),
        "m:114984": (False, "Похищение запускает погоню в картине, представленной как продолжение комедии."),
        "m:209293": (False, "Главный комический контраст в карточке — звёздный полицейский и горе-напарник."),
        "m:164367": (None, "Отказ тормозов ставит семью под угрозу, но подан как ситуационная комедия."),
        "m:99464": (None, "Смертельная болезнь и работа ЦРУ соседствуют с семейной линией."),
        "m:89599": (True, "Мистический триллер о необъяснимом исчезновении в закрытой лечебнице."),
        "m:149877": (False, "Семейная комедия о медвежонке, подарке и пропавшей книге."),
        "m:478492": (False, "Новогодние истории с теплотой, смехом и праздничными чудесами."),
        "m:587012": (True, "Убийца остаётся среди пассажиров поезда, отрезанного снежной бурей."),
    },
    "cozy": {
        "m:149877": (True, "Семейная комедия о медвежонке, желающем порадовать тётушку."),
        "m:478492": (True, "Новогодний альманах о теплоте, смехе и вере в чудо."),
        "m:549648": (True, "Поездка к бабушке, дружба и новогодние каникулы в семейном мультфильме."),
        "m:89599": (False, "Мистическое исчезновение в закрытой лечебнице для преступников."),
        "m:547455": (False, "История о пропадающих детях заявлена как ужасы."),
    },
    "funny": {
        "m:100104": (True, "Рисковый таксист и неудачливый полицейский образуют комедийную пару."),
        "m:146600": (True, "Карточка обещает кулинарную комедию на основе ситкома."),
        "m:143925": (True, "Романтическая комедия с интригой вокруг отцовства."),
        "m:89599": (False, "Карточка описывает мистический детектив с угрозой и тревогой."),
        "m:547455": (False, "Карточка описывает расследование исчезновений детей и пугающие события."),
    },
}

# Additional failure analysis limited to the five lowest SHA-256(uid) values
# per tone among changed matches. Its selection depends on the ablation.
CHANGED_LABELS = {
    "tense": {
        "m:602510": (None, "Есть охота на демонов и жестокая тайна, но карточка не раскрывает развитие конфликта."),
        "m:99943": (False, "Многолетняя любовная история об отношениях и браке."),
        "m:534316": (True, "Смертельная игра с подрывником задаёт основной конфликт."),
        "m:103379": (None, "Герои ищут опасное оружие, но действие подано как комедийный боевик."),
        "m:67958": (False, "В центре синопсиса любовная линия и сорвавшиеся планы изобретателя."),
    },
    "cozy": {
        "m:103379": (False, "Поиск оружия массового поражения задаёт приключение, где герои идут в бой."),
        "m:131998": (True, "Семейная сказка про вечное детство и волшебные приключения."),
        "m:482279": (None, "Тёплая история о собаке и дружбе соседствует с темой утраты."),
        "m:595351": (False, "Герой оставляет спокойную жизнь и пытается спасти друга из опасной аферы."),
        "m:133979": (True, "Семейная комедия о находчивом примате, любви и изобретениях."),
    },
}

MIXED = "После работы хочу напряжённый французский боевик, не выше 16+"
WITHOUT_TONE = "После работы хочу французский боевик, не выше 16+"
STATE = "Я устал после работы"
QUERY_CASES = {
    "mixed": (MIXED, None, "ok", "tense"),
    "mixed_without_tone": (WITHOUT_TONE, None, "ok", None),
    "explicit_tense": ("Хочу что-нибудь напряжённое", None, "ok", "tense"),
    "explicit_cozy": ("После работы хочу что-нибудь спокойное", None, "ok", "cozy"),
    "ambiguous_state": (STATE, None, "needs_clarification", None),
    "clarification_choice": ("Смешное", {"turns": [STATE], "awaiting": True}, "ok", "funny"),
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def french_action_constraints(item):
    return (
        item.country == "Франция" and "Боевики" in item.genres
        and item.age is not None and item.age <= 16
    )


def compare_profiles(items, catalog, combined, labels):
    rows = []
    for tone, titles in labels.items():
        for uid, (expected, basis) in titles.items():
            row = {
                "uid": uid, "title": items[uid].title, "title_url": items[uid].url,
                "tone": tone, "expected": expected, "basis": basis,
            }
            subtitle = combined.profiles[uid]["subtitle"]
            if subtitle:
                row["subtitle_source"] = {key: subtitle[key] for key in ("bins", "tones", "url")}
            for key, index in (("catalog", catalog), ("catalog_and_subtitles", combined)):
                evidence = index.evidence(uid, tone)
                row[key] = evidence.source if evidence else None
            rows.append(row)
    summary = {}
    for key in ("catalog", "catalog_and_subtitles"):
        summary[key] = {}
        for tone in labels:
            counts = Counter({"tp": 0, "tn": 0, "fp": 0, "fn": 0})
            for row in rows:
                if row["tone"] != tone or row["expected"] is None:
                    continue
                count = ("tp" if row[key] else "fn") if row["expected"] else ("fp" if row[key] else "tn")
                counts[count] += 1
            summary[key][tone] = dict(counts)
    return rows, summary


def compare_queries(worker, catalog, combined):
    modes = {}
    for key, index in (("catalog", catalog), ("catalog_and_subtitles", combined)):
        worker.mood = index
        rows = {}
        clarification_context = None
        for name, (query, context, expected_status, expected_tone) in QUERY_CASES.items():
            if name == "clarification_choice" and clarification_context:
                context = clarification_context
            result = worker.search(query, context)
            if name == "ambiguous_state":
                clarification_context = result.context
            response = result.response
            hits = response.hits[:5]
            intent = detect_mood(" ".join([*(context or {}).get("turns", []), query]))
            row = {
                "query": query,
                "expected_status": expected_status,
                "status": result.status,
                "expected_tone": expected_tone,
                "parsed_tone": intent.tone,
                "interpretation": result.interpretation,
                "clarification": result.clarification,
                "total": len(response.hits),
                "top5": [
                    {"uid": hit.item.uid, "title": hit.item.title,
                     "mood_reasons": [vars(reason) for reason in hit.reasons if reason.kind == "mood"]}
                    for hit in hits
                ],
            }
            if name in {"mixed", "mixed_without_tone"}:
                row["required_constraint_violations"] = [
                    hit.item.uid for hit in response.hits if not french_action_constraints(hit.item)
                ]
                row["non_movie_hits"] = [
                    hit.item.uid for hit in response.hits if hit.item.kind != "movie"
                ]
                row["editorial_tense_top3"] = [
                    LABELS["tense"].get(hit.item.uid, (None, None))[0] for hit in hits[:3]
                ]
            rows[name] = row
        modes[key] = rows
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    agent = Agent()
    worker = SessionSearch(agent, args.scenes, tone_mode="legacy")
    items = {item.uid: item for item in agent.items}
    catalog = MoodIndex(agent.items, agent.enrichment, profiles_path=None)
    combined = worker.mood
    track_profiles = [profile["subtitle"] for profile in combined.profiles.values() if profile["subtitle"]]
    rows, counts = compare_profiles(items, catalog, combined, LABELS)
    changed_rows, changed_counts = compare_profiles(items, catalog, combined, CHANGED_LABELS)
    queries = compare_queries(worker, catalog, combined)
    eligible = sorted(
        uid for uid, item in items.items() if item.kind == "movie" and french_action_constraints(item)
    )
    report = {
        "label_author": "Coding agent, manual reading of local catalogue synopses and genres.",
        "scope": "Purposive diagnostic sample. Ambiguous labels are excluded from the counts.",
        "dataset": {"items": len(items), "catalog_sha256": digest(Path("data/ivi.db")),
                    "mood_profiles_sha256": digest(PROFILES_PATH), "mood_version": VERSION,
                    "scenes_version": worker.scene.metadata["version"] if worker.scene else None,
                    "session_search_sha256": digest(Path("ivi_agent/session_search.py"))},
        "subtitle_coverage": {
            "tracks": len(track_profiles),
            "tense_signal": sum("tense" in profile["tones"] for profile in track_profiles),
            "new_tense_matches": sum(
                catalog.evidence(uid, "tense") is None
                and combined.evidence(uid, "tense") is not None for uid in items
            ),
            "removed_cozy_matches": sum(
                catalog.evidence(uid, "cozy") is not None
                and combined.evidence(uid, "cozy") is None for uid in items
            ),
        },
        "expected_french_action_candidates": eligible,
        "pair_counts": counts,
        "pairs": rows,
        "changed_matches_review": {
            "selection": "Five lowest SHA-256(uid) values per tone among changed matches, no population estimate.",
            "pair_counts": changed_counts,
            "pairs": changed_rows,
        },
        "queries": queries,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
