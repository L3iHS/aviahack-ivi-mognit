import json

import pytest

from ivi_agent.mood import MoodIndex, build_profiles, detect_mood
from ivi_agent.types import Item


def item(**kwargs):
    fields = dict(uid="m:1", id=1, kind="movie", title="Пример", synopsis="Семья празднует Рождество.",
                  year_from=2020, year_to=2020, genres=("Семейные",), tags=(), categories=(), age=6,
                  country="Россия", rating=None, poster=None, url="https://www.ivi.ru/watch/1")
    fields.update(kwargs)
    return Item(**fields)


@pytest.mark.parametrize("query,tone,clarify", [
    ("После работы хочу что-нибудь спокойное", "cozy", False),
    ("Устал, хочу нервный триллер", "tense", False),
    ("Пришёл с работы, хочу напряжённый французский боевик не выше 16+", "tense", False),
    ("Устал после работы", None, True),
    ("Мне грустно", None, True),
    ("Французские комедии", None, False),
    ("не хочу мрачное", None, False),
])
def test_intent(query, tone, clarify):
    intent = detect_mood(query)
    assert intent.tone == tone
    assert intent.needs_clarification is clarify


def test_retains_constraints():
    intent = detect_mood("Устал, хочу нервный французский триллер не выше 16+")
    assert "французский триллер не выше 16+" in intent.remaining_query
    assert "Устал" not in intent.remaining_query
    assert "нервный" not in intent.remaining_query


def test_catalog_is_interpretation_with_source():
    index = MoodIndex([item()], profiles_path=None)
    match = index.evidence("m:1", "cozy")
    assert match and match.score > 0
    assert "Интерпретация" in match.text
    assert match.url == item().url
    assert index.evidence("m:1", "tense") is None
    assert index.evidence("m:404", "cozy") is None


def test_dark_family_film_is_not_cozy():
    film = item(genres=("Семейные", "Триллеры"))
    index = MoodIndex([film], profiles_path=None)
    assert index.evidence(film.uid, "cozy") is None
    assert index.evidence(film.uid, "tense")


def write_track(tmp_path, times=(1, 21, 41, 61), words="Я убью тебя"):
    import csv
    # Full four-quarter coverage, separated on a longer timeline.
    srt = "\n\n".join(f"{i}\n00:{s//60:02d}:{s%60:02d},000 --> 00:{(s+1)//60:02d}:{(s+1)%60:02d},000\n{words}" for i, s in enumerate(times, 1))
    (tmp_path / "1.ru.srt").write_text(srt)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ivi_id", "status", "subtitle_source", "srt_file", "source_url"])
        writer.writeheader()
        writer.writerow(dict(ivi_id="1", status="saved", subtitle_source="OpenSubtitles", srt_file="1.ru.srt", source_url="https://example.test/track"))
    return manifest


def test_subtitle_aggregates_distributed_signals_without_quotes(tmp_path):
    manifest = write_track(tmp_path)
    profiles = build_profiles([item()], manifest, tmp_path)
    track = profiles[0]["subtitle"]
    assert track["tones"] == ["tense"]
    assert len(track["bins"]) >= 3
    assert len(track["sha256"]) == 64
    assert "Я убью тебя" not in json.dumps(profiles, ensure_ascii=False)
    output = tmp_path / "profiles.jsonl"
    output.write_text(json.dumps(profiles[0], ensure_ascii=False) + "\n")
    index = MoodIndex([item()], profiles_path=output)
    assert index.evidence("m:1", "tense").source == "mood:subtitles"
    assert index.evidence("m:1", "cozy") is None
    # Stale catalogue binding must not alter current evidence.
    changed = item(synopsis="Новое описание")
    assert MoodIndex([changed], profiles_path=output).evidence("m:1", "tense") is None


def test_single_threat_is_not_whole_film_tone(tmp_path):
    manifest = write_track(tmp_path, times=(1,))
    profiles = build_profiles([item()], manifest, tmp_path)
    assert profiles[0]["subtitle"]["tones"] == []


def test_manifest_binding_rejected(tmp_path):
    manifest = write_track(tmp_path)
    manifest.write_text(manifest.read_text().replace("1.ru.srt", "../other.ru.srt"))
    with pytest.raises(ValueError):
        build_profiles([item()], manifest, tmp_path)


def test_ivi_tags_and_shields_extend_profile():
    from ivi_agent.ivi_scrape import IviMeta
    film = item(genres=("Драмы",), synopsis="Люди живут в городе.", age=12)
    meta = {film.uid: IviMeta(description="Семейная история.", shields=("простой сюжет",),
                              tones=("комедии", "семейные"))}
    index = MoodIndex([film], profiles_path=None, meta=meta)
    profile = index.profiles[film.uid]
    assert {"funny", "cozy"} <= set(profile["tones"])
    assert "плашка Иви: простой сюжет" in profile["ivi"]["sources"]["funny"]
    assert "теги и плашки Иви" in index.evidence(film.uid, "funny").text


def test_passing_dark_mention_in_full_text_is_ignored_without_dark_genre():
    from ivi_agent.ivi_scrape import IviMeta
    film = item(genres=("Комедии",), synopsis="Весёлая семья.", age=12)
    meta = {film.uid: IviMeta(description="Весёлая семья. Соседи боятся маньяка из новостей.")}
    assert "cozy" in MoodIndex([film], profiles_path=None, meta=meta).profiles[film.uid]["tones"]


def test_profile_hash_tracks_ivi_data(tmp_path):
    from ivi_agent.ivi_scrape import IviMeta
    film = item()
    out = tmp_path / "profiles.jsonl"
    meta = {film.uid: IviMeta(tones=("комедии",))}
    profiles = build_profiles([film], write_track(tmp_path), tmp_path, meta=meta)
    out.write_text(json.dumps(profiles[0], ensure_ascii=False) + "\n")
    assert MoodIndex([film], profiles_path=out, meta=meta).profiles[film.uid]["subtitle"] is not None
    assert MoodIndex([film], profiles_path=out, meta={}).profiles[film.uid]["subtitle"] is None
