from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from threading import Barrier, Lock
from time import sleep

import pytest

from ivi_agent.scene_search import SceneIndex, build_scene_index, parse_srt


def fixture_index(tmp_path, texts, sources=None):
    fields = ['ivi_id', 'status', 'subtitle_source', 'srt_file', 'release']
    with (tmp_path / 'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, text in enumerate(texts, 1):
            (tmp_path / f'{i}.ru.srt').write_text(text)
            writer.writerow(dict(ivi_id=i, status='saved', subtitle_source=(sources or ['OpenSubtitles'] * len(texts))[i-1], srt_file=f'{i}.ru.srt', release='external-release'))
    report = build_scene_index(tmp_path / 'manifest.csv', tmp_path, tmp_path / 'index.db')
    return SceneIndex(tmp_path / 'index.db'), report


def cue(text, n=1, start='00:00:01,000', end='00:00:03,000'):
    return f'{n}\n{start} --> {end}\n{text}\n\n'


def test_parse_validation_order_and_cleanup():
    raw = cue('<i>Второй</i>', 2, '00:00:05,000', '00:00:06,000') + cue('Первый &amp; второй', 1) + cue('bad', 3, end='00:00:00,000')
    cues, invalid = parse_srt(raw)
    assert [c[0] for c in cues] == ['1', '2']
    assert cues[0][3] == 'Первый & второй'
    assert invalid == 1


def test_numbered_cues_survive_missing_and_misplaced_blank_lines():
    raw = (
        '\ufeff1\r\n00:00:01,000 --> 00:00:02,000\r\n\r\nПервая реплика.\r\n'
        '2\r\n00:00:03,000 --> 00:00:04,000\r\n<i>Вторая &amp; последняя.</i>\r\n'
        '3\r\n00:00:06,000 --> 00:00:05,000\r\nПовреждённая реплика.\r\n'
        '4\r\n00:00:07,000 --> 00:00:08,000 X1:000\r\nЦелая реплика.\r\n'
    )
    assert parse_srt(raw) == ([
        ('1', 1000, 2000, 'Первая реплика.'),
        ('2', 3000, 4000, 'Вторая & последняя.'),
        ('4', 7000, 8000, 'Целая реплика.'),
    ], 1)


def test_isolated_text_after_complete_cue_remains_unbound():
    raw = cue('Сохранить эту строку.') + 'Абзац без подтверждённого времени.\n\n' + cue(
        'Следующая реплика.', 2, '00:00:04,000', '00:00:06,000')
    assert parse_srt(raw) == ([
        ('1', 1000, 3000, 'Сохранить эту строку.'),
        ('2', 4000, 6000, 'Следующая реплика.'),
    ], 1)


def test_master_track_retains_original_ids_and_timing():
    raw = Path('subtitles/551119.ru.srt').read_text(encoding='utf-8-sig')
    cues, invalid = parse_srt(raw)
    assert [int(cue[0]) for cue in cues] == list(range(1, 1247))
    assert cues[0][:3] == ('1', 220386, 223283)
    assert cues[-1][:3] == ('1246', 6619078, 6620045)
    assert all('-->' not in cue[3] for cue in cues)
    assert invalid == 1


def test_quote_stemming_scope_and_provenance(tmp_path):
    index, report = fixture_index(tmp_path, [cue('Мы получили загадочное письмо.'), cue('Мы получили письмо от Александра.')])
    hits = index.search('загадочное письмо')
    assert hits[0].uid == 'm:1' and hits[0].match_kind == 'exact'
    assert index.search('загадочные письма')[0].uid == 'm:1'
    assert index.search('письмо', allowed_uids={'m:2'})[0].uid == 'm:2'
    assert index.search('письмо', allowed_uids={'c:1'}) == []
    assert index.search('письмо', allowed_uids=set()) == []
    assert index.search('письмо Наполеон') == []
    h = hits[0]
    assert h.time_label == 'время в дорожке' and h.release == 'external-release'
    assert h.manifest_ref.endswith('manifest.csv#L2') and len(h.sha256) == 64
    assert h.source_url is None and report['indexed_tracks'] == 2
    index.close()


def test_parallel_scene_reads_keep_each_cursor_exclusive(tmp_path, monkeypatch):
    index, _ = fixture_index(tmp_path, [cue('Живая сталь выдерживает нагрузку.'),
                                        cue('Летит полосатый дирижабль.')])
    queries = ['живая сталь', 'полосатый дирижабль']
    expected = [index.search(query) for query in queries]
    connection = index.db
    active_cursor = Lock()
    start = Barrier(len(queries))

    class CheckedCursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchall(self):
            try:
                sleep(0.02)
                return self.cursor.fetchall()
            finally:
                active_cursor.release()

    class CheckedConnection:
        def execute(self, *args):
            assert active_cursor.acquire(blocking=False), 'SQLite already has a cursor in use'
            return CheckedCursor(connection.execute(*args))

    def search(query):
        start.wait(timeout=5)
        return index.search(query)

    try:
        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=len(queries)) as executor:
            patch.setattr(index, 'db', CheckedConnection())
            assert list(executor.map(search, queries)) == expected
    finally:
        index.close()


def test_concept_paraphrase_and_unknown_name(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('Солдаты отправились на фронт.')])
    assert index.search('война')[0].uid == 'm:1'
    assert index.search('война Наполеон') == []
    index.close()


def test_short_excerpt_and_overlaps(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('письмо ' * 60) + cue('письмо опять', 2, '00:00:02,000', '00:00:04,000')])
    hits = index.search('письмо')
    assert len(hits) == 1 and len(hits[0].text) <= 160
    assert hits[0].start_ms == 1000 and hits[0].end_ms == 4000
    assert set(hits[0].cue_ids) == {'1', '2'}
    index.close()


def test_excluded_source_never_published(tmp_path):
    index, report = fixture_index(tmp_path, [cue('секретная цитата')], ['LordFilm'])
    assert report['saved_tracks'] == 1 and report['excluded_source_tracks'] == 1
    assert report['indexed_tracks'] == 0 and index.search('секретная цитата') == []
    index.close()


def test_missing_track_and_empty_query(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('письмо')])
    assert index.search('') == [] and index.search('" OR *') == []
    assert index.search('письмо', limit=0) == []
    index.close()
    (tmp_path / '1.ru.srt').unlink()
    report = build_scene_index(tmp_path / 'manifest.csv', tmp_path, tmp_path / 'index.db')
    assert report['missing_tracks'] == 1 and report['indexed_tracks'] == 0


def test_invalid_binding_rejected(tmp_path):
    (tmp_path / 'manifest.csv').write_text('ivi_id,status,subtitle_source,srt_file\n1,saved,OpenSubtitles,../other.srt\n')
    with pytest.raises(ValueError):
        build_scene_index(tmp_path / 'manifest.csv', tmp_path, tmp_path / 'index.db')


def test_truncated_timestamp_is_invalid():
    cues, invalid = parse_srt('1\n00:00:01,000 -->\ntext\n')
    assert cues == [] and invalid == 1


def test_exact_short_stopword_quote(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('Ты кто?')])
    assert index.search('ты кто')[0].match_kind == 'exact'
    index.close()


def test_exact_is_whole_phrase_not_substring(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('О войнах рассказывают книги.')])
    assert index.search('война')[0].match_kind == 'lexical'
    assert index.search('война', exact_only=True) == []
    index.close()


def test_exact_search_requires_word_order_and_respects_scope(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('Не брат ты мне!'), cue('Ты мне не брат.')])
    assert [hit.uid for hit in index.search('не брат ты мне', exact_only=True)] == ['m:1']
    assert index.search('не брат ты мне', {'m:2'}, exact_only=True) == []
    assert index.search('ты мне', exact_only=True)[0].match_kind == 'exact'
    index.close()


def test_short_query_requires_local_evidence_beyond_colliding_stems(tmp_path):
    index, _ = fixture_index(tmp_path, [
        cue('Я стал лучше, умнее стал. Живу чище.'),
        cue('Наше поле живым стало.'),
        cue('Балку выковали из живой стали.'),
        cue('Живая сталь выдерживает нагрузку.'),
        cue('Редкий металл привезли. Мы долго ждали. Все живы.'),
        cue('Этот живой редкий металл выдерживает нагрузку.'),
        cue('Чемодан был набит редкими вещами.'),
    ])
    hits = index.search('живая сталь')
    assert [h.uid for h in hits] == ['m:4', 'm:3']
    assert [h.match_kind for h in hits] == ['exact', 'lexical']
    assert [h.uid for h in index.search('из живой стали')] == ['m:3']
    assert [h.uid for h in index.search('живой металл')] == ['m:6']
    assert [h.uid for h in index.search('редкая вещь')] == ['m:7']
    assert [h.uid for h in index.search('умнее стал', exact_only=True)] == ['m:1']
    index.close()


def test_short_concept_query_preserves_source_paraphrase_and_does_not_drop_unknown_word(tmp_path):
    index, _ = fixture_index(tmp_path, [cue('Солдаты отправились на фронт. В небе показался истребитель.')])
    assert [h.uid for h in index.search('военный самолет')] == ['m:1']
    assert not index.search('Наполеон самолет')
    index.close()


def test_recover_short_quote_requires_unambiguous_adjacent_track_words(tmp_path):
    index, _ = fixture_index(tmp_path, [cue("Мой полосатый дирижабль уже здесь."),
                                        cue("Увы, полосатый воздушный дирижабль исчез.")])
    try:
        assert index.recover_quote("полосатый дирижабзь") == "полосатый дирижабль"
        assert index.recover_quote("мой полосатый дирижабзь") == "мой полосатый дирижабль"
        assert not index.recover_quote("дирижабзь полосатый")
        assert not index.recover_quote("полосатый дирижабль")
        assert not index.recover_quote("полосатый крокодил")
    finally:
        index.close()


def test_distinctive_exclamation_requires_spoken_form_and_one_title(tmp_path):
    index, _ = fixture_index(tmp_path, [cue("А ну, полосатый дирижабль! Где загадочное письмо?"),
                                        cue("Летит почтовый голубь! Полосатый дирижабль прилетел.")])
    try:
        assert not index.is_distinctive_exclamation(["полосатый", "дирижабль"])
        assert not index.is_distinctive_exclamation(["почтовый", "голубь"])
    finally:
        index.close()


def test_numeric_quotes_preserve_transcript_scope_order_and_cue_gaps(tmp_path):
    index, _ = fixture_index(tmp_path, [
        cue("Проверили. Осталось") + cue("Сорок две детали.", 2, "00:00:04,000", "00:00:06,000"),
        cue("Осталось 41 деталь."),
        cue("Осталось") + cue("42 детали.", 2, "00:00:24,000", "00:00:26,000"),
        cue("Осталось сто сорок две детали."),
        cue("В отчёте 42 детали."),
        cue("Сорок. Две детали."),
    ])
    try:
        hit, = index.search("осталось 42 детали", exact_only=True)
        assert hit.uid == "m:1" and hit.match_kind == "numeric"
        assert hit.text == "Проверили. Осталось Сорок две детали."
        assert (hit.start_ms, hit.end_ms, hit.cue_ids) == (1000, 6000, ("1", "2"))
        assert not index.search("осталось 42 детали", {"m:3", "m:4"}, exact_only=True)
        spelled, = index.search("в отчёте сорок две детали", exact_only=True)
        assert spelled.uid == "m:5" and spelled.text == "В отчёте 42 детали."
        assert not index.search("42 детали", {"m:6"}, exact_only=True)
        assert not index.search("2 детали", {"m:1", "m:4"}, exact_only=True)
    finally:
        index.close()
