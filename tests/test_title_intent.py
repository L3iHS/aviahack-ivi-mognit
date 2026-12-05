import pytest
import csv
from ivi_agent.agent import Agent
from ivi_agent.data import load_catalog
from ivi_agent.session_search import SessionSearch
from ivi_agent.title_parts import numbered_title_aliases
from scripts.ivi_scrape.export_original_titles import DATA, export_original_titles


def test_original_title_snapshot_reproduces_from_ivi_meta(tmp_path):
    output = tmp_path / 'titles.csv'
    export_original_titles(load_catalog(), DATA / 'ivi_scrape/meta', output)
    assert output.read_bytes() == (DATA / 'ivi_original_titles.csv').read_bytes()
    with output.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len({row['uid'] for row in rows}) == len(rows)
    assert any(row['uid'] == 'm:109726' and row['original_title'] == 'Intouchables' for row in rows)


@pytest.fixture(scope='module')
def session():
    s = SessionSearch(Agent(), None)
    yield s
    s.close()


@pytest.mark.parametrize(('query', 'expected'), [
    ('брат', True),
    ('  «БРАТ»! ', True),
    ('Intouchables', True),
    ('Брат, 1997', False),
    ('Брат, не выше 12+', False),
    ('не брат', False),
    ('Бра', False),
    ('реплика «Брат»', False),
    ('«»', False),
])
def test_exact_title_requires_a_whole_catalogue_title_or_alias(session, query, expected):
    assert session.is_exact_title(query) is expected


def test_normalized_title_preserves_distinct_versions(session):
    query = '«ГРАФ МОНТЕ-КРИСТО»'
    assert session.is_exact_title(query)
    result = session.search(query)
    assert {hit.item.uid for hit in result.response.hits} == {'m:543790', 'c:19881'}
    assert {item['label'] for item in result.suggestions} == {'Фильм 2024 года', 'Сериал 2024 года'}


def test_numbered_aliases_keep_exact_titles_and_other_title_tokens():
    assert numbered_title_aliases([
        'джон уик 2', 'рэмбо iv', 'другая история-5', 'книга iii', 'книга 3',
        'чернобыль 1986', 'история 02', 'фильм i', 'иностранное название 1', 'шпион x', 'i', 'x', '2',
    ]) == {
        'джон уик ii': 'джон уик 2',
        'рэмбо 4': 'рэмбо iv',
        'другая история-v': 'другая история-5',
    }


@pytest.mark.parametrize(('query', 'uid', 'source'), [
    ('Джон Уик II', 'm:137070', 'catalog:title'),
    ('Джона Уика 2', 'm:137070', 'catalog:title'),
    ('Джона Уика II', 'm:137070', 'catalog:title'),
    ('фильм под названием «Джона Уика 2»', 'm:137070', 'catalog:title'),
    ('Рэмбо 4', 'm:59561', 'catalog:title'),
    ('Saw X', 'm:573280', 'ivi:original_title'),
])
def test_numbered_title_variants_retain_part_and_source(session, query, uid, source):
    result = session.search(query)
    assert result.status == 'ok'
    assert result.response.trace['strategy'] == 'title'
    hit = result.response.hits[0]
    assert hit.item.uid == uid
    assert hit.reasons[0].source == source
    assert all(related.reasons[0].kind == 'franchise' for related in result.response.hits[1:])


def test_numbered_alias_respects_year_and_missing_part(session):
    assert not session.is_exact_title('Chinaehaneun 10')
    known = session.search('фильм «Джон Уик II» 2017 года')
    assert [hit.item.uid for hit in known.response.hits] == ['m:137070']
    wrong_year = session.search('фильм «Джон Уик II» 2019 года')
    assert wrong_year.status == 'no_results'
    missing = session.search('название «Джон Уик XII»')
    assert missing.response.trace['why_empty'] == 'title_not_in_catalog'
    assert not missing.response.hits
    assert not session.search('Форсаж 2').response.hits


@pytest.mark.parametrize('query', [
    'фильм по названию Живая сталь', 'Название: Живая сталь',
    'Ищу фильм «Живая сталь»', '«Живая сталь»',
])
def test_missing_title_never_returns_unrelated_movies(session, query):
    result = session.search(query)
    assert result.status == 'no_results'
    assert not result.response.hits
    assert result.response.trace['why_empty'] == 'title_not_in_catalog'
    assert 'Живая сталь' in result.response.message
    assert 'не найдено в доступном каталоге' in result.response.message


@pytest.mark.parametrize(('query', 'uid'), [
    ('фильм по названию Брат', 'm:33531'),
    ('название Брат 2', 'm:33560'),
    ('фильм «Брат»', 'm:33531'),
    ('сериал по названию Граф Монте-Кристо', 'c:19881'),
])
def test_known_title_and_kind_are_preserved(session, query, uid):
    result = session.search(query)
    assert result.status == 'ok'
    assert result.response.hits[0].item.uid == uid
    assert result.response.hits[0].reasons[0].source == 'catalog:title'


def test_title_homonyms_respect_kind_and_year(session):
    for query, uid in [('фильм «Граф Монте-Кристо» 2024 года', 'm:543790'),
                       ('сериал «Граф Монте-Кристо» 2024 года', 'c:19881')]:
        result = session.search(query)
        assert [hit.item.uid for hit in result.response.hits] == [uid]


@pytest.mark.parametrize('query', ['ДЖОН УИК', 'Название: жон Уи', 'Название: Wick: Chapter'])
def test_title_fragment_matches_catalog_and_original_titles(session, query):
    result = session.search(query)
    assert [hit.item.uid for hit in result.response.hits] == ['m:137070', 'm:184614', 'm:513744']
    assert result.interpretation['strict'][0].startswith('Часть названия · ')
    for hit in result.response.hits:
        reason = hit.reasons[0]
        expected = 'ivi:original_title' if 'Wick' in query else 'catalog:title'
        assert reason.kind == 'title' and reason.source == expected and reason.url
        assert 'часть' in reason.text


def test_title_fragment_respects_explicit_year(session):
    result = session.search('фильм «Джон Уик» 2019 года')
    assert [hit.item.uid for hit in result.response.hits] == ['m:184614']


def test_normal_plot_query_keeps_its_search(session):
    result = session.search('фильм где аристократ нанимает помощника')
    assert any(hit.item.uid == 'm:109726' for hit in result.response.hits)
    assert result.response.trace.get('why_empty') != 'title_not_in_catalog'


def test_known_quoted_title_with_plot_is_not_reported_missing(session):
    result = session.search('Ищу фильм «1+1», где аристократ нанимает помощника')
    assert result.response.trace.get('why_empty') != 'title_not_in_catalog'
    assert any(hit.item.uid == 'm:109726' for hit in result.response.hits)


def test_quoted_dialogue_is_not_title(session):
    result = session.search('«не брат ты мне»')
    assert result.response.trace.get('why_empty') == 'subtitles_unavailable'
    assert 'Дословная реплика' in result.interpretation['strict']


def test_ambiguous_short_query_uses_neutral_empty_message(session):
    result = session.search('живая сталь')
    assert result.status == 'no_results'
    assert result.response.message == 'По запросу «живая сталь» ничего не нашли. Можно уточнить название или описать сюжет.'
    assert not any(value.startswith('Сюжет · ') for value in result.interpretation['preferences'])


def test_unknown_single_word_asks_for_detail_and_accepts_a_new_title(session):
    result = session.search('какшки')

    assert result.status == 'needs_clarification'
    assert result.clarification['question']
    assert result.context == {'turns': [], 'awaiting': True}

    clarified = session.search('Такси 2', {**result.context, 'refine': True})
    assert clarified.response.hits[0].item.uid == 'm:114984'
    assert clarified.context['turns'] == ['Такси 2']


def test_original_titles_validate_identity_and_keep_collisions(session, tmp_path):
    path = tmp_path / 'original.csv'
    rows = [
        {'uid': 'm:109726', 'title': '1+1', 'original_title': 'Intouchables', 'source_url': 'https://www.ivi.ru/watch/109726'},
        {'uid': 'm:109726', 'title': '1+1', 'original_title': 'The Intouchables', 'source_url': 'https://www.ivi.ru/watch/1-plus-1'},
        {'uid': 'm:109726', 'title': '1+1', 'original_title': 'Брат', 'source_url': 'https://www.ivi.ru/watch/109726'},
        {'uid': 'm:109726', 'title': 'Другая работа', 'original_title': 'Bad Title', 'source_url': 'https://www.ivi.ru/watch/109726'},
        {'uid': 'm:109726', 'title': '1+1', 'original_title': 'Bad Source', 'source_url': 'https://example.com/watch/109726'},
        {'uid': 'm:109726', 'title': '1+1', 'original_title': 'Wrong Source', 'source_url': 'https://www.ivi.ru/watch/33531'},
        {'uid': 'c:9999999', 'title': '1+1', 'original_title': 'Unknown UID', 'source_url': 'https://www.ivi.ru/watch/9999999'},
    ]
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['uid', 'title', 'original_title', 'source_url'])
        writer.writeheader(); writer.writerows(rows)
    search = SessionSearch(session.base, None, original_titles_path=path)
    try:
        for query in ('Intouchables', 'фильм по названию Intouchables', 'фильм «Intouchables» 2011 года'):
            result = search.search(query)
            hit = next(hit for hit in result.response.hits if hit.item.uid == 'm:109726')
            assert hit.reasons[0].text == 'Совпадает оригинальное название'
            assert hit.reasons[0].source == 'ivi:original_title'
            assert hit.reasons[0].url == 'https://www.ivi.ru/watch/109726'
        assert search.search('The Intouchables').response.hits[0].reasons[0].url == 'https://www.ivi.ru/watch/1-plus-1'
        result = search.search('Брат')
        assert search.is_exact_title('Брат')
        reasons = {hit.item.uid: hit.reasons[0] for hit in result.response.hits}
        assert reasons['m:33531'].source == 'catalog:title'
        assert reasons['m:109726'].source == 'ivi:original_title'
        for query in ('Bad Title', 'Bad Source', 'Wrong Source', 'Unknown UID'):
            assert not search.is_exact_title(query)
            assert search.search(f'название {query}').response.trace['why_empty'] == 'title_not_in_catalog'
    finally:
        search.close()


def test_absent_original_titles_file_preserves_catalog(session, tmp_path):
    search = SessionSearch(session.base, None, original_titles_path=tmp_path / 'absent.csv')
    try:
        assert search.search('Брат').response.hits[0].item.uid == 'm:33531'
        assert search.search('название Intouchables').response.trace['why_empty'] == 'title_not_in_catalog'
    finally:
        search.close()
