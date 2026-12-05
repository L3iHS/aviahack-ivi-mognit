import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ivi_agent.credits import CreditIndex
from ivi_agent.data import load_catalog

PUBLIC_CREDITS = Path(__file__).resolve().parents[1] / 'data/credits.ivi.jsonl'


@pytest.fixture(scope='module')
def credits():
    return CreditIndex(load_catalog())


def test_real_corpus_bindings(credits):
    assert credits.rejected == []
    assert len(credits._names) > 8000
    rows = [json.loads(line) for line in PUBLIC_CREDITS.read_text().splitlines()]
    for row in rows:
        expected = {'minutes': row['runtime_minutes'], 'url': row['ivi_url']}
        if 'runtime_seconds' in row:
            expected['seconds'] = row['runtime_seconds']
        assert credits.runtime(row['uid']) == expected


@pytest.mark.parametrize('name', ['Омаром Си', 'Омара Си'])
def test_omar_declension(credits, name):
    result = credits.resolve('французский фильм с ' + name)
    assert len(result.matches) == 1
    assert result.matches[0].name == 'Омар Си'
    assert result.remaining_query == 'французский фильм'


@pytest.mark.parametrize('name', ['Пьером Нинэ', 'Пьером Нине'])
def test_verified_alias(credits, name):
    result = credits.resolve('с ' + name)
    assert len(result.matches) == 1
    match = result.matches[0]
    assert match.person_id == 'Q3386444'
    assert 'm:543790' in match.uids
    assert credits.evidence('m:543790', match)['url'] == 'https://www.ivi.ru/watch/graf-monte-kristo/person'


def test_short_public_name(credits):
    result = credits.resolve('с Иваном Дмитриевым')
    assert len(result.matches) == 1
    assert 'm:19761' in result.matches[0].uids


def test_unknown_is_explicit(credits):
    assert credits.resolve('с актёром Васей Пупкиным').unknown == ('Васей Пупкиным',)
    assert not credits.resolve('про Васю Пупкина').unknown


def test_runtime_and_positive_evidence(credits):
    match = credits.resolve('Пьер Нине').matches[0]
    assert credits.evidence('m:15111', match) is None
    assert credits.runtime('m:543790') == {'minutes': 178, 'url': 'https://www.ivi.ru/watch/graf-monte-kristo'}
    assert credits.runtime('c:543790') is None
    assert credits.runtime('m:15111')['minutes'] == 132


def test_dub_not_original(credits):
    result = credits.resolve('Анастасия Жаркова')
    assert not any('m:158920' in actor.uids for actor in result.matches)


def test_ambiguous_names_and_full_qualification(tmp_path):
    item = load_catalog()[0]
    item = replace(item, uid='m:1', kind='movie', title='Тест', year_from=2000)
    rows = [dict(uid='m:1', title='Тест', year=2000, source_url='https://www.wikidata.org/wiki/Q1#P161', cast=[
        dict(person_id='Q1', name_ru='Сергей Сергеевич Бодров'),
        dict(person_id='Q2', name_ru='Сергей Владимирович Бодров'),
    ])]
    path = tmp_path / 'cast.jsonl'
    path.write_text(json.dumps(rows[0], ensure_ascii=False))
    index = CreditIndex([item], wikidata_path=path, ivi_path=None)
    result = index.resolve('с Сергеем Бодровым')
    assert not result.matches
    assert len(result.ambiguous) == 2
    result = index.resolve('с Сергеем Сергеевичем Бодровым')
    assert len(result.matches) == 1
    assert not result.ambiguous


def test_reject_wrong_title_and_year(tmp_path):
    item = load_catalog()[0]
    path = tmp_path / 'cast.jsonl'
    path.write_text(json.dumps(dict(uid=item.uid, title='Другой фильм', year=item.year_from, cast=[])))
    index = CreditIndex([item], wikidata_path=path, ivi_path=None)
    assert index.rejected == [item.uid]


def test_all_verified_public_names_resolve(credits):
    rows = [json.loads(line) for line in PUBLIC_CREDITS.read_text().splitlines()]
    assert any(row['cast'] for row in rows)
    for row in rows:
        for person in row['cast']:
            result = credits.resolve(person['name'])
            assert any(row['uid'] in match.uids for match in (*result.matches, *result.ambiguous)), person['name']


@pytest.mark.parametrize(('nominative', 'instrumental'), [
    ('Гоша Куценко', 'Гошей Куценко'),
    ('Даша Некрасова', 'Дашей Некрасовой'),
    ('Серёжа Тарасов', 'Серёжей Тарасовым'),
])
def test_sibilant_name_instrumental(credits, nominative, instrumental):
    expected = credits.resolve(nominative).matches
    assert len(expected) == 1
    assert credits.resolve('с ' + instrumental).matches == expected
    negative = credits.resolve('не с ' + instrumental)
    assert negative.excluded == expected and not negative.matches


def test_two_inflected_actors_preserve_intersection_and_namesakes(credits):
    result = credits.resolve('Фильмы с Константином Хабенским и Гошей Куценко')
    assert len(result.matches) == 2 and not result.ambiguous
    left, right = result.matches
    assert {'m:7995', 'm:8196', 'm:70404'} <= left.uids & right.uids
    other = credits.resolve('с Гошей Куценко и Александром Петровым')
    assert other.matches == (right,)
    assert len(other.ambiguous) > 1
    omitted = credits.resolve('не с Константином Хабенским и Гошей Куценко')
    assert set(omitted.excluded) == {left, right} and not omitted.matches
    separate = credits.resolve('без Гоши Куценко и с Константином Хабенским')
    assert separate.excluded == (right,) and separate.matches == (left,)


def test_different_transliterations_require_shared_name_evidence(tmp_path):
    item = next(i for i in load_catalog() if i.uid == 'm:543790')
    item = replace(item, id=1, uid='m:1')
    cast = tmp_path / 'cast.jsonl'
    cast.write_text(json.dumps(dict(uid=item.uid, title=item.title, year=item.year_from,
        source_url='https://www.wikidata.org/wiki/Q1#P161',
        cast=[dict(person_id='Q3386444', name_ru='Пьер Нине', name_en='Pierre Niney')])))
    ivi = tmp_path / 'ivi.jsonl'
    ivi.write_text(json.dumps(dict(uid=item.uid, title=item.title, year=item.year_from,
        credits_url='https://www.ivi.ru/watch/1/person',
        cast=[dict(name='Пьер Нинэ', url='https://www.ivi.ru/person/per-nine')])))
    index = CreditIndex([item], wikidata_path=cast, ivi_path=ivi, projection_path=None)
    assert index.resolve('Пьер Нине').matches[0].person_id == 'Q3386444'
    assert index.resolve('Пьер Нинэ').matches[0].person_id != 'Q3386444'

@pytest.mark.parametrize(('second_wikidata', 'second_ivi', 'old_format', 'linked'), [
    (False, False, False, True),
    (True, False, False, False),
    (False, True, False, False),
    (False, False, True, False),
])
def test_bilingual_cast_link_requires_unique_identity_on_both_sides(
        tmp_path, second_wikidata, second_ivi, old_format, linked):
    item = replace(load_catalog()[0], uid='m:1', id=1, kind='movie', title='Контроль', year_from=2001)
    cast = [dict(person_id='Q1', name_ru='Джон Смис', name_en='John Smith')]
    if second_wikidata:
        cast.append(dict(person_id='Q2', name_ru='Иван Смит', name_en='John Smith'))
    wiki = tmp_path / 'cast.jsonl'
    wiki.write_text(json.dumps(dict(uid=item.uid, title=item.title, year=item.year_from,
                                    source_url='https://www.wikidata.org/wiki/Q3#P161', cast=cast)))
    actors = [[10, 'Джон Смит']] if old_format else [[10, 'Джон Смит', 'John Smith']]
    if second_ivi:
        actors.append([11, 'Джонни Смит', 'John Smith'])
    projection = tmp_path / 'cast.gz'
    with gzip.open(projection, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps([item.uid, item.title, item.url, 90, actors]) + '\n')
    index = CreditIndex([item], wikidata_path=wiki, ivi_path=None, projection_path=projection)
    result = index.resolve('с Джоном Смитом')
    assert len(result.matches) == 1
    assert result.matches[0].person_id == ('Q1' if linked else 'ivi:10')
