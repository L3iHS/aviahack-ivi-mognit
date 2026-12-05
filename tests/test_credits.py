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
