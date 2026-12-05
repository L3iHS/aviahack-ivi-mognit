import json
from dataclasses import replace

from ivi_agent.credits import CreditIndex
from ivi_agent.data import load_catalog
from ivi_agent.title_parts import verified_parts


def test_numbered_movies_require_independent_evidence_and_consistent_identity(tmp_path):
    template = next(item for item in load_catalog() if item.kind == "movie")

    def movie(i, title, year, synopsis="", country="Россия"):
        return replace(template, uid=f"m:{i}", id=i, title=title, year_from=year, year_to=year,
                       synopsis=synopsis, country=country, url=f"https://www.ivi.ru/watch/{i}")

    original = movie(1, "Маяк", 2000)
    sequel = movie(2, "Маяк 2", 2001)
    items = [
        original, sequel, movie(3, "Маяк 3", 2024, "Гости ждут продолжения банкета."),
        movie(4, "Маяк", 1999, country="США"), movie(5, "Маяки", 2002),
        movie(6, "Маяк: Зима", 2003), movie(7, "Маяк 4", 1980),
        movie(8, "Маяк 5", 2004, "Продолжение популярной комедии о моряках."),
    ]
    path = tmp_path / "credits.jsonl"
    records = []
    for item in items:
        cast = ["Q1"] if item.id == 3 else [] if item.id == 8 else ["Q1", "Q2"]
        records.append(json.dumps({
            "uid": item.uid, "year": item.year_from, "title": item.title,
            "source_url": f"https://www.wikidata.org/wiki/Q{100 + item.id}#P161",
            "cast": [{"person_id": pid, "name_ru": f"Имя {pid}"} for pid in cast],
        }))
    path.write_text("\n".join(records))
    relations = verified_parts(items, CreditIndex(items, wikidata_path=path, ivi_path=None))
    assert set(relations[original.uid]) == {sequel.uid, "m:8"}
    assert relations[original.uid][sequel.uid].url.endswith("/Q102#P161")
    assert relations[original.uid]["m:8"].url == items[-1].url
    assert relations["m:8"][original.uid].url == items[-1].url
    assert "m:3" not in relations


def test_catalogue_sequel_description_does_not_attach_an_unrelated_homonym():
    items = load_catalog()
    relations = verified_parts(items, CreditIndex(items))
    sequel = next(it for it in items if it.title == "Чебурашка 2")
    matches = [it for it in items if it.uid in relations[sequel.uid]]
    assert [(it.title, it.year_from, it.country) for it in matches] == [("Чебурашка", 2023, "Россия")]
    reason = relations[sequel.uid][matches[0].uid]
    assert reason.source == "catalog:synopsis" and reason.url == sequel.url
