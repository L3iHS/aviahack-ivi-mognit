import csv
from dataclasses import replace

import numpy as np
import pytest

from ivi_agent.data import load_catalog
from ivi_agent.query import parse_query
from ivi_agent.rank import RankConfig, rank
from ivi_agent.index import SearchIndex
from ivi_agent.rating_prior import DATA, SNAPSHOT, bayesian_estimates, build_snapshot, rating_percentiles


def test_snapshot_is_reproducible_from_source(tmp_path):
    output = tmp_path / "ratings.csv"
    coverage = build_snapshot(load_catalog(), DATA / "ivi_scrape" / "meta", output)
    assert coverage == {"movie": 1916, "series": 3083, "identity_mismatch": 1}
    assert output.read_bytes() == SNAPSHOT.read_bytes()


def test_missing_raw_input_preserves_existing_snapshot(tmp_path):
    output = tmp_path / "ratings.csv"
    output.write_text("existing snapshot")
    with pytest.raises(ValueError, match="No verified rating/count pairs"):
        build_snapshot(load_catalog()[:1], tmp_path / "missing", output)
    assert output.read_text() == "existing snapshot"


def test_cohort_shrinkage_and_unknown_identity():
    with SNAPSHOT.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    scores, cohorts = bayesian_estimates(rows)
    by_id = {r["uid"]: (float(r["ivi_rating_10"]), int(r["ivi_rating_10_count"]), s)
             for r, s in zip(rows, scores)}
    assert by_id["m:33531"][:2] == (8.84, 190697)
    for uid in ("m:33531", "m:678193", "c:20589"):
        observed, votes, score = by_id[uid]
        cohort = cohorts[uid[0]]
        weight, center = cohort["prior_votes"], cohort["mean"]
        assert score == pytest.approx((votes * observed + weight * center) / (votes + weight))
    assert by_id["m:678193"][0] > by_id["m:33531"][0]
    assert by_id["m:678193"][2] < by_id["m:33531"][2]
    wrong = replace(next(i for i in load_catalog() if i.uid == "m:33531"), title="другая редакция")
    assert rating_percentiles([wrong], np.array([0.123])).tolist() == [0.123]


@pytest.fixture(scope="module")
def ix():
    return SearchIndex(load_catalog())


def test_frozen_movie_pool_demotes_small_samples(ix):
    results = []
    for mode in ("catalog", "bayes"):
        hits = rank(parse_query("Фильмы"), ix, k=ix.N, cfg=RankConfig(rating_prior=mode, dedup_titles=False)).hits
        results.append({h.item.uid: h.rank for h in hits})
    before, after = results
    assert before.keys() == after.keys() and len(before) == 1916
    assert after["m:678193"] > before["m:678193"]
    assert after["m:33531"] < before["m:33531"]


def test_opt_in_keeps_raw_filters_and_does_not_change_the_candidate_set(ix):
    plan = parse_query("Французские фильмы с рейтингом от 7 до 8")
    results = [rank(plan, ix, k=ix.N, cfg=RankConfig(rating_prior=mode)) for mode in ("catalog", "bayes")]
    assert results[0].hits and {h.item.uid for h in results[0].hits} == {h.item.uid for h in results[1].hits}
    for result in results:
        assert all(7 <= h.item.rating <= 8 for h in result.hits)
        assert all(any(r.source == "catalog:ivi_rating" for r in h.reasons) for h in result.hits)
        assert result.trace["semantic_used"] is False
