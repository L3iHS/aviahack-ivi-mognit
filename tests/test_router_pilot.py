from eval.router_pilot import Document, aggregate, fixed_pool, measure


def doc(key, uid, layer, start=None):
    return Document(
        key,
        uid,
        layer,
        "film text",
        "source",
        "hash",
        start,
        start + 10 if start else None,
    )


def test_same_title_different_time_or_source_is_not_the_displayed_ground():
    docs = [
        doc("another", "m:8", "plot"),
        doc("wrong", "m:1", "scene", 10),
        doc("right", "m:1", "scene", 30),
    ]
    case = {"layer": "scene", "uid": "m:1", "start_ms": 30, "end_ms": 40}
    row = measure(case, docs, [0, 1, 2])
    assert row["uid_rank"] == 2 and row["ground_doc_rank"] == 3
    assert row["displayed_ground_for_target"] is False
    assert aggregate([row])["displayed_grounded_target_top3"] == 0
    assert measure(case, docs, [2, 0, 1])["displayed_ground_for_target"] is True


def test_both_channels_and_both_models_contribute_before_reranking():
    pools = {
        "e5": {"plot": [0, 1, 2, 3, 4, 50], "scene": [5, 6]},
        "qwen8": {"plot": [4, 7], "scene": [6, 8, 9]},
    }
    assert fixed_pool(pools) == list(range(10))


def test_absent_uid_does_not_count_as_recall_or_reciprocal_rank():
    docs = [doc("distractor", "m:2", "plot")]
    row = measure({"layer": "plot", "uid": "m:1"}, docs, [0])
    assert row["uid_rank"] is None
    assert aggregate([row])["uid_mrr"] == 0


def test_only_one_paid_process_can_fill_the_same_cache(tmp_path):
    import pytest
    from eval.router_pilot import Cache

    path = tmp_path / "pilot.sqlite"
    first = Cache(path, live=True)
    try:
        with pytest.raises(RuntimeError, match="Another paid run"):
            Cache(path, live=True)
    finally:
        first.close()
    Cache(path, live=True).close()
