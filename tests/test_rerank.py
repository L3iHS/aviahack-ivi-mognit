from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import pytest

from ivi_agent import deployment, server
from ivi_agent.langfuse_local import _rerank_attributes
from ivi_agent.planner.fusion import Fused
from ivi_agent.planner.rerank import (CrossEncoderScorer, RerankConfig, Reranker, RerankSettings, planner_texts,
                                      positive_text, rerank_fused, scene_document)
from ivi_agent.planner.router import PlannerRouter
from ivi_agent.planner.schema import CatalogFilter, CatalogText, PlotDense, SceneDense, ToneProfile
from ivi_agent.planner.testing import ScriptedClient
from ivi_agent.rank import RankConfig
from ivi_agent.session_search import SceneReason


class ScorerDouble:
    def __init__(self):
        self.batches = []

    def score(self, pairs):
        self.batches.append(pairs)
        return list(map(float, range(len(pairs))))


def pool(size=8):
    return [Fused(f"m:{i}", 1 / i, {"catalog_text": 1 / i}, {"catalog_text": i}) for i in range(1, size + 1)]


def rank(scorer, *, order=None, cfg=None, **options):
    fused = pool() if order is None else order
    return rerank_fused(fused, cfg=cfg or RerankConfig(top=4), scorer=scorer, deadline=perf_counter() + 1,
                        query_texts=options.pop("query_texts", {"plot": "герой"}),
                        documents=options.pop("documents", lambda uid, kind: f"{kind} {uid}"), **options)


def test_second_rrf_retains_first_stage_and_tail():
    fused = pool()
    scorer = ScorerDouble()
    result = rank(scorer, order=fused)
    assert result.status == "used"
    assert [entry.uid for entry in result.order] == ["m:1", "m:4", "m:2", "m:3", "m:5", "m:6", "m:7", "m:8"]
    assert all(tail is orig for tail, orig in zip(result.order[4:], fused[4:]))
    assert result.trace["lists"] == {"first_stage": 4, "rerank_plot": 4}
    assert result.order[1].parts.keys() == {"catalog_text", "rerank.first_stage", "rerank.plot"}
    assert result.trace["top"]["after"][1]["plot"]["logit"] == 3
    assert result.trace["top"]["after"][1]["plot"]["probability"] > 0.9
    assert sum(map(len, scorer.batches)) == 4


def test_two_document_lists_dedupe_same_pairs_and_missing_scene():
    scorer = ScorerDouble()
    def document(uid, kind):
        if kind == "scene" and uid == "m:4":
            return None
        return f"{kind} duplicate" if uid in {"m:1", "m:2"} else f"{kind} {uid}"

    result = rank(scorer, query_texts={"plot": "герой", "scene": "спор"}, documents=document)
    assert result.status == "used"
    assert result.trace["lists"] == {"first_stage": 4, "rerank_plot": 4, "rerank_scene": 3}
    assert sum(map(len, scorer.batches)) == 5
    assert "rerank.scene" not in next(entry for entry in result.order if entry.uid == "m:4").parts
    ranks = {entry.uid: entry.ranks["rerank.plot"] for entry in result.order[:4]}
    assert ranks["m:1"] < ranks["m:2"]


def test_mixed_exact_preserves_the_exact_prefix_and_tail():
    original = pool()
    scorer = ScorerDouble()
    result = rank(scorer, order=original, cfg=RerankConfig(top=6), protected={"m:2"})
    assert result.status == "used"
    assert result.order[:2] == original[:2] and result.order[6:] == original[6:]
    assert all(document not in {"plot m:1", "plot m:2"} for batch in scorer.batches for _, document in batch)


def test_deadline_keeps_only_completed_prefix_and_busy_rejects_concurrent_waiter():
    release = threading.Event()
    slow_started = threading.Event()

    class Slow(ScorerDouble):
        def score(self, pairs):
            if self.batches:
                slow_started.set()
                release.wait(3)
            return super().score(pairs)

    original = pool()
    cfg = RerankConfig(top=8, batch_size=4, timeout_s=0.1)
    layer = Reranker(scorer=Slow())
    started = perf_counter()
    try:
        partial = rank(layer, order=original, cfg=cfg)
        assert slow_started.is_set() and perf_counter() - started < 0.8
        assert partial.status == "used" and partial.trace["partial"] and partial.trace["scored"] == 4
        assert partial.order[4:] == original[4:]
        busy = rank(layer, order=original, cfg=cfg, query_texts={"plot": "новый запрос"})
        assert busy.status == "busy" and busy.order is original
    finally:
        release.set()


def test_timeout_without_prefix_and_score_failure_keep_baseline():
    original = pool()
    pause = threading.Event()

    class Slow(ScorerDouble):
        def score(self, pairs):
            pause.wait(2)
            return super().score(pairs)

    try:
        result = rank(Slow(), order=original, cfg=RerankConfig(timeout_s=0.02))
        assert result.status == "timeout" and result.order is original
    finally:
        pause.set()

    class InvalidScores:
        def score(self, pairs):
            return [float("nan")] * len(pairs)

    result = rank(InvalidScores(), order=original)
    assert result.status == "error:ValueError" and result.order is original


def test_cache_skips_known_pairs_and_evicts_old_queries():
    scorer = ScorerDouble()
    layer = Reranker(scorer=scorer)
    cfg = RerankConfig(top=4, cache_size=4)
    original = pool()
    first = rank(layer, order=original, cfg=cfg)
    repeated = rank(layer, order=original, cfg=cfg)
    assert first.order == repeated.order and repeated.trace["cache_hits"] == 4
    assert sum(map(len, scorer.batches)) == 4
    updated = rank(layer, order=original[1:], cfg=cfg)
    assert updated.trace["cache_hits"] == 3 and sum(map(len, scorer.batches)) == 5
    assert rank(layer, order=original, cfg=cfg).trace["cache_hits"] == 3


def test_skip_rules_never_load_optional_model():
    def load():
        pytest.fail("model should not load on skipped request")

    layer = Reranker(loader=load)
    for reason in ("skipped:exact_match", "skipped:explicit_sort", "skipped:pure_filter"):
        assert rank(layer, skip=reason).status == reason
    assert rank(layer, query_texts={}).status == "skipped:no_text"
    assert rank(layer, order=pool(3)).status == "skipped:small_pool"
    assert layer.health()["rerank"] == "loading"


def test_numerical_plot_text_survives_applied_filters_and_exclusions():
    text = "фильм про спасение 17 человек в 1945, до 2010 года, но не про блокаду"
    calls = [CatalogText(id="1", source=text, query=text, exclude_terms=["блокада"]),
             PlotDense(id="2", source=text, query=text),
             CatalogFilter(id="3", source="фильм до 2010 года", kinds=["movie"], year_max=2009),
             ToneProfile(id="4", source="после смены", tone="cozy", situation="после смены")]
    assert planner_texts(calls) == {"plot": "про спасение 17 человек в 1945"}
    assert positive_text("фантастика без космоса") == "фантастика"
    assert positive_text("17 человек ищут дорогу") == "17 человек ищут дорогу"
    text = "семья живёт в деревне до 1945 года, фильм снят до 2010 года"
    bound = CatalogFilter(id="3", source=text, year_max=2009)
    result = planner_texts([CatalogText(id="1", source=text, query=text), bound])
    assert "до 1945 года" in result["plot"] and "2010" not in result["plot"]


@pytest.mark.parametrize("query, source, terms, expected", [
    ("советские фильмы про войну", "про войну", "война", {}),
    ("итальянские фильмы про катастрофы", "про катастрофы", "катастрофа", {}),
    ("советские фильмы про войну на борту подлодки", "про войну на борту подлодки", "война", {"plot": "война"}),
    ("фильмы, получившие Оскар", "Оскар", "Оскар", {}),
    ("фильмы, которые получили премию «Золотой глобус»", "Золотой глобус", "Золотой глобус", {}),
    ("фильмы, получившие Оскар, про побег", "Оскар, про побег", "Оскар побег", {"plot": "побег"}),
    ("фильм про актёра, получившего Оскар", "получившего Оскар", "Оскар", {"plot": "Оскар"}),
    ("фильм с Оскаром Айзеком", "с Оскаром Айзеком", "Оскар Айзек", {"plot": "Оскар Айзек"}),
    ("фильмы про ограбление", "про ограбление", "ограбление", {"plot": "ограбление"}),
])
def test_plot_queries_require_independent_story_evidence(query, source, terms, expected):
    calls = [CatalogText(id="2", source=source, query=terms), PlotDense(id="3", source=source, query=terms)]
    for word, country in (("советские", "СССР"), ("итальянские", "Италия")):
        if word in query:
            calls.append(CatalogFilter(id="1", source=word, countries_any=[country]))
    assert planner_texts(calls, query) == expected
    scene = SceneDense(id="4", source="вручают награду", description="вручают награду")
    assert planner_texts([*calls, scene], query) == {**expected, "scene": "вручают награду"}


def test_scene_document_uses_only_bound_evidence():
    evidence = SceneReason("scene", "Похожий фрагмент реплик. Вижу 17 человек.", "subtitles:OpenSubtitles", None,
                           3000, 7000, "время в дорожке", "", "subtitles/manifest.csv#L5", "semantic", "m:9",
                           "9.ru.srt", "0" * 64)
    assert scene_document("m:9", [evidence]) == "Вижу 17 человек."
    assert scene_document("m:10", [evidence]) is None
    assert scene_document("m:9", [replace(evidence, manifest_ref="")]) is None


def test_truncation_uses_token_offsets_and_keeps_catalogue_identity():
    class Tokenizer:
        def __call__(self, value, **kwargs):
            import re
            words = list(re.finditer(r"\S+", value))[:kwargs["max_length"]]
            return {"offset_mapping": [word.span() for word in words]}

    scorer = CrossEncoderScorer.__new__(CrossEncoderScorer)
    scorer._encoder = type("Encoder", (), {"tokenizer": Tokenizer()})()
    assert scorer._truncate("название (2024, драма). Короткий синопсис. Следующее предложение длинное.", 7,
                            document=True) == "название (2024, драма). Короткий синопсис."
    assert scorer._truncate("раз два три четыре", 2) == "раз два"


def test_absent_or_failed_model_and_invalid_environment_keep_baseline():
    missing = Reranker(RerankSettings.from_env({"IVI_RERANK": "on"}))
    assert missing.health()["rerank"] == "unavailable"
    assert rank(missing).status == "unavailable:no_model"
    def failed_load():
        raise RuntimeError("could not load weight")

    failed = Reranker(loader=failed_load)
    assert rank(failed).status == "unavailable:load_failed"
    assert failed.health()["rerank"] == "unavailable"
    invalid = RerankSettings.from_env({"IVI_RERANK_TIMEOUT_S": "nan"})
    assert invalid.mode == "off" and invalid.warning == "invalid_configuration"


def test_manifest_checks_weight_bytes_and_config(monkeypatch, tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"first set of weights")
    monkeypatch.setattr(deployment, "RERANK_MODEL_HASHES", {path.name: hashlib.sha256(path.read_bytes()).hexdigest()})
    valid = deployment.rerank_model_record(tmp_path)
    assert valid["status"] == "present" and valid["revision"]
    path.write_bytes(b"changed set of weights")
    changed = deployment.rerank_model_record(tmp_path)
    assert changed["status"] == "invalid" and changed["weights_sha256"] != valid["weights_sha256"]
    old = RerankSettings.from_env({"IVI_RERANK_TOP": "8"}).manifest(RankConfig())
    new = RerankSettings.from_env({"IVI_RERANK_TOP": "9"}).manifest(RankConfig())
    assert deployment.digest(old) != deployment.digest(new)


def test_langfuse_exposes_only_fixed_metrics():
    result = _rerank_attributes({"status": "error:PrivateError", "pool": 8, "ms": 3.14,
                                 "plot_text": "do not export", "top": {"uid": "m:5"}})
    assert [a["value"] for a in result] == [{"stringValue": "error"}, {"intValue": "8"}, {"doubleValue": 3.14}]
    assert _rerank_attributes({"status": "private_text", "pool": True, "ms": float("inf")}) == []


def _step(*calls, done=True):
    return json.dumps({"action": "new_search", "done": done,
                       "calls": [{"id": f"c{i}", **call} for i, call in enumerate(calls)]})


def test_planner_reranks_once_after_retries_and_respects_the_mask(planner_session, monkeypatch):
    scorer = ScorerDouble()
    layer = Reranker(RerankSettings(config=RerankConfig(top=8, timeout_s=1)), scorer=scorer)
    query = "фильмы про ограбление до 2016 года"
    calls = [{"tool": "catalog_text", "source": "про ограбление", "query": "ограбление"},
             {"tool": "catalog_filter", "source": "до 2016 года", "year_max": 2015, "kinds": ["movie"]}]
    def search():
        return PlannerRouter(planner_session, client=ScriptedClient([_step(*calls, done=False), _step(*calls)])).search(query).response

    first = search()
    monkeypatch.setattr(planner_session, "reranker", layer)
    result = search()
    assert len(result.trace["turns"]) == 2 and result.trace["rerank"]["status"] == "used"
    assert sum(map(len, scorer.batches)) == result.trace["rerank"]["scored"]
    assert result.trace["rerank"]["plot_text"] == "ограбление"
    assert {hit.item.uid for hit in result.hits} == {hit.item.uid for hit in first.hits}
    assert [hit.item.uid for hit in result.hits[8:]] == [hit.item.uid for hit in first.hits[8:]]
    assert all(hit.item.kind == "movie" and hit.item.year_to <= 2015 for hit in result.hits)


@pytest.mark.parametrize("query, why", [
    ("французские комедии до 2010 года", "skipped:pure_filter"),
    ("советские фильмы про войну", "skipped:no_text"),
    ("фильмы, получившие Оскар", "skipped:no_text"),
    ("самые новые фильмы про космос", "skipped:explicit_sort"),
    ("Брат", "skipped:exact_match"),
    ("Дословная реплика «не брат ты мне»", "skipped:exact_match"),
])
def test_local_skips_keep_all_cards_and_scores(query, why, planner_session, monkeypatch):
    original = planner_session.search(query).response
    scorer = ScorerDouble()
    monkeypatch.setattr(planner_session, "reranker", Reranker(scorer=scorer))
    result = planner_session.search(query).response
    assert result.hits == original.hits and result.message == original.message
    assert result.trace["rerank"]["status"] == why and not scorer.batches


def test_first_http_search_scores_once_then_pages_slice_the_same_order(monkeypatch):
    monkeypatch.setenv("IVI_RERANK", "off")
    scorer = ScorerDouble()
    layer = Reranker(RerankSettings(config=RerankConfig(top=8, timeout_s=1)), scorer=scorer)
    with server.make_server(port=0, scenes=Path("absent-scenes.db")) as site:
        site.RequestHandlerClass.state._dialog.reranker = layer
        thread = threading.Thread(target=site.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{site.server_port}"

        def request(query, **options):
            body = {"query": query, "k": 2, "conversation_id": "rerank-pages", **options}
            req = Request(base + "/api/search", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=15) as result:
                return json.load(result)

        try:
            query = "фильмы про ограбление банка"
            first = request(query)
            assert first["trace"]["rerank"]["status"] == "used" and scorer.batches
            initial_batches = len(scorer.batches)
            second = request(query, cursor=first["next_cursor"])
            third = request(query, cursor=second["next_cursor"])
            assert len(scorer.batches) == initial_batches
            whole = request(query, k=6)
            assert [*first["hits"], *second["hits"], *third["hits"]] == whole["hits"]
            assert len(scorer.batches) == initial_batches
        finally:
            site.shutdown()
            thread.join(timeout=3)


def test_rerank_keeps_arc_reason_and_uses_plot_text(planner_session, monkeypatch):
    from ivi_agent.emotion_arc import ArcMatch

    class ArcFixture:
        @staticmethod
        def known(uid, field):
            return field == "arc_ending"

        @staticmethod
        def match(uid, **fields):
            return ArcMatch("arc_ending", fields["arc_ending"], 1, "По репликам финал светлее середины.")

    monkeypatch.setenv("IVI_EMOTION_ARCS", "on")
    monkeypatch.setattr(planner_session, "emotion_arcs", ArcFixture())
    scorer = ScorerDouble()
    monkeypatch.setattr(planner_session, "reranker", Reranker(scorer=scorer))
    calls = ({"tool": "catalog_text", "source": "про ограбление", "query": "ограбление"},
             {"tool": "tone_profile", "source": "чтобы кончилось хорошо", "arc_ending": "bright"})
    router = PlannerRouter(planner_session, client=ScriptedClient([_step(*calls)]))
    response = router.search("фильмы про ограбление, чтобы кончилось хорошо").response
    assert response.trace["rerank"]["status"] == "used"
    assert response.trace["rerank"]["plot_text"] == "ограбление"
    assert response.hits and all(hit.reasons[0].kind == "arc" for hit in response.hits)
