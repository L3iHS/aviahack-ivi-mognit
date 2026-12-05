"""Запуск `planner_eval intent-run` без провайдера: отчёт собирается после слияния T-0042/T-0043."""
import argparse
import json
from types import SimpleNamespace

from eval import intent_eval, planner_eval as pe
from ivi_agent.planner.llm import LLMError


class NoModel(SimpleNamespace):
    def complete(self, messages, schema, *, name="agent_step", timeout=None):
        raise LLMError("provider", "offline test")


def test_intent_run_writes_report_with_eval_hashes(tmp_path, monkeypatch):
    # cmd_run выставляет режим стадии намерений в окружении процесса; monkeypatch вернёт прежние значения.
    monkeypatch.setenv("IVI_INTENT", "off")
    monkeypatch.setenv("IVI_INTENT_VARIANT", "B3")
    gold = pe.ROOT / "eval/intent_holdout.jsonl"
    out = tmp_path / "report.json"
    args = argparse.Namespace(
        variant="A", suite="holdout", gold=gold, gold_sha256=pe.sha256(gold), ids=["H-S11"], limit=None,
        cache_dir=None, cache_only=False, routerai_route=None, timeout=None, inject_intent_timeout=False,
        neutral=False, out=out, scenes=tmp_path / "missing.db", k=10, workers=1)
    inner = NoModel(model="offline", provider_name="offline", timeout=1, route=None, effort=None, max_tokens=100)
    assert intent_eval.cmd_run(args, inner=inner) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["meta"]["eval_files_sha256"]["intent_holdout.jsonl"] == pe.sha256(gold)
    assert [row["id"] for row in report["per_turn"]] == ["H-S11"]
    assert report["per_turn"][0]["fallback_reason"] == "llm_provider"
