from pathlib import Path

from ivi_agent.planner import contract, prompts
from ivi_agent.planner.schema import TOOL_NAMES


def test_all_tools_and_arguments_are_documented():
    definitions = contract.definitions()
    assert set(definitions) == set(TOOL_NAMES) == set(contract.GUIDANCE) == set(contract.REJECTIONS)
    for tool, definition in definitions.items():
        assert definition["description"].strip(), tool
        for field, info in definition["properties"].items():
            assert info.get("description", "").strip(), (tool, field)
    for example in prompts.EXAMPLES:
        for call in example["answer"]["calls"]:
            assert set(definitions[call["tool"]]["required"]) <= call.keys(), (example["query"], call["tool"])


def test_reference_and_prompt_use_the_published_contract():
    system = prompts.build_system({})
    assert contract.render_tool_guidance() in system
    markdown = (Path(__file__).resolve().parents[1] / "docs" / "PLANNER.md").read_text(encoding="utf-8")
    _, start, tail = markdown.partition("<!-- planner-reference:start -->")
    reference, end, _ = tail.partition("<!-- planner-reference:end -->")
    assert start and end and reference.strip() == contract.render_reference()


def test_prompt_revision_changes_both_hashes(monkeypatch):
    before = contract.version_fields()
    with monkeypatch.context() as patch:
        patch.setattr(prompts, "ROLE", prompts.ROLE + "\nПример изменения роли.")
        contract.versions.cache_clear()
        after = contract.version_fields()
    contract.versions.cache_clear()
    assert before.keys() == after.keys()
    assert all(len(value) == 64 and value != before[key] for key, value in after.items())
    assert contract.version_fields() == before
