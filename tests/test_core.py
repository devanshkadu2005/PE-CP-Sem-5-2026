import pytest
from promptlens import core


def test_validate_rejects_empty():
    with pytest.raises(ValueError):
        core.validate_prompt("   \n ")


def test_validate_rejects_too_long():
    with pytest.raises(ValueError, match="4000"):
        core.validate_prompt("a" * 4001)


def test_validate_strips():
    assert core.validate_prompt("  hi  ") == "hi"


def test_rule_checks_flags_vague_words():
    r = core.rule_checks("Write something good")
    assert r == {"word_count": 3, "vague_words": ["something", "good"], "has_format_hint": False}


def test_score_uses_task_type_weights():
    present = {i: False for i in ["role", "context", "task", "constraints", "output_format", "examples"]}
    present.update(task=True, context=True)
    assert core.score("qa", present) == 8.0
    assert core.score("unknown-type", present) == 5.6
