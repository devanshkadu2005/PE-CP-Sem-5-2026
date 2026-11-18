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


import random


def test_validate_prompt_normalizes_windows_line_endings():
    assert core.validate_prompt("a\r\nb\r\n") == "a\nb"


# ---- suggest() ----


# ---- apply() ----

def _sug(sid, kind, start=None, end=None, replacement=None, position=None):
    return {"id": sid, "kind": kind, "principle": "task clarity", "original": "", "replacement": replacement,
            "start": start, "end": end, "position": position, "reason": "", "source": "llm"}


def test_apply_replace_and_cut_tidies_spacing():
    prompt = "explain this error please do it fast"
    sugs = [_sug("a", "replace", 8, 18, "the TypeError below"), _sug("b", "cut", 19, 36, "")]
    assert core.apply(prompt, sugs) == "explain the TypeError below"


def test_apply_only_the_chosen_ids():
    prompt = "explain this error please do it fast"
    sugs = [_sug("a", "replace", 8, 18, "the TypeError below"), _sug("b", "cut", 19, 36, "")]
    assert core.apply(prompt, sugs, ids={"b"}) == "explain this error"
    assert core.apply(prompt, sugs, ids=set()) == prompt


def test_apply_skips_a_suggestion_that_overlaps_an_earlier_one():
    prompt = "abcdefghijklmnopqrstuvwxyz"
    sugs = [_sug("late", "replace", 5, 15, "LATE"), _sug("early", "replace", 0, 10, "EARLY")]
    assert core.apply(prompt, sugs) == "EARLYklmnopqrstuvwxyz"


def test_apply_adds_at_start_and_end():
    sugs = [_sug("r", "add", replacement="You are a physics teacher.", position="start"),
            _sug("f", "add", replacement="Answer in a table.", position="end")]
    assert core.apply("explain tides  ", sugs) == "You are a physics teacher.\nexplain tides\n\nAnswer in a table."


def test_apply_ignores_advice_only_suggestions():
    sugs = [_sug("m", "add", replacement=None, position="end"), _sug("x", "fix", 0, 7, None)]
    assert core.apply("explain tides", sugs) == "explain tides"


def test_apply_without_suggestions_leaves_the_text_alone():
    assert core.apply("keep  the   spacing", []) == "keep  the   spacing"


def test_apply_tidies_only_the_seam_of_an_edit():
    cut = lambda p, w: [{"id": "c", "kind": "cut", "replacement": "", "start": p.index(w), "end": p.index(w) + len(w),  # noqa: E731
                         "position": None, "original": w, "principle": "token economy", "reason": "", "source": "rule"}]
    p = "SELECT * FROM t WHERE age > 30. Please hurry."
    assert core.apply(p, cut(p, "Please hurry")) == "SELECT * FROM t WHERE age > 30."
    p = "explain it, maybe. Don't be long"
    assert core.apply(p, cut(p, "maybe")) == "explain it. Don't be long"
    p = "fix it please\nif x:\n        return 1"
    assert core.apply(p, cut(p, "please")) == "fix it\nif x:\n        return 1"  # indentation elsewhere untouched


def test_a_comma_left_dangling_by_a_cut_at_the_end_of_a_line_is_dropped():
    cut = lambda p, w: [{"id": "c", "kind": "cut", "replacement": "", "start": p.index(w), "end": p.index(w) + len(w),  # noqa: E731
                         "position": None, "original": w, "principle": "token economy", "reason": "", "source": "rule"}]
    assert core.apply("explain it, thanks!", cut("explain it, thanks!", "thanks!")) == "explain it"
    assert core.apply("fix it, please\nnext", cut("fix it, please\nnext", "please")) == "fix it\nnext"
