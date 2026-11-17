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


ALL_ITEMS = ["role", "context", "task", "constraints", "output_format", "examples"]




def _fake_json(reply):
    def fake(role, s, u, validate=None):
        if validate:
            validate(reply)
        return reply
    return fake


import random


def _fake_chat(role, s, u, run=0, json_mode=False):
    return {"text": "out:" + u, "tokens": len(u)}


def test_compare_maps_judge_position_back(monkeypatch):
    monkeypatch.setattr(core.llm, "chat", _fake_chat)
    monkeypatch.setattr(core.llm, "chat_json", lambda role, s, u, validate=None: {"winner": "1", "reason": "first"})
    r = core.compare("short", "much longer prompt", runs=3, rng=random.Random(0))
    for run in r["runs"]:
        assert run["winner"] == ("improved" if run["improved_first"] else "original")
    assert r["avg_tokens_original"] == 5 and r["avg_tokens_improved"] == 18


def test_compare_tie_counts_half(monkeypatch):
    monkeypatch.setattr(core.llm, "chat", _fake_chat)
    monkeypatch.setattr(core.llm, "chat_json", lambda role, s, u, validate=None: {"winner": "tie", "reason": "same"})
    r = core.compare("a", "b", runs=2, rng=random.Random(1))
    assert [x["winner"] for x in r["runs"]] == ["tie", "tie"] and r["win_rate"] == 0.5


def test_compare_default_order_is_stable_across_calls(monkeypatch):
    monkeypatch.setattr(core.llm, "chat", _fake_chat)
    monkeypatch.setattr(core.llm, "chat_json", lambda role, s, u, validate=None: {"winner": "1", "reason": "x"})
    a = core.compare("same original", "improved", runs=3)
    b = core.compare("same original", "improved", runs=3)
    assert [x["improved_first"] for x in a["runs"]] == [x["improved_first"] for x in b["runs"]]


class FirstRng:
    def random(self):
        return 0.0  # improved goes first


class SecondRng:
    def random(self):
        return 0.9  # original goes first


def test_validate_prompt_normalizes_windows_line_endings():
    assert core.validate_prompt("a\r\nb\r\n") == "a\nb"


@pytest.mark.parametrize("raw,expected", [(1, "improved"), ("Tie", "tie"), (" 2 ", "original")])
def test_compare_normalizes_judge_winner(monkeypatch, raw, expected):
    monkeypatch.setattr(core.llm, "chat", _fake_chat)
    monkeypatch.setattr(core.llm, "chat_json", _fake_json({"winner": raw, "reason": "r"}))
    assert core.compare("a", "b", runs=1, rng=FirstRng())["runs"][0]["winner"] == expected


def test_compare_judge_sees_original_prompt_and_responses_in_shown_order(monkeypatch):
    seen = []
    monkeypatch.setattr(core.llm, "chat",
                        lambda role, s, u, run=0, json_mode=False: {"text": "ANS(" + u + ")", "tokens": 1})

    def judge(role, s, u, validate=None):
        seen.append((role, s, u))
        return {"winner": "1", "reason": "r"}

    monkeypatch.setattr(core.llm, "chat_json", judge)
    core.compare("ORIG", "IMPR", runs=1, rng=FirstRng())
    core.compare("ORIG", "IMPR", runs=1, rng=SecondRng())
    assert seen[0] == ("judge", core.JUDGE_SYSTEM, "ORIGINAL PROMPT:\nORIG\n\nRESPONSE 1:\nANS(IMPR)\n\nRESPONSE 2:\nANS(ORIG)")
    assert seen[1][2] == "ORIGINAL PROMPT:\nORIG\n\nRESPONSE 1:\nANS(ORIG)\n\nRESPONSE 2:\nANS(IMPR)"


def test_compare_default_order_is_the_same_in_every_process(monkeypatch):
    monkeypatch.setattr(core.llm, "chat", _fake_chat)
    monkeypatch.setattr(core.llm, "chat_json", _fake_json({"winner": "1", "reason": "r"}))
    r = core.compare("fix my code", "better prompt", runs=3)
    assert [x["improved_first"] for x in r["runs"]] == [False, False, True]  # fixed by sha256 seed, not hash()


# ---- suggest() ----

def _suggest_reply(suggestions, task_type="code"):
    items = {i: {"present": i == "task", "reason": "r"} for i in ALL_ITEMS}
    return {"task_type": task_type, "technique": "zero-shot", "items": items,
            "risk": {"flag": False, "reason": ""}, "suggestions": suggestions}


def _s(kind, original="", replacement=None, principle="task clarity", position=None, reason="why"):
    return {"kind": kind, "principle": principle, "original": original, "replacement": replacement,
            "position": position, "reason": reason}


def test_suggest_locates_quotes_and_keeps_analysis(monkeypatch):
    reply = _suggest_reply([_s("replace", "this error", "the TypeError below"), _s("cut", "please do it fast", "", "token economy")])
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(reply))
    r = core.suggest("explain this error please do it fast")
    assert [(s["kind"], s["start"], s["end"]) for s in r["suggestions"]] == [("replace", 8, 18), ("cut", 19, 36)]
    assert r["suggestions"][1]["replacement"] == "" and r["suggestions"][0]["source"] == "llm"
    assert r["score"] == 3.0 and r["task_type"] == "code" and set(r["items"]) == set(ALL_ITEMS)


def test_suggest_drops_a_quote_that_is_not_in_the_prompt(monkeypatch):
    reply = _suggest_reply([_s("cut", "Please Do It Fast", "", "token economy"), _s("replace", "this error", "the error below")])
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(reply))
    r = core.suggest("explain this error please do it fast")
    assert [s["original"] for s in r["suggestions"]] == ["this error"]


def test_suggest_repeated_quote_maps_to_successive_occurrences(monkeypatch):
    reply = _suggest_reply([_s("replace", "the bug", "bug A"), _s("replace", "the bug", "bug B")])
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(reply))
    r = core.suggest("fix the bug and the bug")
    assert [s["start"] for s in r["suggestions"]] == [4, 16]


@pytest.mark.parametrize("bad", [
    _s("rewrite", "tides", "waves"),
    _s("replace", "tides", "waves", principle="vibes"),
    _s("add", "", "Answer in a table.", position="middle"),
    _s("replace", "tides", "tides"),
    _s("replace", "", "waves"),
])
def test_suggest_drops_invalid_suggestions(monkeypatch, bad):
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(_suggest_reply([bad])))
    assert core.suggest("explain tides")["suggestions"] == []


def test_suggest_add_suggestions_have_no_span(monkeypatch):
    reply = _suggest_reply([_s("add", "", "You are a physics teacher.", "role", "start"), _s("add", "", None, "missing material", "end")])
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(reply))
    a, b = core.suggest("explain tides")["suggestions"]
    assert (a["start"], a["end"], a["position"], a["replacement"]) == (None, None, "start", "You are a physics teacher.")
    assert b["replacement"] is None  # advice only


def test_suggest_rule_marks_vague_words_unless_the_llm_covers_them(monkeypatch):
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(_suggest_reply([])))
    r = core.suggest("write something good")
    assert [(s["original"], s["kind"], s["replacement"], s["source"], s["principle"]) for s in r["suggestions"]] == [
        ("something", "fix", None, "rule", "ambiguity"), ("good", "fix", None, "rule", "ambiguity")]
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(_suggest_reply([_s("replace", "something good", "a haiku about tea")])))
    r = core.suggest("write something good")
    assert [s["source"] for s in r["suggestions"]] == ["llm"]


def test_suggest_caps_the_number_of_suggestions(monkeypatch):
    words = [f"w{i}" for i in range(12)]
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(_suggest_reply([_s("cut", w, "", "token economy") for w in words])))
    assert len(core.suggest(" ".join(words))["suggestions"]) == 8


def test_suggest_ids_are_stable_and_unique(monkeypatch):
    reply = _suggest_reply([_s("replace", "this error", "x"), _s("cut", "please", "", "token economy")])
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(reply))
    ids1 = [s["id"] for s in core.suggest("explain this error please")["suggestions"]]
    ids2 = [s["id"] for s in core.suggest("explain this error please")["suggestions"]]
    assert ids1 == ids2 and len(set(ids1)) == 2


def test_suggest_empty_prompt_makes_no_api_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("API must not be called")
    monkeypatch.setattr(core.llm, "chat_json", boom)
    with pytest.raises(ValueError):
        core.suggest("   ")


def test_suggest_rejects_a_reply_without_a_suggestions_list(monkeypatch):
    bad = _suggest_reply([])
    bad["suggestions"] = "none"
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(bad))
    with pytest.raises(ValueError):
        core.suggest("hello there")


def test_suggest_replace_with_empty_text_is_shown_as_a_cut(monkeypatch):
    monkeypatch.setattr(core.llm, "chat_json", _fake_json(_suggest_reply([_s("replace", "i think", "", "task clarity")])))
    s = core.suggest("it is in the react component i think")["suggestions"][0]
    assert (s["kind"], s["replacement"]) == ("cut", "")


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
