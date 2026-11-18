import pytest

from promptlens import compliance as c
from promptlens import local


def kinds(prompt):
    return {(x["kind"], x["unit"], x["value"]) for x in c.constraints_of(prompt)}


def test_constraints_are_read_out_of_the_prompt_text():
    k = kinds("Summarize in under 50 words as 3 bullet points. Return valid JSON only.")
    assert ("max", "word", 50) in k and ("exact", "bullet", 3) in k and ("format", "json", None) in k
    assert ("about", "word", 500) in kinds("write 500 words on tides")
    assert ("min", "sentence", 4) in kinds("use at least 4 sentences")


def test_word_limits_are_checked_with_a_tolerance_for_about_n_words():
    cons = c.constraints_of("write 100 words on tides")
    assert c.check("word " * 100, cons)[0]["passed"]
    assert c.check("word " * 110, cons)[0]["passed"]       # within 15%
    assert not c.check("word " * 150, cons)[0]["passed"]
    over = c.check("word " * 60, c.constraints_of("answer in under 50 words"))[0]
    assert not over["passed"] and over["actual"] == "60 words"


def test_counts_bullets_sentences_paragraphs_and_steps():
    assert c.count("bullet", "- a\n- b\n* c\n1. d") == 4
    assert c.count("sentence", "One. Two! Three?") == 3
    assert c.count("paragraph", "a\n\nb\n\n\nc") == 3
    assert c.count("step", "1. do\n2. then\nStep 3 end") == 3


def test_exact_bullet_count_and_format_checks():
    cons = c.constraints_of("list fruits as exactly 3 bullet points")
    assert c.check("- a\n- b\n- c", cons)[0]["passed"] and not c.check("- a\n- b", cons)[0]["passed"]
    assert c.check('{"a": 1}', c.constraints_of("return valid JSON"))[0]["passed"]
    assert not c.check("here you go: {a}", c.constraints_of("return valid JSON"))[0]["passed"]
    table = "| a | b |\n|---|---|\n| 1 | 2 |"
    assert c.check(table, c.constraints_of("present it as a table"))[0]["passed"]


def test_code_only_means_no_prose_around_the_code_block():
    cons = c.constraints_of("return only the code")
    assert c.check("```python\nprint(1)\n```", cons)[0]["passed"]
    assert not c.check("Sure! Here is the code you wanted, hope it helps you a lot today.\n```\nx\n```", cons)[0]["passed"]


def test_pass_rate():
    assert c.pass_rate([{"passed": True}, {"passed": False}]) == 0.5 and c.pass_rate([]) is None


def test_local_compare_scores_both_answers_against_the_edited_prompts_constraints():
    answers = {"fix": "long " * 80, "fix it in under 30 words": "short answer here"}
    out = local.compare("fix", "fix it in under 30 words", runs=2, ask_fn=lambda p, seed=0: answers[p])
    assert out["compliance_original"] == 0.0 and out["compliance_edited"] == 1.0
    assert out["runs"][0]["words_original"] == 80 and out["constraints"][0]["value"] == 30


def test_local_compare_without_checkable_constraints_reports_none():
    out = local.compare("a b c", "a b c d", runs=1, ask_fn=lambda p, seed=0: "x")
    assert out["compliance_original"] is None and out["constraints"] == []


def test_local_model_errors_are_explained(monkeypatch):
    def down(path, body=None, timeout=0):
        raise local.LocalModelError("Ollama is not running. Start it")

    monkeypatch.setattr(local, "_post", down)
    assert local.available() is False
    with pytest.raises(local.LocalModelError, match="not running|not installed"):
        local.ask("hi")
    monkeypatch.setattr(local, "_post", lambda path, body=None, timeout=0: {"models": []})
    with pytest.raises(local.LocalModelError, match="ollama pull"):
        local.ask("hi")


def test_inline_bullet_characters_are_counted():
    assert c.count("bullet", "• one thing • another thing • last thing") == 3
    assert c.count("bullet", "• a\n• b\n- c") == 3


def test_a_counted_bullet_demand_is_not_double_counted_as_a_format():
    cons = c.constraints_of("Summarize in exactly 3 bullet points.")
    assert [(x["kind"], x["unit"]) for x in cons] == [("exact", "bullet")]
    assert [(x["kind"], x["unit"]) for x in c.constraints_of("answer as bullet points")] == [("format", "bullets")]


def test_inline_numbered_lists_count_but_stray_numbers_do_not():
    assert c.count("bullet", "1. sun enters; 2. blue scatters; 3. blue wins") == 3
    assert c.count("bullet", "We shipped version 3. Next we start") == 0
    assert c.count("bullet", "1. a\n2. b\n- c") == 3


def test_local_compare_also_checks_the_users_own_limits_from_the_original_prompt():
    answers = {"say hi in under 4 words": "hello there friend", "say hi in under 4 words. Return valid JSON only.": "hello there my dear friend"}
    out = local.compare("say hi in under 4 words", "say hi in under 4 words. Return valid JSON only.", runs=1,
                        ask_fn=lambda p, seed=0: answers[p])
    assert [c["value"] for c in out["own_constraints"]] == [4]
    assert out["own_rate_original"] == 1.0 and out["own_rate_edited"] == 0.0  # the edit made it break the user's own limit
    assert out["runs"][0]["own_checks_edited"][0]["passed"] is False


def test_local_compare_without_own_limits_reports_none():
    out = local.compare("say hi", "say hi as JSON", runs=1, ask_fn=lambda p, seed=0: "{}")
    assert out["own_constraints"] == [] and out["own_rate_original"] is None


# ---- review fixes ----

def test_negated_formats_are_not_demands():
    assert not c.constraints_of("Don't use bullet points. Explain tides.")
    assert not c.constraints_of("Explain it without a table.")
    assert c.constraints_of("Use a table.")[0]["unit"] == "table"


def test_ranges_fewer_than_and_singular_bullet():
    r35 = c.constraints_of("Give the summary as 3 to 5 bullet points.")
    assert [(x["kind"], x["value"], x.get("hi")) for x in r35] == [("range", 3, 5)]
    assert c.check("- a\n- b\n- c\n- d", r35)[0]["passed"] and not c.check("- a\n- b\n- c\n- d\n- e\n- f", r35)[0]["passed"]
    s23 = c.constraints_of("Write 2-3 sentences.")
    assert c.check("One. Two.", s23)[0]["passed"] and not c.check("One. Two. Three. Four.", s23)[0]["passed"]
    assert c.check("word " * 120, c.constraints_of("between 100 and 150 words"))[0]["passed"]
    fewer = c.constraints_of("answer in fewer than 50 words")
    assert c.check("word " * 20, fewer)[0]["passed"] and not c.check("word " * 60, fewer)[0]["passed"]
    assert not c.constraints_of("rephrase this bullet point")


def test_sentence_counting_ignores_decimals():
    assert c.count("sentence", "Pi is 3.14 approx. It works fine.") == 2
    assert c.count("sentence", "One. Two") == 2 and c.count("sentence", "no terminator") == 1


def test_http_and_connection_errors_get_the_right_explanation(monkeypatch):
    import urllib.error
    import urllib.request

    def boom(exc):
        def _raise(*a, **k):
            raise exc
        return _raise

    monkeypatch.undo()  # use the real _post, not the conftest guard
    monkeypatch.setattr(urllib.request, "urlopen", boom(urllib.error.HTTPError("u", 500, "x", {}, None)))
    with pytest.raises(local.LocalModelError, match="500"):
        local._post("/api/tags")
    monkeypatch.setattr(urllib.request, "urlopen", boom(ConnectionResetError("dropped")))
    with pytest.raises(local.LocalModelError, match="not running"):
        local._post("/api/tags")


# ---- second review ----

def test_and_is_a_range_separator_only_after_between():
    assert not [x for x in c.constraints_of("Use Python 3 and 5 steps") if x["kind"] == "range"]
    assert [x["kind"] for x in c.constraints_of("between 3 and 5 bullets")] == ["range"]


def test_negation_does_not_reach_across_commas_or_live_inside_words():
    assert c.constraints_of("Do not worry, give a table")[0]["unit"] == "table"
    assert c.constraints_of("No need for an intro; answer as JSON")[0]["unit"] == "json"
    assert c.constraints_of("Play the piano, then present it as a table")[0]["unit"] == "table"


def test_sentence_count_handles_lists_and_abbreviations():
    assert c.count("sentence", "1. Do x\n2. Do y") == 2
    assert c.count("sentence", "- one\n- two\n- three") == 3
    assert c.count("sentence", "Dr. Smith went home. He slept.") == 2
