import pytest

from promptlens import techniques as t


def test_add_role_picks_the_role_from_the_domain_and_is_idempotent():
    out = t.add_role("make my resume sound better for an amazon internship")
    assert out["text"].startswith("You are an experienced technical recruiter.\n") and out["changed"]
    again = t.add_role(out["text"])
    assert not again["changed"] and again["text"] == out["text"]


def test_few_shot_chain_of_thought_and_self_check_append_once():
    for fn, marker in ((t.add_few_shot, "Example:"), (t.add_chain_of_thought, "step by step"), (t.add_self_check, "check your answer")):
        first = fn("classify these reviews as positive or negative")
        assert marker in first["text"] and first["changed"]
        assert not fn(first["text"])["changed"]


def test_output_format_uses_the_task_default_or_the_requested_kind():
    assert "table" in t.add_output_format("analyze this sales dataset for trends")["text"]
    assert "valid JSON" in t.add_output_format("list three fruits", "json")["text"]
    assert not t.add_output_format("list three fruits as bullet points")["changed"]


def test_delimit_fences_the_longest_paragraph_and_needs_a_separate_paragraph():
    body = "alpha " * 60
    out = t.delimit("Summarize this.\n\n" + body)
    assert '"""\n' + body.strip() + '\n"""' in out["text"]
    assert not t.delimit("Summarize this text: " + body)["changed"]  # no separate paragraph to fence


def test_number_steps_splits_two_tasks_in_one_sentence():
    out = t.number_steps("make a graph of sales and then tell me why it dropped")
    assert out["text"] == "Do the following in order:\n1. Make a graph of sales\n2. Tell me why it dropped"
    assert not t.number_steps("write a poem about tides")["changed"]


def test_restructure_orders_the_parts_and_drops_filler():
    prompt = ("Return it as a table. Use at most 5 steps. Write a recipe for pasta. You are a chef. "
              "I am cooking for four people. please do it fast")
    out = t.restructure(prompt)["text"]
    order = [out.index(h) for h in ("Role:", "Context:", "Task:", "Constraints:", "Output format:")]
    assert order == sorted(order)
    assert "please do it fast" not in out and "- Use at most 5 steps." in out


def test_restructure_keeps_pasted_data_verbatim_under_input():
    body = "data " * 80
    out = t.restructure("Summarize the text below in two lines.\n\n" + body)["text"]
    assert out.startswith("Task: Summarize the text below in two lines.") and '"""\n' + body.strip() in out


def test_apply_dispatches_by_name_and_rejects_unknown_names():
    assert t.apply("cot", "why is the sky blue")["changed"]
    with pytest.raises(ValueError, match="Unknown technique"):
        t.apply("magic", "x y z")


def test_restructure_is_idempotent_on_text_that_is_already_structured():
    first = t.restructure("Return it as a table. Write a recipe for pasta. Use at most 5 steps. I am cooking for four people.")
    again = t.restructure(first["text"])
    assert again["text"] == first["text"] and not again["changed"]


def test_numbering_the_tasks_then_restructuring_keeps_the_numbered_steps():
    stepped = t.number_steps("Write a recipe for pasta and then tell me how long it takes")["text"]
    out = t.restructure(stepped)["text"]
    assert "1. Write a recipe for pasta" in out and "2. Tell me how long it takes" in out and "1. 2." not in out


def test_restructure_twice_on_a_single_section_prompt_changes_nothing_more():
    once = t.restructure("Explain gravity.")["text"]
    assert t.restructure(once)["text"] == once and once.count("Task:") == 1


def test_restructure_keeps_a_fenced_block_with_a_blank_line_whole():
    out = t.restructure("Please summarize the text below.\n\n```\nline one\n\nline two\n```\n\nThanks!")["text"]
    assert "```\nline one\n\nline two\n```" in out and out.index("Task:") < out.index("Input:")


def test_restructure_does_not_edit_inside_quotes():
    assert '"I think maybe it is good"' in t.restructure('Translate "I think maybe it is good" into Hindi.')["text"]


# ---- second review ----

def test_number_steps_leaves_code_and_blank_lines_exactly_as_they_were():
    p = "Fix the bug and then explain the change.\n\n```python\ndef f(x):\n    if x:\n        return 1\n```"
    out = t.number_steps(p)["text"]
    assert out.startswith("Do the following in order:\n1. Fix the bug\n2. Explain the change")
    assert out.endswith("\n\n```python\ndef f(x):\n    if x:\n        return 1\n```")


def test_a_long_single_paragraph_prompt_is_a_task_not_data():
    p = " ".join(f"Write about topic number {i} for a mid-sized logistics company in a friendly tone." for i in range(6))
    out = t.restructure(p)["text"]
    assert "Task:" in out and "Input:" not in out


def test_restructure_keeps_list_items_and_tables_on_their_own_lines():
    out = t.restructure("# Title\n\n- write a summary\n- list the key points\n\n1. Do A.\n2. Do B.")["text"]
    assert "1. write a summary\n2. list the key points\n3. Do A.\n4. Do B." in out and "# Title" in out
    tab = t.restructure("Analyze this table:\n| a | b |\n|---|---|\n| 1 | 2 |")["text"]
    assert "Input:" in tab and "| a | b |\n|---|---|\n| 1 | 2 |" in tab and tab.index("Task:") < tab.index("Input:")


def test_restructure_is_not_refused_just_because_the_r17_example_template_is_there():
    p = "Classify the sentiment of these reviews.\n\nExample:\nInput: [your example input]\nOutput: [the output you want]"
    assert t.restructure(p)["changed"]


def test_an_unclosed_fence_is_data_to_the_end():
    out = t.restructure("Explain this.\n\n```\ncode here maybe")["text"]
    assert "```\ncode here maybe" in out
