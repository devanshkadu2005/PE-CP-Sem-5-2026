from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from promptlens import core, llm

APP = Path(__file__).resolve().parent.parent / "app.py"
ITEMS = {i: {"present": i == "task", "reason": "r"} for i in core.config.ITEMS}


def _analysis(score=3.0):
    return {"task_type": "qa", "technique": "zero-shot", "items": ITEMS,
            "risk": {"flag": False, "reason": ""},
            "rules": {"word_count": 3, "vague_words": [], "has_format_hint": False}, "score": score}


REWRITE = {"improved": "Explain tides to [AUDIENCE].",
           "changes": [{"change": "added audience", "reason": "clarity"}],
           "placeholders": {"AUDIENCE": "a general audience"}}
COMPARE = {"runs": [{"winner": "improved", "improved_first": True, "reason": "more complete",
                     "output_original": "OUT-ORIG", "output_improved": "OUT-IMPR",
                     "tokens_original": 10, "tokens_improved": 20}],
           "win_rate": 1.0, "avg_tokens_original": 10.0, "avg_tokens_improved": 20.0}


@pytest.fixture
def make_app(monkeypatch):
    seen = {}

    def build(score=3.0):
        monkeypatch.setattr(llm, "DEMO", False)
        monkeypatch.setattr(core, "analyze", lambda p: _analysis(score))
        monkeypatch.setattr(core, "rewrite", lambda p, a: REWRITE)

        def compare(original, improved):
            seen["original"], seen["improved"] = original, improved
            return COMPARE

        monkeypatch.setattr(core, "compare", compare)
        at = AppTest.from_file(str(APP), default_timeout=20)
        at.run()
        return at, seen

    return build


def go_to_rewrite(at, prompt="explain tides"):
    at.text_area(key="prompt").set_value(prompt).run()
    at.button(key="analyze").click().run()
    at.button(key="rewrite").click().run()
    return at


def test_empty_prompt_warns_and_shows_nothing(make_app):
    at, _ = make_app()
    at.text_area(key="prompt").set_value("   ").run()
    at.button(key="analyze").click().run()
    assert at.warning and not at.metric and not at.exception


def test_full_flow_shows_score_rewrite_and_comparison(make_app):
    at, seen = make_app()
    go_to_rewrite(at)
    assert at.metric[0].value == "3.0"
    assert any("Explain tides to [AUDIENCE]." in c.value for c in at.code)
    at.button(key="compare").click().run()
    assert seen["original"] == "explain tides"
    assert any("100%" in m.value for m in at.metric) and not at.exception


def test_blank_placeholder_falls_back_to_default(make_app):
    at, seen = make_app()
    go_to_rewrite(at)
    at.text_input[0].set_value("   ").run()
    at.button(key="compare").click().run()
    assert seen["improved"] == "Explain tides to a general audience."


def test_filled_placeholder_is_used(make_app):
    at, seen = make_app()
    go_to_rewrite(at)
    at.text_input[0].set_value("teenagers").run()
    at.button(key="compare").click().run()
    assert seen["improved"] == "Explain tides to teenagers."


def test_high_score_offers_rewrite_anyway(make_app):
    at, _ = make_app(score=9.0)
    at.text_area(key="prompt").set_value("a very good prompt").run()
    at.button(key="analyze").click().run()
    assert at.info and at.button(key="rewrite").label == "Rewrite anyway"


def test_demo_cache_miss_shows_friendly_message(make_app, monkeypatch):
    at, _ = make_app()

    def miss(p):
        raise llm.DemoMiss("x")

    monkeypatch.setattr(core, "analyze", miss)
    at.text_area(key="prompt").set_value("anything").run()
    at.button(key="analyze").click().run()
    assert "demo cache" in at.warning[0].value.lower() and not at.exception


def test_demo_sidebar_ignores_a_truncated_results_line(make_app, monkeypatch, tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "results.jsonl").write_text(
        '{"prompt": "explain tides"}\n{"prompt": "half', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    at, _ = make_app()
    at.toggle(key="demo").set_value(True).run()
    assert not at.exception and at.selectbox(key="example").options == ["explain tides"]


def test_unchanged_rewrite_says_so(make_app, monkeypatch):
    at, _ = make_app()
    monkeypatch.setattr(core, "rewrite", lambda p, a: {"improved": p, "changes": [], "placeholders": {}})
    go_to_rewrite(at)
    assert any("already" in i.value.lower() for i in at.info) and not at.exception
