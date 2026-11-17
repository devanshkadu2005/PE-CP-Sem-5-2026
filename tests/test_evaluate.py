import json

import pandas as pd
import pytest

import evaluate
from promptlens import core, llm


@pytest.fixture
def fakes(monkeypatch):
    calls = {"analyze": 0}
    items = {i: {"present": False, "reason": "r"} for i in core.config.ITEMS}

    def analyze(p):
        calls["analyze"] += 1
        if "boom" in p:
            raise llm.LLMError("rate limit")
        return {"task_type": "qa", "technique": "zero-shot", "items": items,
                "risk": {"flag": False, "reason": ""}, "rules": {}, "score": 3.0}

    monkeypatch.setattr(core, "analyze", analyze)
    monkeypatch.setattr(core, "rewrite", lambda p, a: {"improved": p + " for [AUDIENCE]", "changes": [],
                                                       "placeholders": {"AUDIENCE": "everyone"}})
    monkeypatch.setattr(core, "compare", lambda o, n: {
        "runs": [], "win_rate": 0.25 if "code" in o else 0.75,
        "avg_tokens_original": 100.0, "avg_tokens_improved": 150.0})
    return calls


def make_csv(tmp_path, rows):
    path = tmp_path / "prompts.csv"
    pd.DataFrame(rows, columns=["id", "domain", "source", "prompt"]).to_csv(path, index=False)
    return path


def test_run_writes_results_and_resumes(tmp_path, fakes):
    csv = make_csv(tmp_path, [["a", "academic", "form", "explain tides"], ["b", "code", "form", "fix my code"]])
    out = tmp_path / "results.jsonl"
    evaluate.run(data=csv, out=out)
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in lines] == ["a", "b"]
    assert lines[0]["improved_filled"] == "explain tides for everyone"
    evaluate.run(data=csv, out=out)
    assert fakes["analyze"] == 2  # second run skipped both ids


def test_run_logs_error_and_continues(tmp_path, fakes, capsys):
    csv = make_csv(tmp_path, [["a", "academic", "form", "boom"], ["b", "code", "form", "fix my code"]])
    out = tmp_path / "results.jsonl"
    evaluate.run(data=csv, out=out)
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["b"]
    assert "a: error" in capsys.readouterr().out


def test_run_limit_takes_first_n_rows(tmp_path, fakes):
    csv = make_csv(tmp_path, [["a", "academic", "f", "p1"], ["b", "code", "f", "p2"], ["c", "data", "f", "p3"]])
    out = tmp_path / "results.jsonl"
    evaluate.run(limit=2, data=csv, out=out)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_summary_writes_csv_chart_and_losses(tmp_path, fakes):
    csv = make_csv(tmp_path, [["a", "academic", "f", "explain tides"], ["b", "code", "f", "fix my code"]])
    out = tmp_path / "results.jsonl"
    evaluate.run(data=csv, out=out)
    evaluate.summary(results=out, out_dir=tmp_path)
    s = pd.read_csv(tmp_path / "summary.csv", index_col=0)
    assert s.loc["overall", "n"] == 2 and s.loc["overall", "win_rate"] == 0.5
    assert s.loc["code", "win_rate"] == 0.25
    assert (tmp_path / "win_rate_by_domain.png").exists()
    losses = pd.read_csv(tmp_path / "losses.csv")
    assert list(losses["id"]) == ["b"] and losses.loc[0, "token_increase"] == 50.0


def test_summary_with_no_results_does_not_crash(tmp_path, capsys):
    evaluate.summary(results=tmp_path / "missing.jsonl", out_dir=tmp_path)
    assert "no results" in capsys.readouterr().out.lower()
