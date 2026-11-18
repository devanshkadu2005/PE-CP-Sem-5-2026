import json

import pandas as pd
import pytest

import evaluate
from promptlens import local

GOOD = ["You are a chef. Write a recipe for 4 people. Use at most 5 steps. Return it as a table.",
        "Write a Pandas script to clean the CSV below. Return only the python code.\n```\nid\n1\n```"]
BAD = ["make food i think please do it fast", "fix stuff asap"]


def make_csv(tmp_path, rows, columns=("id", "domain", "quality", "prompt")):
    path = tmp_path / "prompts.csv"
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)
    return path


def labelled(tmp_path):
    rows = [[f"g{i}", "code", "good", p] for i, p in enumerate(GOOD)] + [[f"b{i}", "code", "bad", p] for i, p in enumerate(BAD)]
    return make_csv(tmp_path, rows)


# ---- loading ----

def test_a_form_style_csv_gets_ids_lowercase_domains_and_keeps_quality(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text("Domain,Quality,Prompt_Text\nCode,Bad,fix my code\nData,Good,summarize this csv\n", encoding="utf-8")
    rows = evaluate._load_prompts(path)
    assert [(r["id"], r["domain"], r["quality"], r["source"], r["prompt"]) for r in rows] == [
        ("p001", "code", "bad", "form", "fix my code"), ("p002", "data", "good", "form", "summarize this csv")]


def test_an_excel_cp1252_csv_is_read(tmp_path):
    path = tmp_path / "p.csv"
    path.write_bytes("id,domain,source,prompt\r\na,academic,form,explain the tide’s pull\r\n".encode("cp1252"))
    assert evaluate._load_prompts(path)[0]["prompt"] == "explain the tide’s pull"


def test_loader_errors_are_clear(tmp_path):
    bad = tmp_path / "a.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt"):
        evaluate._load_prompts(bad)
    dup = make_csv(tmp_path, [["a", "code", "", "one"], ["a", "data", "", "two"]])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate._load_prompts(dup)


def test_blank_prompt_rows_are_skipped(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text("Domain,Prompt_Text\nCode,fix my code\nCode,\nData,summarize this\n", encoding="utf-8")
    assert [r["id"] for r in evaluate._load_prompts(path)] == ["p001", "p003"]


# ---- lint report (no model, no network) ----

def test_lint_report_scores_before_and_after_and_checks_that_good_beats_bad(tmp_path):
    r = evaluate.lint_report(data=labelled(tmp_path), out_dir=tmp_path / "out")
    assert r["n"] == 4 and r["mean_after"] > r["mean_before"]
    assert r["separation"] == 1.0  # every Good prompt scores above every Bad one
    for f in ("lint_report.csv", "lint_summary.csv", "lint_by_rule.csv", "score_before_after.png"):
        assert (tmp_path / "out" / f).exists()
    summary = pd.read_csv(tmp_path / "out" / "lint_summary.csv", index_col=0)
    assert summary.loc["good (team label)", "score_before"] > summary.loc["bad (team label)", "score_before"]
    assert {"R01", "R02"} <= set(r["rules"]["rule"])


def test_lint_report_without_quality_labels_has_no_separation(tmp_path):
    path = make_csv(tmp_path, [["a", "code", "", "fix my code i think"], ["b", "data", "", "summarize this csv please"]])
    assert evaluate.lint_report(data=path, out_dir=tmp_path / "out")["separation"] is None


# ---- offline test (the model is faked here) ----

def fake_result(o=0.0, e=1.0, own_o=None, own_e=None):
    return {"constraints": [{"text": "a table"}] if e is not None else [], "own_constraints": [], "runs": [],
            "compliance_original": o, "compliance_edited": e, "own_rate_original": own_o, "own_rate_edited": own_e,
            "tokens_prompt_original": 10, "tokens_prompt_edited": 30}


def test_offline_test_writes_results_resumes_and_checks_the_applied_prompt(tmp_path):
    seen = []

    def compare(original, edited, runs=2):
        seen.append((original, edited))
        return fake_result()

    csv, out = labelled(tmp_path), tmp_path / "off.jsonl"
    evaluate.offline_test(data=csv, out=out, compare_fn=compare)
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in recs] == ["g0", "g1", "b0", "b1"]
    assert all(o != e for o, e in seen)  # a prompt is never compared with itself
    compared = {r["id"] for r in recs if r["result"] is not None}
    unchanged = {r["id"] for r in recs if r["result"] is None}
    assert len(seen) == len(compared) and compared | unchanged == {"g0", "g1", "b0", "b1"} and compared
    evaluate.offline_test(data=csv, out=out, compare_fn=compare)
    assert len(seen) == len(compared)  # the second run skipped everything


def test_prompts_with_nothing_to_accept_are_recorded_without_calling_the_model(tmp_path):
    called = []
    csv = make_csv(tmp_path, [["a", "qa", "good", "What is the capital of France? Answer in one sentence."]])
    out = tmp_path / "off.jsonl"
    evaluate.offline_test(data=csv, out=out, compare_fn=lambda o, e, runs=2: called.append(o))
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert called == [] and rec["result"] is None and rec["edited"] == rec["prompt"]
    assert evaluate.offline_summary(out)["prompts"] == 1 and evaluate.offline_summary(out)["added_limits_n"] == 0


def test_offline_test_stops_cleanly_when_the_local_model_is_down(tmp_path, capsys):
    calls = []

    def compare(original, edited, runs=2):
        calls.append(original)
        if len(calls) == 2:
            raise local.LocalModelError("Ollama is not running. Start it")
        return fake_result()

    out = tmp_path / "off.jsonl"
    evaluate.offline_test(data=labelled(tmp_path), out=out, compare_fn=compare)
    # g0 needs no model call (nothing to accept), g1 is compared, b0 hits the error and the run stops there
    assert len(calls) == 2
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["g0", "g1"]
    assert "stopped" in capsys.readouterr().out


def test_offline_test_survives_a_truncated_last_line(tmp_path):
    out = tmp_path / "off.jsonl"
    out.write_text(json.dumps({"id": "g0", "result": fake_result()}) + "\n" + '{"id": "g1", "res', encoding="utf-8")
    evaluate.offline_test(data=labelled(tmp_path), out=out, compare_fn=lambda o, e, runs=2: fake_result())
    ids = []
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            ids.append(json.loads(line)["id"])
        except ValueError:
            pass
    assert ids == ["g0", "g1", "b0", "b1"]


def test_offline_summary_reports_both_views(tmp_path):
    out = tmp_path / "off.jsonl"
    recs = [{"id": "a", "result": fake_result(0.0, 1.0, own_o=1.0, own_e=0.5)},
            {"id": "b", "result": fake_result(0.5, 0.5)},
            {"id": "c", "result": fake_result(None, None)}]
    out.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    s = evaluate.offline_summary(out)
    assert (s["prompts"], s["added_limits_n"]) == (3, 2)
    assert (s["added_limits_original"], s["added_limits_edited"]) == (0.25, 0.75)
    assert (s["own_limits_n"], s["own_limits_original"], s["own_limits_edited"]) == (1, 1.0, 0.5)
    assert evaluate.offline_summary(tmp_path / "missing.jsonl") == {}


def test_lint_report_survives_a_prompt_that_is_emptied_by_its_own_suggestions(tmp_path):
    path = make_csv(tmp_path, [["a", "code", "bad", "please"], ["b", "code", "good", GOOD[0]]])
    assert evaluate.lint_report(data=path, out_dir=tmp_path / "out")["n"] >= 1


def test_lint_report_also_reports_the_length_baseline_and_where_the_gain_comes_from(tmp_path):
    r = evaluate.lint_report(data=labelled(tmp_path), out_dir=tmp_path / "out")
    assert r["separation_by_length"] == 1.0
    assert set(r) >= {"gain_adds_only", "gain_cuts_replaces"} and r["gain_adds_only"] >= r["gain_cuts_replaces"] - 0.01


def test_offline_summary_also_gives_the_per_check_rate_and_counts(tmp_path):
    ok, bad = {"passed": True}, {"passed": False}
    res = fake_result(0.5, 1.0)
    res["runs"] = [{"checks_original": [ok, bad], "checks_edited": [ok, ok]}, {"checks_original": [bad], "checks_edited": [ok]}]
    out = tmp_path / "off.jsonl"
    out.write_text(json.dumps({"id": "a", "result": res}) + "\n", encoding="utf-8")
    s = evaluate.offline_summary(out)
    assert (s["checks"], s["checks_passed_original"], s["checks_passed_edited"]) == (3, 1, 3)
