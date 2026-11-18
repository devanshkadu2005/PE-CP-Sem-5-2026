import http.client
import json
import threading
import urllib.error
import urllib.request

import pytest

import server
from promptlens import config, lint, local, techniques


@pytest.fixture
def base(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "EXAMPLES", tmp_path / "prompts.csv")
    httpd = server.make_server(0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def call(base, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def test_index_is_served(base):
    status, body = call(base, "/")
    assert status == 200 and "PromptLens" in body


def test_unknown_path_is_404(base):
    assert call(base, "/nope")[0] == 404 and call(base, "/api/nope", {})[0] == 404


def test_suggest_runs_our_own_rules_with_no_model_and_adds_weights(base):
    status, body = call(base, "/api/suggest", {"prompt": "fix my code i think please do it fast"})
    data = json.loads(body)
    assert status == 200 and {s["rule"] for s in data["suggestions"]} >= {"R01", "R02"}
    assert data["weights"] == config.WEIGHTS[data["task_type"]] and data["score_breakdown"]


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b"{}", b'{"prompt": 5}'])
def test_bad_bodies_are_400_with_a_json_error(base, raw):
    status, body = call(base, "/api/suggest", raw=raw)
    assert status == 400 and "error" in json.loads(body)


def test_empty_and_too_long_prompts_are_400(base):
    assert call(base, "/api/suggest", {"prompt": "   "})[0] == 400
    status, body = call(base, "/api/suggest", {"prompt": "a" * 4001})
    assert status == 400 and "4000" in json.loads(body)["error"]


def test_techniques_are_listed_and_applied(base):
    listed = json.loads(call(base, "/api/techniques")[1])["techniques"]
    assert [t["name"] for t in listed] == list(techniques.TECHNIQUES) and all(t["label"] and t["principle"] for t in listed)
    status, body = call(base, "/api/technique", {"name": "cot", "prompt": "why is the sky blue"})
    assert status == 200 and "step by step" in json.loads(body)["text"]
    assert call(base, "/api/technique", {"name": "magic", "prompt": "x"})[0] == 400


def test_test_route_uses_the_local_model_and_explains_when_it_is_missing(base, monkeypatch):
    monkeypatch.setattr(local, "compare", lambda o, e: {"compliance_original": 0.0, "compliance_edited": 1.0, "runs": []})
    status, body = call(base, "/api/test", {"original": " a ", "edited": "b under 5 words"})
    assert status == 200 and json.loads(body)["compliance_edited"] == 1.0

    def down(o, e):
        raise local.LocalModelError("Ollama is not running. Start it")

    monkeypatch.setattr(local, "compare", down)
    status, body = call(base, "/api/test", {"original": "a", "edited": "b"})
    assert status == 503 and "Ollama" in json.loads(body)["error"]
    assert call(base, "/api/test", {"original": "a"})[0] == 400
    assert call(base, "/")[0] == 200  # the server survived


def test_unexpected_crash_is_a_json_500_and_the_server_survives(base, monkeypatch):
    def crash(p):
        raise RuntimeError("bug")

    monkeypatch.setattr(lint, "analyze", crash)
    status, body = call(base, "/api/suggest", {"prompt": "hello there"})
    assert status == 500 and "error" in json.loads(body)
    assert call(base, "/")[0] == 200


def test_state_reports_whether_the_local_model_is_installed(base, monkeypatch):
    monkeypatch.setattr(local, "available", lambda model=local.MODEL: True)
    assert json.loads(call(base, "/api/state")[1]) == {"local_model": True}


def test_examples_come_from_the_teams_prompt_csv_in_either_encoding(base, tmp_path):
    (tmp_path / "prompts.csv").write_bytes(
        "Domain,Quality,Prompt_Text\r\nCode,Bad,fix my code\r\nData,Good,summarize the tide’s pull\r\nData,Good,\r\n".encode("cp1252"))
    got = json.loads(call(base, "/api/examples")[1])["prompts"]
    assert got == [{"prompt": "fix my code", "domain": "code", "quality": "bad"},
                   {"prompt": "summarize the tide’s pull", "domain": "data", "quality": "good"}]
    (tmp_path / "prompts.csv").unlink()
    assert json.loads(call(base, "/api/examples")[1]) == {"prompts": []}


def test_post_without_a_json_content_type_is_rejected(base):
    """A web page you visit could otherwise POST to the local server and make it run the local model."""
    req = urllib.request.Request(base + "/api/suggest", data=b'{"prompt": "hi there"}', method="POST",
                                 headers={"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 415


def test_a_foreign_host_header_is_rejected(base):
    """DNS-rebinding guard: only 127.0.0.1 / localhost may address the server."""
    port = int(base.rsplit(":", 1)[1])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/", headers={"Host": "evil.example"})
    assert c.getresponse().status == 403
    c.close()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/", headers={"Host": "localhost:8600"})
    assert c.getresponse().status == 200
    c.close()


def test_rejected_posts_get_a_clean_answer_every_time(base):
    """The server must read the body before refusing, or the client can see a connection reset instead of the reply."""
    body = b'{"prompt": "' + b"x" * 50_000 + b'"}'
    for _ in range(25):
        req = urllib.request.Request(base + "/api/suggest", data=body, method="POST", headers={"Content-Type": "text/plain"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 415


def test_a_negative_content_length_is_a_400_and_does_not_hang(base):
    c = http.client.HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1]), timeout=5)
    c.putrequest("POST", "/api/suggest")
    c.putheader("Content-Type", "application/json")
    c.putheader("Content-Length", "-1")
    c.endheaders()
    assert c.getresponse().status == 400
    c.close()


def test_apply_endpoint_applies_the_chosen_suggestions_to_the_given_text(base):
    text = "explain tides please\nif x:\n        return 1"
    sug = [{"id": "a", "kind": "cut", "replacement": "", "start": 14, "end": 20, "position": None},
           {"id": "b", "kind": "add", "replacement": "You are a tutor.", "start": None, "end": None, "position": "start"}]
    status, body = call(base, "/api/apply", {"prompt": text, "suggestions": sug})
    assert status == 200 and json.loads(body)["text"] == "You are a tutor.\nexplain tides\nif x:\n        return 1"
    only = json.loads(call(base, "/api/apply", {"prompt": text, "suggestions": sug, "ids": ["a"]})[1])["text"]
    assert only == "explain tides\nif x:\n        return 1"
    assert call(base, "/api/apply", {"prompt": text, "suggestions": [{"id": "x", "kind": "cut", "replacement": "", "start": 5}]})[0] == 400
    assert call(base, "/api/apply", {"prompt": text, "suggestions": "nope"})[0] == 400


@pytest.mark.parametrize("body", [
    {"prompt": "Write a poem please", "suggestions": [{"id": "a", "kind": "cut", "replacement": "", "start": 10, "end": 3}]},
    {"prompt": "Write a poem please", "suggestions": [{"id": "a", "kind": "cut", "replacement": "", "start": 0, "end": 999}]},
    {"prompt": "Write a poem please", "suggestions": [{"id": "a", "kind": "cut", "replacement": "", "start": True, "end": 3}]},
    {"prompt": "Write a poem please", "suggestions": [{"id": "a", "kind": "replace", "replacement": 5, "start": 0, "end": 3}]},
    {"prompt": "Write a poem please", "suggestions": [{"id": "a", "kind": "add", "replacement": "x"}]},
    {"prompt": "Write a poem please", "suggestions": [], "ids": "a"},
    {"prompt": "   ", "suggestions": []},
    {"prompt": "x" * 5000, "suggestions": []},
])
def test_apply_rejects_bad_input_with_a_400_not_garbage(base, body):
    assert call(base, "/api/apply", body)[0] == 400
