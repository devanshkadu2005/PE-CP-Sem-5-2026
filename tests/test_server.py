import json
import threading
import urllib.error
import urllib.request

import pytest

import server
from promptlens import config, core, llm

FAKE_RESULT = {"task_type": "code", "technique": "zero-shot", "items": {}, "risk": {"flag": False, "reason": ""},
               "rules": {}, "score": 3.0, "suggestions": []}


@pytest.fixture
def base(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RESULTS", tmp_path / "results.jsonl")
    monkeypatch.setattr(llm, "DEMO", False)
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
    assert call(base, "/nope")[0] == 404


def test_suggest_returns_the_result_plus_weights(base, monkeypatch):
    seen = []
    monkeypatch.setattr(core, "suggest", lambda p: seen.append(p) or dict(FAKE_RESULT))
    status, body = call(base, "/api/suggest", {"prompt": "  fix my code "})
    data = json.loads(body)
    assert status == 200 and seen == ["  fix my code "] and data["score"] == 3.0
    assert data["weights"] == config.WEIGHTS["code"]


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b"{}", b'{"prompt": 5}'])
def test_bad_bodies_are_400_with_a_json_error(base, raw):
    status, body = call(base, "/api/suggest", raw=raw)
    assert status == 400 and "error" in json.loads(body)


def test_empty_prompt_is_400(base):
    assert call(base, "/api/suggest", {"prompt": "   "})[0] == 400


def test_too_long_prompt_is_400_and_states_the_limit(base):
    status, body = call(base, "/api/suggest", {"prompt": "a" * 4001})
    assert status == 400 and "4000" in json.loads(body)["error"]


def test_daily_limit_is_429_and_the_server_keeps_serving(base, monkeypatch):
    def limited(p):
        raise llm.DailyLimit("daily limit reached; try again in 19m")

    monkeypatch.setattr(core, "suggest", limited)
    status, body = call(base, "/api/suggest", {"prompt": "hello"})
    assert status == 429 and "19m" in json.loads(body)["error"]
    monkeypatch.setattr(core, "suggest", lambda p: dict(FAKE_RESULT))
    assert call(base, "/api/suggest", {"prompt": "hello"})[0] == 200


def test_demo_cache_miss_is_404_and_other_llm_errors_are_503(base, monkeypatch):
    def miss(p):
        raise llm.DemoMiss("not cached")

    monkeypatch.setattr(core, "suggest", miss)
    assert call(base, "/api/suggest", {"prompt": "hello"})[0] == 404

    def down(p):
        raise llm.LLMError("API call failed")

    monkeypatch.setattr(core, "suggest", down)
    assert call(base, "/api/suggest", {"prompt": "hello"})[0] == 503


def test_unexpected_crash_is_a_json_500_and_the_server_survives(base, monkeypatch):
    def crash(p):
        raise RuntimeError("bug")

    monkeypatch.setattr(core, "suggest", crash)
    status, body = call(base, "/api/suggest", {"prompt": "hello"})
    assert status == 500 and "error" in json.loads(body)
    assert call(base, "/")[0] == 200


def test_compare_validates_both_prompts_and_returns_the_result(base, monkeypatch):
    seen = []
    monkeypatch.setattr(core, "compare", lambda o, n: seen.append((o, n)) or {"win_rate": 0.6, "runs": []})
    status, body = call(base, "/api/compare", {"original": " a ", "improved": "b\r\nc"})
    assert status == 200 and json.loads(body)["win_rate"] == 0.6 and seen == [("a", "b\nc")]
    assert call(base, "/api/compare", {"original": "a"})[0] == 400


def test_demo_toggle_and_state(base):
    assert json.loads(call(base, "/api/state")[1]) == {"demo": False}
    assert json.loads(call(base, "/api/demo", {"on": True})[1]) == {"demo": True}
    assert llm.DEMO is True and json.loads(call(base, "/api/state")[1]) == {"demo": True}


def test_examples_skip_broken_lines_and_duplicates(base, tmp_path):
    (tmp_path / "results.jsonl").write_text(
        json.dumps({"prompt": "one"}) + "\n" + '{"prompt": "tr' + "\n" + json.dumps({"prompt": "two"}) + "\n"
        + json.dumps({"prompt": "one"}) + "\n", encoding="utf-8")
    assert json.loads(call(base, "/api/examples")[1]) == {"prompts": ["one", "two"]}
    (tmp_path / "results.jsonl").unlink()
    assert json.loads(call(base, "/api/examples")[1]) == {"prompts": []}


def test_post_without_a_json_content_type_is_rejected(base):
    """A web page you visit could otherwise POST to the local server and spend your API quota."""
    req = urllib.request.Request(base + "/api/suggest", data=b'{"prompt": "hi"}', method="POST",
                                 headers={"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 415


def test_a_foreign_host_header_is_rejected(base):
    """DNS-rebinding guard: only 127.0.0.1 / localhost may address the server."""
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1]), timeout=10)
    c.request("GET", "/", headers={"Host": "evil.example"})
    assert c.getresponse().status == 403
    c.close()
    c = http.client.HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1]), timeout=10)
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
