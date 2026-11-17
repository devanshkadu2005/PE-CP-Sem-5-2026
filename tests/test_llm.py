import pytest
from promptlens import llm


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "DEMO", False)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def fake(responses):
    calls = []

    def _call(role, messages, temperature, json_mode):
        calls.append(role)
        r = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(r, Exception):
            raise r
        return r, 10

    return _call, calls


def test_cache_hit_skips_api(monkeypatch):
    call, calls = fake(["hi"])
    monkeypatch.setattr(llm, "_call_api", call)
    assert llm.chat("target", "s", "u")["text"] == "hi"
    assert llm.chat("target", "s", "u")["text"] == "hi"
    assert len(calls) == 1


def test_different_run_index_is_a_different_cache_entry(monkeypatch):
    call, calls = fake(["a", "b"])
    monkeypatch.setattr(llm, "_call_api", call)
    llm.chat("target", "s", "u", run=0)
    llm.chat("target", "s", "u", run=1)
    assert len(calls) == 2


def test_chat_json_retries_once_then_raises(monkeypatch):
    call, calls = fake(["not json", "still not json"])
    monkeypatch.setattr(llm, "_call_api", call)
    with pytest.raises(llm.LLMError):
        llm.chat_json("analyzer", "s", "u")
    assert len(calls) == 2


def test_chat_json_retries_when_validate_rejects(monkeypatch):
    call, calls = fake(['{"winner": "9"}', '{"winner": "1"}'])
    monkeypatch.setattr(llm, "_call_api", call)

    def validate(d):
        if d["winner"] not in {"1", "2", "tie"}:
            raise ValueError("bad winner")

    assert llm.chat_json("judge", "s", "u", validate)["winner"] == "1"


def test_failed_json_is_not_stuck_in_cache(monkeypatch):
    call, _ = fake(["bad", "bad"])
    monkeypatch.setattr(llm, "_call_api", call)
    with pytest.raises(llm.LLMError):
        llm.chat_json("analyzer", "s", "u")
    call, _ = fake(['{"ok": 1}'])
    monkeypatch.setattr(llm, "_call_api", call)
    assert llm.chat_json("analyzer", "s", "u") == {"ok": 1}


def test_rate_limit_backs_off_then_succeeds(monkeypatch):
    call, calls = fake([llm.RateLimited(), "ok"])
    monkeypatch.setattr(llm, "_call_api", call)
    assert llm.chat("target", "s", "u")["text"] == "ok"


def test_rate_limit_gives_up_after_5(monkeypatch):
    call, calls = fake([llm.RateLimited()])
    monkeypatch.setattr(llm, "_call_api", call)
    with pytest.raises(llm.LLMError):
        llm.chat("target", "s", "u")
    assert len(calls) == 5


def test_demo_mode_cache_miss_raises(monkeypatch):
    monkeypatch.setattr(llm, "DEMO", True)
    with pytest.raises(llm.DemoMiss):
        llm.chat("target", "s", "u")


def test_json_retry_success_is_replayable_offline(monkeypatch):
    call, calls = fake(["bad", '{"ok": 1}'])
    monkeypatch.setattr(llm, "_call_api", call)
    assert llm.chat_json("analyzer", "s", "u") == {"ok": 1}
    monkeypatch.setattr(llm, "DEMO", True)
    assert llm.chat_json("analyzer", "s", "u") == {"ok": 1}
    assert len(calls) == 2


def test_rate_limit_backoff_spans_a_free_tier_minute(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    call, _ = fake([llm.RateLimited()])
    monkeypatch.setattr(llm, "_call_api", call)
    with pytest.raises(llm.LLMError):
        llm.chat("target", "s", "u")
    assert sum(sleeps) >= 60


def test_corrupt_cache_file_is_refetched(monkeypatch):
    call, calls = fake(["fresh"])
    monkeypatch.setattr(llm, "_call_api", call)
    path = llm._path("target", "s", "u", 0, False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{trunca", encoding="utf-8")
    assert llm.chat("target", "s", "u")["text"] == "fresh"


def test_corrupt_cache_file_in_demo_mode_is_a_miss(monkeypatch):
    path = llm._path("target", "s", "u", 0, False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{trunca", encoding="utf-8")
    monkeypatch.setattr(llm, "DEMO", True)
    with pytest.raises(llm.DemoMiss):
        llm.chat("target", "s", "u")


class _FakeClient:
    def __init__(self, error=None, **kwargs):
        self.kwargs = kwargs
        self.error = error
        outer = self

        class _Completions:
            def create(self, **kw):
                raise outer.error

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _install_client(monkeypatch, error):
    import httpx
    made = []

    def factory(**kwargs):
        made.append(_FakeClient(error=error, **kwargs))
        return made[-1]

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm, "OpenAI", factory)
    monkeypatch.setattr(llm, "_clients", {})
    return made, httpx.Request("POST", "http://example.test")


def test_client_has_a_short_timeout_and_no_hidden_sdk_retries(monkeypatch):
    import openai
    import httpx
    made, _ = _install_client(monkeypatch, openai.APITimeoutError(request=httpx.Request("POST", "http://x.test")))
    with pytest.raises(Exception):
        llm._call_api("target", [{"role": "user", "content": "x"}], 0.7, False)
    assert made[0].kwargs["max_retries"] == 0
    assert made[0].kwargs["timeout"] <= 120


def test_timeout_is_retried_like_a_rate_limit(monkeypatch):
    import openai
    _, req = _install_client(monkeypatch, None)
    made, req = _install_client(monkeypatch, openai.APITimeoutError(request=req))
    with pytest.raises(llm.RateLimited):
        llm._call_api("target", [{"role": "user", "content": "x"}], 0.7, False)


def test_connection_error_is_retried_like_a_rate_limit(monkeypatch):
    import openai
    _, req = _install_client(monkeypatch, None)
    made, req = _install_client(monkeypatch, openai.APIConnectionError(request=req))
    with pytest.raises(llm.RateLimited):
        llm._call_api("target", [{"role": "user", "content": "x"}], 0.7, False)


def test_daily_limit_is_not_retried(monkeypatch):
    call, calls = fake([llm.DailyLimit("judge: daily token limit")])
    monkeypatch.setattr(llm, "_call_api", call)
    with pytest.raises(llm.DailyLimit):
        llm.chat("judge", "s", "u")
    assert len(calls) == 1


def test_groq_tokens_per_day_429_becomes_daily_limit(monkeypatch):
    import httpx
    import openai
    req = httpx.Request("POST", "http://x.test")
    err = openai.RateLimitError(
        "Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000, Used 199622. "
        "Please try again in 19m40.656s.", response=httpx.Response(429, request=req), body=None)
    _install_client(monkeypatch, err)
    with pytest.raises(llm.DailyLimit, match="19m40"):
        llm._call_api("judge", [{"role": "user", "content": "x"}], 0, False)


def test_per_minute_429_is_still_retried(monkeypatch):
    import httpx
    import openai
    req = httpx.Request("POST", "http://x.test")
    err = openai.RateLimitError("Rate limit reached on tokens per minute (TPM): Limit 8000. Please try again in 2.1s.",
                                response=httpx.Response(429, request=req), body=None)
    _install_client(monkeypatch, err)
    with pytest.raises(llm.RateLimited):
        llm._call_api("judge", [{"role": "user", "content": "x"}], 0, False)


class _RecordingClient:
    def __init__(self, **kwargs):
        self.calls = []
        outer = self

        class _Completions:
            def create(self, **kw):
                outer.calls.append(kw)
                from types import SimpleNamespace as NS
                return NS(choices=[NS(message=NS(content="ok"))], usage=NS(total_tokens=5))

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def test_cache_key_changes_when_extra_changes(monkeypatch):
    before = llm._path("judge", "s", "u", 0, False)
    monkeypatch.setitem(llm.config.ROLES["judge"], "extra", {"reasoning_effort": "high"})
    assert llm._path("judge", "s", "u", 0, False) != before


def test_call_api_sends_extra_body_only_when_configured(monkeypatch):
    clients = []

    def factory(**kwargs):
        clients.append(_RecordingClient(**kwargs))
        return clients[-1]

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm, "OpenAI", factory)
    monkeypatch.setattr(llm, "_clients", {})
    llm._call_api("judge", [{"role": "user", "content": "x"}], 0, False)
    llm._call_api("analyzer", [{"role": "user", "content": "x"}], 0, False)
    by_role = {c.calls[0]["model"]: c.calls[0] for c in clients}
    assert by_role[llm.config.ROLES["judge"]["model"]]["extra_body"] == {"reasoning_effort": "low"}
    assert "extra_body" not in by_role[llm.config.ROLES["analyzer"]["model"]]


def test_empty_answer_is_retried_and_never_cached(monkeypatch):
    call, calls = fake(["", "real answer"])
    monkeypatch.setattr(llm, "_call_api", call)
    assert llm.chat("target", "s", "u")["text"] == "real answer"
    assert len(calls) == 2
    assert llm.chat("target", "s", "u")["text"] == "real answer"  # served from cache, no third call
    assert len(calls) == 2


def test_always_empty_answer_raises_a_clear_error(monkeypatch):
    call, calls = fake(["   "])
    monkeypatch.setattr(llm, "_call_api", call)
    with pytest.raises(llm.LLMError, match="empty"):
        llm.chat("target", "s", "u")
    assert len(calls) == 3
