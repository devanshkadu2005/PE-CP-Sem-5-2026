import pytest


@pytest.fixture(autouse=True)
def no_real_api(monkeypatch):
    """Tests must never reach the network (or spend free-tier quota): a test that forgets to fake the API fails fast.
    Tests that need a client install their own fake over this one."""
    def blocked(**kwargs):
        raise AssertionError("this test tried to create a real API client; fake the call instead")

    monkeypatch.setattr("promptlens.llm.OpenAI", blocked)
