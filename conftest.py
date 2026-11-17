import pytest


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    """Tests must never reach the network, not even the local model: a test that forgets to fake it fails fast.
    Tests that need the HTTP layer install their own fake over this one."""
    def blocked(*args, **kwargs):
        raise AssertionError("this test tried to call the local model server; fake it instead")

    monkeypatch.setattr("promptlens.local._post", blocked)
