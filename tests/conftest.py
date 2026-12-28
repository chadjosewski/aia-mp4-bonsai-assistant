import httpx
import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A test that misses its fake transport must fail here, not reach a server."""

    def refuse(self, request):
        raise AssertionError(f"a test tried to send a real request to {request.url.host}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
