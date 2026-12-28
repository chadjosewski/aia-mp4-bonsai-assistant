"""The guard in conftest.py. Every attempt here aims at a closed port on this machine, with no
proxy, so that nothing could leave it even if the guard were missing."""

import asyncio
import contextlib
import socket
import urllib.request
from pathlib import Path

import httpx
import httpx2
import openai
import pytest
import requests

pytest_plugins = ["pytester"]

HOST, PORT = "127.0.0.1", 9
URL = f"http://{HOST}:{PORT}/v1"
ASK = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def connect():
    with socket.socket() as s:
        s.connect((HOST, PORT))


def connect_ex():
    with socket.socket() as s:
        s.connect_ex((HOST, PORT))


def httpx_async():
    async def get():
        async with httpx.AsyncClient() as client:
            await client.get(URL)

    asyncio.run(get())


def openai_sync():
    client = openai.OpenAI(api_key="x", base_url=URL, max_retries=0)
    client.chat.completions.create(**ASK)


def openai_async():
    async def ask():
        client = openai.AsyncOpenAI(api_key="x", base_url=URL, max_retries=0)
        async with client:
            await client.chat.completions.create(**ASK)

    asyncio.run(ask())


def asyncio_streams():
    asyncio.run(asyncio.open_connection(HOST, PORT))


ATTEMPTS = {
    "connect": connect,
    "connect_ex": connect_ex,
    "create_connection": lambda: socket.create_connection((HOST, PORT)),
    "getaddrinfo": lambda: socket.getaddrinfo("localhost", PORT),
    "asyncio": asyncio_streams,
    "httpx": lambda: httpx.get(URL),
    "httpx-async": httpx_async,
    "httpx2": lambda: httpx2.get(URL),
    "openai": openai_sync,
    "openai-async": openai_async,
    "requests": lambda: requests.get(URL, timeout=5),
    "urllib": lambda: urllib.request.urlopen(URL, timeout=5),
}


@pytest.mark.parametrize("attempt", ATTEMPTS.values(), ids=ATTEMPTS.keys())
def test_an_attempt_is_refused_and_recorded(refused_attempts, attempt):
    with contextlib.suppress(Exception):  # each client wraps the refusal in its own type
        attempt()
    assert refused_attempts, "the attempt was not stopped by the guard"
    refused_attempts.clear()  # meant to happen, so this test is not failed for it


def test_unix_sockets_and_socket_pairs_still_work(refused_attempts, tmp_path):
    left, right = socket.socketpair()
    with left, right:
        left.sendall(b"x")
        assert right.recv(1) == b"x"
    if hasattr(socket, "AF_UNIX"):
        with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
            server.bind(str(tmp_path / "s"))
            server.listen()
            client.connect(str(tmp_path / "s"))
    assert refused_attempts == []


def test_an_attempt_that_is_swallowed_still_fails_its_test(pytester):
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(
        f"""
        import socket

        def test_swallows():
            try:
                socket.create_connection(("{HOST}", {PORT}))
            except Exception:
                pass
        """
    )
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines([f"*tried to use the network*{HOST}*"])
