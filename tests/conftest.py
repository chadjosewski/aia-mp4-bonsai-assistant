import asyncio
import socket
import threading

import httpx
import pytest


@pytest.fixture(autouse=True)
def refused_attempts(monkeypatch):
    """No test reaches the network, and one that tries fails.

    Refused at the socket, so that every client library is covered. A library may wrap the refusal
    in an error that the test expects, so each attempt is also recorded and fails the test when it
    ends. A test that means to be refused asks for this list and empties it.
    """
    attempts: list[str] = []
    pairing = threading.local()  # set while socketpair runs, which connects to itself on Windows

    def refuse(where):
        attempts.append(str(where))
        raise AssertionError(f"a test tried to use the network: {where}")

    def guarded(real):
        def connect(sock, address):
            if sock.family == getattr(socket, "AF_UNIX", None) or getattr(pairing, "on", False):
                return real(sock, address)
            refuse(address)

        return connect

    real_socketpair = socket.socketpair

    def socketpair(*args, **kwargs):
        pairing.on = True
        try:
            return real_socketpair(*args, **kwargs)
        finally:
            pairing.on = False

    real_loop_connect = asyncio.BaseEventLoop.create_connection

    async def loop_connect(loop, factory, host=None, port=None, **kwargs):
        # Windows' event loop connects without calling socket.connect.
        if kwargs.get("sock") is None:
            refuse((host, port))
        return await real_loop_connect(loop, factory, host, port, **kwargs)

    monkeypatch.setattr(socket, "socketpair", socketpair)
    monkeypatch.setattr(socket.socket, "connect", guarded(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "create_connection", lambda address, *a, **k: refuse(address))
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, *a, **k: refuse((host, port)))
    monkeypatch.setattr(asyncio.BaseEventLoop, "create_connection", loop_connect)
    # For a message that names the server, when the client is the usual one.
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: refuse(request.url.host)
    )

    yield attempts

    if attempts:
        pytest.fail(f"the test tried to use the network: {', '.join(attempts)}", pytrace=False)
