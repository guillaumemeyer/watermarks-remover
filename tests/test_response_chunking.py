"""Responses are written in bounded pieces (WinError 10054 regression).

On some Windows hosts a single loopback send() larger than the peer's 64 KiB
receive window stalls once that window fills, and after ~19 s the client gets
WinError 10054 with a truncated body. Measured on such a host: GET
/openapi.json (78 KB) failed 18 of 40 times and a 3 MB body 15 of 15 when sent
in one write. In 16 KiB writes it failed 0 of 40 and 0 of 15. The first test
below checks the write pattern on any OS; the second runs a real socket.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "service" / "scripts"))

import server
import synthid_score_server
import synthid_text_server

HANDLER_MODULES = (server, synthid_score_server, synthid_text_server)


class _RecordingWriter:
    def __init__(self) -> None:
        self.writes: list[bytes] = []

    def write(self, data) -> int:
        chunk = bytes(data)
        self.writes.append(chunk)
        return len(chunk)

    def flush(self) -> None:
        pass


def _bare_handler(module):
    handler = module.Handler.__new__(module.Handler)
    handler.wfile = _RecordingWriter()
    handler.request_version = "HTTP/1.1"
    handler.requestline = "GET /openapi.json HTTP/1.1"
    handler.command = "GET"
    handler.client_address = ("127.0.0.1", 0)
    handler.close_connection = True
    handler.log_message = lambda *args: None
    return handler


@pytest.mark.parametrize("module", HANDLER_MODULES, ids=lambda m: m.__name__)
def test_respond_never_writes_more_than_one_chunk(module):
    payload = {"ok": True, "blob": "x" * 300_000}
    handler = _bare_handler(module)

    handler._respond(200, payload)

    writes = handler.wfile.writes
    head, body = writes[0], b"".join(writes[1:])
    assert head.split(b"\r\n", 1)[0].split(b" ")[1] == b"200"
    assert head.endswith(b"\r\n\r\n")
    assert json.loads(body) == payload
    assert f"Content-Length: {len(body)}".encode() in head
    assert len(writes) > 2  # the body really was split
    assert max(len(w) for w in writes[1:]) <= module.RESPONSE_WRITE_CHUNK


@pytest.mark.parametrize("module", HANDLER_MODULES, ids=lambda m: m.__name__)
def test_small_response_is_one_write(module):
    handler = _bare_handler(module)
    handler._respond(200, {"ok": True})
    assert len(handler.wfile.writes) == 2  # headers, then the whole small body


def test_large_response_arrives_whole_over_a_real_socket(monkeypatch):
    blob = {"blob": "y" * 3_000_000}
    monkeypatch.setattr(server, "openapi_spec", lambda: blob)
    monkeypatch.setattr(server.Handler, "log_message", lambda *args: None)
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        for _ in range(3):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
            try:
                conn.request("GET", "/openapi.json")
                resp = conn.getresponse()
                data = resp.read()
            finally:
                conn.close()
            assert resp.status == 200
            assert json.loads(data) == blob
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)
