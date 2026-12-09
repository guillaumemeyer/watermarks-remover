"""Tests for the remove-ai-marks skill's bundled HTTP client (scripts/wm.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import server

WM_PATH = ROOT / "skills" / "remove-ai-marks" / "scripts" / "wm.py"
_spec = importlib.util.spec_from_file_location("wm_client", WM_PATH)
wm = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(wm)


@pytest.fixture(autouse=True)
def _no_ambient_settings(monkeypatch):
    for var in (
        "WATERMARKS_SERVICE_URL",
        "WATERMARKS_SERVER_API_KEY",
        "WATERMARKS_SERVICE_API_KEY",
        "WATERMARKS_REPO",
    ):
        monkeypatch.delenv(var, raising=False)


def _serve(handler_cls) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _stop(srv: ThreadingHTTPServer) -> None:
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def service_url():
    srv, url = _serve(server.Handler)
    yield url
    _stop(srv)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    code = wm.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("notes.md", "notes.cleaned.md"),
        ("deck v2.pptx", "deck v2.cleaned.pptx"),
        ("archive.tar.gz", "archive.tar.cleaned.gz"),
        ("README", "README.cleaned"),
    ],
)
def test_default_output_name(tmp_path, name, expected):
    assert wm.default_output(tmp_path / name) == tmp_path / expected


def test_parse_options_types_and_errors():
    opts = wm.parse_options(
        ["detect_after=true", "deep_images=always", "x=0.5"], '{"nfkc": false, "x": 1}'
    )
    assert opts == {"nfkc": False, "x": 0.5, "detect_after": True, "deep_images": "always"}
    with pytest.raises(wm.ClientError):
        wm.parse_options(["no-equals-sign"], None)
    with pytest.raises(wm.ClientError):
        wm.parse_options([], "[1, 2]")
    with pytest.raises(wm.ClientError):
        wm.parse_options([], "{not json")


def test_service_url_rejects_other_schemes():
    with pytest.raises(wm.ClientError):
        wm.service_url("ftp://127.0.0.1:8765")
    assert wm.service_url("http://127.0.0.1:8765/") == "http://127.0.0.1:8765"


def test_api_key_never_sent_over_remote_plain_http(monkeypatch):
    monkeypatch.setenv("WATERMARKS_SERVER_API_KEY", "secret")
    with pytest.raises(wm.ClientError, match="plain remote HTTP"):
        wm.auth_headers("http://example.com:8765")
    assert wm.auth_headers("https://example.com") == {"Authorization": "Bearer secret"}
    assert wm.auth_headers("http://127.0.0.1:8765") == {"Authorization": "Bearer secret"}
    assert wm.auth_headers("http://localhost:8765") == {"Authorization": "Bearer secret"}


def test_legacy_api_key_name_is_still_read(monkeypatch):
    monkeypatch.setenv("WATERMARKS_SERVICE_API_KEY", "legacy")
    assert wm.auth_headers("http://127.0.0.1:8765") == {"Authorization": "Bearer legacy"}


def test_find_repo_precedence(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    (repo / "service" / "scripts").mkdir(parents=True)
    (repo / "service" / "scripts" / "server.py").write_text("", encoding="utf-8")

    found, _ = wm.find_repo(str(repo))
    assert found == repo.resolve()

    monkeypatch.setenv("WATERMARKS_REPO", str(repo))
    found, _ = wm.find_repo(None)
    assert found == repo.resolve()

    found, tried = wm.find_repo(str(tmp_path / "nowhere"))
    assert found is None
    assert tried == [str(tmp_path / "nowhere")]


def test_find_repo_from_this_checkout():
    found, _ = wm.find_repo(None)
    assert found == ROOT


# --------------------------------------------------------------------------
# against a real in-process service
# --------------------------------------------------------------------------


def test_health_ok_and_refusal(capsys, service_url):
    code, out, _ = _run(capsys, "--url", service_url, "health")
    assert code == wm.EXIT_OK
    assert json.loads(out)["ok"] is True

    dead = f"http://127.0.0.1:{_free_port()}"
    code, out, err = _run(capsys, "--url", dead, "health")
    assert code == wm.EXIT_UNREACHABLE
    assert out == ""
    assert wm.REFUSAL.format(url=dead) in err


def test_refusal_matches_skill_contract():
    skill = (ROOT / "skills" / "remove-ai-marks" / "SKILL.md").read_text(encoding="utf-8")
    assert wm.REFUSAL.format(url="$WM") in skill


def test_file_commands_refuse_when_service_down(capsys, tmp_path):
    src = tmp_path / "notes.md"
    src.write_text("hello​\n", encoding="utf-8")
    dead = f"http://127.0.0.1:{_free_port()}"
    for command in ("inspect", "detect", "clean"):
        code, _, err = _run(capsys, "--url", dead, command, str(src))
        assert code == wm.EXIT_UNREACHABLE
        assert "No files or text have been modified" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.md"]


def test_inspect_reports_invisible_characters(capsys, service_url, tmp_path):
    src = tmp_path / "notes.md"
    src.write_text("# T\n\nzero​width\n", encoding="utf-8")
    code, out, _ = _run(capsys, "--url", service_url, "inspect", str(src))
    assert code == wm.EXIT_OK
    assert json.loads(out)["report"]["suspicious_total"] >= 1


def test_clean_writes_default_output_and_never_prints_base64(capsys, service_url, tmp_path):
    src = tmp_path / "it's a é note.md"
    src.write_text("# Title\n\nHello​ world.\n", encoding="utf-8")
    code, out, _ = _run(capsys, "--url", service_url, "clean", str(src))
    assert code == wm.EXIT_OK
    result = json.loads(out)
    dest = tmp_path / "it's a é note.cleaned.md"
    assert result["output"] == str(dest)
    assert "cleaned" not in result
    assert dest.read_text(encoding="utf-8") == "# Title\n\nHello world.\n"
    assert src.read_text(encoding="utf-8") == "# Title\n\nHello​ world.\n"


def test_clean_large_file(capsys, service_url, tmp_path):
    # Far past the ~24 KB where inline base64 overruns a Windows command line.
    src = tmp_path / "big.md"
    src.write_text("Lorem ipsum dolor sit amet.​\n" * 4000, encoding="utf-8")
    code, out, _ = _run(capsys, "--url", service_url, "clean", str(src))
    assert code == wm.EXIT_OK
    dest = Path(json.loads(out)["output"])
    assert "​" not in dest.read_text(encoding="utf-8")
    assert dest.read_text(encoding="utf-8").count("Lorem") == 4000


def test_clean_refuses_to_overwrite(capsys, service_url, tmp_path):
    src = tmp_path / "notes.md"
    src.write_text("a​b\n", encoding="utf-8")
    dest = tmp_path / "notes.cleaned.md"
    dest.write_text("keep me", encoding="utf-8")

    code, _, err = _run(capsys, "--url", service_url, "clean", str(src))
    assert code == wm.EXIT_REJECTED
    assert "--force" in err
    assert dest.read_text(encoding="utf-8") == "keep me"

    code, _, err = _run(capsys, "--url", service_url, "clean", str(src), "-o", str(src), "--force")
    assert code == wm.EXIT_REJECTED
    assert "--in-place" in err
    assert src.read_text(encoding="utf-8") == "a​b\n"

    code, _, _ = _run(capsys, "--url", service_url, "clean", str(src), "--force")
    assert code == wm.EXIT_OK
    assert dest.read_text(encoding="utf-8") == "ab\n"


def test_clean_in_place(capsys, service_url, tmp_path):
    src = tmp_path / "notes.md"
    src.write_text("a​b\n", encoding="utf-8")
    code, out, _ = _run(capsys, "--url", service_url, "clean", str(src), "--in-place")
    assert code == wm.EXIT_OK
    assert json.loads(out)["output"] == str(src)
    assert src.read_text(encoding="utf-8") == "ab\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.md"]  # no temp leftovers


def test_clean_rejected_option_writes_nothing(capsys, service_url, tmp_path):
    src = tmp_path / "doc.md"
    src.write_text("text\n", encoding="utf-8")
    code, out, err = _run(
        capsys, "--url", service_url, "clean", str(src), "--option", "deep_images=bogus"
    )
    assert code == wm.EXIT_REJECTED
    assert out == ""
    assert "400" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.md"]


def test_upload_is_streamed_in_small_writes(capsys, monkeypatch, service_url, tmp_path):
    # A single large loopback send() can stall on some Windows hosts (WinError
    # 10054), so the request body must go out in bounded pieces.
    import http.client

    sizes: list[int] = []
    original_send = http.client.HTTPConnection.send

    def recording_send(self, data):
        sizes.append(len(data))
        return original_send(self, data)

    monkeypatch.setattr(http.client.HTTPConnection, "send", recording_send)
    src = tmp_path / "big.md"
    src.write_text("Some prose here.​\n" * 20000, encoding="utf-8")  # ~360 KB

    code, out, _ = _run(capsys, "--url", service_url, "inspect", str(src))

    assert code == wm.EXIT_OK
    assert json.loads(out)["ok"] is True
    assert sum(sizes) > src.stat().st_size  # the base64 body really went through send()
    assert max(sizes) <= 64 * 1024


def test_missing_input_is_rejected(capsys, service_url, tmp_path):
    code, _, err = _run(capsys, "--url", service_url, "clean", str(tmp_path / "absent.md"))
    assert code == wm.EXIT_REJECTED
    assert "not a file" in err


def test_unauthorized_service_is_not_reported_as_offline(capsys, monkeypatch, service_url):
    monkeypatch.setattr(server, "API_KEY", "right")
    code, _, err = _run(capsys, "--url", service_url, "health")
    assert code == wm.EXIT_REJECTED
    assert "WATERMARKS_SERVER_API_KEY" in err

    monkeypatch.setenv("WATERMARKS_SERVER_API_KEY", "right")
    code, _, _ = _run(capsys, "--url", service_url, "health")
    assert code == wm.EXIT_OK


def test_redirects_are_never_followed(monkeypatch):
    hits = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *args):
            pass

    target, target_url = _serve(Target)

    class Redirector(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"{target_url}/health")
            self.end_headers()

        def log_message(self, *args):
            pass

    redirector, redirector_url = _serve(Redirector)
    monkeypatch.setenv("WATERMARKS_SERVER_API_KEY", "secret")
    try:
        assert wm.health(redirector_url) is None
        assert hits == []
    finally:
        _stop(redirector)
        _stop(target)


# --------------------------------------------------------------------------
# start
# --------------------------------------------------------------------------


def test_start_is_a_noop_when_the_service_answers(service_url):
    result = wm.start_service(service_url, None, "auto", 5)
    assert result["started"] is False


def test_start_refuses_remote_urls():
    with pytest.raises(wm.ClientError) as exc:
        wm.start_service(f"http://192.0.2.1:{_free_port()}", None, "auto", 1)
    assert exc.value.code == wm.EXIT_UNREACHABLE


def test_start_without_checkout(tmp_path):
    url = f"http://127.0.0.1:{_free_port()}"
    with pytest.raises(wm.ClientError, match="cannot find the watermarks-remover checkout"):
        wm.start_service(url, str(tmp_path), "local", 1)


FAKE_SERVER = """
import argparse, json, os
from http.server import BaseHTTPRequestHandler, HTTPServer

p = argparse.ArgumentParser()
p.add_argument("--host")
p.add_argument("--port", type=int)
a = p.parse_args()

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"ok": True, "version": "fake", "cwd": os.getcwd()}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer((a.host, a.port), H).serve_forever()
"""


def _fake_repo(tmp_path: Path, script: str) -> Path:
    repo = tmp_path / "repo"
    (repo / "service" / "scripts").mkdir(parents=True)
    (repo / "service" / "scripts" / "server.py").write_text(script, encoding="utf-8")
    return repo


def _kill(pid: int) -> None:
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM)


def test_start_launches_a_detached_local_service(tmp_path):
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    repo = _fake_repo(tmp_path, FAKE_SERVER)
    result = wm.start_service(url, str(repo), "local", 30)
    try:
        assert result["started"] is True
        assert result["method"] == "local"
        body = wm.health(url)
        assert body is not None
        assert body["version"] == "fake"
        # Started from the repo root, like `make serve`.
        assert Path(body["cwd"]).resolve() == repo.resolve()
    finally:
        _kill(result["pid"])
        deadline = time.monotonic() + 10
        while wm.health(url, timeout=1) and time.monotonic() < deadline:
            time.sleep(0.2)
        Path(result["log"]).unlink(missing_ok=True)


def test_start_reports_a_crashing_service(tmp_path):
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    repo = _fake_repo(
        tmp_path, "import sys\nprint('boom: port taken', file=sys.stderr)\nsys.exit(3)\n"
    )
    try:
        with pytest.raises(wm.ClientError) as exc:
            wm.start_service(url, str(repo), "local", 20)
        assert exc.value.code == wm.EXIT_UNREACHABLE
        assert "boom: port taken" in str(exc.value)
    finally:
        wm._log_path(port).unlink(missing_ok=True)


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(payload, zlib.crc32(ctype)) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def test_clean_binary_file_roundtrip(capsys, service_url, tmp_path):
    # Binary-safe: a PNG with a C2PA marker comes back as a PNG without it.
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b"tEXt", b"Comment\x00c2pa test contentcredentials")
        + _png_chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + _png_chunk(b"IEND", b"")
    )
    src = tmp_path / "shot.png"
    src.write_bytes(png)
    code, out, _ = _run(capsys, "--url", service_url, "clean", str(src))
    assert code == wm.EXIT_OK
    result = json.loads(out)
    cleaned = Path(result["output"]).read_bytes()
    assert result["bytes_out"] == len(cleaned)
    assert cleaned.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"c2pa" not in cleaned
    assert src.read_bytes() == png
