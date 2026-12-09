#!/usr/bin/env python3
"""Client for the watermarks-remover HTTP service. Uses the standard library only.

This file holds no cleaning code. Every inspect, detect, and clean runs
inside the service. The client sends the request, decodes the answer and
writes the output file, because hand-typed curl commands break in several ways:
the file's base64 inline on the command line overruns the Windows limit of
32,767 characters, a file name with a quote breaks the JSON, and the agent
still has to decode and write `cleaned` itself.

    python wm.py health                 # preflight: exit 0 only when /health answers 200
    python wm.py start                  # start a local service if none answers (loopback only)
    python wm.py capabilities
    python wm.py inspect FILE
    python wm.py detect FILE
    python wm.py clean FILE [-o OUT | --in-place] [--force] [--option KEY=VALUE ...]

Settings: WATERMARKS_SERVICE_URL (default http://127.0.0.1:8765),
WATERMARKS_SERVER_API_KEY (bearer token, never sent over plain HTTP to a
remote host), WATERMARKS_REPO (repository checkout used by `start`).

Exit codes: 0 success, 1 the service is unreachable or could not be started
(nothing was modified), 2 the request was refused or invalid (nothing was
modified).

Run it with `python -I`. The script imports only the standard library, so
isolated mode costs nothing and keeps a planted module in the working
directory from being imported.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8765"
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
API_KEY_VARS = ("WATERMARKS_SERVER_API_KEY", "WATERMARKS_SERVICE_API_KEY")
SERVER_SCRIPT = Path("service") / "scripts" / "server.py"

EXIT_OK = 0
EXIT_UNREACHABLE = 1
EXIT_REJECTED = 2

REFUSAL = (
    "The watermarks-remover service is offline or unreachable at {url}. "
    "No files or text have been modified. Start the service with `make serve` "
    "or `docker compose up -d` before retrying."
)

# Windows process-creation flags (subprocess exposes them only on Windows).
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


class ClientError(Exception):
    """A refusal or failure that ends the command with a given exit code."""

    def __init__(self, message: str, code: int = EXIT_REJECTED) -> None:
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------
# connection settings
# --------------------------------------------------------------------------


def service_url(explicit: str | None = None) -> str:
    url = (explicit or os.environ.get("WATERMARKS_SERVICE_URL") or DEFAULT_URL).strip()
    url = url.rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ClientError(f"invalid service URL: {url!r} (expected http:// or https://)")
    return url


def is_loopback(url: str) -> bool:
    return urllib.parse.urlsplit(url).hostname in LOOPBACK_HOSTS


def api_key() -> str:
    for var in API_KEY_VARS:
        value = os.environ.get(var, "").strip()
        if value:
            return value
    return ""


def auth_headers(url: str) -> dict[str, str]:
    key = api_key()
    if not key:
        return {}
    if urllib.parse.urlsplit(url).scheme == "http" and not is_loopback(url):
        raise ClientError(f"Refusing to send API key over plain remote HTTP: {url}")
    return {"Authorization": f"Bearer {key}"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could forward the bearer token to another host: never follow one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise urllib.error.HTTPError(
            req.full_url, code, f"refusing to follow redirect to {newurl}", headers, fp
        )


def _opener(url: str) -> urllib.request.OpenerDirector:
    handlers: list[urllib.request.BaseHandler] = [_NoRedirect()]
    if is_loopback(url):
        # A proxy from HTTP_PROXY would otherwise see local files and the token.
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def request_json(
    url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    """GET (payload None) or POST JSON. Returns (status, body); raises ClientError."""
    headers = {"Accept": "application/json", "User-Agent": "watermarks-remover-skill"}
    headers.update(auth_headers(url))
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        # With an explicit length, http.client streams a file-like body in 8 KiB
        # writes instead of one send(). A single large loopback send() can stall
        # on some Windows hosts until the peer resets the connection (WinError
        # 10054); see server.RESPONSE_WRITE_CHUNK.
        headers["Content-Length"] = str(len(data))
    # The service keeps no state between requests, so one retry after a reset
    # is safe.
    for attempt in (1, 2):
        stream = io.BytesIO(data) if data is not None else None  # fresh per attempt
        req = urllib.request.Request(f"{url}{path}", data=stream, headers=headers)  # noqa: S310
        try:
            with _opener(url).open(req, timeout=timeout) as resp:
                status, raw = resp.status, resp.read()
            break
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read() or b""
            break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(e, ConnectionResetError) or isinstance(reason, ConnectionResetError):
                if attempt == 1:
                    continue
                raise ClientError(
                    f"connection reset by {url}{path}: the service may have refused an "
                    "oversized request (limit WATERMARKS_MAX_INPUT_BYTES, default 256 MiB)",
                    EXIT_UNREACHABLE,
                ) from e
            raise ClientError(f"cannot reach {url}{path}: {reason}", EXIT_UNREACHABLE) from e
    try:
        body = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ClientError(f"{url}{path} answered {status} with a non-JSON body") from e
    if not isinstance(body, dict):
        raise ClientError(f"{url}{path} answered {status} with unexpected JSON")
    return status, body


def health(url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    """The /health body when the service answers 200 with ok=true, else None."""
    auth_headers(url)  # refuse a token over plain remote HTTP before any request
    try:
        status, body = request_json(url, "/health", timeout=timeout)
    except ClientError:
        return None
    if status == 401:
        # Up, but this client lacks the token: starting another service would not help.
        raise ClientError(
            f"{url} requires an API key: set WATERMARKS_SERVER_API_KEY", EXIT_REJECTED
        )
    return body if status == 200 and body.get("ok") is True else None


# --------------------------------------------------------------------------
# starting a local service
# --------------------------------------------------------------------------


def _is_repo(path: Path) -> bool:
    return (path / SERVER_SCRIPT).is_file()


def find_repo(explicit: str | None = None) -> tuple[Path | None, list[str]]:
    """Locate the repository checkout. Returns (repo or None, candidates tried)."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    elif os.environ.get("WATERMARKS_REPO"):
        candidates.append(Path(os.environ["WATERMARKS_REPO"]))
    else:
        # Running from a checkout: <repo>/skills/remove-ai-marks/scripts/wm.py
        parents = Path(__file__).resolve().parents
        if len(parents) > 3:
            candidates.append(parents[3])
        candidates.append(Path.home() / "watermarks-remover")
    tried = []
    for candidate in candidates:
        candidate = candidate.expanduser()
        tried.append(str(candidate))
        if _is_repo(candidate):
            return candidate.resolve(), tried
    return None, tried


def _repo_python(repo: Path) -> str:
    for rel in (Path(".venv") / "Scripts" / "python.exe", Path(".venv") / "bin" / "python"):
        venv_python = repo / rel
        if venv_python.is_file():
            return str(venv_python)
    return sys.executable


def _log_path(port: int) -> Path:
    return Path(tempfile.gettempdir()) / f"watermarks-remover-service-{port}.log"


def _tail(path: Path, lines: int = 15) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _wait_healthy(url: str, seconds: float, proc: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if health(url, timeout=2.0):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.5)
    return bool(health(url, timeout=2.0))


def _docker() -> str | None:
    """Full path of a docker CLI whose daemon answers, else None."""
    docker = shutil.which("docker")
    if docker is None:
        return None
    try:
        probe = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return docker if probe.returncode == 0 and probe.stdout.strip() else None


def _start_docker(docker: str, repo: Path) -> tuple[bool, str]:
    """`docker compose up -d` without building or pulling: fast, or a clean failure."""
    cmd = [
        docker,
        "compose",
        "-f",
        str(repo / "compose.yaml"),
        "up",
        "-d",
        "--no-build",
        "--pull",
        "never",
        "wr-core",
    ]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"docker compose failed: {e}"
    if run.returncode != 0:
        return False, f"docker compose failed: {(run.stderr or run.stdout).strip()[-400:]}"
    return True, "docker compose up -d wr-core"


def _start_local(repo: Path, host: str, port: int) -> tuple[subprocess.Popen, Path, str]:
    python = _repo_python(repo)
    log = _log_path(port)
    cmd = [python, str(repo / SERVER_SCRIPT), "--host", host, "--port", str(port)]
    kwargs: dict[str, Any] = {
        # The repo root, like `make serve`, so config/clean_strategy.json is found.
        "cwd": str(repo),
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    with open(log, "ab") as log_file:
        kwargs["stdout"] = log_file
        kwargs["stderr"] = subprocess.STDOUT
        if os.name == "nt":
            base = _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
            try:
                # Leave the caller's job object so the service outlives this shell.
                flags = base | _CREATE_BREAKAWAY_FROM_JOB
                proc = subprocess.Popen(cmd, creationflags=flags, **kwargs)
            except OSError:
                proc = subprocess.Popen(cmd, creationflags=base, **kwargs)
        else:
            proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    return proc, log, " ".join(cmd)


def start_service(url: str, repo_arg: str | None, method: str, wait: float) -> dict[str, Any]:
    running = health(url)
    if running:
        return {"ok": True, "url": url, "started": False, "version": running.get("version")}
    if not is_loopback(url):
        raise ClientError(
            f"{url} is not a loopback address; start that service on its own host",
            EXIT_UNREACHABLE,
        )
    repo, tried = find_repo(repo_arg)
    if repo is None:
        raise ClientError(
            "cannot find the watermarks-remover checkout (looked in: "
            + ", ".join(tried)
            + "); pass --repo or set WATERMARKS_REPO",
            EXIT_UNREACHABLE,
        )
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host = parsed.hostname or "127.0.0.1"
    notes: list[str] = []

    # compose.yaml publishes wr-core on 127.0.0.1:8765 only.
    docker = _docker() if method in ("auto", "docker") and port == 8765 else None
    if docker is not None:
        started, detail = _start_docker(docker, repo)
        if started:
            if _wait_healthy(url, wait):
                return {
                    "ok": True,
                    "url": url,
                    "started": True,
                    "method": "docker",
                    "repo": str(repo),
                }
            # The container holds the port now: a local server could not bind it.
            raise ClientError(
                f"the docker service started but {url}/health did not answer within "
                f"{wait:g}s; check `docker compose logs wr-core`",
                EXIT_UNREACHABLE,
            )
        notes.append(detail)
    elif method == "docker":
        notes.append("the docker daemon is not running, or the URL's port is not 8765")
    if method == "docker":
        raise ClientError(
            "could not start the service with docker: " + "; ".join(notes), EXIT_UNREACHABLE
        )

    if parsed.scheme != "http" or host == "::1":
        # server.py serves plain HTTP on IPv4 only.
        raise ClientError(
            "a local service needs an http:// URL on 127.0.0.1 or localhost; "
            "fix WATERMARKS_SERVICE_URL",
            EXIT_UNREACHABLE,
        )
    proc, log, cmdline = _start_local(repo, host, port)
    if _wait_healthy(url, wait, proc):
        return {
            "ok": True,
            "url": url,
            "started": True,
            "method": "local",
            "repo": str(repo),
            "pid": proc.pid,
            "log": str(log),
        }
    detail = _tail(log)
    raise ClientError(
        f"started `{cmdline}` but {url}/health did not answer within {wait:g}s"
        + (f"\n--- {log} ---\n{detail}" if detail else ""),
        EXIT_UNREACHABLE,
    )


# --------------------------------------------------------------------------
# file requests
# --------------------------------------------------------------------------


def _read_input(path: Path) -> bytes:
    if not path.is_file():
        raise ClientError(f"not a file: {path}")
    return path.read_bytes()


def _payload(
    path: Path, data: bytes, name: str | None, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "file": base64.b64encode(data).decode("ascii"),
        "name": name or path.name,
    }
    if extra:
        body.update(extra)
    return body


def parse_options(pairs: list[str], options_json: str | None) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if options_json:
        try:
            loaded = json.loads(options_json)
        except json.JSONDecodeError as e:
            raise ClientError(f"--options-json is not valid JSON: {e}") from e
        if not isinstance(loaded, dict):
            raise ClientError("--options-json must be a JSON object")
        options.update(loaded)
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key.strip():
            raise ClientError(f"--option expects KEY=VALUE, got {pair!r}")
        try:
            value: Any = json.loads(raw)  # true / false / numbers / quoted strings
        except json.JSONDecodeError:
            value = raw
        options[key.strip()] = value
    return options


def default_output(path: Path) -> Path:
    """notes.md -> notes.cleaned.md; README -> README.cleaned."""
    return path.with_name(f"{path.stem}.cleaned{path.suffix}") if path.suffix else path.with_name(
        f"{path.name}.cleaned"
    )


def write_atomic(dest: Path, data: bytes, mode_from: Path | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if mode_from is not None:
            shutil.copymode(mode_from, tmp)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check(status: int, body: dict[str, Any], what: str) -> dict[str, Any]:
    if status == 401:
        raise ClientError(f"{what}: unauthorized (set WATERMARKS_SERVER_API_KEY)")
    if status != 200 or body.get("ok") is not True:
        raise ClientError(f"{what} refused ({status}): {body.get('error', body)}")
    return body


def _require_service(url: str) -> None:
    if health(url) is None:
        raise ClientError(REFUSAL.format(url=url), EXIT_UNREACHABLE)


def cmd_file(url: str, args: argparse.Namespace) -> dict[str, Any]:
    path = Path(args.file)
    data = _read_input(path)
    _require_service(url)
    extra = {"detect": True} if getattr(args, "detect", False) else None
    status, body = request_json(
        url, f"/{args.command}", _payload(path, data, args.name, extra), timeout=args.timeout
    )
    return _check(status, body, args.command)


def cmd_clean(url: str, args: argparse.Namespace) -> dict[str, Any]:
    src = Path(args.file)
    if args.in_place and args.output:
        raise ClientError("use either --in-place or -o, not both")
    dest = src if args.in_place else Path(args.output) if args.output else default_output(src)
    if not args.in_place and dest.exists() and not args.force:
        raise ClientError(f"{dest} already exists; pass --force to overwrite it")
    if not args.in_place and src.exists() and dest.resolve() == src.resolve():
        raise ClientError("the output is the input file; pass --in-place to overwrite it")
    options = parse_options(args.option, args.options_json)
    data = _read_input(src)
    _require_service(url)
    extra = {"options": options} if options else None
    status, body = request_json(
        url, "/clean", _payload(src, data, args.name, extra), timeout=args.timeout
    )
    body = _check(status, body, "clean")
    try:
        cleaned = base64.b64decode(body["cleaned"], validate=True)
    except (KeyError, TypeError, ValueError) as e:
        raise ClientError("clean answered without a valid base64 'cleaned' field") from e
    write_atomic(dest, cleaned, mode_from=src if args.in_place else None)
    return {
        "ok": True,
        "kind": body.get("kind"),
        "input": str(src),
        "output": str(dest),
        "bytes_in": len(data),
        "bytes_out": len(cleaned),
        "report": body.get("report"),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wm.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--url", help=f"service URL (default: WATERMARKS_SERVICE_URL or {DEFAULT_URL})")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="preflight: exit 0 only when the service is up")
    start = sub.add_parser("start", help="start a local service if none answers")
    start.add_argument("--repo", help="repository checkout (default: WATERMARKS_REPO, guesses)")
    start.add_argument(
        "--method",
        choices=("auto", "docker", "local"),
        default="auto",
        help="auto: docker when its daemon runs and the image is present, else local Python",
    )
    start.add_argument("--wait", type=float, default=45.0, help="seconds to wait for /health")
    sub.add_parser("capabilities", help="optional tools and backends present server-side")

    file_commands = (
        ("inspect", "report marks without changing anything"),
        ("detect", "run watermark detectors"),
    )
    for name, help_text in file_commands:
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("file")
        cmd.add_argument("--name", help="name sent to the service (default: the file's name)")
        cmd.add_argument("--timeout", type=float, default=900.0)
        if name == "inspect":
            cmd.add_argument("--detect", action="store_true", help="also run detectors")

    clean = sub.add_parser("clean", help="clean a file and write the result")
    clean.add_argument("file")
    clean.add_argument("-o", "--output", help="output path (default: NAME.cleaned.EXT)")
    clean.add_argument("--in-place", action="store_true", help="overwrite the input file")
    clean.add_argument("--force", action="store_true", help="overwrite an existing output file")
    clean.add_argument("--name", help="name sent to the service (default: the file's name)")
    clean.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a /clean option; VALUE is parsed as JSON when it can be (true, 0.8, ...)",
    )
    clean.add_argument("--options-json", help="all /clean options as one JSON object")
    clean.add_argument("--timeout", type=float, default=900.0)
    return p


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        url = service_url(args.url)
        if args.command == "health":
            body = health(url)
            if body is None:
                raise ClientError(REFUSAL.format(url=url), EXIT_UNREACHABLE)
            _emit({"ok": True, "url": url, "version": body.get("version")})
        elif args.command == "start":
            _emit(start_service(url, args.repo, args.method, args.wait))
        elif args.command == "capabilities":
            _require_service(url)
            status, body = request_json(url, "/capabilities", timeout=120.0)
            _emit(_check(status, body, "capabilities"))
        elif args.command == "clean":
            _emit(cmd_clean(url, args))
        else:
            _emit(cmd_file(url, args))
    except ClientError as e:
        print(str(e), file=sys.stderr)
        return e.code
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
