#!/usr/bin/env python3
"""Inspect or clean a file an agent just wrote, driven by a PostToolUse hook.

A skill only ever *asks* a model to clean its output, and the model decides
whether to comply. A hook is executed by the harness, so it runs on every
matching tool call whether or not the model cooperates. That makes this the
deterministic half of the workflow — but only for files on disk: no hook can
rewrite the assistant's chat message before the user sees it (Claude Code's
Stop hook receives `last_assistant_message` read-only).

Reads a hook payload on stdin (Claude Code PostToolUse shape):

    {"tool_name": "Write", "tool_input": {"file_path": "..."}, "cwd": "..."}

Modes:
  check  report provenance marks, leave the file alone (default)
  clean  strip them in place, then report what changed

Exit codes follow the PostToolUse contract: 0 = nothing to say, 2 = stderr is
shown to the model. It never blocks a tool call, because PostToolUse fires
after the tool has already run.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_lib import is_actionable, scan_file
from common import MAX_INPUT_BYTES, eprint, subprocess_creationflags
from text_unicode import describe_zwsp_joins

CLEAN_FILE_PY = Path(__file__).resolve().parent / "clean_file.py"

# Tools whose payload names a single file the agent just wrote. The hook
# matcher should filter these too; this is the defensive second check.
FILE_WRITING_TOOLS = frozenset({"Write", "Edit", "MultiEdit", "NotebookEdit", "Update"})

MODES = ("check", "clean")
DEFAULT_MODE = "check"

EXIT_QUIET = 0
EXIT_SHOW_MODEL = 2  # PostToolUse: stderr is surfaced to the model
EXIT_HOOK_ERROR = 1  # non-blocking "hook error" notice


def resolve_mode(requested: str | None) -> str:
    """CLI flag first, then the plugin option, then the env var, then check.

    The mode deliberately does *not* travel through ``${user_config.hook_mode}``
    in hooks.json. Claude Code 2.1.235 refuses to run a hook whose command
    references an option the user has never opened /plugin manage to set --
    "Plugin option \"hook_mode\" isn't set" -- and a declared `default` does
    not satisfy it. Substituting it would mean the hook silently never runs for
    anyone who installed the plugin and changed nothing, which is the worst
    possible default for a deterministic guard. Claude Code exports a set
    option as CLAUDE_PLUGIN_OPTION_<KEY>, so read that instead: unset simply
    falls through to the default.
    """
    for candidate in (
        requested,
        os.environ.get("CLAUDE_PLUGIN_OPTION_HOOK_MODE"),
        os.environ.get("WATERMARKS_HOOK_MODE"),
    ):
        value = (candidate or "").strip().lower()
        if not value:
            continue
        if value in MODES:
            return value
        eprint(f"watermarks-remover: unknown hook mode {value!r}; using {DEFAULT_MODE}")
        return DEFAULT_MODE
    return DEFAULT_MODE


def target_path(payload: dict) -> Path | None:
    """The file the tool call wrote, or None when the payload names no file."""
    if payload.get("tool_name") not in FILE_WRITING_TOOLS:
        return None

    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    raw = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not isinstance(raw, str) or not raw.strip():
        return None

    path = Path(raw).expanduser()
    if not path.is_absolute():
        # Hook payloads may carry a project-relative path; cwd is the session's.
        path = Path(payload.get("cwd") or Path.cwd()) / path
    return path


def _split_patterns(values: list[str]) -> list[str]:
    """Flatten comma- and newline-separated globs into a clean list."""
    patterns: list[str] = []
    for value in values:
        for item in (value or "").replace("\n", ",").split(","):
            pattern = item.strip()
            if pattern:
                patterns.append(pattern)
    return patterns


def resolve_excludes(requested: list[str] | None = None) -> list[str]:
    """CLI flags first, then the plugin option, then the env var.

    Each source is a comma- or newline-separated list of glob patterns, and the
    first source carrying any pattern wins — so `--exclude` overrides an
    inherited environment value exactly as `--mode` does. Like the mode, the
    list is never interpolated into hooks.json: Claude Code exports a set plugin
    option as CLAUDE_PLUGIN_OPTION_<KEY>, and an unset one simply falls through
    to the environment variable and then to no excludes.
    """
    for values in (
        requested or [],
        [os.environ.get("CLAUDE_PLUGIN_OPTION_HOOK_EXCLUDE") or ""],
        [os.environ.get("WATERMARKS_HOOK_EXCLUDE") or ""],
    ):
        patterns = _split_patterns(values)
        if patterns:
            return patterns
    return []


def is_excluded(path: Path, patterns: list[str], cwd: Path | None = None) -> bool:
    """True when *path* matches any glob in *patterns*.

    Both the native and POSIX spellings are compared, so the same pattern works
    whether the user wrote it with `~`, forward slashes, or Windows separators.
    A pattern whose `~user` prefix cannot be resolved is skipped instead of
    aborting the whole list, and the backslash spelling is tried as a second
    interpretation without rewriting the native one. When *cwd* is given, the
    path is also compared in its session-relative form, so `docs/internal/*`
    excludes a file written there without the user repeating the absolute path.
    """
    if not patterns:
        return False
    targets = {str(path), path.as_posix()}
    if cwd is not None:
        for base in {cwd, Path(os.path.realpath(cwd))}:
            try:
                relative = path.relative_to(base)
            except ValueError:
                continue
            targets.add(str(relative))
            targets.add(relative.as_posix())

    for raw in patterns:
        spellings = [raw]
        alternate = raw.replace("\\", "/")
        if alternate != raw:
            spellings.append(alternate)
        for spelling in spellings:
            try:
                expanded = Path(spelling).expanduser()
            except RuntimeError:
                # Unresolvable `~user`: no real path can match this spelling.
                continue
            for candidate in {str(expanded), expanded.as_posix()}:
                if any(fnmatch.fnmatch(target, candidate) for target in targets):
                    return True
    return False


def _emit(system_message: str, additional_context: str | None = None) -> None:
    """Print the PostToolUse JSON the harness reads from stdout."""
    specific = {"hookEventName": "PostToolUse"}
    if additional_context:
        # Claude Code reads additionalContext only from inside hookSpecificOutput.
        specific["additionalContext"] = additional_context
    print(json.dumps({"systemMessage": system_message, "hookSpecificOutput": specific}))


def run_check(path: Path) -> int:
    # scan_file/is_actionable are audit_dir.py's own per-file logic, so this
    # hook, the pre-commit gate, and the CI SARIF export agree on what counts.
    item = scan_file(path)
    if item.get("status") == "service_unavailable" or item.get("error") == "service_unavailable":
        detail = item.get("detail") or "service unavailable"
        _emit(f"watermarks-remover: {path.name}: service_unavailable ({detail})")
        eprint(f"watermarks-remover: {path}: service_unavailable ({detail})")
        return EXIT_HOOK_ERROR

    if item.get("kind") == "unknown" or not is_actionable(item):
        return EXIT_QUIET

    findings = list(item.get("findings", []))
    if item.get("has_c2pa"):
        findings.append("C2PA manifest present")
    if item.get("has_ai_metadata"):
        findings.append("AI-generator metadata present")

    detail = "; ".join(findings) or "provenance marks detected"
    _emit(f"watermarks-remover: {path.name} carries provenance marks ({detail})")
    eprint(f"watermarks-remover: {path} carries AI/C2PA provenance marks:")
    for finding in findings:
        eprint(f"  - {finding}")
    cmd = "python" if sys.platform == "win32" else "python3"
    if sys.platform == "win32":
        # cmd.exe tokenizes on whitespace, so a path with spaces must be quoted.
        command = f'{cmd} "{CLEAN_FILE_PY}" "{path}" --in-place'
    else:
        command = f"{cmd} {shlex.quote(str(CLEAN_FILE_PY))} {shlex.quote(str(path))} --in-place"
    eprint(
        f"Strip them with `{command}`, or set WATERMARKS_HOOK_MODE=clean to have this hook do it."
    )
    return EXIT_SHOW_MODEL


def _clean_target(path: Path) -> Path:
    """Return the regular file to rewrite, following a symlink if there is one.

    ``os.replace`` swaps the directory entry it is handed, so replacing a
    symlink would leave the file the editor actually wrote untouched and turn
    the link into a regular file. The tool call already followed the link when
    it wrote, so clean its target and keep the link where it is.
    """
    if not path.is_symlink():
        return path
    try:
        target = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise OSError(f"refusing to clean symlink {path}: cannot resolve its target") from exc
    if not target.is_file():
        raise OSError(f"refusing to clean symlink {path}: {target} is not a regular file")
    return target


def run_clean(path: Path) -> int:
    try:
        target = _clean_target(path)
    except OSError as exc:
        eprint(f"watermarks-remover: {exc}")
        return EXIT_HOOK_ERROR

    # Clean to a sibling temp file and swap only on a real difference: this
    # hook fires on every write, and rewriting identical bytes would churn
    # mtimes and retrigger file watchers on files that were already clean.
    # The temp file lives beside the target, not the link, so the rename stays
    # on one filesystem and the link survives.
    handle, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        proc = subprocess.run(
            [sys.executable, str(CLEAN_FILE_PY), str(target), "-o", str(temp_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess_creationflags,
        )
        if proc.returncode == 2:
            # Unrecognized format or oversized input; clean_file.py explained
            # why on stderr. Not this hook's problem — stay quiet.
            return EXIT_QUIET

        # clean_file.py returns 1 for two different things: a genuine failure,
        # and a successful clean that left residual signals (a degraded PDF, an
        # image whose C2PA scan still trips). They are told apart by whether it
        # printed its JSON report, so parse first and judge on that — treating
        # every exit 1 as failure threw away real cleans.
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError:
            result = None
        if not isinstance(result, dict) or proc.returncode not in (0, 1):
            detail = proc.stderr.strip() or "clean produced no usable report"
            eprint(f"watermarks-remover: {path}: {detail}")
            return EXIT_HOOK_ERROR

        if (
            result.get("status") == "service_unavailable"
            or result.get("error") == "service_unavailable"
        ):
            detail = result.get("detail") or "service unavailable"
            _emit(f"watermarks-remover: {path.name}: service_unavailable ({detail})")
            eprint(f"watermarks-remover: {path}: service_unavailable ({detail})")
            return EXIT_HOOK_ERROR

        residual = result.get("still_has_c2pa") or result.get("still_has_ai_metadata")
        if temp_path.read_bytes() == target.read_bytes():  # NOSONAR
            if residual:
                findings = result.get("post_findings") or []
                detail = "; ".join(str(finding) for finding in findings) or _describe(result)
                _emit(
                    f"watermarks-remover: {path.name} was left unchanged; "
                    f"cleanup left residual or inconclusive signals ({detail})",
                    additional_context=(
                        f"The watermarks-remover hook could not confirm that {path} is clean. "
                        f"The file was left unchanged ({detail})."
                    ),
                )
            return EXIT_QUIET

        # mkstemp creates the temp file 0600; without this the swap would strip
        # the original's permissions, silently de-executabling a script.
        # S8707: this path is the hook's contract — it is the file the tool
        # just wrote, and following it is the point of the fix — so a
        # "traversal" here is the intended target, not an escape.
        shutil.copymode(target, temp_path)  # NOSONAR
        os.replace(temp_path, target)  # NOSONAR
    finally:
        temp_path.unlink(missing_ok=True)

    summary = _describe(result)
    if residual:
        summary += "; residual provenance signals may remain"
    _emit(
        f"watermarks-remover: cleaned {path.name} in place ({summary})",
        additional_context=(
            f"The watermarks-remover hook stripped provenance marks from {path} "
            f"after the write ({summary}). The file on disk no longer matches "
            "what was written; re-read it before editing again."
        ),
    )
    return EXIT_QUIET


def _describe(result: dict) -> str:
    stats = result.get("stats")
    if isinstance(stats, dict):
        removed = stats.get("removed_count") or 0
        replaced = stats.get("replaced_count") or 0
        parts = []
        if removed:
            parts.append(f"{removed} character(s) removed")
        if replaced:
            parts.append(f"{replaced} replaced")
        joins = describe_zwsp_joins(stats)
        if joins:
            parts.append(joins)
        if parts:
            return ", ".join(parts)
    actions = result.get("actions")
    if isinstance(actions, list) and actions:
        return "; ".join(str(action) for action in actions)
    return "metadata stripped"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        default=None,
        help=(
            "check (report only, default) or clean (strip in place). Falls back to "
            "CLAUDE_PLUGIN_OPTION_HOOK_MODE, then WATERMARKS_HOOK_MODE, then check."
        ),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help=(
            "Glob pattern(s) of paths this hook must ignore; repeat the flag for "
            "several patterns. Comma-separated lists also work. Overrides "
            "CLAUDE_PLUGIN_OPTION_HOOK_EXCLUDE and WATERMARKS_HOOK_EXCLUDE, which "
            "are comma- or newline-separated."
        ),
    )
    args = parser.parse_args(argv)

    raw = sys.stdin.read()
    if not raw.strip():
        return EXIT_QUIET
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        eprint("watermarks-remover: hook payload was not valid JSON")
        return EXIT_HOOK_ERROR
    if not isinstance(payload, dict):
        eprint("watermarks-remover: hook payload was not a JSON object")
        return EXIT_HOOK_ERROR

    path = target_path(payload)
    if path is None:
        return EXIT_QUIET
    cwd_raw = payload.get("cwd")
    # Same fallback target_path uses, so relative patterns resolve against the
    # directory the payload was written from.
    cwd = Path(cwd_raw).expanduser() if isinstance(cwd_raw, str) and cwd_raw.strip() else Path.cwd()
    if is_excluded(path, resolve_excludes(args.exclude), cwd=cwd):
        return EXIT_QUIET
    if not path.is_file():
        return EXIT_QUIET
    if path.stat().st_size > MAX_INPUT_BYTES:
        return EXIT_QUIET

    mode = resolve_mode(args.mode)
    try:
        return run_clean(path) if mode == "clean" else run_check(path)
    except OSError as error:
        # A hook must never take the session down with it.
        eprint(f"watermarks-remover: hook failed on {path}: {error}")
        return EXIT_HOOK_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
