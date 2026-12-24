"""Ensure HTTP servers reject --api-key on argv and remain env-only."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "service" / "scripts"


@pytest.mark.parametrize(
    ("script_name", "module_name", "env_var"),
    [
        ("server.py", "server", "WATERMARKS_SERVER_API_KEY"),
        ("synthid_score_server.py", "synthid_score_server", "WATERMARKS_SYNTHID_SCORER_API_KEY"),
        ("synthid_text_server.py", "synthid_text_server", "WATERMARKS_SYNTHID_TEXT_API_KEY"),
    ],
)
def test_servers_reject_api_key_argv_and_read_env(
    script_name: str, module_name: str, env_var: str
) -> None:
    env = dict(os.environ)
    env[env_var] = "env-secret-token"

    import_check = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys, {module_name}; sys.exit(0 if {module_name}.API_KEY == 'env-secret-token' else 1)",
        ],
        cwd=SCRIPTS_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_check.returncode == 0, import_check.stderr

    for cli_args in (
        ["--api-key", "argv-secret"],
        ["--api-key=argv-secret"],
        ["--api-k", "argv-secret"],
        ["--api-k=argv-secret"],
        ["--a", "argv-secret"],
        ["--a=argv-secret"],
        ["--", "--api-key", "argv-secret"],
        ["--", "--api-key=argv-secret"],
    ):
        cli_check = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / script_name), *cli_args],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert cli_check.returncode == 2
        assert "--api-key has been removed" in cli_check.stderr
        assert env_var in cli_check.stderr
        assert "argv-secret" not in cli_check.stderr
