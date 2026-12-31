"""Ensure the wr-core Docker setup can run Layer B rewrites (issue #524).

``wr-core`` serves ``POST /clean`` for text files. Without forwarding
``WATERMARKS_REWRITE_*`` in ``compose.yaml`` and shipping a ``transformers``-free
default strategy at ``/app/config/clean_strategy.json`` in ``service/Dockerfile``,
text requests fail with HTTP 400 even when ``.env`` configures a rewrite backend.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from rewrite_text import parse_strategy

COMPOSE = ROOT / "compose.yaml"
DOCKERFILE = ROOT / "service" / "Dockerfile"

REWRITE_ENV_VARS = (
    "WATERMARKS_REWRITE_BACKEND",
    "WATERMARKS_REWRITE_MODEL",
    "WATERMARKS_REWRITE_BASE_URL",
    "WATERMARKS_REWRITE_API_KEY",
    "WATERMARKS_REWRITE_ALLOW_REMOTE",
    "WATERMARKS_REWRITE_REASONING_EFFORT",
)


def _service_block(compose_text: str, service: str) -> str:
    m = re.search(
        rf"^  {re.escape(service)}:\n(.*?)(?=^  \S|\Z)",
        compose_text,
        re.M | re.S,
    )
    assert m, f"service {service!r} not found in compose.yaml"
    return m.group(1)


def _environment_mapping(service_block: str) -> dict[str, str]:
    m = re.search(r"^    environment:\n((?:      .*\n|\s*#.*\n)*)", service_block, re.M)
    assert m, "environment block not found"
    entries: dict[str, str] = {}
    for key, raw_val in re.findall(r"^      ([A-Z0-9_]+):[ \t]*(.*)$", m.group(1), re.M):
        entries[key] = raw_val.split("#", 1)[0].strip()
    return entries


def test_wr_core_forwards_rewrite_env_vars():
    block = _service_block(COMPOSE.read_text(encoding="utf-8"), "wr-core")
    env = _environment_mapping(block)
    mismatched = {var: env.get(var) for var in REWRITE_ENV_VARS if env.get(var) != f"${{{var}:-}}"}
    assert not mismatched, f"compose.yaml wr-core rewrite env var mismatch: {mismatched}"


def test_core_dockerfile_ships_transformers_free_default_strategy():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    m = re.search(
        r"printf\s+'([^']+)'\s*>\s*/app/config/clean_strategy\.json",
        dockerfile,
    )
    assert m, "service/Dockerfile must create /app/config/clean_strategy.json"
    data = json.loads(m.group(1).replace(r"\n", ""))
    strategy = data.get("default_strategy")
    assert isinstance(strategy, str) and strategy
    steps = parse_strategy(strategy)
    tactics = {tactic for tactic, _ in steps}
    assert "mlm" not in tactics, "wr-core image does not install transformers for mlm"
    assert "humanize" not in tactics, "default strategy must not include humanize"
    assert "chmod -R a+rX /app/config" in dockerfile
