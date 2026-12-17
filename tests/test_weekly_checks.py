"""Scheduled blind-spot checks for the published images and plugin manifest.

`ci.yml` runs on every PR but never builds the Dockerfiles or runs the Claude
plugin CLI, so a broken Dockerfile pin or manifest only shows up at release
time. `weekly-checks.yml` closes that gap on a weekly schedule.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "weekly-checks.yml"


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def test_workflow_has_schedule_and_dispatch():
    text = _text()
    assert re.search(r"^\s*schedule:\s*$", text, re.M)
    assert re.search(r"^\s*-\s+cron:\s*['\"]", text, re.M)
    assert re.search(r"^\s*workflow_dispatch:\s*$", text, re.M)


def test_workflow_has_read_only_permissions():
    assert re.search(r"^permissions:\s*\n\s+contents:\s*read\s*$", _text(), re.M)


def test_every_action_is_pinned_to_a_full_sha():
    uses = re.findall(r"uses:\s*([^\s#]+)", _text())
    assert uses
    for ref in uses:
        assert re.search(r"@[0-9a-f]{40}$", ref), f"unpinned action: {ref}"


def test_workflow_covers_published_images_plugin_and_core_health():
    text = _text()
    for command in (
        "make smoke",
        "make plugin-validate",
        "make docker-core-build",
        "make docker-core-help",
        "make docker-markllm-build",
        "make docker-markllm-help",
        "make docker-markdiffusion-build",
        "make docker-markdiffusion-help",
        "docker compose --profile harness --profile heavy config -q",
        "/health",
    ):
        assert command in text, command


def test_workflow_never_builds_local_only_images():
    text = _text()
    assert "docker-ctrlregen-build" not in text
    assert "docker-synthid-build" not in text


def test_workflow_pins_installer_inputs():
    text = _text()
    assert "pip install" not in text
    npm_lines = [line for line in text.splitlines() if "npm install" in line]
    assert len(npm_lines) == 1
    line = npm_lines[0]
    assert "--ignore-scripts" in line
    assert re.search(r"@anthropic-ai/claude-code@\d+\.\d+\.\d+", line)
    assert 'node "$(npm root -g)/@anthropic-ai/claude-code/install.cjs"' in text
