"""Tests for the humanize-and-clean skill's scope and safety language."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "humanize-and-clean"


def _read(relative: str = "SKILL.md") -> str:
    return (SKILL / relative).read_text(encoding="utf-8")


def test_skill_frontmatter_matches_directory_and_agent_skills_limits():
    content = _read()
    frontmatter = content.split("---", 2)[1]
    fields = {
        line.split(":", 1)[0].strip()
        for line in frontmatter.splitlines()
        if line and not line.startswith((" ", "\t")) and ":" in line
    }

    assert fields == {"name", "description"}
    assert "name: humanize-and-clean" in frontmatter
    description = frontmatter.split("description:", 1)[1]
    assert 0 < len(description.strip()) <= 1024


def test_skill_preserves_meaning_and_does_not_promise_detector_evasion():
    content = " ".join(_read().split())

    assert "Preserve the source's claims, facts" in content
    assert "Do not promise detector evasion" in content
    assert "cannot establish human authorship" in content


def test_metadata_removal_requires_consent_and_preserves_original_by_default():
    content = " ".join(_read().split())

    assert "informed consent" in content
    assert "Preserve the original" in content
    assert "separate cleaned copy" in content


def test_skill_describes_sibling_skills_without_claiming_automatic_invocation():
    content = _read()

    assert "does not programmatically invoke" in content
    assert "clean-user-facing-text" in content
    assert "remove-ai-marks" in content
