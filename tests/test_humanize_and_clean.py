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


def test_editorial_file_edits_preflight_effective_post_tool_use_hook():
    content = " ".join(_read().split())

    assert "inspect active hooks with the `/hooks` menu" in content
    assert "inspect the watermarks-remover plugin options through `/plugin` management" in content
    assert "matching hook is in `clean` mode" in content
    assert "do not write to that path" in content
    assert "switch the plugin `hook_mode` to `check`" in content
    assert "post-write notification as consent" in content


def test_exif_only_jpeg_request_cannot_use_broader_cleaner():
    content = " ".join(_read().split())
    limitations = " ".join(_read("references/provenance-limitations.md").split())
    examples = " ".join(_read("references/workflow-examples.md").split())

    for text in (content, limitations, examples):
        assert "EXIF-only" in text
        assert "do not use" in text.lower() or "do not call" in text.lower()
        assert "unrelated JPEG metadata" in text or "unrelated JPEG application segments" in text
    assert "explicit consent" in content
    assert "keep_non_ai_metadata" in content

def test_remote_service_transfer_requires_separate_authorization():
    content = " ".join(_read().split())

    assert "complete file bytes and filename" in content
    assert "explicit authorization for that transfer" in content
    assert "HTTPS protects transport but does not replace authorization" in content
    assert "health checks, API-key authentication" in content


def test_hook_preflight_covers_new_output_paths_before_writing():
    content = " ".join(_read().split())

    assert "newly created cleaned output or derivative" in content
    assert "checking the source path does not check the output path" in content
    assert "do not write to that path" in content
