"""Safety-contract tests for the service-backed remove-ai-marks skill."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "remove-ai-marks" / "SKILL.md"


def _content() -> str:
    return " ".join(SKILL.read_text(encoding="utf-8").split())


def test_remote_file_transfer_requires_explicit_destination_specific_consent():
    content = _content()

    assert "complete file bytes" in content
    assert "`/inspect`, `/detect`, and `/clean`" in content
    assert "explicit authorization for that transfer to that destination" in content
    assert "Authorization to inspect metadata or remove metadata is not" in content
    assert "do not call `/inspect`, `/detect`, or `/clean`" in content


def test_remote_transfer_security_controls_do_not_substitute_for_consent():
    content = _content()

    assert "Use HTTPS for remote destinations" in content
    assert "HTTPS protects data in transit; it does" in content
    assert "Do not follow redirects" in content
    assert "Health and capabilities checks may be used" in content
    assert "They do not authorize a subsequent" in content


def test_loopback_and_uncertain_destinations_are_distinguished():
    content = _content()

    assert "localhost" in content
    assert "127.0.0.1" in content
    assert "[::1]" in content
    assert "must be treated as remote or unverified" in content
    assert "complete file" in content and "local service" in content
