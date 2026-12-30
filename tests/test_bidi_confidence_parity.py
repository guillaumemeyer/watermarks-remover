"""Bidi marks kept by default cleaning must not fail pre-commit checks.

``clean_text()`` keeps directional marks/isolates and paired LRE/RLE...PDF
embeddings by default, while ``inspect_text()`` still reports them. Those
preserved hits must be rated ``informational`` across both plain text and
container formats (matching the Layer A space parity rule), while overrides
(U+202D/U+202E) and unpaired embedding controls stay ``probable``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from audit_lib import is_actionable, scan_file
from common import classify_finding_confidence
from text_unicode import clean_text, inspect_text


def _run_check_staged(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "check_staged.py"), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("rlm", "\u05e9\u05dc\u05d5\u05dd (abc)\u200f\n"),
        ("lrm", "Price: 123\u200e EUR\n"),
        ("alm", "\u0627\u0644\u0633\u0639\u0631 \u061c123\n"),
        ("isolate", "\u0627\u0644\u0633\u0639\u0631 \u2066123 USD\u2069\u200f\n"),
        ("paired_rle", "English \u202b\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u202c end\n"),
        ("paired_lre", "Text \u202a123\u202c end\n"),
    ],
)
@pytest.mark.parametrize("ext", [".txt", ".md"])
def test_preserved_bidi_is_reported_as_informational_and_passes_check_staged(
    tmp_path: Path, name: str, content: str, ext: str
) -> None:
    report = inspect_text(content).to_dict()
    assert any(h["kind"] == "bidi" for h in report["hits"])
    assert all(h["confidence"] == "informational" for h in report["hits"] if h["kind"] == "bidi")
    assert clean_text(content)[0] == content

    target = tmp_path / f"{name}{ext}"
    target.write_text(content, encoding="utf-8")
    item = scan_file(target)
    assert not is_actionable(item), item
    proc = _run_check_staged(target)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("rlo", "ab\u202eef\n"),
        ("lro", "ab\u202def\n"),
        ("override_with_pdf", "abc\u202edef\u202c\n"),
        ("unpaired_rle", "abc\u202bdef\n"),
        ("unpaired_pdf", "abc\u202cdef\n"),
        (
            "mixed_paired_and_unpaired_rle",
            "ok \u202b\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u202c bad \u202btext\n",
        ),
    ],
)
@pytest.mark.parametrize("ext", [".txt", ".md"])
def test_stripped_bidi_stays_probable_and_actionable(
    tmp_path: Path, name: str, content: str, ext: str
) -> None:
    assert clean_text(content)[0] != content
    target = tmp_path / f"{name}{ext}"
    target.write_text(content, encoding="utf-8")
    item = scan_file(target)
    assert is_actionable(item), item
    proc = _run_check_staged(target)
    assert proc.returncode == 1


def test_classify_finding_confidence_for_bidi_variants() -> None:
    assert (
        classify_finding_confidence(
            "layer-a: U+200F U+200F RIGHT-TO-LEFT MARK (Cf) x1 (bidi, preserved)"
        )
        == "informational"
    )
    assert (
        classify_finding_confidence("layer-a: U+202E U+202E RIGHT-TO-LEFT OVERRIDE (Cf) x1 (bidi)")
        == "probable"
    )
