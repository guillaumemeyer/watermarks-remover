"""A leading UTF-8 BOM is an encoding signature, not a Layer A carrier (#442).

PowerShell 5.1 reads a ``.ps1`` without a BOM as the ANSI code page, Excel needs
one on a ``.csv``, and some ``.cmd``/``.resx`` toolchains require one. Reporting
it as ``layer-a [zwj_family] U+FEFF`` made the PostToolUse hook exit 2 and point
the user at ``clean_file.py --in-place``, which then stripped the signature and
broke the file.

The contract pinned here: a BOM at offset 0 is not content. It is not reported,
and a clean writes it back. A U+FEFF anywhere after offset 0 still is content.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from audit_lib import is_actionable, scan_file
from common import UTF8_BOM, split_utf8_bom
from container_meta import clean_container, inspect_container

BOM = UTF8_BOM
ZWSP = "\u200b"


def _write(path: Path, body: str, *, bom: bool) -> Path:
    data = body.encode("utf-8")
    path.write_bytes((BOM if bom else b"") + data)
    return path


# --------------------------------------------------------------------------
# the helper itself
# --------------------------------------------------------------------------


def test_split_returns_the_signature_and_the_body():
    assert split_utf8_bom(BOM + b"hi") == (BOM, b"hi")


def test_split_leaves_a_file_without_one_alone():
    assert split_utf8_bom(b"hi") == (b"", b"hi")


def test_split_does_not_touch_an_empty_file():
    assert split_utf8_bom(b"") == (b"", b"")


def test_a_bom_after_offset_zero_is_not_a_signature():
    body = ("x" + "\ufeff" + "y").encode("utf-8")
    assert split_utf8_bom(body) == (b"", body)


# --------------------------------------------------------------------------
# scan: the false positive the report is about
# --------------------------------------------------------------------------


def test_a_powershell_script_with_a_bom_is_clean(tmp_path: Path):
    path = _write(tmp_path / "bom.ps1", 'Write-Host "Größe"\n', bom=True)
    item = scan_file(path)
    assert item["findings"] == []
    assert item["suspicious_total"] == 0
    assert not is_actionable(item)


def test_a_markdown_file_with_a_bom_is_clean(tmp_path: Path):
    path = _write(tmp_path / "bom.md", "# Title\n", bom=True)
    item = scan_file(path)
    assert item["findings"] == []
    assert not is_actionable(item)


# --------------------------------------------------------------------------
# stylometry spans: the report indexes the file, not the stripped body
# --------------------------------------------------------------------------

DELVE_BODY = "# Notes\n\nWe delve into the result.\n"


def _first_delve_span(item: dict) -> list[int]:
    markers = item["stylometry"]["matched_markers"]
    return next(m["spans"][0] for m in markers if m["phrase"] == "delve into")


def test_text_stylometry_spans_stay_file_relative_with_a_bom(tmp_path: Path):
    body = "Note: we delve into the result.\n"
    path = _write(tmp_path / "bom.txt", body, bom=True)
    item = scan_file(path, check_stylometry=True)
    start = body.find("delve into") + 1
    assert _first_delve_span(item) == [start, start + len("delve into")]


def test_container_stylometry_spans_stay_file_relative_with_a_bom(tmp_path: Path):
    path = _write(tmp_path / "bom.md", DELVE_BODY, bom=True)
    item = scan_file(path, check_stylometry=True)
    start = DELVE_BODY.find("delve into") + 1
    assert _first_delve_span(item) == [start, start + len("delve into")]


def test_stylometry_spans_are_untouched_without_a_bom(tmp_path: Path):
    path = _write(tmp_path / "plain.txt", "Note: we delve into the result.\n", bom=False)
    item = scan_file(path, check_stylometry=True)
    start = "Note: we delve into the result.\n".find("delve into")
    assert _first_delve_span(item) == [start, start + len("delve into")]


def test_a_bom_inside_the_body_is_still_reported(tmp_path: Path):
    # The report's third case: the signature is exempt, the embedded one is not.
    path = _write(tmp_path / "bom_inner.ps1", "Write-Host " + "\ufeff" + "b\n", bom=True)
    item = scan_file(path)
    assert is_actionable(item)
    assert item["suspicious_total"] == 1
    assert any("U+FEFF" in f for f in item["findings"])


def test_the_same_files_without_a_bom_are_unaffected(tmp_path: Path):
    path = _write(tmp_path / "plain.ps1", "Write-Host hi\n", bom=False)
    item = scan_file(path)
    assert item["findings"] == []
    assert not is_actionable(item)


# --------------------------------------------------------------------------
# container inspect: markdown/html/latex go through the container path
# --------------------------------------------------------------------------


def test_markdown_inspect_does_not_report_the_signature(tmp_path: Path):
    path = _write(tmp_path / "bom.md", "# Title\n\nOrdinary prose.\n", bom=True)
    report = inspect_container(path)
    assert report.layer_a_total == 0
    assert not any("layer-a" in f for f in report.findings)


def test_markdown_inspect_still_reports_a_body_carrier(tmp_path: Path):
    path = _write(tmp_path / "body.md", "# Title\n\nA" + ZWSP + "B\n", bom=True)
    report = inspect_container(path)
    assert report.layer_a_total == 1


def test_html_inspect_does_not_report_the_signature(tmp_path: Path):
    path = _write(tmp_path / "bom.html", "<p>Ordinary prose.</p>\n", bom=True)
    report = inspect_container(path)
    assert report.layer_a_total == 0


# --------------------------------------------------------------------------
# clean: the signature has to survive
# --------------------------------------------------------------------------


def test_clean_markdown_keeps_the_signature(tmp_path: Path):
    src = _write(tmp_path / "bom.md", "# Title\n\nA" + ZWSP + "B\n", bom=True)
    dest = tmp_path / "out.md"
    clean_container(src, dest)
    data = dest.read_bytes()
    assert data.startswith(BOM)
    assert ZWSP.encode("utf-8") not in data
    # Exactly one BOM: the signature, restored after Layer A.
    assert data.count(BOM) == 1


def test_clean_markdown_of_a_bom_only_file_is_a_no_op(tmp_path: Path):
    src = _write(tmp_path / "clean.md", "# Title\n\nNothing hidden.\n", bom=True)
    dest = tmp_path / "out.md"
    result = clean_container(src, dest)
    assert dest.read_bytes() == src.read_bytes()
    assert result["changed"] is False


@pytest.mark.parametrize("bom", [True, False])
def test_clean_markdown_keeps_crlf_frontmatter_bytes_when_no_field_is_dropped(
    tmp_path: Path, bom: bool
):
    # Rebuilding the block rewrote the fences with LF even when every field was
    # kept, so a clean file came back changed. The original bytes stay.
    body = "---\r\ntitle: Example\r\n---\r\nBody\r\n"
    src = _write(tmp_path / "frontmatter.md", body, bom=bom)
    dest = tmp_path / "out.md"
    result = clean_container(src, dest)
    assert dest.read_bytes() == src.read_bytes()
    assert result["changed"] is False


def test_clean_markdown_still_drops_provenance_from_bom_crlf_frontmatter(tmp_path: Path):
    body = "---\r\ntitle: Example\r\nai_generated: true\r\n---\r\nBody\r\n"
    src = _write(tmp_path / "frontmatter.md", body, bom=True)
    dest = tmp_path / "out.md"
    result = clean_container(src, dest)
    data = dest.read_bytes()
    assert data.startswith(BOM)
    assert b"ai_generated" not in data
    assert b"title: Example" in data
    assert result["changed"] is True


def test_clean_html_keeps_the_signature(tmp_path: Path):
    src = _write(tmp_path / "bom.html", "<p>A" + ZWSP + "B</p>\n", bom=True)
    dest = tmp_path / "out.html"
    clean_container(src, dest)
    data = dest.read_bytes()
    assert data.startswith(BOM)
    assert ZWSP.encode("utf-8") not in data


def test_clean_without_a_signature_does_not_add_one(tmp_path: Path):
    src = _write(tmp_path / "plain.md", "# Title\n\nA" + ZWSP + "B\n", bom=False)
    dest = tmp_path / "out.md"
    clean_container(src, dest)
    assert not dest.read_bytes().startswith(BOM)


# --------------------------------------------------------------------------
# clean_file.py: the CLI the hook points at
# --------------------------------------------------------------------------


def _run_clean_file(path: Path, *extra: str):
    import subprocess

    return subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / "clean_file.py"), str(path), *extra],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_clean_file_in_place_keeps_the_signature(tmp_path: Path):
    path = _write(tmp_path / "bom.ps1", 'Write-Host "A' + ZWSP + 'B"\n', bom=True)
    result = _run_clean_file(path, "--in-place")
    assert result.returncode == 0, result.stderr

    data = path.read_bytes()
    assert data.startswith(BOM)
    assert ZWSP.encode("utf-8") not in data
    assert data.count(BOM) == 1
    assert path.with_suffix(".ps1.bak").read_bytes().startswith(BOM)


def test_clean_file_in_place_on_a_bom_only_file_keeps_it(tmp_path: Path):
    body = 'Write-Host "Größe"\n'
    path = _write(tmp_path / "bom.ps1", body, bom=True)
    result = _run_clean_file(path, "--in-place")
    assert result.returncode == 0, result.stderr
    assert path.read_bytes() == BOM + body.encode("utf-8")


def test_clean_file_to_a_separate_output_keeps_the_signature(tmp_path: Path):
    path = _write(tmp_path / "bom.txt", "A" + ZWSP + "B\n", bom=True)
    out = tmp_path / "out.txt"
    result = _run_clean_file(path, "-o", str(out))
    assert result.returncode == 0, result.stderr
    data = out.read_bytes()
    assert data.startswith(BOM)
    assert ZWSP.encode("utf-8") not in data
    # The input is untouched when the output goes elsewhere.
    assert path.read_bytes() == BOM + ("A" + ZWSP + "B\n").encode("utf-8")


@pytest.mark.parametrize("bom", [True, False])
def test_clean_file_does_not_change_the_signature_state(tmp_path: Path, bom: bool):
    path = _write(tmp_path / "doc.txt", "Ordinary prose.\n", bom=bom)
    result = _run_clean_file(path, "--in-place")
    assert result.returncode == 0, result.stderr
    assert path.read_bytes().startswith(BOM) is bom


# --------------------------------------------------------------------------
# inspect_file.py: the paired inspector has to agree with the clean
# --------------------------------------------------------------------------


def _run_inspect_file(path: Path, *extra: str):
    import subprocess

    return subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / "inspect_file.py"), str(path), *extra],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_inspect_file_does_not_report_the_signature(tmp_path: Path):
    # #442 review: clean keeps the BOM, so inspect must not flag it or the
    # documented inspect -> clean -> inspect loop never reaches a clean result.
    path = _write(tmp_path / "bom.ps1", 'Write-Host "Größe"\n', bom=True)
    result = _run_inspect_file(path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "U+FEFF" not in result.stdout + result.stderr


def test_inspect_file_still_reports_an_embedded_signature(tmp_path: Path):
    path = _write(tmp_path / "inner.ps1", "Write-Host " + "\ufeff" + "b\n", bom=True)
    result = _run_inspect_file(path)
    assert result.returncode == 1
    assert "U+FEFF" in result.stdout + result.stderr


def test_layer_a_offsets_stay_file_relative_with_a_bom(tmp_path: Path):
    # #442 review: the report indexes the file, not the stripped body.
    for suffix, prefix in (("md", "# T\n\n"), ("html", "<p>"), ("tex", "")):
        path = _write(tmp_path / f"body.{suffix}", prefix + "A" + ZWSP + "B\n", bom=True)
        report = inspect_container(path)
        hit = next(h for h in report.layer_a_hits if h["codepoint"] == "U+200B")
        assert hit["sample_offsets"] == [len(prefix) + 2], (suffix, hit)


def test_layer_a_offsets_are_untouched_without_a_bom(tmp_path: Path):
    path = _write(tmp_path / "plain.md", "# T\n\nA" + ZWSP + "B\n", bom=False)
    report = inspect_container(path)
    hit = next(h for h in report.layer_a_hits if h["codepoint"] == "U+200B")
    assert hit["sample_offsets"] == [6]
