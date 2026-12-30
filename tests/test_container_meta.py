"""Tests for SVG/HTML/MD/DOCX/ODT container cleaners."""

from __future__ import annotations

import io
import json
import posixpath
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from container_meta import (
    clean_container,
    clean_docx,
    clean_html,
    clean_markdown,
    clean_odt,
    clean_svg,
    detect_container_format,
    inspect_container,
    inspect_docx,
    inspect_html,
    inspect_markdown,
    inspect_odt,
    inspect_svg,
)


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_markdown_frontmatter():
    text = """---
title: Hello
generator: Claude
ai_generated: true
---
Body\u200b text.
"""
    _c2, has_ai, findings, _d = inspect_markdown(text)
    assert has_ai
    assert any("generator" in f or "ai" in f.lower() for f in findings)
    cleaned, actions = clean_markdown(text)
    assert "generator:" not in cleaned
    assert "ai_generated:" not in cleaned
    assert "title: Hello" in cleaned
    assert any("drop" in a for a in actions)


def test_markdown_frontmatter_with_blank_line_does_not_crash():
    """Regression: a blank line inside frontmatter used to raise IndexError."""
    text = "---\ntitle: Demo\n\nauthor: you\n---\nBody\n"
    cleaned, actions = clean_markdown(text)
    assert "title: Demo" in cleaned
    assert "author: you" in cleaned
    assert actions


def test_markdown_drops_nested_children_of_dropped_key():
    """Regression: nested values under a dropped AI key survived the clean."""
    text = "---\ntitle: Demo\nmodel:\n  name: claude-opus\n  version: 4\nauthor: you\n---\nBody\n"
    cleaned, actions = clean_markdown(text)
    assert "claude-opus" not in cleaned  # the leak
    assert "version: 4" not in cleaned
    assert "title: Demo" in cleaned  # siblings untouched
    assert "author: you" in cleaned
    assert any("drop frontmatter key: model" in a for a in actions)


def test_markdown_clean_output_is_no_longer_flagged():
    """Round-trip: re-inspecting a cleaned document reports nothing AI-ish."""
    text = "---\ntitle: Demo\nmodel:\n  name: claude-opus\ngenerator: Claude\n---\nBody\n"
    cleaned, _ = clean_markdown(text)
    _c2, has_ai, findings, _d = inspect_markdown(cleaned)
    assert not has_ai, findings


def test_markdown_preserves_comments_and_non_ai_keys():
    text = "---\n# editorial notes\ntitle: Demo\ntags:\n  - one\n  - two\n---\nBody\n"
    cleaned, _ = clean_markdown(text)
    assert "# editorial notes" in cleaned
    assert "- one" in cleaned and "- two" in cleaned


def test_html_meta_strip():
    html = """<html><head>
<meta name="generator" content="ChatGPT">
<meta name="viewport" content="width=device-width">
<meta name="description" content="ok">
</head><body data-ai-model="gpt">Hi</body></html>"""
    _c2, has_ai, _findings, _ = inspect_html(html)
    assert has_ai
    cleaned, actions = clean_html(html)
    assert "ChatGPT" not in cleaned
    assert "viewport" in cleaned
    assert "data-ai-model" not in cleaned
    assert any("drop" in a for a in actions)


def test_html_data_ai_prefix_attributes_not_ai():
    # Issue #395: the scan matched any attribute name starting with "data-ai",
    # so ordinary application attributes were flagged and silently stripped.
    html = (
        '<html><body><div data-aid="42">Donor</div>'
        '<span data-airline="LH">Lufthansa</span></body></html>'
    )
    _c2, has_ai, findings, _ = inspect_html(html)
    assert not has_ai, findings
    cleaned, actions = clean_html(html)
    assert 'data-aid="42"' in cleaned
    assert 'data-airline="LH"' in cleaned
    assert "no HTML AI meta removed" in actions


def test_html_data_ai_attribute_value_with_embedded_quote_stripped_whole():
    # Regression: the data-ai* scan used `[^"']*` for the value, which stops at
    # the *other* quote character. A double-quoted value holding an apostrophe
    # was truncated mid-value: clean_html dropped only `data-ai-summary="Bob'`
    # and left `s review"` behind, corrupting the tag (same class as #373).
    html = (
        "<html><body>"
        '<div class="wrap" data-ai-summary="Bob\'s review of the page">text</div>'
        "<span data-ai-note='say \"hi\" now'>more</span>"
        "</body></html>"
    )
    _c2, has_ai, findings, _ = inspect_html(html)
    assert has_ai, findings
    cleaned, _actions = clean_html(html)
    assert "data-ai-summary" not in cleaned
    assert "data-ai-note" not in cleaned
    assert '<div class="wrap">text</div>' in cleaned
    assert "<span>more</span>" in cleaned
    # No half-removed value may leak into the tag.
    assert "review of the page" not in cleaned
    assert 'say "hi"' not in cleaned


def test_html_data_ai_attribute_value_spanning_newlines_matched_whole():
    # Regression: without re.S, `.` cannot match line breaks, so a quoted
    # data-ai* value containing a newline was missed by inspect_html and
    # left in the document by clean_html (the pre-`\"`-aware `[^"']*`
    # pattern did match newlines).
    html = '<html><body><div data-ai-note="first\nsecond">text</div></body></html>'
    _c2, has_ai, findings, _ = inspect_html(html)
    assert has_ai, findings
    cleaned, _actions = clean_html(html)
    assert "data-ai-note" not in cleaned
    assert "first" not in cleaned and "second" not in cleaned
    assert "<div>text</div>" in cleaned


def test_html_data_ai_in_body_prose_untouched():
    # Follow-up regression: the scan ran on the full document text, so prose
    # that merely mentions `data-ai="..."` lost the quoted words it held --
    # visible text, not provenance. Only real attributes inside start tags
    # may be flagged or stripped.
    html = '<p>Set data-ai="Bob\'s note" in prose.</p>'
    _c2, has_ai, findings, _ = inspect_html(html)
    assert not has_ai, findings
    cleaned, actions = clean_html(html)
    assert cleaned == html
    assert "no HTML AI meta removed" in actions


def test_html_data_ai_inside_other_attribute_value_untouched():
    # `data-ai=` text inside another attribute's quoted value is not an
    # attribute; the real data-ai* attribute in the same tag still goes.
    html = '<div title="keep data-ai=\'x\' here" data-ai="real">text</div>'
    _c2, has_ai, findings, _ = inspect_html(html)
    assert has_ai, findings
    assert findings == ['attr: data-ai="real"'], findings
    cleaned, _actions = clean_html(html)
    assert "keep data-ai='x' here" in cleaned
    assert 'data-ai="real"' not in cleaned
    assert "<div title=\"keep data-ai='x' here\">text</div>" in cleaned


def test_html_unquoted_value_quote_is_literal():
    # A quote inside an unquoted attribute value (e.g. title=it's) is literal
    # text, not the opening of a quoted region; only quotes right after '='
    # open one. Before the '=' guard this tag scanned as unterminated.
    html = '<div title=it\'s data-ai="x">text</div>'
    _c2, has_ai, findings, _ = inspect_html(html)
    assert has_ai, findings
    cleaned, _actions = clean_html(html)
    assert 'data-ai="x"' not in cleaned
    assert "<div title=it's>text</div>" in cleaned


def test_html_data_ai_value_with_tag_close_char_stripped():
    # Quote-aware tag scanning: a '>' inside a quoted value must not end the
    # tag and hide the attribute from the strip.
    html = '<div data-ai="a>b">text</div>'
    cleaned, _actions = clean_html(html)
    assert "data-ai" not in cleaned
    assert "a>b" not in cleaned
    assert "<div>text</div>" in cleaned


@pytest.mark.parametrize(
    "attr",
    ['data-ai="gpt"', 'data-ai-generated="yes"', "data-ai_model='gpt'"],
)
def test_html_data_ai_metadata_attributes_still_stripped(attr):
    html = f"<html><body><div {attr}>Hi</div></body></html>"
    _c2, has_ai, findings, _ = inspect_html(html)
    assert has_ai, findings
    cleaned, _actions = clean_html(html)
    assert attr.split("=")[0] not in cleaned


def test_html_cms_generator_not_ai():
    html = '<meta name="generator" content="WordPress 6.0">'
    has_c2pa, has_ai, findings, _ = inspect_html(html)
    assert not has_c2pa
    assert not has_ai
    assert any("cms" in f for f in findings)


def test_html_cms_generator_preserved_by_clean():
    html = '<html><head><meta name="generator" content="WordPress 6.0"><meta name="viewport" content="width=device-width"></head></html>'
    cleaned, _actions = clean_html(html)
    assert "WordPress" in cleaned
    assert "viewport" in cleaned


def test_html_cms_generator_attribute_names_are_case_insensitive():
    for html in (
        '<META NAME="generator" CONTENT="WordPress 6.0">',
        '<meta Name="generator" Content="WordPress 6.0">',
    ):
        has_c2pa, has_ai, findings, _ = inspect_html(html)
        assert not has_c2pa
        assert not has_ai
        assert any("cms" in finding for finding in findings)
        assert clean_html(html)[0] == html

    ai_html = '<META NAME="generator" CONTENT="Claude">'
    assert inspect_html(ai_html)[1]
    assert clean_html(ai_html)[0] == ""


@pytest.mark.parametrize(
    "tag",
    [
        '<meta name="claude:viewport-fit-sides" content="cover">',
        "<META CONTENT='cover' NAME='Claude:Viewport-Fit-Sides'>",
    ],
)
def test_html_claude_viewport_setting_is_not_provenance(tag):
    has_c2pa, has_ai, findings, _ = inspect_html(tag)
    assert not has_c2pa
    assert not has_ai
    assert findings == []
    assert clean_html(tag)[0] == tag


@pytest.mark.parametrize(
    "tag",
    [
        '<meta name="claude:generated" content="true">',
        '<meta name="claude:viewport-fit-sides-x" content="cover">',
        '<meta name="claude:viewport-fit-sides" content="cover" data-source="anthropic">',
        '<meta name="claude:viewport-fit-sides" content="Generated by ChatGPT">',
    ],
)
def test_html_claude_viewport_exemption_hides_no_provenance(tag):
    assert inspect_html(tag)[1]
    assert clean_html(tag)[0] == ""


def test_html_jsonld_ai_block_detected_and_cleaned():
    ai = (
        '<script type="application/ld+json">'
        '{"@type":"CreativeWork","digitalSourceType":"trainedAlgorithmicMedia"}'
        "</script>"
    )
    _has_c2pa, has_ai, findings, _ = inspect_html(ai)
    assert has_ai is True
    assert any("json-ld provenance-like block" in f for f in findings)
    cleaned, _actions = clean_html(ai)
    assert "digitalSourceType" not in cleaned


def test_html_jsonld_clean_keeps_plain_jsonld_and_regular_scripts():
    # Only json-ld blocks that actually carry AI provenance are dropped. A plain
    # json-ld block and an ordinary <script> that merely mention the marker
    # text must be preserved (the tag scanner + separate type check must not
    # over-match non-jsonld scripts).
    html = (
        '<script type="application/ld+json">{"@type":"Book","name":"plain"}</script>'
        '<script>var x = "trainedAlgorithmicMedia";</script>'
    )
    _c2, _has_ai, _findings, _ = inspect_html(html)
    cleaned, actions = clean_html(html)
    assert cleaned == html
    assert not any("json-ld" in a for a in actions)


@pytest.mark.parametrize("tag", ["script", "SCRIPT", "ScRiPt"])
def test_html_jsonld_unicode_offsets_preserve_body_and_other_scripts(tag):
    prefix = "<p>İstanbul</p>"
    middle = '<script>const city = "İzmir";</script>'
    suffix = '<script type="application/ld+json">{"name":"İstanbul"}</script>'
    ai = (
        f'<{tag} type="application/ld+json">'
        '{"digitalSourceType":"trainedAlgorithmicMedia"}'
        f"</{tag}>"
    )
    html = prefix + ai + middle + ai + suffix
    assert inspect_html(html)[1] is True
    cleaned, actions = clean_html(html)
    assert cleaned == prefix + middle + suffix
    assert actions.count("drop json-ld provenance-like script") == 2
    assert inspect_html(cleaned)[1] is False
    assert clean_html(cleaned)[0] == cleaned


def test_html_jsonld_form_feed_is_whitespace():
    # HTML treats form feed (\f) as whitespace, so it must separate the tag name
    # from the type attribute rather than being consumed into the tag name.
    ai = (
        '<script\ftype="application/ld+json">'
        '{"@type":"CreativeWork","digitalSourceType":"trainedAlgorithmicMedia"}'
        "</script>"
    )
    _has_c2pa, has_ai, findings, _ = inspect_html(ai)
    assert has_ai is True
    assert any("json-ld provenance-like block" in f for f in findings)
    cleaned, _actions = clean_html(ai)
    assert "digitalSourceType" not in cleaned


def test_html_jsonld_opening_tag_longer_than_2048():
    # A valid opening tag longer than 2048 characters must still be detected
    # (no arbitrary length cap on the tag-scan boundary).
    padding = " ".join(f'data-{i}="x"' for i in range(300))
    ai = (
        f'<script {padding} type="application/ld+json">'
        '{"@type":"Image","digitalSourceType":"trainedAlgorithmicMedia"}'
        "</script>"
    )
    assert len(ai.split(">", 1)[0]) > 2048
    _has_c2pa, has_ai, findings, _ = inspect_html(ai)
    assert has_ai is True
    assert any("json-ld provenance-like block" in f for f in findings)
    cleaned, _actions = clean_html(ai)
    assert "digitalSourceType" not in cleaned


def test_html_jsonld_gt_in_quoted_attribute_value():
    # A '>' inside a quoted attribute value must not be treated as the end of
    # the opening tag.
    ai = (
        '<script title="a > b" type="application/ld+json">'
        '{"@type":"Image","digitalSourceType":"trainedAlgorithmicMedia"}'
        "</script>"
    )
    _has_c2pa, has_ai, findings, _ = inspect_html(ai)
    assert has_ai is True
    assert any("json-ld provenance-like block" in f for f in findings)
    cleaned, _actions = clean_html(ai)
    assert "digitalSourceType" not in cleaned


def test_html_script_slash_outside_quotes_terminates_and_detects_jsonld():
    # Regression: '/' outside quotes in a <script ...> opening tag previously
    # caused an infinite loop in _script_tag_is_jsonld().
    xhtml_script = '<script src="app.js"/><script>1</script>'
    _has_c2pa, has_ai, findings, _ = inspect_html(xhtml_script)
    assert has_ai is False
    assert findings == []
    cleaned, _actions = clean_html(xhtml_script)
    assert cleaned == xhtml_script

    for open_tag in (
        '<script/type="application/ld+json">',
        '<script / type="application/ld+json">',
        "<script type=application/ld+json>",
    ):
        ai = f'{open_tag}{{"@type":"Image","digitalSourceType":"trainedAlgorithmicMedia"}}</script>'
        _has_c2pa, has_ai, findings, _ = inspect_html(ai)
        assert has_ai is True, open_tag
        assert any("json-ld provenance-like block" in f for f in findings), open_tag
        cleaned, _actions = clean_html(ai)
        assert "digitalSourceType" not in cleaned, open_tag


def test_html_ai_generator_still_dropped():
    html = '<meta name="generator" content="Claude">'
    cleaned, actions = clean_html(html)
    assert "Claude" not in cleaned
    assert any("drop" in a for a in actions)


def test_html_gt_in_quoted_meta_value_keeps_own_description():
    # A '>' inside a quoted attribute value is part of the value, not the end
    # of the tag: the page's own description must not be flagged, and clean
    # must neither truncate the tag nor leave stray markup behind.
    html = (
        '<html><head><meta name="description" '
        'content="Compare Claude > GPT-4o performance"></head>'
        "<body>Body</body></html>"
    )
    _has_c2pa, has_ai, _findings, _ = inspect_html(html)
    assert not has_ai
    cleaned, _actions = clean_html(html)
    assert cleaned == html


def test_html_gt_in_quoted_meta_value_hides_no_provenance():
    # The same quoted-'>' form must not hide provenance either: the marker
    # sits after the '>' inside the value, so it only counts once the tag is
    # matched to its real end.
    html = (
        '<html><head><meta name="keywords" '
        'content="notes > generated by ChatGPT"></head>'
        "<body>Body</body></html>"
    )
    _has_c2pa, has_ai, findings, _ = inspect_html(html)
    assert has_ai
    assert any(f.startswith("meta:") for f in findings)
    cleaned, _actions = clean_html(html)
    assert "generated by ChatGPT" not in cleaned
    assert "notes >" not in cleaned
    assert "<body>Body</body>" in cleaned


def test_html_meta_scan_preserved_without_quoted_gt():
    # Existing whole-tag behaviour is unchanged when no '>' hides inside a
    # quoted value: generator provenance is still dropped, other tags kept.
    html = """<html><head>
<meta name="generator" content="ChatGPT">
<meta name="viewport" content="width=device-width">
</head></html>"""
    assert inspect_html(html)[1]
    cleaned, actions = clean_html(html)
    assert "ChatGPT" not in cleaned
    assert "viewport" in cleaned
    assert any("drop" in a for a in actions)


def test_pdf_stream_byte_collision_not_ai(tmp_path: Path):
    from container_meta import inspect_pdf

    pdf = b"%PDF-1.4\n1 0 obj<< /Length 4 >>stream\nAIGC\nendstream\nendobj\n%%EOF\n"
    src = tmp_path / "collision.pdf"
    src.write_bytes(pdf)
    has_c2pa, has_ai, _findings, _ = inspect_pdf(src, pdf)
    assert not has_c2pa
    assert not has_ai


def test_svg_metadata():
    svg = b"""<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg">
  <metadata>c2pa contentcredentials Anthropic</metadata>
  <circle cx="1" cy="1" r="1"/>
</svg>"""
    has_c2pa, has_ai, _findings, _ = inspect_svg(svg)
    assert has_c2pa or has_ai
    cleaned, actions = clean_svg(svg)
    assert b"<metadata" not in cleaned.lower() or b"c2pa" not in cleaned.lower()
    assert b"<circle" in cleaned
    assert any("metadata" in a or "drop" in a for a in actions)


def _make_docx_with_app(
    app_name: str = "Microsoft Macintosh Word", company: str = "Acme AI Corp"
) -> bytes:
    """Generate a synthetic DOCX bytes payload containing extended app properties."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
  <Override PartName="/customXml/item1.xml" ContentType="application/xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>',
        )
        zf.writestr(
            "docProps/app.xml",
            f'<?xml version="1.0"?><Properties><Application>{app_name}</Application><Company>{company}</Company><AppVersion>14.0000</AppVersion></Properties>',
        )
        zf.writestr(
            "customXml/item1.xml",
            '<?xml version="1.0"?><root>c2pa contentcredentials</root>',
        )
    return buf.getvalue()


def test_docx_strips_app_and_customxml(tmp_path: Path):
    """Verify DOCX cleans Application/Company and customXml while keeping AppVersion."""
    data = _make_docx_with_app()
    cleaned, actions = clean_docx(data)
    assert any(
        "customXml" in a or "Application" in a or "Company" in a or "drop" in a for a in actions
    )
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        names = zf.namelist()
        assert "word/document.xml" in names
        assert not any(n.startswith("customXml/") for n in names)
        app = zf.read("docProps/app.xml").decode()
        assert "Acme AI Corp" not in app
        assert "<Application></Application>" in app or "<Application/>" in app
        # AppVersion is preserved to avoid ECMA-376 schema corruption (#283)
        assert "<AppVersion>14.0000</AppVersion>" in app


def _dangling_rels(zip_bytes: bytes) -> list[str]:
    """Return every internal relationship whose target part is missing."""
    bad: list[str] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        for rels in (n for n in names if n.endswith(".rels")):
            base = posixpath.dirname(posixpath.dirname(rels))
            text = zf.read(rels).decode()
            for m in re.finditer(r'<Relationship\b[^>]*Target="([^"]*)"[^>]*/>', text, re.I):
                target, tag = m.group(1), m.group(0)
                if re.search(r"\bTargetMode\s*=", tag, re.I):
                    continue  # external
                if target.startswith("/"):
                    resolved = posixpath.normpath(target.lstrip("/"))
                else:
                    resolved = posixpath.normpath(posixpath.join(base, target))
                if resolved not in ("", ".") and resolved not in names:
                    bad.append(f"{rels} -> {target}")
    return bad


def _make_docx_with_rels() -> bytes:
    """DOCX whose document rels reference customXml, a kept part and a URL."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/customXml/item1.xml" ContentType="application/xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>',
        )
        zf.writestr(
            "customXml/item1.xml",
            '<?xml version="1.0"?><root>c2pa contentcredentials</root>',
        )
        zf.writestr(
            "word/_rels/document.xml.rels",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXml" Target="../customXml/item1.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://example.com/" TargetMode="External"/>
</Relationships>""",
        )
    return buf.getvalue()


def test_docx_dropped_customxml_prunes_dangling_relationships():
    data = _make_docx_with_rels()
    assert _dangling_rels(data) == []
    cleaned, actions = clean_docx(data)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        names = zf.namelist()
        assert not any(n.startswith("customXml/") for n in names)
        rels = zf.read("word/_rels/document.xml.rels").decode()
        assert "../customXml/item1.xml" not in rels
        assert 'Target="document.xml"' in rels
        assert 'TargetMode="External"' in rels
    assert _dangling_rels(cleaned) == []
    assert any("prune dangling relationships" in a for a in actions)


def test_docx_thumbnail_binary_member_preserved():
    """docProps/thumbnail.jpeg must stay byte-safe: decoding it as UTF-8 text and
    re-encoding corrupts a binary member into U+FFFD replacement bytes (#312)."""
    jpeg = bytes.fromhex("FFD8FFE0") + b"\x00\x10JFIF\x00" + b"\xde\xad\xbe\xef" * 64
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t>'
                "</w:r></w:p></w:body></w:document>"
            ),
        )
        zf.writestr(
            "docProps/core.xml",
            (
                "<cp:coreProperties xmlns:cp='http://schemas.openxmlformats.org/package/"
                "2006/metadata/core-properties' xmlns:dc='http://purl.org/dc/elements/"
                "1.1/'><dc:creator>Bot</dc:creator></cp:coreProperties>"
            ),
        )
        zf.writestr("docProps/thumbnail.jpeg", jpeg)

    cleaned, _actions = clean_docx(buf.getvalue())
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        out = zf.read("docProps/thumbnail.jpeg")
        core = zf.read("docProps/core.xml").decode("utf-8")
    assert out == jpeg
    assert out.startswith(b"\xff\xd8\xff\xe0")
    assert b"\xef\xbf\xbd" not in out
    # XML provenance scrubbing on the same tree still works
    assert "Bot" not in core


def test_docx_inspect_reports_body_layer_a_carriers(tmp_path: Path):
    """/inspect must report the Layer A carriers /clean removes from the visible
    body text runs (word/*.xml), not only provenance/media parts (#312)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello\u200bWorld</w:t>'
                "</w:r></w:p></w:body></w:document>"
            ),
        )
        zf.writestr(
            "word/footer1.xml",
            (
                '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
                '2006/main"><w:p><w:r><w:t>Foot\u200bnote</w:t></w:r></w:p></w:ftr>'
            ),
        )

    path = tmp_path / "doc.docx"
    path.write_bytes(buf.getvalue())

    rep = inspect_container(path)
    assert rep.layer_a_total == 2
    assert rep.layer_a_hits
    assert any("word/document.xml" in f for f in rep.findings)
    assert any("word/footer1.xml" in f for f in rep.findings)

    out = tmp_path / "doc_clean.docx"
    clean_container(path, out)
    after = inspect_container(out)
    assert after.layer_a_total == 0
    assert after.layer_a_hits == []


def _make_docx_with_body_text(body_text: str = "Claude wrote this.") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
            + body_text
            + "</w:t></w:r></w:p></w:body></w:document>",
        )
        zf.writestr(
            "docProps/core.xml",
            '<?xml version="1.0"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"></cp:coreProperties>',
        )
    return buf.getvalue()


def test_docx_body_vendor_word_is_not_ai_metadata():
    from container_meta import inspect_docx

    data = _make_docx_with_body_text()
    has_c2pa, has_ai, findings, _ = inspect_docx(data)
    assert not has_c2pa
    assert not has_ai
    assert not any("Claude" in f for f in findings)


def test_docx_metadata_vendor_word_is_still_flagged():
    from container_meta import inspect_docx

    data = _make_docx_with_app("Claude AI Writer")
    _has_c2pa, has_ai, findings, _ = inspect_docx(data)
    assert has_ai
    assert any("Claude" in f for f in findings)


def _make_docx_with_docprops() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
  <Override PartName="/docProps/custom.xml" ContentType="application/vnd.openxmlformats-officedocument.custom-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>',
        )
        zf.writestr(
            "docProps/core.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">
  <dc:title>My Document</dc:title>
  <dc:creator>ChatGPT</dc:creator>
  <cp:lastModifiedBy>Claude</cp:lastModifiedBy>
  <dc:description>Generated by AI</dc:description>
  <cp:keywords>ai, model</cp:keywords>
  <dc:subject>artificial intelligence</dc:subject>
  <cp:category>report</cp:category>
</cp:coreProperties>""",
        )
        zf.writestr(
            "docProps/app.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
  <Application>ChatGPT</Application>
  <AppVersion>16.0</AppVersion>
  <Company>OpenAI</Company>
  <Manager>Someone</Manager>
</Properties>""",
        )
        zf.writestr(
            "docProps/custom.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/custom-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <property fmtid="{D5CDD505-2E9C-101B-9397-08002B2CF9AE}" pid="2" name="Client"><vt:lpwstr>Acme</vt:lpwstr></property>
</Properties>""",
        )
    return buf.getvalue()


def _make_docx_with_invisible_body() -> bytes:
    buf = io.BytesIO()
    document = (
        '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t>Hello\u200b world\u2060 with\u00a0space </w:t></w:r></w:p>"
        '<w:p><w:r><w:instrText xml:space="preserve"> FIELD \u200b KEEP </w:instrText></w:r></w:p>'
        '<w:p><w:r><w:t xml:space="preserve">keep\u200bme </w:t></w:r></w:p>'
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr("word/document.xml", document)
        zf.writestr(
            "docProps/core.xml",
            '<?xml version="1.0"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"></cp:coreProperties>',
        )
    return buf.getvalue()


def test_docx_scrubs_docprops_provenance_fields_unconditionally():
    """Verify unconditional scrubbing of docProps provenance fields in DOCX."""
    import xml.etree.ElementTree as ET

    data = _make_docx_with_docprops()
    cleaned, actions = clean_docx(data)

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        names = zf.namelist()
        assert "docProps/core.xml" in names
        assert "docProps/app.xml" in names
        assert "docProps/custom.xml" not in names
        ct = zf.read("[Content_Types].xml").decode()
        assert 'PartName="/docProps/custom.xml"' not in ct

        core = zf.read("docProps/core.xml").decode()
        app = zf.read("docProps/app.xml").decode()

    # Every provenance field is emptied...
    for field in (
        "dc:creator",
        "cp:lastModifiedBy",
        "dc:description",
        "cp:keywords",
        "dc:subject",
        "cp:category",
    ):
        assert f"<{field}></{field}>" in core or f"<{field}/>" in core
    for field in ("Application", "Company", "Manager"):
        assert f"<{field}></{field}>" in app or f"<{field}/>" in app
    # ...while AppVersion and dc:title survive (issue #283)
    assert "<AppVersion>16.0</AppVersion>" in app
    assert "<dc:title>My Document</dc:title>" in core
    assert "ChatGPT" not in core
    assert "Generated by AI" not in core
    assert "OpenAI" not in app

    # The output docProps remain well-formed XML (trusted in-memory test data).
    ET.fromstring(core)  # noqa: S314
    ET.fromstring(app)  # noqa: S314

    assert any("scrub docProps/core.xml field dc:creator" in a for a in actions)
    assert any("drop part docProps/custom.xml" in a for a in actions)


def _make_docx_with_core_properties() -> bytes:
    """DOCX whose core.xml carries the document's own, non-provenance properties."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>',
        )
        zf.writestr(
            "docProps/core.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">
  <dc:title>Quarterly notes</dc:title>
  <dc:creator>Ghostwriter</dc:creator>
  <cp:lastModifiedBy>Ghostwriter</cp:lastModifiedBy>
  <cp:revision>7</cp:revision>
  <cp:lastPrinted>2024-05-01T10:00:00Z</cp:lastPrinted>
  <cp:contentStatus>Draft</cp:contentStatus>
  <dc:language>en-US</dc:language>
</cp:coreProperties>""",
        )
    return buf.getvalue()


def test_docx_strip_all_metadata_clears_core_properties():
    """#420: strip_all_metadata has to blank the document's own core properties."""
    data = _make_docx_with_core_properties()
    cleaned, actions = clean_docx(data, strip_all_metadata=True)

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        core = zf.read("docProps/core.xml").decode()

    for field in (
        "dc:title",
        "dc:creator",
        "cp:lastModifiedBy",
        "cp:revision",
        "cp:contentStatus",
        "dc:language",
    ):
        assert f"<{field}></{field}>" in core or f"<{field}/>" in core
    for label in ("dc:title", "cp:revision", "cp:contentStatus", "dc:language"):
        assert f"scrub docProps/core.xml field {label}" in actions
    # A date-typed property cannot be blanked without invalidating the part.
    assert "<cp:lastPrinted>2024-05-01T10:00:00Z</cp:lastPrinted>" in core


def test_docx_strip_all_metadata_ignores_cdata_and_empty_elements():
    """#420 review: a self-closing title or a CDATA `</name>` must not corrupt."""
    buf = io.BytesIO()
    core = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        "  <dc:title/>\n"
        "  <cp:revision>7</cp:revision>\n"
        "  <cp:contentStatus><![CDATA[</dc:title>]]></cp:contentStatus>\n"
        "  <dc:language>en-US</dc:language>\n"
        "</cp:coreProperties>"
    )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>",
        )
        zf.writestr("docProps/core.xml", core)

    cleaned, actions = clean_docx(buf.getvalue(), strip_all_metadata=True)

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        result = zf.read("docProps/core.xml").decode()

    # Siblings survive, every populated property is cleared, and the CDATA
    # lookalike closing tag never truncates a later property block.
    assert "<cp:revision></cp:revision>" in result or "<cp:revision/>" in result
    assert "<cp:contentStatus></cp:contentStatus>" in result or "<cp:contentStatus/>" in result
    assert "<dc:language></dc:language>" in result or "<dc:language/>" in result
    assert any("docProps/core.xml field dc:language" in a for a in actions)
    assert any("docProps/core.xml field cp:contentStatus" in a for a in actions)


def test_docx_clean_ignores_opening_tag_inside_cdata():
    """A literal opening tag inside CDATA must not pair with a later closing tag."""
    import xml.etree.ElementTree as ET

    buf = io.BytesIO()
    core = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        "  <dc:title><![CDATA[How <dc:creator> works]]></dc:title>\n"
        "  <dc:creator>Claude</dc:creator>\n"
        "</cp:coreProperties>"
    )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>",
        )
        zf.writestr("docProps/core.xml", core)

    cleaned, actions = clean_docx(buf.getvalue())

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        result = zf.read("docProps/core.xml").decode()

    root = ET.fromstring(result)  # noqa: S314
    ns = {"dc": "http://purl.org/dc/elements/1.1/"}
    assert root.findtext("dc:title", namespaces=ns) == "How <dc:creator> works"
    assert (root.findtext("dc:creator", namespaces=ns) or "") == ""
    assert any("docProps/core.xml field dc:creator" in a for a in actions)


def test_docx_clean_ignores_cdata_delimiters_in_comments_and_pis():
    """CDATA delimiters and literal tags inside XML comments or PIs must not corrupt scrubbing."""
    import xml.etree.ElementTree as ET

    buf = io.BytesIO()
    core = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        "  <!-- <![CDATA[ <dc:creator> -->\n"
        "  <dc:creator>Claude<!-- <![CDATA[ </dc:creator> ]]> --></dc:creator>\n"
        "  <?note <![CDATA[ <cp:lastModifiedBy> ?>\n"
        "  <cp:lastModifiedBy>ChatGPT<?note <![CDATA[ </cp:lastModifiedBy> ]]> ?></cp:lastModifiedBy>\n"
        "</cp:coreProperties>"
    )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>",
        )
        zf.writestr("docProps/core.xml", core)

    cleaned, actions = clean_docx(buf.getvalue())

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        result = zf.read("docProps/core.xml").decode()

    root = ET.fromstring(result)  # noqa: S314
    ns = {
        "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
        "dc": "http://purl.org/dc/elements/1.1/",
    }
    assert (root.findtext("dc:creator", namespaces=ns) or "") == ""
    assert (root.findtext("cp:lastModifiedBy", namespaces=ns) or "") == ""
    assert any("docProps/core.xml field dc:creator" in a for a in actions)
    assert any("docProps/core.xml field cp:lastModifiedBy" in a for a in actions)


def test_docx_default_clean_keeps_core_properties():
    data = _make_docx_with_core_properties()
    cleaned, _ = clean_docx(data)

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        core = zf.read("docProps/core.xml").decode()

    assert "<dc:title>Quarterly notes</dc:title>" in core
    assert "<cp:revision>7</cp:revision>" in core
    assert "<cp:contentStatus>Draft</cp:contentStatus>" in core
    assert "<dc:language>en-US</dc:language>" in core
    # Provenance is still scrubbed unconditionally.
    assert "<dc:creator></dc:creator>" in core or "<dc:creator/>" in core


def test_clean_container_forwards_strip_all_metadata(tmp_path: Path):
    src = tmp_path / "in.docx"
    src.write_bytes(_make_docx_with_core_properties())
    dest = tmp_path / "out.docx"
    result = clean_container(src, dest, strip_all_metadata=True)

    assert result["format"] == "docx"
    with zipfile.ZipFile(dest) as zf:
        core = zf.read("docProps/core.xml").decode()
    assert "Quarterly notes" not in core
    assert "<cp:revision>7</cp:revision>" not in core
    assert any("scrub docProps/core.xml field dc:title" in a for a in result["actions"])


def test_docx_docprops_scrub_clears_residual_warning(tmp_path: Path):
    src = tmp_path / "in.docx"
    src.write_bytes(_make_docx_with_docprops())
    dest = tmp_path / "out.docx"
    result = clean_container(src, dest)
    assert result["format"] == "docx"
    assert not result["still_has_ai_metadata"]
    assert not any("docProps/core.xml" in f for f in result["post_findings"])


def test_docx_layer_a_strips_invisible_body_chars():
    data = _make_docx_with_invisible_body()
    cleaned, actions = clean_docx(data)
    assert any(a.startswith("layer A text: removed=") for a in actions)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        doc = zf.read("word/document.xml").decode()
        # ZWSP / word joiner / NBSP removed from w:t runs...
        assert "Hello\u200b" not in doc
        assert "world\u2060" not in doc
        assert "with\u00a0space" not in doc
        # ...NBSP was replaced with a regular space, trailing space keeps preserve
        assert '<w:t xml:space="preserve">Hello world with space </w:t>' in doc
        # field codes are never touched
        assert " FIELD \u200b KEEP " in doc
        # existing xml:space is retained on cleaned runs
        assert '<w:t xml:space="preserve">keepme </w:t>' in doc


def test_docx_layer_a_can_be_disabled():
    data = _make_docx_with_invisible_body()
    cleaned, actions = clean_docx(data, also_layer_a_text=False)
    assert not any(a.startswith("layer A text:") for a in actions)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        assert "Hello\u200b" in zf.read("word/document.xml").decode()


def test_docx_layer_a_via_clean_container(tmp_path: Path):
    src = tmp_path / "in.docx"
    src.write_bytes(_make_docx_with_invisible_body())
    dest = tmp_path / "out.docx"
    result = clean_container(src, dest)
    assert any(a.startswith("layer A text: removed=") for a in result["actions"])
    with zipfile.ZipFile(dest) as zf:
        doc = zf.read("word/document.xml").decode()
        assert "Hello\u200b" not in doc
        assert " FIELD \u200b KEEP " in doc


def _make_odt_with_invisible_text() -> bytes:
    buf = io.BytesIO()
    content = (
        '<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        "<office:body><office:text>"
        '<text:p text:style-name="P1">Hello\u200b <text:span>world\u2060</text:span>!</text:p>'
        "</office:text></office:body></office:document-content>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        zf.writestr("meta.xml", '<?xml version="1.0"?><office:document-meta/>')
        zf.writestr("content.xml", content)
        zf.writestr("META-INF/manifest.xml", '<?xml version="1.0"?><manifest:manifest/>')
    return buf.getvalue()


def test_odt_layer_a_strips_invisible_text():
    data = _make_odt_with_invisible_text()
    cleaned, actions = clean_odt(data)
    assert any(a.startswith("layer A text: removed=") for a in actions)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        content = zf.read("content.xml").decode()
        assert "\u200b" not in content
        assert "\u2060" not in content
        assert "<text:span>world</text:span>" in content


def _make_odt(generator: str = "Anthropic Claude") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        zf.writestr(
            "meta.xml",
            f'<?xml version="1.0"?><office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0"><meta:generator>{generator}</meta:generator></office:document-meta>',
        )
        zf.writestr(
            "content.xml",
            '<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"/>',
        )
        zf.writestr(
            "META-INF/manifest.xml",
            '<?xml version="1.0"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0"/>',
        )
    return buf.getvalue()


def test_odt_drops_generator(tmp_path: Path):
    data = _make_odt()
    cleaned, actions = clean_odt(data)
    assert any("generator" in a for a in actions)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        meta = zf.read("meta.xml").decode()
        assert "Claude" not in meta
        assert "meta:generator" not in meta or "Anthropic" not in meta


def _make_odt_with_manifest(manifest_entries: list[str], extra_parts: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    manifest = (
        '<?xml version="1.0"?><manifest:manifest '
        'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
        + "".join(manifest_entries)
        + "</manifest:manifest>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        zf.writestr("content.xml", b'<?xml version="1.0"?><office:document-content/>')
        zf.writestr("META-INF/manifest.xml", manifest)
        for name, payload in extra_parts.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def test_odt_dropped_part_removes_manifest_entry():
    """Dropping a marker-bearing part must also drop its manifest entry,
    or readers flag the package as damaged."""
    data = _make_odt_with_manifest(
        [
            '<manifest:file-entry manifest:media-type="application/vnd.oasis.opendocument.text" manifest:full-path="/"/>',
            '<manifest:file-entry manifest:media-type="text/xml" manifest:full-path="content.xml"/>',
            '<manifest:file-entry manifest:media-type="application/octet-stream" manifest:full-path="custommeta.xml"/>',
        ],
        extra_parts={"custommeta.xml": b"<meta><creator>Anthropic Claude</creator></meta>"},
    )
    cleaned, actions = clean_odt(data)
    assert any("drop part custommeta.xml" in a for a in actions)
    assert any("drop manifest entries" in a for a in actions)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        assert zf.namelist().count("META-INF/manifest.xml") == 1
        manifest = zf.read("META-INF/manifest.xml").decode()
        assert "custommeta.xml" not in manifest
        assert 'full-path="content.xml"' in manifest
        assert 'full-path="/"' in manifest


def test_odt_keeps_embedded_object_that_names_a_vendor():
    """A chart titled "OpenAI revenue" is document content, not provenance."""
    chart = b"<office:chart><text:p>OpenAI revenue</text:p></office:chart>"
    entry = '<manifest:file-entry manifest:media-type="text/xml" manifest:full-path="{}"/>'
    data = _make_odt_with_manifest(
        [entry.format("Object 1/content.xml"), entry.format("Object 1/meta.xml")],
        extra_parts={
            "Object 1/content.xml": chart,
            "Object 1/meta.xml": b"<meta:generator>Anthropic Claude</meta:generator>",
        },
    )
    cleaned, _ = clean_odt(data)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        assert zf.read("Object 1/content.xml") == chart
        assert "Object 1/meta.xml" not in zf.namelist()
        manifest = zf.read("META-INF/manifest.xml").decode()
    assert "Object 1/content.xml" in manifest
    assert "Object 1/meta.xml" not in manifest


def test_odt_manifest_rewrite_is_attribute_order_independent():
    """The dropped entry has full-path before media-type; matching must not
    depend on attribute order."""
    data = _make_odt_with_manifest(
        [
            '<manifest:file-entry manifest:full-path="/"/>',
            '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>',
            '<manifest:file-entry manifest:full-path="custommeta.xml" manifest:media-type="application/octet-stream"/>',
        ],
        extra_parts={"custommeta.xml": b"<meta><creator>Anthropic Claude</creator></meta>"},
    )
    cleaned, _actions = clean_odt(data)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        manifest = zf.read("META-INF/manifest.xml").decode()
        assert "custommeta.xml" not in manifest
        assert 'full-path="content.xml"' in manifest


@pytest.mark.parametrize("quote", ['"', "'"])
@pytest.mark.parametrize(
    ("encoded", "filename"),
    [
        ("custom&amp;meta.xml", "custom&meta.xml"),
        ("custom&#38;meta.xml", "custom&meta.xml"),
        ("custom&#x26;meta.xml", "custom&meta.xml"),
        ("custom&#109;eta.xml", "custommeta.xml"),
        ("custom&amp;amp;meta.xml", "custom&amp;meta.xml"),
    ],
)
def test_odt_prunes_xml_encoded_manifest_paths(quote, encoded, filename):
    """Manifest XML references name decoded ZIP members, not literal entity text."""
    removed = (
        f"<manifest:file-entry manifest:full-path={quote}{encoded}{quote} "
        'manifest:media-type="text/xml"/>'
    )
    kept = (
        '<manifest:file-entry xmlns:custom="urn:fixture" '
        f"custom:full-path={quote}{encoded}{quote} "
        'manifest:media-type="text/xml" '
        f"manifest:full-path={quote}kept&amp;meta.xml{quote}/>"
    )
    entries = [
        '<manifest:file-entry manifest:full-path="/"/>',
        '<manifest:file-entry manifest:full-path="content.xml"/>',
        removed,
        kept,
    ]
    data = _make_odt_with_manifest(
        entries,
        extra_parts={
            filename: b"<meta><creator>Anthropic Claude</creator></meta>",
            "kept&meta.xml": b"<meta>ordinary metadata</meta>",
        },
    )

    cleaned, actions = clean_odt(data)

    with zipfile.ZipFile(io.BytesIO(data)) as original, zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        assert filename not in zf.namelist()
        assert zf.read("content.xml") == original.read("content.xml")
        assert zf.read("kept&meta.xml") == original.read("kept&meta.xml")
        manifest = zf.read("META-INF/manifest.xml").decode()
        assert manifest == original.read("META-INF/manifest.xml").decode().replace(removed, "")
    assert "drop manifest entries x1" in actions


def test_odt_manifest_untouched_when_nothing_dropped():
    data = _make_odt_with_manifest(
        [
            '<manifest:file-entry manifest:media-type="application/vnd.oasis.opendocument.text" manifest:full-path="/"/>',
            '<manifest:file-entry manifest:media-type="text/xml" manifest:full-path="content.xml"/>',
        ],
        extra_parts={},
    )
    cleaned, actions = clean_odt(data)
    assert not any("manifest" in a for a in actions)
    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        manifest = zf.read("META-INF/manifest.xml").decode()
        assert 'full-path="content.xml"' in manifest


def test_clean_container_markdown_file(tmp_path: Path):
    src = tmp_path / "x.md"
    src.write_text("---\ngenerator: OpenAI\n---\nHi\u200b\n", encoding="utf-8")
    dest = tmp_path / "x.cleaned.md"
    result = clean_container(src, dest)
    assert dest.is_file()
    body = dest.read_text(encoding="utf-8")
    assert "generator" not in body
    assert "\u200b" not in body
    assert result["format"] == "markdown"


def test_inspect_container_reports_layer_a_body_text(tmp_path: Path):
    """inspect must flag invisible carriers that clean would strip.

    Regression: markdown/html routed to the container inspector, which never
    ran the Layer A scan, so identical bytes were reported suspicious as .txt
    and clean as .md while clean_container() went on to remove them.
    """
    body = "Hello​world‌ test⁠end.\n"
    for name in ("x.md", "x.html"):
        src = tmp_path / name
        src.write_text(body, encoding="utf-8")
        report = inspect_container(src)
        assert report.layer_a_total == 3, name
        assert report.to_dict()["suspicious_total"] == 3, name
        codepoints = {h["codepoint"] for h in report.layer_a_hits}
        assert {"U+200B", "U+200C", "U+2060"} <= codepoints, name
        assert any(f.startswith("layer-a:") for f in report.findings), name


def test_inspect_container_clean_leaves_no_layer_a(tmp_path: Path):
    """The post-clean re-inspect must come back with nothing left."""
    src = tmp_path / "x.md"
    src.write_text("Hi​‌there\n", encoding="utf-8")
    dest = tmp_path / "x.cleaned.md"
    clean_container(src, dest)
    assert inspect_container(dest).layer_a_total == 0


def test_inspect_container_clean_file_stays_clean(tmp_path: Path):
    """No false positives on ordinary prose."""
    src = tmp_path / "x.md"
    src.write_text("# Title\n\nOrdinary prose, nothing hidden.\n", encoding="utf-8")
    report = inspect_container(src)
    assert report.layer_a_total == 0
    assert report.layer_a_hits == []


def test_inspect_container_svg(tmp_path: Path):
    src = tmp_path / "a.svg"
    src.write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"><metadata>c2pa</metadata></svg>')
    report = inspect_container(src)
    assert report.format == "svg"
    assert report.has_c2pa or report.has_ai_metadata


def test_fixtures_md_html_svg_roundtrip(tmp_path: Path):
    root = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
    for name in ("sample_ai.md", "sample_ai.html", "sample_meta.svg"):
        src = root / name
        dest = tmp_path / f"{name}.cleaned{src.suffix}"
        result = clean_container(src, dest)
        assert dest.is_file()
        assert result["format"] in ("markdown", "html", "svg")
        # AI-ish keys/tags should be reduced
        body = dest.read_bytes().lower()
        assert b"chatgpt" not in body
        assert b"generator: claude" not in body


def test_pdf_degraded_clean_without_crash(tmp_path: Path):
    """Minimal PDF with an XMP packet; clean should not raise (may be degraded)."""
    from container_meta import clean_pdf, inspect_pdf

    xmp = (
        b"<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?>"
        b"<x:xmpmeta xmlns:x='adobe:ns:meta/'>"
        b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>"
        b"<rdf:Description>"
        b"<digitalSourceType>trainedAlgorithmicMedia</digitalSourceType>"
        b"</rdf:Description></rdf:RDF></x:xmpmeta>"
        b"<?xpacket end='w'?>"
    )
    # Minimal-ish PDF skeleton (not renderable; enough for byte-level tools)
    pdf = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n" + xmp + b"\n%%EOF\n"
    src = tmp_path / "t.pdf"
    dest = tmp_path / "t.cleaned.pdf"
    src.write_bytes(pdf)
    has_c2pa, has_ai, findings, _ = inspect_pdf(src, pdf)
    assert has_ai or has_c2pa or findings
    actions, meta = clean_pdf(src, dest)
    assert dest.is_file()
    assert actions
    assert meta.get("mode") in ("exiftool", "stdlib-xmp", "copy")


def test_clean_container_accepts_explicit_fmt(tmp_path: Path):
    """A .bak source with no detectable magic bytes still cleans when fmt is pinned."""
    src = tmp_path / "backup.md.bak"
    src.write_text("---\ngenerator: OpenAI\n---\nHi\u200b\n", encoding="utf-8")
    dest = tmp_path / "out.md"
    result = clean_container(src, dest, fmt="markdown")
    assert result["format"] == "markdown"
    body = dest.read_text(encoding="utf-8")
    assert "generator" not in body
    assert "\u200b" not in body


@pytest.mark.parametrize(
    "ext,make_bytes",
    [
        (
            "md",
            (Path(__file__).resolve().parent / "fixtures" / "sample_ai.md").read_bytes,
        ),
        (
            "html",
            (Path(__file__).resolve().parent / "fixtures" / "sample_ai.html").read_bytes,
        ),
        (
            "svg",
            (Path(__file__).resolve().parent / "fixtures" / "sample_meta.svg").read_bytes,
        ),
        ("docx", _make_docx_with_app),
        ("odt", _make_odt),
    ],
)
def test_clean_file_in_place_for_every_container_ext(tmp_path: Path, ext: str, make_bytes):
    path = tmp_path / f"a.{ext}"
    path.write_bytes(make_bytes())
    r = _run("clean_file.py", str(path), "--in-place", "--json")
    assert r.returncode == 0, r.stderr
    assert path.with_suffix(path.suffix + ".bak").is_file()
    data = json.loads(r.stdout)
    assert data["kind"] == "container"
    assert (
        data["format"]
        == {"docx": "docx", "odt": "odt", "svg": "svg", "md": "markdown", "html": "html"}[ext]
    )


def test_container_inspectors_survive_malformed_zip():
    # A truncated or garbage container degrades to a clear finding instead of
    # raising, for docx, odt, and format detection.
    truncated = bytes([0x50, 0x4B, 0x03, 0x04]) + bytes(8)
    garbage = b"not a zip at all"
    for data in (truncated, garbage):
        assert inspect_docx(data) == (False, False, ["not a valid DOCX zip"], {})
        assert inspect_odt(data) == (False, False, ["not a valid ODT zip"], {})
        assert detect_container_format(Path("x.bin"), data) == "unknown"


def test_zip_budget_rejection_propagates_from_inspect(monkeypatch):
    # A refused zip bomb must propagate the same way it does out of clean_*,
    # not be reported as an unparseable container.
    import container_meta

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
    monkeypatch.setattr(container_meta, "MAX_ZIP_DECOMPRESSED_BYTES", 1)
    with pytest.raises(container_meta.ZipBudgetExceeded):
        inspect_docx(buf.getvalue())


def test_inspect_container_shares_zip_budget_across_scans(monkeypatch):
    # The body Layer-A scan must share the format inspector's decompression
    # budget, so an archive of ~half-cap metadata + ~half-cap body XML cannot
    # decompress both past the processing cap (#312 review).
    import container_meta

    def make_docx(member_len: int) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("docProps/core.xml", b" " * member_len)
            zf.writestr("word/document.xml", b"<w:document>" + b" " * member_len + b"</w:document>")
        return buf.getvalue()

    cap = 1000
    member = 600  # each member fits under the cap; the two together do not
    assert member < cap and 2 * member > cap
    monkeypatch.setattr(container_meta, "MAX_ZIP_DECOMPRESSED_BYTES", cap)
    with pytest.raises(container_meta.ZipBudgetExceeded):
        inspect_container(Path("x.docx"), data=make_docx(member))
    # A single small member stays under the cumulative cap.
    rep = inspect_container(Path("x.docx"), data=make_docx(100))
    assert rep.layer_a_total == 0


def test_inspect_odt_content_xml_not_rejected_at_budget_boundary(monkeypatch):
    # ODT content.xml is the visible body. Its bytes must not be charged to the
    # shared budget by both inspect_odt and the body Layer-A scan, or a
    # content.xml just under the cap is falsely rejected with ZipBudgetExceeded
    # (#312 review).
    import container_meta

    def make_odt(content_len: int) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("mimetype", "application/vnd.oasis.opendocument.text")
            zf.writestr("meta.xml", "<office:document-meta/>")
            zf.writestr("META-INF/manifest.xml", "<manifest:manifest/>")
            zf.writestr(
                "content.xml",
                b"<office:document-content>" + b" " * content_len + b"</office:document-content>",
            )
        return buf.getvalue()

    cap = 1000
    content = 600  # fits under the cap once; would exceed it if charged twice
    assert content < cap and 2 * content > cap
    monkeypatch.setattr(container_meta, "MAX_ZIP_DECOMPRESSED_BYTES", cap)
    rep = inspect_container(Path("x.odt"), data=make_odt(content))
    assert rep.format == "odt"


def test_zip_budget_rejection_propagates_from_detect_container_format_mimetype(monkeypatch):
    import container_meta

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
    monkeypatch.setattr(container_meta, "MAX_ZIP_DECOMPRESSED_BYTES", 5)
    with pytest.raises(container_meta.ZipBudgetExceeded):
        detect_container_format(Path("x.bin"), buf.getvalue())


def test_docx_clean_preserves_ooxml_appversion_schema_validity():
    """clean_docx preserves AppVersion while scrubbing application provenance (#283)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>""",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello world</w:t></w:r></w:p></w:body></w:document>',
        )
        zf.writestr(
            "docProps/core.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:creator>Test Author</dc:creator>
  <dc:description>Generated Document</dc:description>
</cp:coreProperties>""",
        )
        zf.writestr(
            "docProps/app.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
  <Application>Microsoft Macintosh Word</Application>
  <AppVersion>16.0000</AppVersion>
  <Company>Test Corp</Company>
  <Manager>Test Manager</Manager>
</Properties>""",
        )
    data = buf.getvalue()
    cleaned, actions = clean_docx(data)
    assert any("scrub docProps/core.xml field dc:creator" in a for a in actions)
    assert any("scrub docProps/app.xml field Application" in a for a in actions)
    assert any("scrub docProps/app.xml field Company" in a for a in actions)
    assert any("scrub docProps/app.xml field Manager" in a for a in actions)
    assert not any("AppVersion" in a for a in actions)

    with zipfile.ZipFile(io.BytesIO(cleaned)) as zf:
        app = zf.read("docProps/app.xml").decode("utf-8")
        assert "<Application></Application>" in app or "<Application/>" in app
        assert "<AppVersion>16.0000</AppVersion>" in app
        assert "<Company></Company>" in app or "<Company/>" in app
        assert "<Manager></Manager>" in app or "<Manager/>" in app


# ---------------------------------------------------------------------------
# HTML / Markdown provenance comments
# ---------------------------------------------------------------------------


def test_html_ai_provenance_comment_detected_and_cleaned():
    html = (
        "<html><body><!-- generated by ChatGPT --><p>Hi</p>"
        "<!-- Made with Claude Sonnet --><!-- footer --></body></html>"
    )
    _c2, has_ai, findings, _ = inspect_html(html)
    assert has_ai
    assert sum(f.startswith("comment:") for f in findings) == 2
    cleaned, actions = clean_html(html)
    assert "ChatGPT" not in cleaned
    assert "Claude" not in cleaned
    assert "<!-- footer -->" in cleaned
    assert "<p>Hi</p>" in cleaned
    assert "drop AI provenance comment x2" in actions


@pytest.mark.parametrize(
    "comment",
    [
        "<!-- generated by Jekyll -->",
        "<!-- START doctoc generated TOC please keep comment here -->",
        "<!-- nav starts here -->",
    ],
)
def test_html_non_ai_comments_kept(comment):
    html = f"<html><body>{comment}<p>Hi</p></body></html>"
    _c2, has_ai, _findings, _ = inspect_html(html)
    assert not has_ai
    cleaned, _actions = clean_html(html)
    assert cleaned == html


def test_html_c2pa_comment_sets_c2pa_flag():
    has_c2pa, has_ai, _f, _ = inspect_html("<!-- C2PA manifest attached --><p>x</p>")
    assert has_c2pa and has_ai


def test_html_provenance_comment_unicode_offsets():
    html = "<p>Café 🥋 naïve</p><!-- AI-generated with GPT-4o --><p>ünï 😀</p>"
    cleaned, _actions = clean_html(html)
    assert cleaned == "<p>Café 🥋 naïve</p><p>ünï 😀</p>"


def test_markdown_provenance_comment_cleaned_outside_fences_only():
    md = (
        "# Title 🥋\n\n"
        "<!-- written by Claude -->\n"
        "Body.\n\n"
        "```html\n<!-- generated by ChatGPT: example code -->\n```\n\n"
        "~~~\n<!-- claude inside tilde fence -->\n~~~\n\n"
        "<!-- TODO: add photo -->\n"
    )
    _c2, has_ai, findings, _ = inspect_markdown(md)
    assert has_ai
    assert sum(f.startswith("comment:") for f in findings) == 1
    cleaned, actions = clean_markdown(md)
    assert "written by Claude" not in cleaned
    assert "<!-- generated by ChatGPT: example code -->" in cleaned
    assert "<!-- claude inside tilde fence -->" in cleaned
    assert "<!-- TODO: add photo -->" in cleaned
    assert "drop AI provenance comment x1" in actions


def test_markdown_unclosed_fence_is_left_alone():
    md = "<!-- by Claude -->\n```\n<!-- by Claude -->\n"
    cleaned, _actions = clean_markdown(md)
    assert cleaned == "\n```\n<!-- by Claude -->\n"


def test_markdown_fence_line_with_trailing_text_does_not_close():
    md = "```\nx\n``` not a close\n<!-- by Claude -->\n```\n<!-- by Claude -->\n"
    cleaned, _actions = clean_markdown(md)
    assert cleaned == "```\nx\n``` not a close\n<!-- by Claude -->\n```\n\n"


def test_markdown_backtick_info_string_with_backtick_is_not_a_fence():
    md = "``` a`b\n<!-- by Claude -->\n"
    cleaned, _actions = clean_markdown(md)
    assert cleaned == "``` a`b\n\n"


def test_markdown_frontmatter_and_comment_both_cleaned():
    md = "---\ngenerator: ChatGPT\ntitle: Post\n---\n<!-- Gemini draft -->\nBody\n"
    cleaned, _actions = clean_markdown(md)
    assert "ChatGPT" not in cleaned
    assert "Gemini" not in cleaned
    assert "title: Post" in cleaned
    assert "Body" in cleaned


@pytest.mark.parametrize(
    ("filename", "owner_filename"),
    [
        ("report.docx", "~$report.docx"),
        ("quarterly-report.docx", "~$arterly-report.docx"),
    ],
)
def test_clean_file_refuses_open_office_document_before_backup(
    tmp_path: Path, filename: str, owner_filename: str
):
    path = tmp_path / filename
    original = _make_docx_with_app()
    path.write_bytes(original)
    (tmp_path / owner_filename).write_text("office owner", encoding="utf-8")

    result = _run("clean_file.py", str(path), "--in-place", "--json")

    assert result.returncode == 2
    assert "Office owner file exists" in result.stderr
    assert path.read_bytes() == original
    assert not path.with_suffix(path.suffix + ".bak").exists()


def test_clean_container_refuses_open_office_document(tmp_path: Path):
    path = tmp_path / "open.docx"
    dest = tmp_path / "cleaned.docx"
    path.write_bytes(_make_docx_with_app())
    (tmp_path / "~$open.docx").write_text("office owner", encoding="utf-8")

    with pytest.raises(ValueError, match="owner file exists"):
        clean_container(path, dest)

    assert not dest.exists()


def test_unknown_extension_html_with_svg_sniffs_as_html():
    """An unknown-extension HTML document containing inline SVG sniffs as HTML, not SVG."""
    data = (
        b"<!DOCTYPE html>\n"
        b'<html><head><meta name="generator" content="Claude"></head>\n'
        b'<body><svg width="10" height="10"><circle r="4"/></svg>\n'
        b"<p>hello</p></body></html>"
    )
    assert detect_container_format(Path("page.hbs"), data) == "html"
    assert detect_container_format(Path("page"), data) == "html"

    # And an actual SVG still sniffs as SVG
    svg_data = b'<svg width="10" height="10"><circle r="4"/></svg>'
    assert detect_container_format(Path("icon"), svg_data) == "svg"


def test_self_closing_xml_text_tags_do_not_corrupt_office_or_odt():
    import xml.etree.ElementTree as ET

    from container_meta import (
        _scrub_docx_text,
        _scrub_odt_text,
        _scrub_pptx_text,
        _scrub_xlsx_text,
    )

    docx_xml = (
        '<?xml version="1.0"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p>"
        "<w:r><w:t/></w:r>"
        "<w:r><w:rPr><w:b/></w:rPr><w:t>Hello\u200bWorld</w:t></w:r>"
        "</w:p></w:body></w:document>"
    )
    cleaned_docx, removed, _ = _scrub_docx_text(docx_xml)
    assert removed == 1
    assert "<w:t/>" in cleaned_docx
    assert "&lt;/w:r&gt;" not in cleaned_docx
    ET.fromstring(cleaned_docx)  # noqa: S314

    xlsx_xml = (
        '<?xml version="1.0"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<si><t/></si><si><t>Quarterly\u200bReport</t></si>"
        "</sst>"
    )
    cleaned_xlsx, removed, _ = _scrub_xlsx_text(xlsx_xml)
    assert removed == 1
    assert "<t/>" in cleaned_xlsx
    assert "QuarterlyReport" in cleaned_xlsx
    ET.fromstring(cleaned_xlsx)  # noqa: S314

    pptx_xml = (
        '<?xml version="1.0"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<a:r><a:t/></a:r><a:r><a:t>Slide\u200bTitle</a:t></a:r>"
        "</p:sld>"
    )
    cleaned_pptx, removed, _ = _scrub_pptx_text(pptx_xml)
    assert removed == 1
    assert "<a:t/>" in cleaned_pptx
    assert "SlideTitle" in cleaned_pptx
    ET.fromstring(cleaned_pptx)  # noqa: S314

    odt_xml = (
        '<?xml version="1.0"?>'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        '<text:p text:style-name="Standard"/>\n'
        '<text:p text:style-name="Standard">Hello\u200bWorld</text:p>'
        "</office:document-content>"
    )
    cleaned_odt, removed, _ = _scrub_odt_text(odt_xml)
    assert removed == 1
    assert '<text:p text:style-name="Standard"/>' in cleaned_odt
    assert "HelloWorld" in cleaned_odt
    ET.fromstring(cleaned_odt)  # noqa: S314


def test_self_closing_xml_metadata_tags_do_not_swallow_epub_or_svg():
    import xml.etree.ElementTree as ET

    from container_meta import _scrub_epub_opf

    opf = (
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<meta name="cover" content="cover-img"/>'
        '<dc:identifier id="uid">urn:uuid:1234</dc:identifier>'
        "<dc:title>My Great Novel</dc:title>"
        "<dc:language>en</dc:language>"
        "<dc:creator/>"
        "<dc:title>Subtitle</dc:title>"
        "<dc:creator>Claude</dc:creator>"
        '<meta property="generator">Claude</meta>'
        "</metadata></package>"
    )
    cleaned_opf, _actions = _scrub_epub_opf(opf)
    assert "My Great Novel" in cleaned_opf
    assert "urn:uuid:1234" in cleaned_opf
    assert '<meta name="cover" content="cover-img"/>' in cleaned_opf
    assert "Subtitle" in cleaned_opf
    assert "Claude" not in cleaned_opf
    ET.fromstring(cleaned_opf)  # noqa: S314

    svg = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<metadata/><rect width="10" height="10"/><metadata>Claude</metadata>'
        b"</svg>"
    )
    cleaned_svg, _actions = clean_svg(svg)
    assert b'<rect width="10" height="10"/>' in cleaned_svg
    assert b"Claude" not in cleaned_svg
    ET.fromstring(cleaned_svg)  # noqa: S314

    svg_quoted = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<metadata data-note="/>"/>'
        b'<rect width="10" height="10"/>'
        b'<metadata data-note="/>">Claude</metadata>'
        b"</svg>"
    )
    cleaned_svg_quoted, _actions = clean_svg(svg_quoted)
    assert b'<rect width="10" height="10"/>' in cleaned_svg_quoted
    assert b"Claude" not in cleaned_svg_quoted
    ET.fromstring(cleaned_svg_quoted)  # noqa: S314

    opf_quoted = (
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:creator data-note="/>"/>'
        "<dc:title>Kept Title</dc:title>"
        '<dc:creator data-note="/>">Claude</dc:creator>'
        "</metadata></package>"
    )
    cleaned_opf_quoted, _actions = _scrub_epub_opf(opf_quoted)
    assert "Kept Title" in cleaned_opf_quoted
    assert "Claude" not in cleaned_opf_quoted
    ET.fromstring(cleaned_opf_quoted)  # noqa: S314


def test_self_closing_xml_scanners_stay_linear_on_repeated_openers():
    import time

    from container_meta import _scrub_docx_text, _scrub_epub_opf

    for payload in (
        "<w:t " * 8000 + "/>",
        "<w:t " * 8000 + "/></w:t>",
        "<w:t " * 8000,
    ):
        t0 = time.perf_counter()
        out, removed, replaced = _scrub_docx_text(payload)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5, f"took {elapsed:.3f}s"
        assert out == payload
        assert removed == 0 and replaced == 0

    for payload in (
        "<dc:creator " * 8000 + "/>",
        "<dc:creator " * 8000 + "/></dc:creator>",
    ):
        t0 = time.perf_counter()
        out, _actions = _scrub_epub_opf(payload)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5, f"took {elapsed:.3f}s"
        assert out == payload

    svg_flood = b"<metadata " * 8000 + b"/></metadata>"
    t0 = time.perf_counter()
    cleaned_svg, _actions = clean_svg(svg_flood)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"took {elapsed:.3f}s"
    assert cleaned_svg == svg_flood
