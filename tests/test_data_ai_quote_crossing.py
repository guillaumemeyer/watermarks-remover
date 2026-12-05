"""Regression tests for quote-crossing `data-ai*` attribute values (#415).

``[^"']*`` stopped a value at the first quote of *either* kind, so
``data-ai-summary="Bob's review"`` matched only as far as ``Bob'`` and
``clean_html`` deleted that truncated span - leaving ``s review"`` behind as
stray markup inside the tag. The ``<meta content>`` scan was fixed the same way
in #373 / #401; the ``data-ai*`` branch kept the flat character class.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from container_meta import clean_html, inspect_html

# A double-quoted value holding an apostrophe, and its mirror image.
APOSTROPHE = """<div class="wrap" data-ai-summary="Bob's review of the page">text</div>"""
DOUBLE_QUOTE = """<div class="wrap" data-ai-note='say "hi" now'>text</div>"""


def test_double_quoted_value_with_apostrophe_is_dropped_whole():
    out, actions = clean_html(APOSTROPHE)
    assert out == '<div class="wrap">text</div>'
    assert actions == ["drop data-ai* attributes x1"]


def test_single_quoted_value_with_double_quote_is_dropped_whole():
    out, actions = clean_html(DOUBLE_QUOTE)
    assert out == '<div class="wrap">text</div>'
    assert actions == ["drop data-ai* attributes x1"]


def test_recorded_sample_is_not_truncated():
    _, has_ai, findings, _ = inspect_html(APOSTROPHE)
    assert has_ai is True
    assert findings == ["""attr: data-ai-summary="Bob's review of the page\""""]


def test_plain_attribute_still_dropped():
    out, actions = clean_html('<div class="wrap" data-ai-generated="yes">text</div>')
    assert out == '<div class="wrap">text</div>'
    assert actions == ["drop data-ai* attributes x1"]


def test_neighbouring_attributes_survive():
    out, actions = clean_html('<div data-ai="x" data-ai-model="gpt" class="z">t</div>')
    assert out == '<div class="z">t</div>'
    assert actions == ["drop data-ai* attributes x2"]


def test_lookalike_attributes_are_untouched():
    # Regression guard for #395: `data-aid` / `data-airline` are not provenance.
    html = '<div data-aid="1" data-airline="x">text</div>'
    out, actions = clean_html(html)
    assert out == html
    assert actions == ["no HTML AI meta removed"]
    _, has_ai, findings, _ = inspect_html(html)
    assert has_ai is False
    assert findings == []


def test_value_containing_a_line_feed_is_dropped_whole():
    # The attribute walk follows the quoted value across a line break; a
    # document-scanning regex without re.S reported nothing here.
    html = '<div class="wrap" data-ai-summary="first line\nsecond line">text</div>'
    out, actions = clean_html(html)
    assert out == '<div class="wrap">text</div>'
    assert actions == ["drop data-ai* attributes x1"]
    _, has_ai, findings, _ = inspect_html(html)
    assert has_ai is True
    assert findings == ['attr: data-ai-summary="first line\nsecond line"']


def test_value_containing_a_greater_than_sign_is_dropped_whole():
    html = '<div data-ai-note="a > b">text</div>'
    out, actions = clean_html(html)
    assert out == "<div>text</div>"
    assert actions == ["drop data-ai* attributes x1"]


def test_data_ai_text_inside_another_attribute_value_is_not_an_attribute():
    # From the review: removing from the document scan deleted the paragraph
    # and the tags between the fake attribute and its closing quote.
    html = '<div title=\' data-ai="example\'>Keep this paragraph.</div><p title="note">Tail</p>'
    out, actions = clean_html(html)
    assert out == html
    assert actions == ["no HTML AI meta removed"]
    _, has_ai, findings, _ = inspect_html(html)
    assert has_ai is False
    assert findings == []


def test_a_real_attribute_after_a_fake_one_inside_a_value_is_removed_alone():
    html = '<div title="x data-ai=\'y\' z" data-ai-model="gpt">body</div><p>Tail</p>'
    out, actions = clean_html(html)
    assert out == "<div title=\"x data-ai='y' z\">body</div><p>Tail</p>"
    assert actions == ["drop data-ai* attributes x1"]


def test_an_apostrophe_in_an_unquoted_value_does_not_hide_later_tags():
    # The tag-end scanner used to read the apostrophe in `title=it's` as an
    # opening quote and run to EOF, so the data-ai attribute after it was
    # invisible to both inspection and cleaning.
    html = '<p title=it\'s>Intro</p><div data-ai-model="gpt">Keep</div>'
    out, actions = clean_html(html)
    assert out == "<p title=it's>Intro</p><div>Keep</div>"
    assert actions == ["drop data-ai* attributes x1"]
    _, has_ai, findings, _ = inspect_html(html)
    assert has_ai is True
    assert findings == ['attr: data-ai-model="gpt"']


def test_a_greater_than_inside_a_quoted_value_does_not_end_the_tag():
    html = '<div data-ai-note="a > b" class="x">text</div><p>Tail</p>'
    out, actions = clean_html(html)
    assert out == '<div class="x">text</div><p>Tail</p>'
    assert actions == ["drop data-ai* attributes x1"]


def test_a_self_closing_script_tag_with_an_apostrophe_terminates():
    # `_script_tag_is_jsonld` used to stop on the self-closing slash without
    # advancing, so this input hung both inspect_html and clean_html.
    html = "<script title=it's />let n = 1;</script><p>Keep</p>"
    out, actions = clean_html(html)
    assert out == html
    assert actions == ["no HTML AI meta removed"]
    _, has_ai, findings, _ = inspect_html(html)
    assert has_ai is False
    assert findings == []


def test_a_quoted_self_closing_script_tag_terminates():
    html = '<script title="x" />let n = 1;</script><p>Keep</p>'
    out, actions = clean_html(html)
    assert out == html
    assert actions == ["no HTML AI meta removed"]


def test_raw_text_content_cannot_swallow_the_next_element():
    # A quote inside `<textarea>` content used to open a value in the tag-end
    # scan and run past the real `</textarea>`, hiding the following div.
    html = '<textarea><img src="</textarea><div data-ai-model="gpt">Body</div>'
    out, actions = clean_html(html)
    assert out == '<textarea><img src="</textarea><div>Body</div>'
    assert actions == ["drop data-ai* attributes x1"]
    _, has_ai, findings, _ = inspect_html(html)
    assert has_ai is True
    assert findings == ['attr: data-ai-model="gpt"']
