# Provenance and metadata limitations

## Distinguish the layers

- **Unicode artifacts:** Invisible or unusual code points can be inspected
  deterministically. Their presence does not establish who created a file.
- **Statistical text watermarking:** Token-sampling signals may be affected by
  rewriting, but a rewrite is not proof of removal. Secret-key schemes cannot
  generally be validated without the relevant detector or key.
- **File metadata:** EXIF, XMP, document properties, container metadata, and
  Content Credentials are separate structures. Removing one does not prove
  that every other structure has been removed.
- **Authorship and authenticity:** Metadata inspection cannot prove that a
  person wrote the content. Missing metadata does not prove human authorship.

## Consent and preservation

Metadata can carry useful information: creator identity, timestamps, software
history, licensing, provenance, and Content Credentials. Explain the likely
consequences before removal. Inspect first by default, retain an untouched
original, and save a separate output unless the user explicitly requests
in-place modification.

Do not remove provenance from a third party's work without authorisation.
Do not remove signatures, audit records, or legally required information
without establishing that the user is authorised and that removal is
appropriate.

## JPEG scope limitations

The current `remove-ai-marks` JPEG cleaner does not expose a verified EXIF-only operation that guarantees preservation of all unrelated JPEG metadata. Its default broad cleanup may remove non-APP0 application segments and JPEG comments. The `keep_non_ai_metadata` option is not an EXIF-only guarantee and may still remove provenance-related segments.

For an EXIF-only request, do not use that cleaner. Leave the file unchanged and explain the limitation. A broader cleanup requires separate, explicit consent after explaining the additional metadata classes that may be removed. Image readability and successful EXIF removal do not prove preservation of unrelated metadata.

## Verification language

Use precise statements such as:

- "The inspected EXIF fields were removed from the output."
- "The available inspection did not find an embedded C2PA manifest."
- "The tool did not inspect every possible metadata structure."
- "The output was re-opened and the visible content was checked."

Avoid unqualified statements such as "all metadata is gone", "the file is
untraceable", "the watermark is removed", or "the document is undetectable"
unless a defined, testable scope supports that exact claim.

## Format-specific uncertainty

Container formats can include nested files, sidecars, embedded previews,
signatures, manifests, and application-specific properties. A successful
operation on one metadata family does not establish that all nested or
proprietary metadata was handled. Report unsupported formats and tool
limitations rather than guessing.
