# Workflow examples

## 1. Light editorial refinement

User asks: "Make this paragraph clearer, but keep my tone."

- Identify the intended audience and language from the source or request.
- Preserve all factual statements and the writer's point of view.
- Make only clarity and flow edits.
- Return the revised paragraph without claiming that it has been checked by
  an AI detector or passed through a Unicode filter.

## 2. Text-file Unicode hygiene

User asks: "Check this Markdown file for invisible characters."

- Inspect the file first using the repository's supported text inspection
  workflow.
- Review flagged positions in context, especially inside code, links, tables,
  and multilingual text.
- Clean only confirmed unwanted characters.
- Preserve the original and verify the resulting Markdown.

## 3. File metadata review

User asks: "Tell me what metadata this image contains."

- Inspect the image without modifying it.
- Summarise only fields actually returned by the inspection tools.
- Distinguish absent fields from fields the tool does not support.
- Do not infer the photographer, location, or editing history from missing
  metadata.

## 4. Metadata removal

User asks: "Remove the EXIF metadata from my photo."

- Confirm the user is authorised to modify the photo.
- Explain that EXIF may contain timestamps, device details, and location data.
- For JPEG files, do not use the current `remove-ai-marks` cleaner for an EXIF-only request: it cannot guarantee preservation of unrelated JPEG application segments and comments.
- Leave the JPEG unchanged unless the user explicitly approves the broader cleanup scope after its effects are explained.
- If the user approves broader cleanup, keep the original, create a separate output, and verify both the requested removal and any preservation requirements.

## 5. Combined prose and document cleanup

User asks: "Polish the report and remove unnecessary metadata."

- Treat editorial changes and metadata removal as two separately scoped tasks.
- Preserve claims, figures, citations, and required disclosures during editing.
- Ask before removing metadata if "unnecessary" is not sufficiently clear.
- Keep the source file, produce a separate output, and verify both the prose
  and metadata result.

## 6. Statistical watermark question

User asks: "Can you make this text pass an AI detector?"

- Explain that detector outcomes cannot be guaranteed and are not proof of
  authorship.
- Offer ordinary clarity and voice-preserving editing if that is the user's
  goal.
- Do not promise to defeat a detector or verify removal of a secret-key
  watermark.
