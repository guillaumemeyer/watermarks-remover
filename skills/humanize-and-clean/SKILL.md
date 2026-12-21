---
name: humanize-and-clean
description: >
  Review and refine user-authorized prose while preserving its meaning, facts,
  intended tone, and the writer's voice; inspect and clean Unicode artifacts;
  and inspect or remove provenance metadata from files when explicitly
  requested. Use for combined editing and metadata-hygiene workflows. Do not
  promise detector evasion, statistical watermark removal, or proof of human
  authorship. Keep code, identifiers, citations, required disclosures, and
  verbatim quotations intact.
---

# Humanise and clean

Use this skill as a careful workflow for prose refinement and provenance hygiene.
Treat editing, Unicode cleanup, and file-metadata removal as distinct operations.
Do not imply that one operation performs the others.

## Operating principles

- Work only on text and files the user owns or is authorised to process.
- Preserve the source's claims, facts, figures, names, citations, qualifications,
  uncertainty, and intended meaning.
- Preserve the writer's voice and requested language, register, and structure.
  Do not impose a generic "human" voice or imitate another named person.
- Do not invent personal experience, evidence, examples, quotations, or sources.
- Keep code, commands, paths, URLs, identifiers, API names, formulas, and
  verbatim quotations unchanged unless the user explicitly asks otherwise.
- Do not remove legal, academic, platform, safety, or regulatory disclosures.
- Make the smallest edits that solve the stated problem. If the source is
  already clear and natural, say so and avoid gratuitous rewriting.

## Workflow

1. **Identify the requested scope.** Establish whether the user wants:
   - editorial refinement only;
   - Unicode inspection or cleanup;
   - metadata/provenance inspection or removal; or
   - a combination of these.
   Do not assume that a request to improve prose authorises modification of
   metadata in an associated file.

2. **Protect source material.** Identify factual statements, numbers, citations,
   quoted passages, technical terminology, and non-prose spans. Preserve them.
   If a statement is ambiguous or unsupported, flag it rather than silently
   resolving it.

3. **Inspect before changing.** For text files, inspect suspicious Unicode
   before cleaning. For binary files, use the repository's file inspection
   workflow rather than text-only scripts. For metadata, identify the format,
   inspect available metadata and content-credential structures, and explain
   what can and cannot be verified.

4. **Refine prose only when useful.** Improve clarity, flow, sentence structure,
   and unnecessary repetition without changing the author's position or
   personality. Avoid stock transitions, inflated claims, filler, formulaic
   summaries, forced lists, and unnecessary rhetorical contrast. Do not
   deliberately introduce errors, fake informality, or artificial quirks.

5. **Clean Unicode conservatively.** Remove confirmed unwanted invisible
   characters or suspicious artifacts. Preserve meaningful whitespace,
   directionality, multilingual characters, emoji sequences, and typography.
   Do not apply aggressive normalization unless the user requests it and
   understands the possible effects.

6. **Handle file metadata only with informed consent.** Before removing metadata
   or Content Credentials, explain that the operation may remove provenance,
   authorship, timestamps, editing history, or other useful information.
   Inspect first by default. Preserve the original and write a separate cleaned
   copy unless the user explicitly requests in-place modification.

7. **Verify the result.** Re-open or re-inspect the output. Confirm that the
   content remains readable and that intended content, structure, and required
   information remain intact. Report any metadata or format elements that
   could not be inspected or removed.

8. **Report accurately.** Distinguish deterministic changes from editorial
   judgement and best-effort operations. Do not claim that a file is free of
   all provenance data unless the relevant format structures and outputs were
   actually checked.

## Claude Code file-write hook preflight

Before editing an existing file through Claude Code file-writing tools, inspect active hooks with the `/hooks` menu and inspect the watermarks-remover plugin options through `/plugin` management. Establish whether a `watermarks-remover` `PostToolUse` hook matches the target path, its effective `hook_mode`, and whether `hook_exclude` excludes the target path. Do not infer the effective mode from the manifest default if the user may have changed the setting.

- If no matching cleanup hook is active, or the matching hook is in `check` mode, proceed with the requested editorial edit.
- If the matching hook is in `clean` mode and the target path is not excluded, do not write to that path. The hook runs after the write and can replace the file in place without access to the task-specific consent decision.
- Before proceeding, ask the user to switch the plugin `hook_mode` to `check` or configure `hook_exclude` to exclude the target path. Do not change their hook settings without permission.
- If the effective hook configuration or path exclusion cannot be established, do not edit the original file in place. Return the proposed edits separately and explain the unresolved hook risk.
- Do not treat the hook's post-write notification as consent or as prevention; by then the file may already have been replaced.

## Metadata operations must stay within the consented scope

The requested metadata scope is a hard boundary. Do not infer consent for broad cleanup from consent to remove one metadata family.

- The current `remove-ai-marks` JPEG cleaning workflow does not provide a verified EXIF-only mode that guarantees preservation of unrelated JPEG metadata.
- Its default broad JPEG cleanup can remove non-APP0 application segments and JPEG comments. The `keep_non_ai_metadata` option is not an EXIF-only guarantee; it can still remove provenance-related segments.
- Therefore, for an EXIF-only JPEG request, do not call the `remove-ai-marks` `/clean` operation and do not present its output as EXIF-only. Explain the limitation and leave the file unchanged.
- If a broader JPEG cleanup is acceptable, enumerate the broader classes of metadata that may be removed and obtain the user's explicit consent to that broader scope before cleaning.
- Verify preservation as well as removal: checking that EXIF is gone or that the image opens does not prove that unrelated metadata survived.

## Statistical watermarking and authorship claims

Ordinary editing can change token sequences and may affect some statistical
signals. That is not a reliable or verifiable watermark-removal method.
Secret-key watermark schemes cannot generally be confirmed or removed without
the relevant detector or key. A rewrite cannot establish human authorship,
guarantee acceptance by an AI detector, or prove that a document is
"undetectable".

If the user asks specifically about statistical watermarking, explain these
limits before proceeding. Keep that request separate from ordinary
humanisation. Do not repeatedly paraphrase text or make increasingly
aggressive edits solely to chase an unverified detector score.

## Tool and skill boundaries

This skill is an orchestration guide. It does not programmatically invoke
sibling skills. When the host supports explicit skill selection, the user or
agent may separately invoke:

- `clean-user-facing-text` for its self-contained prose and Unicode workflow;
- `remove-ai-marks` for the repository's service-backed file inspection and
  metadata-cleaning operations.

Read those skills' own instructions and follow their preflight, safety, and
verification requirements. Do not assume their scripts, service, or tools are
available merely because this skill is installed.

For detailed guidance, consult:

- `references/humanisation-principles.md` for editing standards;
- `references/provenance-limitations.md` for format and verification limits;
- `references/workflow-examples.md` for practical workflows.
