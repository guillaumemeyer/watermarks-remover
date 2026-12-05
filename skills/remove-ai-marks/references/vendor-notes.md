# Vendor notes (public / class-level)

This skill targets **mark classes**, not reverse-engineered private detectors. Details below are from public docs and the research literature. Algorithms may change.

## Industry two-layer model (context)

Product and regulatory guidance often frames AI disclosure as:

1. **C2PA Content Credentials** — signed, hard-bound metadata (easy to strip; what this skill removes).
2. **Imperceptible watermark** (SynthID-class) — survives strip/re-upload; includes **soft binding** that can re-attach a remote C2PA manifest.

See: [Institute of AI PM — C2PA and SynthID guide](https://www.institutepm.com/knowledge-hub/ai-content-provenance-watermarking) (SB 942 / EU AI Act Art. 50 framing). This project only implements the **hard-bound / Unicode / rewrite** side of that stack.

## Anthropic / Claude

- **Embedded text watermarks** at model level (imperceptible; survive copy-paste). Public description matches **statistical token-sampling** class, not only Unicode.
- **C2PA Content Credentials** on supported files (e.g. PNG, JPEG, SVG).
- Models launched on/after **2026-08-02**: marking at launch; older models in transition; **worldwide**.
- Detection APIs for third parties: described as forthcoming.
- Caveats: mark ⇒ may have been processed by Claude; no mark ≠ human-only; proofreading can stamp human text.

**Skill mapping:** Layer A (Unicode hygiene) + Layer B (rewrite) + container/image C2PA strip.

Source: [How Claude marks AI-generated content](https://support.claude.com/en/articles/16266773-how-claude-marks-ai-generated-content).

## Google Gemini / SynthID-Text

- Nature 2024 paper: *Scalable watermarking for identifying large language model outputs* (SynthID-Text).
- **Generative watermarking**: modifies next-token sampling (Tournament sampling); detection uses a scoring function + key; no need for the LLM at detect time.
- Paper also taxonomizes:
  - **Edit-based** (Unicode / synonym rules) → our Layer A (+ Layer B for synonyms)
  - **Data-driven / backdoor** (trigger phrases) → **out of scope**
  - **Generative** (sampling) → Layer B best-effort
- Productionized in Gemini-scale systems; open research code exists, but **production keys are not public** — this skill does **not** ship a SynthID detector.
- **Confirmed watermarked (Aug 19, 2026):** Google staff confirmed on the AI Developers Forum that text generated via the Gemini API **is** SynthID-watermarked, correcting their Aug 5 statement; the confirmation extends to Google AI Studio and Antigravity. No public detection route exists: `DETECT_TEXT_WATERMARK` is rejected on current (3.x) models and the SynthID Detector portal is waitlist-only. The `gemini-synthid-text` vendor detector stays **removed** (no usable endpoint); re-add it if Google exposes detection again (e.g. via Vertex AI). ([Google AI forum, post 4](https://discuss.ai.google.dev/t/does-gemini-api-text-output-carry-synthid-watermarking-gemini-2-5-flash-lite-gemini-3-1-flash-lite-eu-ai-act-art-50-2/177241/4))
- Optional external verification harness: [`THU-BPM/MarkLLM`](https://github.com/THU-BPM/MarkLLM) (Apache-2.0) reimplements SynthID-Text among other schemes with configurable keys; wired as `detect_text_watermark.py` / `rewrite_text.py --markllm-scheme`. Same-config-only — it verifies a mark you generated under a known config, not Google's production keying.
- Current frontier production watermarks are **token-by-token** (streaming constraint); paragraph-level robust methods (SemStamp / PostMark) are not deployed yet, which keeps paraphrase-class attacks effective today.
- Optional external reference: [`aloshdenny/reverse-SynthID`](https://github.com/aloshdenny/reverse-SynthID) provides a reverse-engineered pixel-domain scorer. It is **not bundled** here, is best-effort, and is under a non-commercial Research License; it is not the official Google detector.
- Optional pixel-domain removal: [`mertizci/noai-watermark`](https://github.com/mertizci/noai-watermark)'s CtrlRegen profile is wired through `clean_image.py --remove-pixel ctrlregen` / `clean_ctrlregen.py`. It is **not bundled** (no LICENSE file → all-rights-reserved), and no local detector certifies the result; the official Google check is the final authority. For Tree-Ring-class marks, the optional MarkDiffusion harness (`markdiffusion_harness.py`, Apache-2.0) adds a same-scheme detector and a blind-regeneration removal engine (`--remove-pixel diffusion`) — see `references/markdiffusion.md`.

**Skill mapping:** same Layer B rewrite attacks (paraphrase / back-translate / structural) used in the literature against sampling watermarks.

## Mistral / Keyrings + TextOrca (since 2026-12-02)

- **Output marking, two layers:** a statistical text/speech **watermark** plus
  signed **C2PA Content Credentials** on supported files (PDF, PNG, JPEG, WAV,
  MP3, FLAC, …). Generated images use a third-party provider that adds its own
  marking. Vibe marks eligible outputs always on, but the **Vibe CLI does not
  watermark text**. Studio and the API are **off by default**; the API opts
  in per request with `"watermarking": true`. OCR, speech-to-text, source code,
  and uploaded content are not marked. Opus, PCM, and streamed speech carry the
  watermark but no Content Credentials.
- **Keyrings** (text watermark): distortion-free sampling. Each token is drawn
  with the Gumbel-max trick using Gumbel noise from a secret PRF keyed on the
  preceding tokens, so each step keeps the model's exact next-token law. A bank
  of `L` keyrings × `m` keys samples one hidden keyring per request, restoring
  diversity across repeated prompts; optional Gaussian-copula mixing trades a
  little detection power for more diversity. Supports speculative decoding; the
  guarantees are machine-checked in Lean 4 + Mathlib.
- **TextOrca** (detector): returns a grounded conservative p-value (weighted
  sum of exponentials with a closed-form tail), needs no calibration, and also
  scores TextSeal outputs. Mistral reports 91–95% detection at 0.1% FPR on
  256-token outputs, ahead of SynthID-Text, textGrain, and TextSeal-2 at matched
  diversity cost.
- **Verification:** `POST https://api.mistral.ai/v1/watermarking/detect` with a
  text JSON body or one multipart `file` (exactly one, no other fields).
  Returns `watermarked` and `metadata_valid` (each a string: `"true"`,
  `"false"`, or empty/null when it does not apply or the check could not run —
  for example, unreadable PDF text) plus reasons that explain the verdict. API
  key required, not billed. The public page `https://mistral.ai/verify` checks
  a file for both layers without a key; for text it reads only a PDF. The API
  checks only Serverless and Private Cloud output — it cannot check self-hosted
  content signed with your own keys.
- **C2PA caveat:** generic C2PA tools may show Mistral Content Credentials as
  "untrusted" when the signer is not on the C2PA trust list. That does not mean
  the manifest is invalid; Mistral's own API trusts Mistral signatures. C2PA
  tools read metadata only and cannot detect the watermark.
- **Open-weight models:** watermarking is a property of the inference engine,
  not the weights. Mistral implemented Keyrings in vLLM; other engines
  (vLLM-Omni, SGLang) ship their own schemes.
- **Removal mapping:** Layer B rewrite (paraphrase / back-translation /
  structural) is the attack on the watermark; the container cleaners remove the
  C2PA layer where their prerequisites are met. For PDF, a strip without `qpdf`
  can leave the original metadata bytes recoverable — check the cleaning report
  for what was actually removed. Short text (< ~200 tokens) is hard to detect
  reliably, and edits can dilute the signal, but detection can still succeed;
  a "not detected" result does not prove the mark is gone. Use Mistral's
  detector before/after to measure, and report it as a vendor oracle only for
  Mistral Serverless/Private Cloud output.

Source: [Keyrings and TextOrca](https://mistral.ai/news/keyrings-textorca-watermark/),
[content authenticity announcement](https://mistral.ai/news/content-authenticity/),
[output-marking docs](https://docs.mistral.ai/resources/ai-act-output-marking),
[API usage](https://docs.mistral.ai/inference/watermarking).

## OpenAI / ChatGPT

- Public provenance often surfaces as **labels**, **C2PA / Content Credentials** on some media exports, and product UI disclosure — not a fully public text-sampling watermark spec comparable to SynthID-Text.
- Treat **file metadata / C2PA** as in-scope when present; treat any **unpublished** text watermark as the same statistical class → Layer B only, best-effort.
- Do not invent algorithm claims.

**Skill mapping:** container/image metadata strip + Layer A/B on text.

## Open-weight / open-LLM (Kirchenbauer-style)

- Classic green-list / red-list sampling bias (Kirchenbauer et al.) and variants.
- Detectable with the **key** and tokenizer; removal still relies on heavy paraphrase or regeneration.
- Optional external harness: `MarkLLM` (`detect_text_watermark.py --scheme kgw`) reproduces KGW detection under a config you control, for controlled before/after experiments.

**Skill mapping:** Layer B multi-pass; prefer rewrite with a **different** model family when possible.

## Cross-vendor hygiene rule

| Suspected origin | Prefer rewrite backend |
| --- | --- |
| Claude | Non-Claude (local Ollama, other API) |
| Gemini | Non-Gemini |
| Mistral | Non-Mistral (local Ollama, other API) |
| OpenAI | Non-OpenAI |
| Unknown | Local open-weight if available |

Prefer local open-weight backends and avoid any known-watermarked vendor, not
just the suspected origin. Then re-run Layer A on the rewritten text.
