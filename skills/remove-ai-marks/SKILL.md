---
name: remove-ai-marks
description: >
  Remove multi-vendor AI provenance marks: invisible Unicode (Layer A), statistical
  text watermarks via rewrite (Layer B, always offer), and C2PA/EXIF/XMP/container
  metadata on PNG/JPEG/WebP/SVG/PDF/DOCX/XLSX/PPTX/ODT/EPUB/HTML/MD/TEX. Covers Claude, Gemini/SynthID-class,
  Mistral/Keyrings, OpenAI provenance, and open-LLM sampling marks. Use when the user asks to strip
  watermarks, remove C2PA/Content Credentials, clean AI metadata, remove invisible
  Unicode, anti-detect clean AI output, or runs /remove-ai-marks (aliases:
  /remove-claude-marks).
---

# Remove AI marks

Multi-vendor anti-detection hygiene for **text** (Unicode + statistical rewrite) and **files** (C2PA / AI metadata across common containers).

Read if needed:

- `references/mark-classes.md` — Unicode / sampling / C2PA / containers
- `references/vendor-notes.md` — Claude, Gemini/SynthID, Mistral, OpenAI, open-LLM
- `references/removal-matrix.md` — which layer when
- `references/ethics.md` — intended use
- `references/how-claude-marks.md` — Anthropic-specific detail
- `references/markdiffusion.md` — optional MarkDiffusion image harness (schemes, honesty caveats)

This skill is a **thin client**. All deterministic cleaning machinery runs in a
separate HTTP service (this repo's `service/`), so the agent host needs no
venvs or cleaning tools. Never run cleaning scripts directly.

Talk to the service through the bundled client **`scripts/wm.py`** (standard
library only, Python 3.10+), which lives in this skill's base directory. Call it
as `python -I "<skill-dir>/scripts/wm.py" ...`, with `py -I` on Windows when
`python` is missing. It builds the request, refuses to send a token over plain
remote HTTP, never follows redirects, writes the output file atomically, and
never prints the base64 payload. Raw `curl` is the fallback for hosts without
Python (see [HTTP API](#http-api-curl)). Do not inline base64 into a `curl -d`
argument: it fails on Windows for files over ~24 KB (32,767-character
command-line limit) and breaks the JSON when the file name contains a quote.

| Command | Does |
| --- | --- |
| `wm.py health` | preflight; exit 0 only when `/health` answers 200 |
| `wm.py start` | starts a loopback service when none answers (see [Auto-start](#auto-start)) |
| `wm.py capabilities` | `/capabilities` |
| `wm.py inspect FILE [--detect]` | `/inspect` (read-only) |
| `wm.py detect FILE` | `/detect` (read-only) |
| `wm.py clean FILE [-o OUT \| --in-place] [--force] [--option KEY=VALUE ...]` | `/clean`, writes `NAME.cleaned.EXT` by default and prints `{"output", "bytes_in", "bytes_out", "report"}` |

Exit codes: `0` success, `1` service unreachable or could not be started,
`2` request refused or invalid (an existing output without `--force`, a 400
from the service, a bad option). Exit codes 1 and 2 never modify any file.
`--option` values are parsed as JSON when possible (`--option
detect_after=true`, `--option deep_images=always`). `--name notes.txt` sets
the name sent to the service, which matters for extension-less temp files.

## Service access

Base URL comes from `WATERMARKS_SERVICE_URL`, default `http://127.0.0.1:8765`:

```bash
WM="${WATERMARKS_SERVICE_URL:-http://127.0.0.1:8765}"
```

The service is started either by the operator (`docker compose up -d`, or a
published GHCR image) or locally (`make serve`; on Windows without `make`,
`wm.py start`).

### Mandatory Preflight Check

**Always run this preflight before any inspect, detect, or clean command:**

```bash
AUTH_HEADER=()
if [ -n "$WATERMARKS_SERVER_API_KEY" ]; then
  if [[ "$WM" =~ ^http:// && ! "$WM" =~ ^http://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?(/|$) ]]; then
    echo "Refusing to send API key over plain remote HTTP: $WM" >&2
    exit 1
  fi
  AUTH_HEADER=(-H "Authorization: Bearer $WATERMARKS_SERVER_API_KEY")
fi
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 2 --max-time 5 \
  "${AUTH_HEADER[@]}" \
  "$WM/health")
test "$HTTP_STATUS" = "200"
# {"ok": true, "version": "..."}
```

With Python available, `python -I "<skill-dir>/scripts/wm.py" health` performs
this same check, API-key rule included. It exits 0 only when the service is up,
and otherwise prints the refusal notice below with `$WM` filled in. A service
that answers 401 is reported as "requires an API key" (exit 2), not as offline.

If `WATERMARKS_SERVER_API_KEY` is set on the service, every request (including
the health check and capabilities) needs `-H "Authorization: Bearer $WATERMARKS_SERVER_API_KEY"`. The default URL is
loopback; when the service runs on another host, set `WATERMARKS_SERVICE_URL`
to an `https://` URL so the token is not sent in cleartext, and do not add
`-L` (a redirect could forward the token to another host).

### Auto-start

When the preflight fails **and** `$WM` is a loopback URL (`127.0.0.1`,
`localhost`), try to start the service **once** before refusing:

```bash
python -I "<skill-dir>/scripts/wm.py" start
```

It does nothing when a service already answers. It needs a checkout of this
repository and looks for one in `--repo`, then `WATERMARKS_REPO`, then the
checkout the client itself sits in, then `~/watermarks-remover`. It uses
`docker compose up -d --no-build --pull never wr-core` when the Docker daemon
runs and the image is already present, because that image carries `exiftool`,
`qpdf`, and `ghostscript`. Otherwise it runs `service/scripts/server.py` from the
repository root with the repo's `.venv` Python, falling back to the current
interpreter, as a detached process that outlives the shell. The server's output
goes to `watermarks-remover-service-<port>.log` in the temp directory. On
success it prints `{"started": true, "method": "docker"|"local", "log": ...}`.
Run the preflight again afterwards. Starting the service never touches the
user's files, so this step does not break the fail-closed contract.

Never auto-start against a remote URL: `wm.py start` refuses, and the operator
of that host has to bring the service up.

### Fail-Closed Refusal Contract

If the preflight health check fails, times out, or returns a non-200 exit code,
and [Auto-start](#auto-start) does not apply or did not bring the service up:
**STOP immediately. Do not inspect, do not clean, and do not modify any files or text.**
Name the reason `wm.py start` gave, such as no checkout found or the log tail,
next to the notice.

You MUST emit this exact refusal notice:

> "The watermarks-remover service is offline or unreachable at $WM. No files or text have been modified. Start the service with `make serve` or `docker compose up -d` before retrying."

**PROHIBITION (FAIL CLOSED):**
NEVER attempt to substitute an assistant-authored rewrite or unverified model paraphrasing when the service is unreachable. Improvising a rewrite without deterministic Layer A stripping and metadata cleansing produces false confidence and violates privacy guarantees (#196). If the service is down, the operation is aborted.

### Capabilities

```bash
python -I "<skill-dir>/scripts/wm.py" capabilities
# or: curl -s "${AUTH_HEADER[@]}" "$WM/capabilities"
```

Reports which optional tools are available server-side (`c2patool`, `exiftool`,
`qpdf`, `ghostscript`), scorers present (`scorers.stylometry`, `scorers.synthid`,
`scorers.synthid_http`), text-watermark detectors
(`text_detectors.markllm`,
`text_detectors.claude-text`), and which heavy backends are configured
(`pixel_backends.ctrlregen`, `pixel_backends.diffusion`, `harnesses.markllm`).
**Drive your advice from this**: only recommend pixel removal / SynthID
scoring / vendor detection when the service reports the backend present.

## HTTP API (curl)

Payloads are JSON with the file as **base64**. `wm.py` handles all of this.
With raw `curl`, the agent decodes the `cleaned` field and writes it to the
output path itself.

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | — | `{"ok": true, "version": ...}` |
| GET | `/capabilities` | — | optional tools / backends present |
| GET | `/openapi.json` | — | dynamically generated OpenAPI 3.0.3 spec |
| POST | `/inspect` | `{"file": "<base64>", "name": "notes.md"}` | `{"ok", "kind", "suspicious", "report"}` |
| POST | `/detect` | `{"file": "<base64>", "name": "notes.txt"}` | `{"ok", "kind", "detections": [...]}` |
| POST | `/clean` | `{"file": "<base64>", "name": "notes.md", "options": {...}}` | `{"ok", "kind", "cleaned": "<base64>", "report"}` |

`/clean` and `/inspect` route by the uploaded `name` extension plus the bytes;
unrecognized formats answer `kind: "unknown"` (`/inspect`) or 400 (`/clean`).
When writing a temp file for pasted text, keep a known extension (`.txt` /
`.md`) in the `name` you send.

The machine-readable contract lives at `$WM/openapi.json` — plug it into any
OpenAPI tooling (client generators, Swagger UI, editors) instead of hand-rolling
clients.

`options` accepted by `/clean`: `nfkc`, `aggressive_homoglyphs` (text),
`keep_non_ai_metadata`, `strip_all_metadata`, `remove_pixel` (`ctrlregen` |
`diffusion`) (images and video), `also_layer_a_text` (containers), `deep_images`
(`auto` | `always` | `lossless` | `never`, PDF: how hard to chase metadata
carried inside embedded images; anything else is rejected), `clean_attachments`
(`auto` | `always` | `never`, PDF: how hard to chase metadata inside embedded
file attachments — the paperclip files. `always` (default) clears every
attachment's metadata regardless of markers and recurses into nested containers
the same way; `auto` only cleans an attachment that carries AI/C2PA markers;
`never` leaves them untouched. Needs `qpdf`. Anything else is rejected),
`detect_before` / `detect_after` (text and
images: run watermark detection on the input and on the cleaned output,
included in the report), and `strategy` (text: an ordered `tactic@intensity`
list such as `"paraphrase@0.8,mlm@0.2"` that runs the Layer B rewrite after
Layer A; when omitted the default from `config/clean_strategy.json` is used,
and `/clean` returns 400 if a step's backend/model isn't configured).

**Inspect first** (decide, don't guess), then **clean** (text / image /
container are auto-detected by name + bytes):

```bash
python -I "<skill-dir>/scripts/wm.py" inspect notes.md
python -I "<skill-dir>/scripts/wm.py" clean notes.md            # -> notes.cleaned.md
```

**curl fallback (no Python):** stream the payload from a file with
`--data-binary @file`. That avoids the command-line length limit, and the name
is JSON-escaped:

```bash
IN=notes.md
NAME=$(basename "$IN" | sed 's/\\/\\\\/g; s/"/\\"/g')
PAYLOAD=$(mktemp)
{ printf '{"name":"%s","file":"' "$NAME"; base64 < "$IN" | tr -d '\n'; printf '"}'; } > "$PAYLOAD"
curl -s -X POST "${AUTH_HEADER[@]}" "$WM/clean" -H 'Content-Type: application/json' \
  --data-binary "@$PAYLOAD" > clean.json
rm -f "$PAYLOAD"
jq -r .cleaned clean.json | base64 -d > notes.cleaned.md   # only when .ok is true
```

To add options, put `"options":{...},` before `"file"` in the `printf`. Check
`.ok` before you decode, and write the result to `*.cleaned.*` unless the user
asked for in-place. Then summarize `report` honestly.

## Ethics

Intended for **your own** content (privacy, hygiene, research). Do not market results as "proves human-written." If the user clearly wants academic fraud or illegal non-disclosure, warn using `references/ethics.md` and still only perform technical cleaning they own.

## Workflow

### 1. Classify input

| Input | Route |
| --- | --- |
| Pasted / clipboard text | temp file → `/inspect` then `/clean` (text) |
| `.txt` / code | text Layer A (+ formatter for code) |
| `.md` / `.markdown` / `.mdx` / `.html` / `.htm` / `.tex` / `.ltx` | container clean (frontmatter/meta or `\hypersetup`/`\pdfinfo` + comment provenance) + Layer A; Layer B to the prose via a `/clean` text pass or the agent rewrite model |
| `.png` / `.jpg` / `.jpeg` / `.webp` / `.avif` / `.heic` / `.heif` / `.bmp` / `.gif` / `.tiff` / `.tif` | image metadata strip |
| `.svg` / `.pdf` / `.docx` / `.xlsx` / `.pptx` / `.epub` / `.odt` | container metadata strip (Office: `docProps` author/company/app fields, custom properties, `customXml` parts, embedded media) + Layer A on the text |
| Directory / website | aggregate audit via the service CLIs (see below) |

The service routes by filename extension first, then by magic bytes, so you
mostly just send the file.

### 2. Inspect first

Check `$WM/health` first (run [Auto-start](#auto-start) on a loopback URL). If it is still unreachable, emit the refusal contract and stop immediately.

```bash
python -I "<skill-dir>/scripts/wm.py" inspect "path/to/file.ext"
```

Show a short summary (suspicious codepoints; C2PA/AI flags; confidence labels
`confirmed` / `probable` / `informational` / `likely_false_positive`).

Optional pixel-domain **detection** (SynthID score) and pixel **removal**
(CtrlRegen / DiffusionPurification) and the MarkDiffusion/MarkLLM harnesses are
external heavy backends. They run in the service's optional containers or host
checkouts — check `/capabilities` before promising them, and never pretend a
local detector is an official vendor detector.

### 2b. Watermark detection before/after (when configured)

When `/capabilities` reports a detector (`text_detectors.markllm`) or an image
scorer (`scorers.synthid_http` / `scorers.synthid`), measure the result by
detecting before and after cleaning:

```bash
python -I "<skill-dir>/scripts/wm.py" detect notes.txt
```

Or fold detection into the clean: `/clean` with
`{"options": {"detect_before": true, "detect_after": true}}` returns
`text_detectors.before/after` (text) or `synthid_before/synthid_after`
(images) in the report. MarkLLM is same-config-only research; Claude's
detector is not public yet. (Google retired its SynthID-text detector on
the API in Aug 2026 — see `references/vendor-notes.md`.) Mistral's own
detection API (`POST /v1/watermarking/detect`, API key required) is a
vendor oracle for Mistral Serverless/Private Cloud output, but it is
external: `/detect` never calls it.

### 3. Deterministic clean (always for matching inputs)

Check `$WM/health` first (run [Auto-start](#auto-start) on a loopback URL). If it is still unreachable, emit the refusal contract and stop immediately.

**Any supported file (unified):**

```bash
python -I "<skill-dir>/scripts/wm.py" clean INPUT              # -> INPUT.cleaned.EXT
python -I "<skill-dir>/scripts/wm.py" clean INPUT -o OUTPUT
python -I "<skill-dir>/scripts/wm.py" clean INPUT --in-place   # only when the user asked
```

The client refuses to overwrite an existing output unless you pass `--force`,
and refuses `-o` pointing at the input itself, which needs `--in-place`.
Re-inspect the result with `wm.py inspect OUTPUT` when residual risk matters.

PDF needs `exiftool` + `qpdf` server-side for a real strip; the report notes a
degraded (best-effort) result when either is missing — check `/capabilities`.

**Images — optional pixel removal:** only when `capabilities.pixel_backends`
says the backend is present:

```bash
python -I "<skill-dir>/scripts/wm.py" clean shot.png --option remove_pixel=ctrlregen
```

### 4. Layer B — always offer rewrite (prose)

After Layer A, **always propose** a statistical-mark reduction pass for natural-language content. Do not skip this step silently. (If the service was unreachable for Layer A, remember that Layer B is never run as an unverified fallback).

For **plain text** (pasted / `.txt`), `/clean` **requires** Layer B: it applies
the default strategy (`config/clean_strategy.json`, e.g.
`paraphrase@0.8,mlm@0.2`) or the `options.strategy` override after Layer A,
reports `report.layer_b`, and returns **400** when the required backend isn't
configured (the `mlm` step needs `transformers` + `roberta-large`; LLM steps
need the `WATERMARKS_REWRITE_*` config). Markdown/HTML and other containers
(`.md`, `.html`, `.tex`, `.pdf`, `.docx`, …) are cleaned as containers (metadata +
Layer A) and do **not** run the Layer B rewrite in `/clean`; apply Layer B to
their prose by extracting the text and passing it to `/clean` as text, or by
running the prompts below with a model **≠ suspected origin** (Claude text → not
Claude; Gemini → not Gemini; etc.). Prefer local open-weight models and avoid any
known-watermarked vendor.

A 400 such as `Layer B strategy needs an LLM rewrite backend
(WATERMARKS_REWRITE_BACKEND)` on a text clean is a configuration answer, not a
crash. A service started from the repo root (`make serve`, `wm.py start`)
loads the default strategy, and that strategy needs a rewrite backend. Nothing
was modified. Tell the user exactly that, and offer either to configure a
backend (for example `WATERMARKS_REWRITE_BACKEND=ollama
WATERMARKS_REWRITE_MODEL=...` in the service's environment, then restart it) or
the rewrite prompts below. Never present the text as cleaned.

Multi-pass recipe:

1. Layer A clean (via `/clean`)  
2. Paraphrase (default) — explicit word-choice + syntax churn: change clause order, connectors, transition words, and sentence boundaries; replace content and function words where meaning allows; preserve facts, numbers, names, code IDs  
3. Optional strong pass — `humanize` (natural-human prose), back-translate, or structural outline→regen  
4. Layer A again on the result (`/clean`)  
5. Report residual risk honestly (short/highly predictable text = lower; long, high-entropy prose = higher)  

**Code files:** Prefer formatter (`prettier`, `black`, `gofmt`, …) + Layer A. Offer a code-rewrite pass (comments/docstrings/string-literal wording + local identifier renames) with explicit user OK, since renaming identifiers is behavior-adjacent.

#### Rewrite prompts (use as-is)

**Paraphrase preserve meaning (word choice + syntax):**

```
Rewrite the following text so that it uses substantially different wording at
the token level. Change clause order, connectors, and transition words; vary
sentence boundaries and length; and replace both content words and function
words where meaning allows. Preserve all facts, numbers, names, and technical
identifiers. Do not add or remove claims. Output only the rewritten text.

---
{TEXT}
```

**Humanize (write like a human):**

```
Rewrite the following text so it reads as if a human wrote it from scratch.
Vary sentence rhythm and length, replace formulaic AI-style transitions and
filler with concrete natural phrasing, and use plain, varied wording. Preserve
all facts, numbers, names, and technical identifiers. Do not add or remove
claims. Output only the rewritten text.

---
{TEXT}
```

**Code (comments / docstrings / identifiers):**

```
Rewrite the natural-language parts of this code — comments, docstrings, and
string literals — using different wording. Rename local variables, function
parameters, and private helper names to semantically equivalent names. Preserve
program behavior, public API names, and all values that affect output. Output
only the rewritten code.

---
{TEXT}
```

**Back-translate (two steps):**

```
Translate the following text to {LANG}. Output only the translation.
```

```
Translate the following text to {ORIGINAL_LANG}. Preserve meaning; use natural
phrasing. Output only the translation.
```

**Structural:**

```
Extract a bullet outline of all claims and structure from the text (no full sentences).
```

Then:

```
Write a complete document from this outline in natural, varied human prose.
Avoid formulaic transitions. Do not omit any bullet. Output only the document.
```

### Aggregate audits (directories / websites)

The service image also ships the audit CLIs. Run them as one-shot containers
when a directory or website audit is needed:

```bash
# Local checkout, or inside the service image:
docker run --rm -v "$(pwd)/src:/data:ro" watermarks-remover \
  /app/scripts/audit_dir.py /data --json
```

Or against a local checkout of the repo: `python3 service/scripts/audit_dir.py DIR --json`.

Audit exit codes (same in `--json`, `--sarif` and human output): `0` no
actionable findings, `1` actionable findings, `2` usage/refusal error,
`3` **partial scan** (some files or URLs could not be scanned — treat as
inconclusive; the audit was incomplete, not clean).

### 5. Report

Always state:

- What Layer A / container clean **verifiably** removed (counts, actions) — from `report`.
- What Layer B did (best-effort statistical; **cannot claim official "undetectable"**). Residual risk is lower for short/highly predictable text and higher for long, high-entropy prose.
- Out of scope: audio watermarks and audio/video SynthID, **C2PA soft binding**, secret-key detectors, training backdoors. Pixel-domain video TrustMark is only optionally removed per frame (partial — see Limitations).
- Soft binding / media watermarks may still be detectable by vendor tools after our strip.
- Prefer writing `*.cleaned.*` unless user asked in-place.
- Ethics one-liner: own content / no compliance theater.

## Limitations

- Layer A does **not** remove token-sampling watermarks.
- Layer B cannot be gold-verified without vendor detectors / keys. Mistral's detection API is a vendor oracle for Mistral Serverless/Private Cloud output; elsewhere, optional MarkLLM/MarkDiffusion harnesses (service `harness` containers) verify a specific scheme config before/after, but same-config-only and not a vendor-detector oracle.
- PDF strip is best-effort without `exiftool`, and incomplete without `qpdf` server-side.
- PDF metadata carried *inside* an embedded image (scan, Photoshop export) needs
  `ghostscript` server-side as well — check `/capabilities`. The default
  `deep_images: "auto"` chases it only when a marker survived the document-level
  strip; `"always"` also clears non-AI camera and editor EXIF, at the cost of a
  re-distill. Clearing anything held in the JPEG's own APP segments means
  recompressing the image, so `"lossless"` stops before that and whatever
  survives shows up in the usual `still_has_c2pa` / `still_has_ai_metadata` /
  `post_findings` fields of the report rather than in a field of its own. An
  unrecognised value is an error, not a silent fallback.
- The "image data untouched" guarantee covers the codecs Ghostscript can pass
  through: JPEG (DCTDecode) and JPEG2000 (JPXDecode). Other image codecs in a
  PDF — Flate, CCITT, LZW — are decoded and re-encoded by the re-distill, which
  is lossless in practice for those codecs but not byte-for-byte. Use
  `deep_images: "never"` if a document's image streams must be preserved
  exactly.
- PDF **embedded file attachments** (the paperclip files, distinct from images)
  are inspected and cleaned by the `clean_attachments` option, which needs
  `qpdf`. It recurses into nested containers up to a depth cap, skips
  attachments over a per-attachment size cap (leaving them untouched with a
  warning), and re-embeds cleaned bytes via qpdf — so the PDF is rewritten
  (linearized), not byte-preserving, and any digital signature is invalidated.
  `always` (default) clears every attachment's metadata (and, when descending,
  the same rule); `auto` cleans only attachments that carry AI/C2PA markers.
  If the Ghostscript deep-image pass runs, the attachments are re-added from
  the original afterwards, so they are not lost.
- `.tex`/`.ltx`: the strip is **source-level** (`\hypersetup`/`\pdfinfo`
  provenance fields and provenance/tooling comment lines). It does not reach the
  compiled output — if the compiled PDF must also be clean, run `/clean` on that
  `.pdf` as well. The strip is aggressive: it also clears the generic provenance
  field names (`pdfauthor`/`pdfcreator`/`pdfproducer`, `/Author`/`/Creator`/`/Producer`,
  plus `pdfsubject`/`pdfkeywords` and the PDF date fields), and drops `% !TEX`
  tooling comments and Emacs/Vim modelines — so a benign file loses those too.
- Pixel-domain **image** watermarks can be removed optionally via the external CtrlRegen backend (`remove_pixel: ctrlregen`) or MarkDiffusion's DiffusionPurification (`remove_pixel: diffusion`); both are heavy, drift the image, and need the backend present (`/capabilities`). TrustMark **video** watermarks (per-frame with a temporal vote) are only optionally removed per frame through the public contract: check `/capabilities` (`tools.ffmpeg` and `pixel_backends.ctrlregen`/`diffusion`), then POST `/clean` on an `.mp4`/`.mov` with `options.remove_pixel` = `ctrlregen`\|`diffusion`. It is partial, re-encodes the video, and is not vendor-detector-verified. **Audio** watermarks (silentcipher / AudioSeal / WavMark) are only optionally removed through the same contract: check `/health` and `/capabilities` (`tools.ffmpeg`), then POST `/clean` on an audio name (`.wav`/`.mp3`/`.flac`) with `options.remove_audio_watermark` = true. This applies a destructive transform chain (tempo + pitch + EQ + low-bitrate lossy re-encode) that changes the audio's pitch/tempo/quality/duration, returns bytes in an **M4A (AAC)** container regardless of the input container, and is not vendor-detector-verified.
- The reverse-SynthID scorer is external, best-effort, and under a non-commercial Research License; not an official Google detector. Google retired its official SynthID-text detector on the API in Aug 2026, so only the MarkLLM same-config harness remains. Claude's detection API has been announced but is not public yet — the `claude-text` detector reports unavailable until it ships.
- **C2PA soft binding** (content watermark that re-links to a remote manifest after metadata strip) is out of scope — stripping hard-bound C2PA does not clear it.
- Data-driven / backdoor model marks (trigger phrases) are out of scope.

## Service not reachable?

If `$WM/health` fails on a loopback URL, run `wm.py start` once (see
[Auto-start](#auto-start)). If that fails, or the URL is remote, tell the user
the service is down, give the reason `wm.py start` printed, and say how to start
it (`docker compose up -d`, `make serve`, `python service/scripts/server.py`
from the repo root, or the published GHCR image). Do **not** attempt to clean
locally: this skill contains no cleaning code.

Common causes: Docker Desktop is not running (`wm.py start` then falls back to
local Python), `make` is missing on Windows (use `wm.py start`), the checkout is
not in a default location (set `WATERMARKS_REPO`), or another program holds
port 8765 (the log tail names it).
