# Ethics references index

Where the repo cites [`skills/remove-ai-marks/references/ethics.md`](../skills/remove-ai-marks/references/ethics.md), and other places that state ethics or honesty rules. Line numbers are a snapshot and will drift as files change.

## A. Places that reference `references/ethics.md`

| # | Location | What it says |
|---|---|---|
######################| 1 | `README.md:1233` | `## Ethics and disclaimer` section heading |
######################| 2 | `README.md:1235` | Links to ethics.md: "For privacy and research on **your** content — not academic fraud or false 'human-written' claims." |
######################| 3 | `README.md:1237` | **Responsible use** paragraph: for content you own or are authorized to process, follow local regulations, developers disclaim liability for misuse |
######################| 4 | `README.md:1499` | Changelog: "responsible-use disclaimer; SKILL/matrix/vendor-notes/ethics updates" |
######################| 5 | `README.md:1545` | Changelog: soft-binding and pixel/audio/video watermarks marked out of scope in skill/matrix/ethics |
######################|| 6 | `CONTRIBUTING.md:35` | Lists SKILL.md as "Agent skill entry (workflow, ethics)" |
######################|| 7 | `CONTRIBUTING.md:38` | Lists `references/` as "Vendors, mark classes, matrix, ethics" |
######################|| 8 | `CONTRIBUTING.md:53` | "Keep ethics-aware." |
######################|| 9 | `CONTRIBUTING.md:73` | "Respect `references/ethics.md`: this tool is for content the user owns…" |
######################|| 10 | `SECURITY.md:45-46` | Out of scope: "Bypassing AI provenance marks for fraud, copyright evasion, or illegal non-disclosure (see skill `references/ethics.md`)" |
######################|| 11 | `.coderabbit.yaml:26` | Review rule: "Respect references/ethics.md: tool is only for content the user owns." |
######################|| 12 | `stealer/README.md:149-150` | "Remove provenance marks only on content **you own or are authorized to process**; see ethics.md" |
######################-| 13 | `skills/remove-ai-marks/SKILL.md:157` | "Intended for **your own** content… Do not market results as 'proves human-written.' If the user clearly wants academic fraud or illegal non-disclosure, warn using `references/ethics.md`…" |

## B. Ethics wording that doesn't link to ethics.md

**remove-ai-marks skill**

XxXXXXXXXXXXX- `skills/remove-ai-marks/SKILL.md:150`: "summarize `report` honestly"
XxXXXXXXXXXXX- `skills/remove-ai-marks/SKILL.md:263`: "Report residual risk honestly"
XxXXXXXXXXXXX- `skills/remove-ai-marks/references/mark-classes.md:69`: **Honest report** note that soft-bound or pixel SynthID marks may survive a C2PA strip
XxXXXXXXXXXXX- `skills/remove-ai-marks/references/markdiffusion.md:29`: `## Hard honesty constraints` section

**clean-user-facing-text skill** (has its own ethics wording and never links to ethics.md)

######################- `skills/clean-user-facing-text/SKILL.md:3`: description says "authorized" text and "Don't use for… undisclosed authorship evasion"; keep required disclosures unchanged
######################- `skills/clean-user-facing-text/SKILL.md:8`: owned or authorized prose only; "never claim that a rewrite proves human authorship or is undetectable"; keep academic, legal, platform and regulatory disclosures
XxXXXXXXXXXXX- `skills/clean-user-facing-text/SKILL.md:153`: "Honest caveat" about detectors
######################- `skills/clean-user-facing-text/references/detectors.md:5, 117, 136, 151`: what can and can't be honestly claimed about detection

**README / docs / stealer**

######################- `README.md:244`: the skill is for "authorized manuscripts, documentation…"
XxXXXXXXXXXXX- `README.md:905`: "Same honesty caveat as MarkLLM: same-key replay"
XxXXXXXXXXXXX- `README.md:1069`: "no tool can honestly certify…"; reports must separate verifiable work from best-effort work
XxXXXXXXXXXXX- `README.md:1077`: Layer B "honestly described as *best-effort*"
######################- `README.md:1538`: v0.1.0 release named "provenance honesty"
######################- `docs/deepseek-benchmark.md:6-7`: "Use only content and models you own or are authorized to test"
XxXXXXXXXXXXX- `docs/deepseek-benchmark.md:121`: links to stealer's `#honest-use` caveats
######################-- `stealer/README.md:13`: "authorized to test"
XxXXXXXXXXXXX- `stealer/README.md:146`: "same honesty caveat the repo applies…"
XxXXXXXXXXXXX- `service/scripts/detect_gumbel.py:21`: "Honesty caveat… same-key replay" in the docstring
