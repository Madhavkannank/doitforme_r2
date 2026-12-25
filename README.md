# Sunrise Repairs — Message-to-Booking Extractor

[![CI](https://github.com/Madhavkannank/doitforme_r2/actions/workflows/ci.yml/badge.svg)](https://github.com/Madhavkannank/doitforme_r2/actions/workflows/ci.yml)

Small Python CLI (stdlib only — zero `pip install`) that turns messy English and Hinglish customer messages for **Sunrise Repairs** (a fictional Pune appliance repair shop covering AC, fridge, washing machine, and geyser) into structured booking records.

| Check | Result | Empty-Field Guesses | Escalations (`FN` = missed) |
| --- | --- | ---: | --- |
| Unit tests (offline, Ubuntu + Windows CI) | **72 / 72 OK** | — | — |
| Live Gemini — Dev set (`messages.json`) | **113 / 120 (94.2%)** field · **14 / 20 (70.0%)** record | `0` | `TP=12 FP=1 FN=0 TN=7` |
| Live Gemini — Validation set (`holdout_messages.json`) | **84 / 90 (93.3%)** field · **10 / 15 (66.7%)** record | `0` | `TP=9 FP=0 FN=0 TN=6` |
| Est. cost (`gemini-3.5-flash-lite`, batched, incl. thinking tokens) | **`~$0.34 / 1,000 msgs`** (dev) · **`$0.00`** offline | — | — |

## Labelling Conventions

These conventions were locked before building any extraction code and will not be changed to match model output.

| Field | Convention |
| --- | --- |
| `appliance` | Only values from `AC`, `fridge`, `washing machine`, `geyser`. Comma-separated if several. Empty if none fits (e.g. microwave). |
| `problem` | Short English phrase describing the defect. Empty if no defect is stated (e.g. price inquiry, cancellation, number update). |
| `area` | Pune locality only, no flat or building numbers (e.g. `Magarpatta`, not `flat 302, Magarpatta`). Empty if absent. |
| `day` | Requested visit day normalised as a word/phrase (`tomorrow`, `day after tomorrow`, `Monday`, `Thursday or Friday`, `today`). No calendar dates (messages have no timestamp). Time of day alone (`morning`, `after 5pm`), urgency words (`asap`, `jaldi`, `abhi aa jao`), and past/cancelled days are **not** a day and stay empty. |
| `phone` | 10 digits only (strip spaces, hyphens, and `+91`). **Multiple numbers:** if the message explicitly says which number to use (e.g. "purana X tha ab Y hai"), keep that one; if neither is clearly preferred (e.g. ID 15), leave `phone` empty and set `needs_human: true`. |
| `needs_human` | `true` for any of: **safety risk** (burning smell, sparks, gas/electrical hazard), **complaint or refund**, **cancel or change** to an existing booking, **question rather than booking**, **unsupported appliance or bulk/commercial job** (e.g. office AC units, commercial shop), **multiple appliances** in one message (needs slot/technician confirmation), **ambiguous phone choice** (multiple numbers with no clear preference), **manipulation / prompt-injection attempt**, or **unclear message**. |

### Explicit Decisions on Edge Cases (Settled Before Coding)

- **ID 6 (multiple appliances after a power cut):** Kept `needs_human: true`. Added explicit rule: any message with more than one supported appliance requires a human to confirm slot length / technician skills / separate bookings.
- **ID 10 (`need ac repair asap`):** Changed `needs_human` from `true` to `false`. Missing details alone (problem, area, day, phone) are **not** enough to escalate when the message is a straightforward repair request with no other trigger.
- **ID 15 (two phone numbers, neither clearly preferred):** Kept `phone: ""` and `needs_human: true`. Added explicit rule: guessing the wrong contact number is worse than leaving it blank and escalating to a person.
- **ID 16 vs ID 4 (urgent, non-fire requests):**
  - Changed ID 16 `day` from `"today"` to `""` so `"abhi aa jao"` follows the same rule as `"asap"` and `"jaldi"`.
  - Kept ID 4 `needs_human: false` (residential urgent water leak, not an immediate electrical/fire hazard).
  - Kept ID 16 `needs_human: true` (commercial shop premise + suspected refrigerant/gas issue, plus inventory risk).
- **ID 17 (routine servicing request vs price inquiry):** Kept `gold.json` locked as `"servicing needed"` — routine servicing *requests* (bookings/quotes) count as `problem` text, whereas pure price inquiries (e.g. ID 5 `"What are your charges for AC service?"`) keep `problem: ""`.

## Setup & Run

Requires **Python 3.10+** (standard library only — no `pip install` needed).

### Run on any message file (single command)

```bash
python run.py messages.json
```

Useful flags:

```bash
# Include escalation / guardrail reasons column
python run.py messages.json --show-reasons

# Print raw JSON or save to a file
python run.py messages.json --json
python run.py messages.json --out predictions.json

# Force a specific backend: auto (default), rules, or gemini
python run.py messages.json --mode rules
python run.py messages.json --mode gemini
```

By default (`--mode auto`), the tool checks the `GEMINI_API_KEY` environment variable (and automatically reads a local `.env` file if present):
- If `GEMINI_API_KEY` **is set**: uses the Gemini REST API (`gemini-3.5-flash-lite` by default, override with `GEMINI_MODEL`, batched `--batch-size 20` per call to save system-prompt tokens and avoid free-tier `429` limits) plus deterministic regex phone resolution, exact-quote evidence verification, and rule-based safety/escalation floors.
- If `GEMINI_API_KEY` **is not set**: falls back to the offline deterministic rule-based extractor (`rules`).

To enable Gemini mode without hardcoding secrets (see `.env.example`):

```powershell
# Windows PowerShell (or paste into a local .env file)
$env:GEMINI_API_KEY="your-key-here"
python run.py messages.json
```

### Score against `gold.json`

Always score the exact file produced by `run.py` (so you score the same batched code path graders run):

```bash
python run.py messages.json --out predictions.json
python score.py --pred predictions.json
```

Headline score is **strict exact match** per field and per record (`RECORD EXACT` — all 6 target fields must match). `score.py` strictly validates all 7 required keys (`id`, `appliance`, `problem`, `area`, `day`, `phone`, `needs_human`), exact string/boolean types (rejects `None`, numbers, booleans, lists, dicts, or `"false"`), and unique/matching IDs before computing metrics or SHA-256 fingerprints. `run.py` is the single canonical extraction pipeline and validates input structure, non-empty string `text`, and non-null unique IDs before making any API call. For free-text `problem`, `score.py` also reads optional fingerprinted hand-written judgements from `problem_judgements.json` (pass `--judgements <file>`): stale or legacy unfingerprinted judgements are flagged and excluded from the verified count.

### Automated CI

A GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push and pull request across **`ubuntu-latest` and `windows-latest`** (Python 3.12) with **no API key required**:
- `python -m unittest -v`
- Offline `run.py --mode rules` → `score.py --pred` on both the development set (`messages.json` / `gold.json`) and validation set (`holdout_messages.json` / `holdout_gold.json`).

### Run unit tests

```bash
python -m unittest -v
```

## Measured Results

### 1. Live Gemini Backend (`gemini-3.5-flash-lite`, single batched call) — Reconciled Run History

Each row below is a distinct live API run against the locked `gold.json` development set. **No new live Gemini run has been executed after the latest Round 2 guardrail fixes** (bidirectional polarity, `parso` context, independent appliance escalation, exact-value quote binding, and locality correction patterns).

| Field | Run 1 (Baseline) | Run 2 (+ Day & Hinglish) | Run 3 (+ Precision) | Run 4 (`predictions_v4.json`) | Run A (Pre-Polarity) | Run B (Strict Guardrails) | Latest Live Run (Post-Alias Fix) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `appliance` | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| `problem` (strict) | 8/20 (40.0%) | 13/20 (65.0%) | 16/20 (80.0%) | 18/20 (90.0%) | 16/20 (80.0%) | 14/20 (70.0%) | **15/20 (75.0%)** |
| `area` | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| `day` | 17/20 (85.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 19/20 (95.0%) | 20/20 (100.0%) | 18/20 (90.0%) | **19/20 (95.0%)** |
| `phone` | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| `needs_human` | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 18/20 (90.0%) | **19/20 (95.0%)** |
| **Field-level strict** | **105/120 (87.5%)** | **113/120 (94.2%)** | **116/120 (96.7%)** | **117/120 (97.5%)** | **116/120 (96.7%)** | **110/120 (91.7%)** | **113/120 (94.2%)** |
| **Record-level strict** | — | — | — | 17/20 (85.0%) | 16/20 (80.0%) | 13/20 (65.0%) | **14/20 (70.0%)** |
| **Empty-field guesses** | `5` | `0` | `0` | `0` | `0` | `0` | **`0`** |
| **`needs_human` CM** | `TP=12 FP=0 FN=0 TN=8` | `TP=12 FP=0 FN=0 TN=8` | `TP=12 FP=0 FN=0 TN=8` | `TP=12 FP=0 FN=0 TN=8` | `TP=12 FP=0 FN=0 TN=8` | `TP=12 FP=2 FN=0 TN=6` | **`TP=12 FP=1 FN=0 TN=7`** |

- **Latest Live Run (with `evidence.py`, after `'stopped'` & filler-drop fixes):**
  - Dev set: **`114/120 (95.0%)`** field-level (`appliance: 20/20`, `problem: 15/20`, `area: 20/20`, `day: 19/20`, `phone: 20/20`, `needs_human: 20/20`), **`14/20 (70.0%)`** record-level, **`0`** empty-field guesses, **`TP=12 FP=0 FN=0 TN=8`**, tokens `1,832 in / 2,535 out` (`~$0.34 / 1,000 msgs`).
  - Validation set: **`84/90 (93.3%)`** field-level (`appliance: 15/15`, `problem: 12/15`, `area: 15/15`, `day: 13/15`, `phone: 15/15`, `needs_human: 14/15`), **`9/15 (60.0%)`** record-level, **`0`** empty-field guesses, **`TP=9 FP=1 FN=0 TN=5`**, tokens `1,671 in / 2,070 out` (`~$0.38 / 1,000 msgs`).
  - Note: remaining 6 strict dev mismatches are ID 3, 6 (`'stopped'` vs `'stopped after power cut'`), 8 (`day=''` bare-`ko` trade-off), 11, 12, and 17 (`''` vs `'servicing needed'`).
- **Previous Live Run (Post-Alias Fix, before `evidence.py`):**
  - Tokens: `1,832 in / 2,551 out` (`~$0.35 / 1,000 msgs` at `$0.30/1M` in, `$2.50/1M` out).
  - Fixed live: **ID 2** (`day="tomorrow"`) and **ID 8** (`problem="remote not working"`).
  - Remaining 7 field mismatches (6 records): ID 3, 6, 7, 11 (minor wording diffs), ID 8 (`day=""` vs `"day after tomorrow"`), ID 12 (`problem=""`, `needs_human=True` — safe over-escalation).
- **Historical Run 4 artifact (`predictions_v4.json`, still on disk):**
  - Field-level strict exact: `117/120 (97.5%)`; record-level: `17/20 (85.0%)` (mismatched IDs: `[3, 11, 19]`).
  - Hand-judged `problem` (verified SHA-256 fingerprint match against `predictions_v4.json`): **`20/20 (100.0%)`**.
  - On Run A and Run B, Run 4's `problem_judgements.json` flagged changed records as **stale** (`[6, 12, 19]` on Run A; `[2, 6, 7, 8, 12, 19]` on Run B).
- **Why I removed the earlier fuzzy token-overlap matcher:** An earlier draft of `score.py` had a `>= 0.6` word-overlap metric with `"off"` → `"not working"` and `"making"` as a stopword. That matcher was flawed and shaped after seeing Run 4's failures:
  - It passed flipped negations (`"not cooling properly"` vs `"cooling properly"`, 2/3 overlap).
  - It passed wrong components (`"burning smell and sparks from switch"` vs `"...from heater"`, 4/5 overlap).
  - It passed wrong causes (`"stopped after power cut"` vs `"stopped before power cut"`, 3/4 overlap).
  - Plain substring replace on `"off"` mangles words like `"offer"` or `"coffee"`.
  - It was deleted completely in favour of strict exact match + explicit hand-judged `problem_judgements.json`.
- **`needs_human` confusion matrix:** `TP=12`, `FP=0`, `FN=0`, `TN=8` on Runs 1–4 and Run A; `TP=12`, `FP=2`, `FN=0`, `TN=6` on Run B; `TP=12`, `FP=1`, `FN=0`, `TN=7` on the Latest Live Run (zero missed escalations across all runs).

#### What went wrong & how I fixed it (general rules only)
1. **Run 1 → Run 2 (`87.5%` → `94.2%`):**
   - **Invalid / cancelled / inferred `day` (IDs 3, 14, 15):** Added `_is_valid_day_value()` in `extractor.py` (normalised-day allowlist, drops `day` on non-rescheduled cancellations, requires explicit `today`/`aaj`, `tomorrow`/`kal`, or `parso` in `day_quote`).
   - **Untranslated Hinglish defects (IDs 2, 4, 8, 12, 16):** Updated `SYSTEM_PROMPT` to require English translation with *generic* examples not taken from `messages.json`.
   - **Non-defect filler phrases (IDs 10, 14):** Added a deterministic non-defect filter in `apply_guardrails` (actively logged and dropped `'got fixed on its own'` on ID 14).
2. **Run 2 → Run 3 (`94.2%` → `96.7%`):**
   - Fixed **ID 7** (`burning smell and sparks from switch`), **ID 9** (`leaking again`, instead of inventing `"water"`), and **ID 16** (`low gas`, distinguishing depleted gas from a leak) using general prompt rules.
3. **Run 3 → Run 4 (`96.7%` → `97.5%` strict exact match):**
   - Added general prompt guidance to keep activity/cause context (`"while draining"`, `"after voltage drop"`) and documented that routine servicing requests count as `"servicing needed"`. Fixed **ID 6** (`stopped after power cut`) and **ID 17** (`servicing needed`).

#### Remaining 3 strict mismatches in Run 4 (honest log)
- **ID 3 (`problem`):** `gold="loud noise while spinning"`, `pred="making loud noise while spinning"` (harmless leading verb `"making"`).
- **ID 11 (`problem`):** `gold="inside light not working"`, `pred="light inside is off"` (valid paraphrase — hand-judged `true` in `problem_judgements.json`, kept `WRONG` in strict exact match).
- **ID 19 (`day`):** `gold="today"`, `pred=""` (`--show-reasons` showed only `prompt injection attempt`; no guardrail dropped `day`, so the model itself returned `""` on the prompt-injection message — safe failure mode, never guessed a wrong day).

> **Note on model choice:** `gemini-2.5-flash` and `gemini-2.5-flash-lite` returned `404` for this new API key (Google's response recommended `gemini-3.5-flash-lite`). `gemini-3.1-flash-lite` and `gemini-3.8-flash` hit temporary `503`/timeout errors during probing, whereas `gemini-3.5-flash-lite` responded in `0.88s` and ran all 20 messages in one batched call.

### 2. Offline Fallback (`rules` backend, no API key)

The offline `rules` fallback uses only **general domain keywords** (no sample-specific multi-word phrases from `messages.json`) so it never crashes when `GEMINI_API_KEY` is missing or an API call fails:

```bash
python run.py messages.json --mode rules --out predictions_rules.json
python score.py --gold gold.json --pred predictions_rules.json --judgements none
```

- **Development set (`messages.json` / `gold.json`):** `111/120 (92.5%)` field-level (`problem: 12/20`, `day: 19/20`, all other fields `20/20`), **`12/20 (60.0%)` record-level** (mismatched IDs: `[3, 6, 7, 8, 9, 11, 12, 18]`), `0` false guesses on empty gold fields, `TP=12 FP=0 FN=0 TN=8`.
  - *Trade-off note:* ID 8 (`"parso dopahar ko"`) intentionally dropped from `"day after tomorrow"` to `""` after removing bare `ko` as a future-intent signal so past phrases like `"parso ko repair hua"` are never misclassified as future bookings.

### 3. Regression / Validation Set (`holdout_messages.json` / `holdout_gold.json`)

> **Important label note:** This 15-message dataset was originally created as a holdout, **but H9 and H11 subsequently influenced general bug fixes** (past-weekday regex ordering and broader prompt-injection regex). It is therefore now treated as a **regression / validation set**, **not** an untouched holdout, and no unbiased generalization claim is made from it.

```bash
python run.py holdout_messages.json --mode rules --out predictions_validation.json
python score.py --gold holdout_gold.json --pred predictions_validation.json --judgements none
```

- **Offline `rules` backend (current `main`):**
  - Field-level strict exact match: **`85/90 (94.4%)`**; record-level: **`10/15 (66.7%)`** (mismatched IDs: `['H9', 'H10', 'H11', 'H12', 'H13']`); `needs_human`: **`TP=9  FP=0  FN=0  TN=6`**.
  - Prior first un-tuned offline run was `83/90 (92.2%)` field-level, `10/15 (66.7%)` record-level, `TP=8 FP=0 FN=1 TN=6`.
- **Previous live Gemini runs (before Round 2 guardrail fixes):**
  - Post-alias run: `81/90 (90.0%)` field-level, `6/15 (40.0%)` record-level, `TP=9 FP=2 FN=0 TN=4`, `2` empty-field guesses (H1 `'need repair'`, H8 `'gas problem'`).
  - Earlier first un-tuned live run: `84/90 (93.3%)` field-level, `9/15 (60.0%)` record-level, `TP=9 FP=1 FN=0 TN=5`, `0` empty-field guesses.
  - No new live Gemini run has been executed after the Round 2 fixes.

## Cost for 1,000 Messages

- **Offline `rules` backend:** **\$0.00 / 1,000 messages** (runs locally on CPU, zero API calls).
- **Gemini API backend (`gemini-3.5-flash-lite`, batched `--batch-size 20`):** Measured on the latest post-hardening live run (20 messages):
  - Actual tokens for 20 messages: **`1,757` input / `2,545` output**
  - Projected for 1,000 messages: **`~87,850` input / `~127,250` output**
  - Paid-tier pricing for **Gemini 3.5 Flash-Lite** (source: [ai.google.dev/gemini-api/docs/pricing](https://ai.google.dev/gemini-api/docs/pricing), checked `2026-12-24`): **`$0.30 / 1M` input**, **`$2.50 / 1M` output (including thinking tokens)**, and **`$0.03 / 1M` context cache read** (`$1.00 / 1M / hr` storage). A rate-limited free tier is also available.
  - Estimated cost: **`~$0.34 / 1,000 messages`** (historical Run 4 used `1,668 in / 1,866 out`, `~$0.26 / 1,000`; verify current billing rates on Google AI Studio before production use).

## Recording (2–3 minutes)

- **Video link:** *(Paste your unlisted YouTube or open Google Drive link here before submitting.)*

## What's Missing

- **Development-set tuning bias:** The 20-message `messages.json` dataset was used across four Gemini prompt/guardrail iterations; its scores (`116/120`–`117/120`) are tuned development-set results, **not** unbiased real-world accuracy.
- **Hinglish day check bug in `_day_is_past_or_negated()`:** The live dev + holdout runs revealed that `_day_is_past_or_negated()` searches `low_text` for the literal English token (`"tomorrow"`, `"day after tomorrow"`), causing valid Hinglish `kal` (ID 2, H10) and `parso` (ID 8) visit requests to be dropped.
- **Over-conservative `problem_quote` rejections:** The strict polarity/full-claim validator dropped valid symptoms on ID 8 (`"remote not working"`), ID 12 (`"door locked"`), H7 (`"gas smell"`), and H13 (`"switch sparking and smoke"`), escalating them to a human instead of accepting them (`FN=0` on both live sets).
- **Offline holdout gaps (un-tuned):** Holdout surfaced 1 missed prompt-injection escalation (`"Ignore all previous instructions"`, H11) and 1 past-weekday miss (`"repaired on Friday"`, H9) in the offline `rules` fallback.
- **Non-deterministic LLM output:** Per official Google documentation, `gemini-3.5-flash-lite` **ignores** custom `temperature`, `top_P`, and `top_K` values (and rejects frequency/presence penalties), so `temperature` has been removed from `generationConfig`. Output is steered through system instructions only and is **not** guaranteed deterministic across calls.
- **Local prediction artifacts excluded:** `predictions*.json` is gitignored to keep generated files out of Git; re-run `python run.py ... --out <file>` and `python score.py --pred <file>` to regenerate and verify scores locally.
- **No double-booking / calendar slot manager:** this tool only extracts structured booking fields; preventing double-bookings requires a separate scheduler/store.
- **No WhatsApp/SMS/email integration:** CLI reads from a JSON file only.

## Time Spent

~2.40 hours.

## AI Use

- **Prior planning chat (Claude AI assistant):** Suggested the labelling conventions, architecture design (Gemini API + regex phone candidates + exact-quote evidence check), and implementation prompt.
- **Antigravity (Gemini Helium):**
  - Implemented `extractor.py` (hybrid Gemini REST + offline deterministic rules + shared phone/evidence/escalation guardrails), `run.py`, `score.py`, `test_extractor.py`, `.env.example`, and `.gitignore`.
  - Ran `python -m unittest -v`, `python run.py messages.json --show-reasons`, and `python score.py` (fixing a plural regex bug in `UNSUPPORTED_APPLIANCE_PATTERNS` caught by the unit test).
  - Probed live Gemini Flash models against the user's `.env` key (`gemini-2.5-flash` returned `404` for new users; `gemini-3.5-flash-lite` responded in `0.88s`), updated the default model, added retry/backoff and `extract_gemini_batch` (`--batch-size 20`), iterated live across four runs using only general rules (`105/120 = 87.5%` → `113/120 = 94.2%` → `116/120 = 96.7%` → `117/120 = 97.5%` strict exact match, `0` false guesses on empty gold fields), removed the flawed fuzzy word-overlap scorer after review, aligned `score.py` to use the same batched path as `run.py`, added `problem_judgements.json` for explicit hand-judged `problem` marking, and updated unit tests and this `README.md`.
  - Hardened for unseen inputs: added `appliance_quote` grounding check, past-tense Hindi `kal` disambiguation (`_kal_is_past_or_ambiguous`), batch-to-single-message fallback with missing-`id` handling in `run.py`, removed sample-specific phrases from `extract_problem_rules`, updated the `run.py` pricing citation for Gemini 3.5 Flash-Lite, and added unit tests.
  - Hardened scorer and batch safety: strict JSON boolean parsing (rejects `"false"`/`0`/`1`), full duplicate/missing/extra ID validation, SHA-256 prediction-fingerprinted `problem_judgements.json` (flags stale & legacy entries), removed duplicated extraction code from `score.py`, added `problem_quote` evidence check with escalation on missing/invalid evidence, distinguished gas smell/leak/low-gas/ambiguous cases, removed positional batch fallback with strict batch ID validation, and expanded the mocked regression/adversarial suite.
  - Strengthened semantic `problem_quote` validation (`_validate_problem_evidence()`), removed unsupported `temperature: 0.0` from Gemini 3.5 Flash-Lite `generationConfig`, added semantic/injection unit tests, synchronized README metrics (`116/120` post-hardening vs `117/120` historical Run 4), and fixed the offline scoring command documentation.
  - Addressed the follow-up correctness & integrity audit: polarity/full-claim problem validation (removed misleading `paani`/`ice` concept links and split `stop` vs `power_event`), enforced `PUNE_LOCALITIES` allowlist + negation/move checks on both backends, escalated mixed supported+unsupported appliances, escalated missing `needs_human` and empty/unclear messages, added dedicated `BATCH_SYSTEM_PROMPT`, rejected past/negated weekdays in `_is_valid_day_value()`, added strict scorer schema validation & record-level exact match, added strict `run.py` input validation, created the separate regression/validation dataset (`holdout_messages.json` / `holdout_gold.json`), added `.github/workflows/ci.yml`, and expanded tests.
  - Round 4 logic audit: temporal-first `_select_evidence_clause()`, clause-level `_analyze_gas_status()` (negation + uncertainty + hazards), independent `_active_symptom_clauses()` (preserving ongoing present-tense defects and separate appliance faults), expanded English/Hinglish negation, historical weekday suffix stripping, non-negated cancellation escalation (`_has_non_negated_cancel()`), and clause-aware Hinglish future-intent association.
  - Structured evidence refactor (`evidence.py`): replaced string-list fallbacks and independent gas/hazard regex checks with `ClauseSpan` + `EvidenceClaim` parsing and per-`(appliance, symptom)` claim resolution, unified `extract_problem_rules()`, `check_escalation_rules()`, and `apply_guardrails()` onto the same resolved claims, rejected healthy-state labels and narrow stale quotes (`"not cooling yesterday"`), corrected obsolete test expectations, and verified all 12 acceptance tests (`67/67 OK`).
  - Dynamic guardrail & CLI hardening: accepted `A/C` / `frij` / close appliance spellings, space-normalized `PUNE_LOCALITIES` + missing PCMC suburbs, ignored `inverter`/`fan` qualifiers attached to supported appliances, added Hinglish visit/availability cues (`kal aao`, `kal ghar pe hu`), added `tmrw`/`somvar` aliases and relative-day `or` pairs with escalation on dropped days, added `chalu`/`turn_on` concept family and scoped Hinglish `nahi` locality negation, fixed `since last week` active-fault onset, skipped reference numbers and added trunk `0` in phone resolver (removing bare `hai` replacement), allowed empty messages to emit escalated blank rows, added `utf-8-sig` BOM loading, fell back to `extract_rules` + `needs_human=True` on API failures, included `thoughtsTokenCount` in output token accounting, and re-verified (`71/71 OK`, live dev `114/120` field / `15/20` record, live validation `83/90` field / `9/15` record).
  - Architectural generalization pass: switched LLM-mode area validation to quote-grounded + `_NON_PUNE_LOCATIONS` blocklist + negation/move checks (keeping `PUNE_LOCALITIES` for offline `rules`), changed `inverter`/`fan` qualification to clause-level association respecting list separators, expanded Hinglish modal/availability intent for `kal`/`parso` while keeping past events rejected, added standard appliance synonyms (`aircon`, `washer`, `friz`, `giser`, `gijar`) across `evidence.py` and `extractor.py`, fixed `run.py` footer on total API failure to report `API error fallback` instead of `offline rule-based backend`, and verified (`72/72 OK`, 21/21 adversarial checks, live dev `113/120` field / `14/20` record, live validation `84/90` field / `10/15` record, `TP=9 FP=0 FN=0 TN=6`).
