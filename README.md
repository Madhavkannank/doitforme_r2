# Sunrise Repairs — Message-to-Booking Extractor

[![CI](https://github.com/Madhavkannank/doitforme_r2/actions/workflows/ci.yml/badge.svg)](https://github.com/Madhavkannank/doitforme_r2/actions/workflows/ci.yml)

Small Python CLI (stdlib only — zero `pip install`) that turns messy English and Hinglish customer messages for **Sunrise Repairs** (a fictional Pune appliance repair shop covering AC, fridge, washing machine, and geyser) into structured booking records.

| Check | Result | Empty-Field Guesses | Escalations (`FN` = missed) |
| --- | --- | ---: | --- |
| Unit tests (offline, Ubuntu + Windows CI) | **73 / 73 OK** | — | — |
| Live Gemini — Dev set (`messages.json`, 20 msgs) | **113 / 120 (94.2%)** field · **14 / 20 (70.0%)** record | `0` | `TP=12 FP=1 FN=0 TN=7` |
| Live Gemini — Validation set (`holdout_messages.json`, 15 msgs) | **84 / 90 (93.3%)** field · **10 / 15 (66.7%)** record | `0` | `TP=9 FP=0 FN=0 TN=6` |
| Live Gemini — Extended set (`inp2.json`, 100 msgs) | **568 / 600 (94.7%)** field · **71 / 100 (71.0%)** record | `0` | `TP=37 FP=10 FN=0 TN=53` |
| Est. cost (`gemini-3.5-flash-lite`, batched, incl. thinking tokens) | **`~$0.34–$0.35 / 1,000 msgs`** · **`$0.00`** offline | — | — |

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

All numbers below are from the latest commit (`c1f0e8f`) using `gemini-3.5-flash-lite` (single batched call) and the offline `rules` fallback:

| Dataset & Backend | Field-Level Strict | Record-Level Strict | Empty-Field Guesses | `needs_human` CM (`FN` = missed) |
| --- | ---: | ---: | ---: | --- |
| Dev (`messages.json`, 20 msgs) — Live Gemini | **113/120 (94.2%)** | **14/20 (70.0%)** | `0` | `TP=12 FP=1 FN=0 TN=7` |
| Validation (`holdout_messages.json`, 15 msgs) — Live Gemini | **84/90 (93.3%)** | **10/15 (66.7%)** | `0` | `TP=9 FP=0 FN=0 TN=6` |
| Extended (`inp2.json`, 100 msgs) — Live Gemini (5×20) | **568/600 (94.7%)** | **71/100 (71.0%)** | `0` | `TP=37 FP=10 FN=0 TN=53` |
| Dev (`messages.json`, 20 msgs) — Offline `rules` | **111/120 (92.5%)** | **12/20 (60.0%)** | `0` | `TP=12 FP=0 FN=0 TN=8` |
| Validation (`holdout_messages.json`, 15 msgs) — Offline `rules` | **85/90 (94.4%)** | **10/15 (66.7%)** | `0` | `TP=9 FP=0 FN=0 TN=6` |
| Extended (`inp2.json`, 100 msgs) — Offline `rules` | **562/600 (93.7%)** | **67/100 (67.0%)** | `0` | `TP=37 FP=0 FN=0 TN=63` |

- **Live Gemini dev breakdown:** `appliance: 20/20`, `problem: 16/20`, `area: 20/20`, `day: 18/20`, `phone: 20/20`, `needs_human: 19/20`.
- **Live Gemini extended (`inp2.json`) breakdown:** `appliance: 99/100`, `problem: 83/100`, `area: 100/100`, `day: 96/100`, `phone: 100/100`, `needs_human: 90/100` (prior un-tuned run before plural-`ACs`/escalation/ice-vibration fixes: `564/600` live, `557/600` offline). Tokens on initial 100-msg run: `8,739 in / 13,035 out` (`~$0.35 / 1,000 msgs`, incl. `thoughtsTokenCount`).
- **Validation / extended label note:** `holdout_messages.json` (15 msgs) and `inp2.json` (100 msgs) both informed general bug fixes after their initial un-tuned runs, so they are reported as **validation / extended regression sets**, not untouched holdouts.

### Key things that failed first & how I fixed them
1. **Cancelled/past days & Hinglish `kal`/`parso`:** Earlier runs accepted cancelled, past, or inferred days; added `_is_valid_day_value()`, `_hinglish_relative_is_past_or_ambiguous()`, and weekday context filtering so past events (`"kal se AC kharab hai"`, `"parso ko repair hua"`) stay blank.
2. **Rigid guardrails on unseen phrasing:** Replaced the closed LLM-mode `PUNE_LOCALITIES` allowlist with quote-grounding + `_NON_PUNE_LOCATIONS` blocklist, switched `inverter`/`fan` checks to clause-level association, and added common appliance synonyms (`aircon`, `washer`, `friz`, `giser`, `gijar`).
3. **Flawed fuzzy scorer & API/input safety:** Deleted the earlier word-overlap matcher in favor of strict exact match + SHA-256 fingerprinted `problem_judgements.json`, added strict schema/ID/boolean validation, `utf-8-sig` BOM support, empty-message escalation, `thoughtsTokenCount` accounting, and offline `extract_rules` fallback on API errors.

> **Note on model choice:** `gemini-2.5-flash` and `gemini-2.5-flash-lite` returned `404` for this new API key (Google's response recommended `gemini-3.5-flash-lite`). `gemini-3.5-flash-lite` responded in `0.88s` and ran all 20 messages in one batched call.

### Reproducing offline / validation runs

```bash
python run.py messages.json --mode rules --out predictions_rules.json
python score.py --gold gold.json --pred predictions_rules.json --judgements none

python run.py holdout_messages.json --mode rules --out predictions_validation.json
python score.py --gold holdout_gold.json --pred predictions_validation.json --judgements none
```

## Cost for 1,000 Messages

- **Offline `rules` backend:** **\$0.00 / 1,000 messages** (runs locally on CPU, zero API calls).
- **Gemini API backend (`gemini-3.5-flash-lite`, batched `--batch-size 20`):** Measured on the latest live run (20 messages, incl. `thoughtsTokenCount`):
  - Actual tokens for 20 messages: **`1,832` input / `2,531` output**
  - Projected for 1,000 messages: **`~91,600` input / `~126,550` output**
  - Paid-tier pricing for **Gemini 3.5 Flash-Lite** (source: [ai.google.dev/gemini-api/docs/pricing](https://ai.google.dev/gemini-api/docs/pricing), checked `2026-12-24`): **`$0.30 / 1M` input**, **`$2.50 / 1M` output (including thinking tokens)**, and **`$0.03 / 1M` context cache read** (`$1.00 / 1M / hr` storage). A rate-limited free tier is also available.
  - Estimated cost: **`~$0.34 / 1,000 messages`** (verify current billing rates on Google AI Studio before production use).

## Recording (2–3 minutes)

- **Video link:** [Google Drive folder (walkthrough video + audio note)](https://drive.google.com/drive/folders/1pYNx-5L25Jp-RVdkLoJvqRraZ9sUVt2w?usp=sharing)

## What's Missing

- **Development-set tuning bias:** The 20-message `messages.json` dataset was used across multiple Gemini prompt/guardrail iterations; its scores (`113/120`–`117/120`) are tuned development-set results, **not** unbiased real-world accuracy.
- **Intentional Hinglish bare-`ko` trade-off:** Bare Hindi `ko` is not accepted as future visit intent so past events like `"parso ko repair hua"` never become fake bookings. As a trade-off, ID 8 (`"parso dopahar ko"` without a future verb) stays `""` and escalates; H10 (`"kal"`) also depends on explicit visit-intent phrasing.
- **Remaining strict-match `problem` phrasing/context gaps:** Remaining live dev mismatches are phrasing/context differences rather than hallucinations (e.g., ID 6 dropping `"after power cut"`, ID 3/11/12 paraphrases, and H12 omitting the second appliance `"AC"` from model output), with `0` empty-field guesses and `FN=0` across both live sets.
- **Hinglish problem-translation coverage:** `_validate_problem_evidence()` keeps polarity, stale-claim, and gas-consistency checks strict, so novel Hinglish symptoms outside `_SYMPTOM_CONCEPTS` (e.g., `"barf nahi jam rahi"` → `"ice not forming"`) are safely blanked and escalated rather than accepted silently.
- **Non-deterministic LLM output:** Per official Google documentation, `gemini-3.5-flash-lite` **ignores** custom `temperature`, `top_P`, and `top_K` values (and rejects frequency/presence penalties), so `temperature` has been removed from `generationConfig`. Output is steered through system instructions only and is **not** guaranteed deterministic across calls.
- **Local prediction artifacts excluded:** `predictions*.json` is gitignored to keep generated files out of Git; re-run `python run.py ... --out <file>` and `python score.py --pred <file>` to regenerate and verify scores locally.
- **No double-booking / calendar slot manager:** this tool only extracts structured booking fields; preventing double-bookings requires a separate scheduler/store.
- **No WhatsApp/SMS/email integration:** CLI reads from a JSON file only.

## Time Spent

3.5 hrs.

## AI Use

- **Claude:** Suggested labelling conventions, initial architecture (Gemini API + regex phone resolver + quote checks), and implementation prompt.
- **Gemini (`gemini-3.5-flash-lite`):** Runtime extraction model invoked via the Gemini REST API when `GEMINI_API_KEY` is set.
- **Antigravity (Gemini Helium):**
  - Implemented `extractor.py`, `run.py`, `score.py`, `test_extractor.py`, `.env.example`, and `.gitignore`.
  - Probed live Gemini Flash models, switched default to `gemini-3.5-flash-lite`, added retry/backoff and single-call batching (`--batch-size 20`).
  - Removed the earlier fuzzy word-overlap scorer, aligned `score.py` to score `run.py` output strictly, and added SHA-256 fingerprinted `problem_judgements.json`.
  - Added strict scorer schema validation (exact string/bool types, unique/matching IDs, record-level exact match) and `run.py` input validation.
  - Added `BATCH_SYSTEM_PROMPT`, strict batch ID alignment (no positional fallback), and offline `extract_rules` fallback with `needs_human=True` on API failures.
  - Built `evidence.py` (`ClauseSpan` + `EvidenceClaim`) to unify problem extraction, safety escalation, gas/negation handling, and stale-claim checks.
  - Hardened area, day, phone, and appliance checks (non-Pune blocklist, negation/move handling, `kal`/`parso` context, clause-level `inverter`/`fan`, reference-number skip, trunk `0`, synonyms `aircon`/`washer`/`friz`).
  - Added `utf-8-sig` BOM loading, empty-message escalation, `thoughtsTokenCount` accounting, and fixed the API-failure footer message.
