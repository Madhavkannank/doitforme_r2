"""Single-command CLI for Sunrise Repairs message-to-booking extraction.

Usage:
    python run.py messages.json
    python run.py unseen.json --mode rules
    python run.py messages.json --mode gemini --out predictions.json
    python run.py messages.json --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from extractor import (
    _empty_record,
    _load_dotenv_if_present,
    extract_gemini_batch,
    extract_message,
    extract_rules,
)

# Published Gemini 3.5 Flash-Lite paid-tier standard rates (USD per 1M tokens).
# Source: https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-24).
# Output price includes thinking tokens. Verify current billing rates before production use.
REF_INPUT_USD_PER_1M = 0.30
REF_OUTPUT_USD_PER_1M = 2.50


def validate_input_messages(messages: Any) -> list[dict[str, Any]]:
    """Strictly validate input messages before making any API call.

    - Input must be a JSON array of objects.
    - Every message must have a non-empty string 'text'.
    - Existing 'id' values must be non-null str/int (not bool/float/list/dict) and unique.
    - IDs are auto-assigned only when genuinely absent, avoiding collisions.
    """
    if not isinstance(messages, list):
        raise ValueError(f"Input must be a JSON array, got {type(messages).__name__}")

    used_keys: set[tuple[str, Any]] = set()
    used_ints: set[int] = set()
    explicit_msgs: list[tuple[int, dict[str, Any], bool]] = []

    for idx, msg in enumerate(messages, start=1):
        if not isinstance(msg, dict):
            raise ValueError(f"Message[{idx - 1}] must be a JSON object, got {type(msg).__name__}")
        if "text" not in msg or not isinstance(msg["text"], str):
            raise ValueError(
                f"Message[{idx - 1}] must have a string 'text' field, got {msg.get('text')!r}"
            )

        has_id = "id" in msg
        if has_id:
            mid = msg["id"]
            if mid is None or isinstance(mid, bool) or not isinstance(mid, (str, int)):
                raise ValueError(
                    f"Message[{idx - 1}] has invalid 'id': expected non-null str or int, "
                    f"got {mid!r} ({type(mid).__name__})"
                )
            key = (type(mid).__name__, mid)
            if key in used_keys:
                raise ValueError(f"Duplicate input message ID: {mid!r}")
            used_keys.add(key)
            if isinstance(mid, int):
                used_ints.add(mid)
        explicit_msgs.append((idx, msg, has_id))

    normalized: list[dict[str, Any]] = []
    next_id = 1
    for _idx, msg, has_id in explicit_msgs:
        if has_id:
            normalized.append(msg)
        else:
            while next_id in used_ints:
                next_id += 1
            used_ints.add(next_id)
            used_keys.add(("int", next_id))
            normalized.append({**msg, "id": next_id})
            next_id += 1

    return normalized


def load_messages(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return validate_input_messages(data)


def format_table(records: list[dict[str, Any]], reasons_map: dict[Any, list[str]] | None = None) -> str:
    cols = ["id", "appliance", "problem", "area", "day", "phone", "needs_human"]
    rows: list[list[str]] = []
    for r in records:
        row = [
            str(r.get("id", "")),
            str(r.get("appliance", "")),
            str(r.get("problem", "")),
            str(r.get("area", "")),
            str(r.get("day", "")),
            str(r.get("phone", "")),
            "YES" if r.get("needs_human") else "no",
        ]
        if reasons_map is not None:
            row.append("; ".join(reasons_map.get(r.get("id"), [])))
        rows.append(row)

    headers = cols + (["reasons"] if reasons_map is not None else [])
    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], min(len(val), 42))

    def _clip(s: str, w: int) -> str:
        return s if len(s) <= w else s[: w - 3] + "..."

    header_line = " | ".join(_clip(h, widths[i]).ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "-+-".join("-" * w for w in widths)
    body_lines = [
        " | ".join(_clip(val, widths[i]).ljust(widths[i]) for i, val in enumerate(row))
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract Sunrise Repairs booking records from customer messages JSON."
    )
    parser.add_argument("input", type=Path, help="Path to JSON file of {id, text} messages.")
    parser.add_argument(
        "--mode",
        choices=("auto", "rules", "gemini"),
        default="auto",
        help="Extraction backend (default: auto = Gemini if GEMINI_API_KEY is set, else rules).",
    )
    parser.add_argument("--model", default=None, help="Gemini model override (default: gemini-3.5-flash-lite).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Messages per Gemini API call (default: 20; saves system-prompt tokens and avoids 429s).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save output JSON.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of a table.")
    parser.add_argument("--show-reasons", action="store_true", help="Include escalation/guardrail reasons column.")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 1

    try:
        normalized_messages = load_messages(args.input)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Error: invalid input file {args.input}: {exc}", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    reasons_map: dict[Any, list[str]] = {}
    total_in = 0
    total_out = 0
    api_fallback_count = 0
    backend_used = "rules"

    _load_dotenv_if_present()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    selected_model = args.model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    use_gemini = args.mode == "gemini" or (args.mode == "auto" and bool(api_key))

    if use_gemini and not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    if use_gemini and args.batch_size > 1:
        backend_used = f"gemini:{selected_model}"
        for start in range(0, len(normalized_messages), args.batch_size):
            chunk = normalized_messages[start : start + args.batch_size]
            non_empty_chunk = [m for m in chunk if m["text"].strip()]
            empty_ids = {m["id"] for m in chunk if not m["text"].strip()}
            chunk_by_id: dict[Any, dict[str, Any]] = {}
            chunk_reasons: dict[Any, list[str]] = {}
            for eid in empty_ids:
                blank = _empty_record(eid)
                blank["needs_human"] = True
                chunk_by_id[eid] = blank
                chunk_reasons[eid] = ["empty message"]
            if non_empty_chunk:
                try:
                    recs, api_reasons, usage = extract_gemini_batch(
                        non_empty_chunk, api_key=api_key, model=selected_model
                    )
                    for r in recs:
                        chunk_by_id[r["id"]] = r
                    chunk_reasons.update(api_reasons)
                    total_in += usage.get("input_tokens", 0)
                    total_out += usage.get("output_tokens", 0)
                except Exception as batch_err:
                    print(
                        f"Warning: batch [{start}:{start + len(chunk)}] failed ({batch_err}); "
                        "retrying messages individually.",
                        file=sys.stderr,
                    )
                    for msg in non_empty_chunk:
                        try:
                            rec, notes, usage, backend_used = extract_message(
                                msg, mode=args.mode, model=args.model
                            )
                            chunk_by_id[rec["id"]] = rec
                            chunk_reasons[rec["id"]] = notes
                            total_in += usage.get("input_tokens", 0)
                            total_out += usage.get("output_tokens", 0)
                        except Exception as single_err:
                            api_fallback_count += 1
                            fallback, fb_notes, _ = extract_rules(msg)
                            fallback["needs_human"] = True
                            chunk_by_id[msg["id"]] = fallback
                            chunk_reasons[msg["id"]] = [f"API error fallback: {single_err}", *fb_notes]
            for msg in chunk:
                mid = msg["id"]
                results.append(chunk_by_id[mid])
                reasons_map[mid] = chunk_reasons.get(mid, [])
    else:
        for msg in normalized_messages:
            if not msg["text"].strip():
                blank = _empty_record(msg["id"])
                blank["needs_human"] = True
                results.append(blank)
                reasons_map[msg["id"]] = ["empty message"]
                continue
            try:
                rec, notes, usage, backend_used = extract_message(msg, mode=args.mode, model=args.model)
                results.append(rec)
                reasons_map[rec["id"]] = notes
                total_in += usage.get("input_tokens", 0)
                total_out += usage.get("output_tokens", 0)
            except Exception as single_err:
                api_fallback_count += 1
                fallback, fb_notes, _ = extract_rules(msg)
                fallback["needs_human"] = True
                results.append(fallback)
                reasons_map[msg["id"]] = [f"API error fallback: {single_err}", *fb_notes]

    if args.out is not None:
        args.out.write_text(json.dumps(results, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(results, indent=4, ensure_ascii=False))
    else:
        print(f"Backend: {backend_used} | Messages: {len(results)}")
        print()
        print(format_table(results, reasons_map if args.show_reasons else None))
        print()
        if total_in or total_out:
            scale = 1000.0 / max(1, len(results))
            est_in = total_in * scale
            est_out = total_out * scale
            est_cost = (est_in / 1_000_000) * REF_INPUT_USD_PER_1M + (
                est_out / 1_000_000
            ) * REF_OUTPUT_USD_PER_1M
            fallback_note = (
                f" ({api_fallback_count} message(s) fell back to offline rules due to API error)"
                if api_fallback_count
                else ""
            )
            print(
                f"Tokens: {total_in} in / {total_out} out "
                f"(~{est_in:.0f} in / ~{est_out:.0f} out per 1,000 msgs; "
                f"est. ~${est_cost:.2f} / 1,000 msgs at ${REF_INPUT_USD_PER_1M}/1M in, ${REF_OUTPUT_USD_PER_1M}/1M out)"
                f"{fallback_note}"
            )
        elif api_fallback_count:
            print(
                f"API error fallback: {api_fallback_count}/{len(results)} message(s) fell back "
                "to offline rules and were escalated (needs_human=True). Cost: $0.00."
            )
        else:
            print("Cost: $0.00 / 1,000 messages (offline rule-based backend).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
