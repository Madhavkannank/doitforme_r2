"""Honest per-field scorer for Sunrise Repairs predictions vs gold.json.

Canonical prediction generation lives in run.py. This script only evaluates
already-generated predictions JSON against gold.json:

    python run.py messages.json --out predictions.json
    python score.py --pred predictions.json

Primary metric: strict exact match (lowercased, collapsed whitespace) per field.
Optional secondary line: human-written judgements from problem_judgements.json,
bound to the exact prediction via SHA-256 fingerprint. Stale or legacy
(unfingerprinted) judgements are flagged and never counted as verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

FIELDS = ("appliance", "problem", "area", "day", "phone", "needs_human")
STRING_FIELDS = ("appliance", "problem", "area", "day", "phone")
REQUIRED_RECORD_KEYS = ("id", *FIELDS)


def _parse_bool(value: Any, context: str) -> bool:
    """Strictly parse a JSON boolean. Rejects strings like 'false', ints, None, etc."""
    if not isinstance(value, bool):
        raise ValueError(
            f"Invalid boolean for {context}: expected true/false, "
            f"got {value!r} ({type(value).__name__})"
        )
    return value


def _parse_str(value: Any, context: str) -> str:
    """Strictly validate a JSON string field. Rejects None, ints, bools, lists, dicts."""
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid string for {context}: expected str, "
            f"got {value!r} ({type(value).__name__})"
        )
    return value


def _validate_record_schema(rec: Any, label: str, idx: int) -> None:
    """Validate that a gold or prediction record has all required keys with exact types."""
    if not isinstance(rec, dict):
        raise ValueError(f"{label}[{idx}] must be a JSON object, got {type(rec).__name__}")
    if "id" not in rec or rec["id"] is None:
        raise ValueError(f"{label}[{idx}] is missing required 'id'")
    rid = rec["id"]
    missing = [k for k in REQUIRED_RECORD_KEYS if k not in rec]
    if missing:
        raise ValueError(f"{label}[{idx}] (id={rid!r}) is missing required fields: {missing}")
    for sf in STRING_FIELDS:
        _parse_str(rec[sf], f"{label} id={rid!r} field {sf!r}")
    _parse_bool(rec["needs_human"], f"{label} id={rid!r} field 'needs_human'")


def _id_key(val: Any, context: str) -> tuple[str, Any]:
    if isinstance(val, bool) or not isinstance(val, (str, int)):
        raise ValueError(
            f"Invalid ID in {context}: expected str or int, "
            f"got {val!r} ({type(val).__name__})"
        )
    return (type(val).__name__, val)


def _validate_and_index(
    records: Any, label: str
) -> tuple[list[Any], dict[tuple[str, Any], dict[str, Any]]]:
    """Validate record list structure, required fields, types, IDs, and uniqueness."""
    if not isinstance(records, list):
        raise ValueError(f"{label} must be a JSON array, got {type(records).__name__}")

    ordered_ids: list[Any] = []
    index: dict[tuple[str, Any], dict[str, Any]] = {}
    duplicates: list[Any] = []

    for idx, rec in enumerate(records):
        _validate_record_schema(rec, label, idx)
        key = _id_key(rec["id"], f"{label}[{idx}]")
        if key in index:
            duplicates.append(rec["id"])
            continue
        index[key] = rec
        ordered_ids.append(rec["id"])

    if duplicates:
        raise ValueError(f"{label} contains duplicate IDs: {duplicates}")

    return ordered_ids, index


def prediction_fingerprint(record: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a schema-validated prediction record.

    Missing or invalid fields raise ValueError instead of colliding with ''.
    """
    _validate_record_schema(record, "prediction", 0)
    canonical = {
        "id": record["id"],
        "appliance": record["appliance"],
        "problem": record["problem"],
        "area": record["area"],
        "day": record["day"],
        "phone": record["phone"],
        "needs_human": record["needs_human"],
    }
    payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_judgements(path: Path) -> dict[str, Any]:
    """Load problem judgements in either fingerprinted-v1 or legacy flat format.

    Returns a normalized structure:
        {
            "format": "fingerprinted-v1" | "legacy",
            "entries": {
                "<id>": {"verdict": bool, "fingerprint": str | None}
            }
        }
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Judgements file {path} must be a JSON object")

    if raw.get("_format") == "fingerprinted-v1" or isinstance(raw.get("judgements"), dict):
        items = raw.get("judgements")
        if not isinstance(items, dict):
            raise ValueError(f"Judgements file {path} has invalid 'judgements' field")
        entries: dict[str, dict[str, Any]] = {}
        for k, entry in items.items():
            if not isinstance(entry, dict) or "verdict" not in entry or "fingerprint" not in entry:
                raise ValueError(
                    f"Judgements entry for id={k!r} must have 'verdict' and 'fingerprint'"
                )
            verdict = _parse_bool(entry["verdict"], f"judgements id={k!r} field 'verdict'")
            fp = entry["fingerprint"]
            if not isinstance(fp, str) or not fp.strip():
                raise ValueError(f"Judgements entry for id={k!r} has invalid 'fingerprint'")
            entries[str(k)] = {"verdict": verdict, "fingerprint": fp.strip()}
        return {"format": "fingerprinted-v1", "entries": entries}

    # Legacy flat format: {"1": true, ...} — never silently treated as verified.
    entries = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        verdict = _parse_bool(v, f"legacy judgements id={k!r}")
        entries[str(k)] = {"verdict": verdict, "fingerprint": None}
    return {"format": "legacy", "entries": entries}


def _norm(field: str, value: Any, context: str) -> Any:
    if field == "needs_human":
        return _parse_bool(value, context)
    return " ".join(_parse_str(value, context).strip().lower().split())


def score_records(
    gold_list: list[dict[str, Any]],
    pred_list: list[dict[str, Any]],
    problem_judgements: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gold_ids, gold_by_key = _validate_and_index(gold_list, "gold")
    pred_ids, pred_by_key = _validate_and_index(pred_list, "predictions")

    gold_key_set = set(gold_by_key.keys())
    pred_key_set = set(pred_by_key.keys())

    missing_ids = [mid for mid in gold_ids if _id_key(mid, "gold") not in pred_key_set]
    extra_ids = [mid for mid in pred_ids if _id_key(mid, "predictions") not in gold_key_set]
    if missing_ids or extra_ids:
        parts = []
        if missing_ids:
            parts.append(f"missing IDs: {missing_ids}")
        if extra_ids:
            parts.append(f"unexpected extra IDs: {extra_ids}")
        raise ValueError("Prediction ID mismatch against gold (" + "; ".join(parts) + ")")

    per_field_ok = {f: 0 for f in FIELDS}
    record_exact_ok = 0
    record_mismatch_ids: list[Any] = []
    hallucinated_nonempty = {f: 0 for f in FIELDS if f != "needs_human"}
    gold_empty_count = {f: 0 for f in FIELDS if f != "needs_human"}
    mismatches: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []

    tp = fp = fn = tn = 0

    for msg_id in gold_ids:
        key = _id_key(msg_id, "gold")
        g = gold_by_key[key]
        p = pred_by_key[key]
        row: dict[str, Any] = {"id": msg_id}
        record_all_ok = True
        for f in FIELDS:
            gv = _norm(f, g[f], f"gold id={msg_id!r} field {f!r}")
            pv = _norm(f, p[f], f"predictions id={msg_id!r} field {f!r}")
            ok = gv == pv
            row[f] = ok
            if ok:
                per_field_ok[f] += 1
            else:
                record_all_ok = False
                mismatches.append(
                    {"id": msg_id, "field": f, "gold": g[f], "pred": p[f]}
                )
            if f != "needs_human" and gv == "":
                gold_empty_count[f] += 1
                if pv != "":
                    hallucinated_nonempty[f] += 1

        if record_all_ok:
            record_exact_ok += 1
        else:
            record_mismatch_ids.append(msg_id)

        gh = _parse_bool(g["needs_human"], f"gold id={msg_id!r} field 'needs_human'")
        ph = _parse_bool(p["needs_human"], f"predictions id={msg_id!r} field 'needs_human'")
        if gh and ph:
            tp += 1
        elif not gh and ph:
            fp += 1
        elif gh and not ph:
            fn += 1
        else:
            tn += 1

        matrix_rows.append(row)

    # Human judgements check with fingerprint binding
    hand_judged_ok: int | None = None
    hand_judged_total: int | None = None
    stale_judgement_ids: list[Any] = []
    legacy_judgement_ids: list[Any] = []
    missing_judgement_ids: list[Any] = []

    if problem_judgements is not None:
        # Accept either normalized {"format": ..., "entries": ...} or legacy flat dict.
        if "entries" in problem_judgements and "format" in problem_judgements:
            j_format = problem_judgements["format"]
            entries = problem_judgements["entries"]
        else:
            j_format = "legacy"
            entries = {}
            for k, v in problem_judgements.items():
                if k.startswith("_"):
                    continue
                entries[str(k)] = {
                    "verdict": _parse_bool(v, f"legacy judgements id={k!r}"),
                    "fingerprint": None,
                }

        verified_verdicts: list[bool] = []
        for msg_id in gold_ids:
            sid = str(msg_id)
            if sid not in entries:
                missing_judgement_ids.append(msg_id)
                continue
            entry = entries[sid]
            verdict = _parse_bool(entry["verdict"], f"judgements id={sid!r} field 'verdict'")
            expected_fp = entry.get("fingerprint")
            if j_format == "legacy" or not expected_fp:
                legacy_judgement_ids.append(msg_id)
                continue
            actual_fp = prediction_fingerprint(pred_by_key[_id_key(msg_id, "gold")])
            if expected_fp != actual_fp:
                stale_judgement_ids.append(msg_id)
                continue
            verified_verdicts.append(verdict)

        hand_judged_ok = sum(1 for v in verified_verdicts if v)
        hand_judged_total = len(verified_verdicts)

    total = len(gold_ids)
    return {
        "total": total,
        "per_field_ok": per_field_ok,
        "record_exact_ok": record_exact_ok,
        "record_mismatch_ids": record_mismatch_ids,
        "hand_judged_ok": hand_judged_ok,
        "hand_judged_total": hand_judged_total,
        "stale_judgement_ids": stale_judgement_ids,
        "legacy_judgement_ids": legacy_judgement_ids,
        "missing_judgement_ids": missing_judgement_ids,
        "hallucinated_nonempty": hallucinated_nonempty,
        "gold_empty_count": gold_empty_count,
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "matrix_rows": matrix_rows,
        "mismatches": mismatches,
    }


def print_report(result: dict[str, Any], backend_label: str) -> None:
    total = result["total"]
    print(f"Scoring Report ({backend_label}) — {total} messages")
    print("=" * 72)
    print()

    # 1. Per-message strict exact-match table
    header = "id | " + " | ".join(f"{f[:7]:^7}" for f in FIELDS)
    sep = "---+" + "+".join("-" * 9 for _ in FIELDS)
    print(header)
    print(sep)
    for row in result["matrix_rows"]:
        cells = " | ".join(f"{('OK' if row[f] else 'WRONG'):^7}" for f in FIELDS)
        print(f"{row['id']:>2} | {cells}")
    print()

    # 2. Per-field strict exact-match summary (headline score)
    print("Per-Field Strict Exact-Match Accuracy:")
    print(f"{'field':<14} {'correct':>8} {'total':>6} {'pct':>8}")
    print("-" * 40)
    total_correct = 0
    for f in FIELDS:
        c = result["per_field_ok"][f]
        total_correct += c
        print(f"{f:<14} {c:>8} {total:>6} {(100.0 * c / total):>7.1f}%")
    total_cells = total * len(FIELDS)
    print("-" * 40)
    print(f"{'ALL FIELDS':<14} {total_correct:>8} {total_cells:>6} {(100.0 * total_correct / total_cells):>7.1f}%")
    rec_ok = result["record_exact_ok"]
    rec_pct = 100.0 * rec_ok / total if total else 0.0
    print(f"{'RECORD EXACT':<14} {rec_ok:>8} {total:>6} {rec_pct:>7.1f}%")
    if result["record_mismatch_ids"]:
        print(f"Record-level mismatched IDs: {result['record_mismatch_ids']}")

    if result.get("hand_judged_total") is not None:
        hj_ok = result["hand_judged_ok"]
        hj_tot = result["hand_judged_total"]
        stale = result["stale_judgement_ids"]
        legacy = result["legacy_judgement_ids"]
        missing = result["missing_judgement_ids"]
        print()
        if hj_tot > 0:
            print(
                f"problem, hand-judged (verified fingerprint): "
                f"{hj_ok}/{hj_tot} ({100.0 * hj_ok / hj_tot:.1f}%)"
            )
        else:
            print("problem, hand-judged (verified fingerprint): 0 verified")
        if stale:
            print(f"  WARNING: stale judgements require re-review for IDs: {stale}")
        if legacy:
            print(f"  WARNING: legacy unfingerprinted judgements (not verified) for IDs: {legacy}")
        if missing:
            print(f"  WARNING: missing judgements for IDs: {missing}")
    print()

    # 3. Unknowns / hallucination audit
    print("Unknown-Field Discipline (lower guesses is better):")
    print(f"{'field':<14} {'gold_empty':>10} {'guessed':>9}")
    print("-" * 36)
    for f in FIELDS:
        if f == "needs_human":
            continue
        print(f"{f:<14} {result['gold_empty_count'][f]:>10} {result['hallucinated_nonempty'][f]:>9}")
    print()

    # 4. needs_human confusion matrix
    cm = result["confusion"]
    print(
        f"needs_human Confusion Matrix: "
        f"TP={cm['TP']}  FP={cm['FP']}  FN={cm['FN']}  TN={cm['TN']} "
        f"(FN = missed escalation)"
    )
    print()

    # 5. Detailed strict mismatches
    if result["mismatches"]:
        print(f"Strict Mismatches ({len(result['mismatches'])}):")
        for m in result["mismatches"]:
            print(f"  ID {m['id']:>2} | {m['field']:<12} | gold={m['gold']!r} | pred={m['pred']!r}")
    else:
        print("Strict Mismatches: none")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score predictions JSON produced by run.py strictly against gold.json. "
            "Run 'python run.py messages.json --out predictions.json' first."
        )
    )
    parser.add_argument("--gold", type=Path, default=Path("gold.json"))
    parser.add_argument(
        "--pred",
        type=Path,
        required=True,
        help="Predictions JSON produced by run.py (canonical extraction pipeline).",
    )
    parser.add_argument(
        "--judgements",
        type=Path,
        default=Path("problem_judgements.json"),
        help="Optional fingerprinted hand-marked problem judgements JSON.",
    )
    args = parser.parse_args(argv)

    if not args.gold.exists():
        print(f"Error: gold file not found: {args.gold}", file=sys.stderr)
        return 1
    if not args.pred.exists():
        print(
            f"Error: predictions file not found: {args.pred}. "
            "Generate it with: python run.py messages.json --out predictions.json",
            file=sys.stderr,
        )
        return 1

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    preds = json.loads(args.pred.read_text(encoding="utf-8"))

    judgements: dict[str, Any] | None = None
    if args.judgements is not None and args.judgements.exists():
        judgements = load_judgements(args.judgements)

    try:
        res = score_records(gold, preds, problem_judgements=judgements)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_report(res, f"file:{args.pred}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
