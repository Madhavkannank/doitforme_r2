"""Honest per-field scorer for Sunrise Repairs predictions vs gold.json.

Primary metric: strict exact match (lowercased, collapsed whitespace) per field.
Optional secondary line: human-written judgements from problem_judgements.json
(e.g., {"1": true, "2": false, ...}), reported beside the strict score.

To guarantee you score the exact code path graders run, generate predictions
with run.py first and pass --pred:

    python run.py messages.json --out predictions.json
    python score.py --pred predictions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from extractor import _load_dotenv_if_present, extract_gemini_batch, extract_message

FIELDS = ("appliance", "problem", "area", "day", "phone", "needs_human")


def _norm(field: str, value: Any) -> Any:
    if field == "needs_human":
        return bool(value)
    return " ".join(str(value or "").strip().lower().split())


def score_records(
    gold_list: list[dict[str, Any]],
    pred_list: list[dict[str, Any]],
    problem_judgements: dict[str, bool] | None = None,
) -> dict[str, Any]:
    gold_by_id = {g["id"]: g for g in gold_list}
    pred_by_id = {p["id"]: p for p in pred_list}

    ids = [g["id"] for g in gold_list]
    missing_ids = [i for i in ids if i not in pred_by_id]
    if missing_ids:
        raise ValueError(f"Predictions missing message IDs: {missing_ids}")

    per_field_ok = {f: 0 for f in FIELDS}
    hallucinated_nonempty = {f: 0 for f in FIELDS if f != "needs_human"}
    gold_empty_count = {f: 0 for f in FIELDS if f != "needs_human"}
    mismatches: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []

    tp = fp = fn = tn = 0

    for msg_id in ids:
        g = gold_by_id[msg_id]
        p = pred_by_id[msg_id]
        row: dict[str, Any] = {"id": msg_id}
        for f in FIELDS:
            gv = _norm(f, g.get(f))
            pv = _norm(f, p.get(f))
            ok = gv == pv
            row[f] = ok
            if ok:
                per_field_ok[f] += 1
            else:
                mismatches.append(
                    {"id": msg_id, "field": f, "gold": g.get(f), "pred": p.get(f)}
                )
            if f != "needs_human" and gv == "":
                gold_empty_count[f] += 1
                if pv != "":
                    hallucinated_nonempty[f] += 1

        gh = bool(g.get("needs_human"))
        ph = bool(p.get("needs_human"))
        if gh and ph:
            tp += 1
        elif not gh and ph:
            fp += 1
        elif gh and not ph:
            fn += 1
        else:
            tn += 1

        matrix_rows.append(row)

    hand_judged_ok = None
    hand_judged_total = None
    if problem_judgements is not None:
        marked = [
            bool(problem_judgements[str(msg_id)])
            for msg_id in ids
            if str(msg_id) in problem_judgements
        ]
        if marked:
            hand_judged_ok = sum(1 for v in marked if v)
            hand_judged_total = len(marked)

    total = len(ids)
    return {
        "total": total,
        "per_field_ok": per_field_ok,
        "hand_judged_ok": hand_judged_ok,
        "hand_judged_total": hand_judged_total,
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
    if result.get("hand_judged_ok") is not None:
        hj_ok = result["hand_judged_ok"]
        hj_tot = result["hand_judged_total"]
        print(
            f"\nproblem, hand-judged (from judgements file): "
            f"{hj_ok}/{hj_tot} ({100.0 * hj_ok / hj_tot:.1f}%)"
        )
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


def _run_same_path_as_cli(
    messages: list[dict[str, Any]],
    mode: str,
    model: str | None,
    batch_size: int,
) -> tuple[list[dict[str, Any]], str]:
    """Run the exact same code path as run.py (batched Gemini when batch_size > 1)."""
    import os

    _load_dotenv_if_present()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    selected_model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    use_gemini = mode == "gemini" or (mode == "auto" and bool(api_key))

    if use_gemini and not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    preds: list[dict[str, Any]] = []
    if use_gemini and batch_size > 1:
        backend_label = f"gemini:{selected_model} (batch={batch_size})"
        for start in range(0, len(messages), batch_size):
            chunk = messages[start : start + batch_size]
            recs, _, _ = extract_gemini_batch(chunk, api_key=api_key, model=selected_model)
            preds.extend(recs)
        return preds, backend_label

    backend_label = "rules"
    for msg in messages:
        rec, _, _, backend_label = extract_message(msg, mode=mode, model=model)
        preds.append(rec)
    return preds, backend_label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score predictions strictly against gold.json.")
    parser.add_argument("--messages", type=Path, default=Path("messages.json"))
    parser.add_argument("--gold", type=Path, default=Path("gold.json"))
    parser.add_argument("--pred", type=Path, default=None, help="Predictions JSON produced by run.py.")
    parser.add_argument(
        "--judgements",
        type=Path,
        default=Path("problem_judgements.json"),
        help="Optional hand-marked problem judgements JSON (default: problem_judgements.json if present).",
    )
    parser.add_argument("--mode", choices=("auto", "rules", "gemini"), default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args(argv)

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    if args.pred is not None:
        preds = json.loads(args.pred.read_text(encoding="utf-8"))
        backend_label = f"file:{args.pred}"
    else:
        messages = json.loads(args.messages.read_text(encoding="utf-8"))
        preds, backend_label = _run_same_path_as_cli(
            messages, mode=args.mode, model=args.model, batch_size=args.batch_size
        )

    judgements: dict[str, bool] | None = None
    if args.judgements is not None and args.judgements.exists():
        raw_j = json.loads(args.judgements.read_text(encoding="utf-8"))
        if isinstance(raw_j, dict):
            # Ignore metadata keys like "_note" or "_run"
            judgements = {k: bool(v) for k, v in raw_j.items() if not k.startswith("_")}

    res = score_records(gold, preds, problem_judgements=judgements)
    print_report(res, backend_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
