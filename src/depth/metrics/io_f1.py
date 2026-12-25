"""Compute F1 split by whether values appear in the input HTML.

The two partitions approximate extraction and imputation. We partition
predicted and reference leaves independently, then average section-level F1.

Expected JSONL schema (eval_results/<variant>/generations.jsonl):
    response: str            # raw LLM completion (may contain <think>...</think>)
    labels:   str            # ground truth JSON string
    messages: list           # one user message holds the input HTML

Usage:
    python -m depth.metrics.io_f1 \\
        --reference datasets/test.jsonl \\
        --generations runs/depth_4b/generations.jsonl \\
        --output runs/depth_4b/io_f1.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


from depth.data import parse_target
from depth.json_tree import leaf_values as extract_leaf_values, try_parse, value_repr
from depth.responses import (
    extract_input_html,
    add_reference_args,
    aligned_runs,
    json_text,
    prediction_text,
)

_UNIT_SUFFIXES = ("rem", "px", "em", "pt", "vh", "vw", "%")
_RGB_RE = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
# Only six-digit hex colors are converted to RGB.
_HEX_RE = re.compile(r"^#([0-9a-f]{6})$")


def _normalize_html(html: str) -> str:
    """Lowercase the HTML for containment checks. Whitespace is left intact to keep substring matching reliable."""
    return html.lower()


def _strip_trailing_zero(s: str) -> str:
    """Drop a trailing .0 ('96.0' -> '96') so integer representations match."""
    if "." in s:
        try:
            f = float(s)
            if f.is_integer():
                return str(int(f))
        except ValueError:
            pass
    return s


def value_in_html(value: Any, html_lower: str) -> bool:
    """Check whether value occurs in the input HTML via normalized substring match.

    bool / None are structural flags that rarely appear as string literals in
    HTML, so they are always treated as False (= not_in_input).
    """
    if value is None or isinstance(value, bool):
        return False
    if not isinstance(value, (str, int, float)):
        return False

    s = str(value).strip().lower()
    if not s:
        return False

    # 1. Direct substring
    if s in html_lower:
        return True

    # 2. Strip trailing .0 (96.0 -> 96)
    s_no_zero = _strip_trailing_zero(s)
    if s_no_zero != s and s_no_zero in html_lower:
        return True

    # 3. Strip trailing unit (96px -> 96)
    for suffix in _UNIT_SUFFIXES:
        if s.endswith(suffix):
            stripped = s[: -len(suffix)].strip()
            if stripped and stripped in html_lower:
                return True

    # 4. Color: rgba/rgb -> #rrggbb
    rgb_match = _RGB_RE.match(s)
    if rgb_match:
        try:
            r, g, b = (int(x) for x in rgb_match.groups())
        except ValueError:  # An oversized digit string is not a color channel.
            return False
        hex_form = f"#{r:02x}{g:02x}{b:02x}"
        if hex_form in html_lower:
            return True

    # 5. Color: #rrggbb -> rgb(r, g, b) / rgb(r,g,b)
    hex_match = _HEX_RE.match(s)
    if hex_match:
        h = hex_match.group(1)
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
        if f"rgb({r}, {g}, {b})" in html_lower:
            return True
        if f"rgb({r},{g},{b})" in html_lower:
            return True
        # Ignore alpha, but require the blue channel to end (1 must not match 100).
        return bool(
            re.search(rf"rgba\((?:{r}, {g}, {b}|{r},{g},{b})\s*[,)]", html_lower)
        )

    return False


def partition_leaves(
    leaves: dict[str, Any], html_lower: str
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Split the leaf dict into (in_input, not_in_input) sets.

    Each element is a (path, repr_value) tuple. Values are normalized with
    json.dumps to avoid false positives from type mismatches between pred/gold.
    """
    in_set: set[tuple[str, str]] = set()
    out_set: set[tuple[str, str]] = set()
    for path, value in leaves.items():
        pair = (path, value_repr(value))
        if value_in_html(value, html_lower):
            in_set.add(pair)
        else:
            out_set.add(pair)
    return in_set, out_set


def compute_partition_f1(
    pred_set: set[tuple[str, str]],
    gold_set: set[tuple[str, str]],
) -> tuple[float, float, float]:
    """Return (precision, recall, F1) between the two sets.

    Same convention as src/depth/reward/kv_f1.py:compute_kv_f1:
      - both empty   -> (1.0, 1.0, 1.0)
      - one empty    -> (0.0, 0.0, 0.0)
    """
    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gold_set:
        return 0.0, 0.0, 0.0
    tp = len(pred_set & gold_set)
    if tp == 0:
        return 0.0, 0.0, 0.0
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def process_one_sample(
    record: dict, *, response_key: str = "response", ground_truth_key: str = "labels"
) -> dict | None:
    """Compute F1 for a single sample.

    Returns:
        A metrics dict, or None on fatal errors. A response parse failure yields
        empty predicted leaf sets (scored against the gold), not None.
    """
    html = extract_input_html(record)
    labels = record.get(ground_truth_key)
    response = record.get(response_key)

    if not html or not html.strip() or response is None:
        return None
    try:
        gold_obj = parse_target(json_text(labels))
    except (ValueError, TypeError, RecursionError):
        return None

    html_lower = _normalize_html(html)

    try:
        pred_obj, pred_ok = try_parse(prediction_text(response))
        pred_leaves = extract_leaf_values(pred_obj) if pred_ok else {}
    except (ValueError, TypeError, RecursionError):
        pred_leaves = {}
        pred_ok = False

    try:
        gold_leaves = extract_leaf_values(gold_obj)
    except RecursionError:
        return None

    pred_in, pred_out = partition_leaves(pred_leaves, html_lower)
    gold_in, gold_out = partition_leaves(gold_leaves, html_lower)

    p_in, r_in, f1_in = compute_partition_f1(pred_in, gold_in)
    p_out, r_out, f1_out = compute_partition_f1(pred_out, gold_out)
    p_all, r_all, f1_all = compute_partition_f1(pred_in | pred_out, gold_in | gold_out)

    return {
        "parse_failed": not pred_ok,
        "gold_in_size": len(gold_in),
        "gold_not_in_size": len(gold_out),
        "pred_in_size": len(pred_in),
        "pred_not_in_size": len(pred_out),
        "in_input": {"precision": p_in, "recall": r_in, "f1": f1_in},
        "not_in_input": {"precision": p_out, "recall": r_out, "f1": f1_out},
        "overall": {"precision": p_all, "recall": r_all, "f1": f1_all},
    }


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def aggregate(per_sample: list[dict]) -> dict:
    """Aggregate per-sample results with Macro averaging."""
    n = len(per_sample)
    parse_failed = sum(1 for s in per_sample if s.get("parse_failed"))
    keys = ("in_input", "not_in_input", "overall")
    f1 = {k: _mean([s[k]["f1"] for s in per_sample]) for k in keys}
    precision = {k: _mean([s[k]["precision"] for s in per_sample]) for k in keys}
    recall = {k: _mean([s[k]["recall"] for s in per_sample]) for k in keys}
    avg_size = {
        "gold_in_input": _mean([s["gold_in_size"] for s in per_sample]),
        "gold_not_in_input": _mean([s["gold_not_in_size"] for s in per_sample]),
        "pred_in_input": _mean([s["pred_in_size"] for s in per_sample]),
        "pred_not_in_input": _mean([s["pred_not_in_size"] for s in per_sample]),
    }
    return {
        "num_samples": n,
        "num_parse_failed": parse_failed,
        "macro_f1": f1,
        "macro_precision": precision,
        "macro_recall": recall,
        "average_partition_size": avg_size,
    }


def format_summary(result: dict, generations_path: Path) -> str:
    """Build the summary string for stdout display."""
    f1 = result["macro_f1"]
    p = result["macro_precision"]
    r = result["macro_recall"]
    sz = result["average_partition_size"]
    lines = [
        f"Generations : {generations_path}",
        f"Samples     : {result['num_samples']} (parse_failed={result['num_parse_failed']})",
        "",
        f"{'Partition':<14} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AvgGoldSize':>13}",
        "-" * 60,
        f"{'in_input':<14} {p['in_input']:>10.4f} {r['in_input']:>10.4f} "
        f"{f1['in_input']:>10.4f} {sz['gold_in_input']:>13.2f}",
        f"{'not_in_input':<14} {p['not_in_input']:>10.4f} {r['not_in_input']:>10.4f} "
        f"{f1['not_in_input']:>10.4f} {sz['gold_not_in_input']:>13.2f}",
        f"{'overall':<14} {p['overall']:>10.4f} {r['overall']:>10.4f} "
        f"{f1['overall']:>10.4f} "
        f"{sz['gold_in_input'] + sz['gold_not_in_input']:>13.2f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--generations",
        type=Path,
        required=True,
        help="Path to generations.jsonl (eval_results/<variant>/generations.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for the aggregated JSON. If omitted, nothing is written.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Process only the first N samples (for debugging)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-sample F1 as it is computed",
    )
    add_reference_args(parser)
    parser.add_argument(
        "--transformed-input",
        action="store_true",
        help="For transformed prompts (e.g. ReaderLM-v2), use original HTML from --reference.",
    )
    args = parser.parse_args(argv)
    if args.max_samples is not None and not args.allow_partial:
        parser.error("--max-samples requires --allow-partial")

    if not args.generations.exists():
        print(f"[error] not found: {args.generations}", file=sys.stderr)
        return 1

    per_sample: list[dict] = []
    try:
        records = aligned_runs(
            [args.generations],
            args.reference,
            max_samples=args.max_samples,
            transformed_inputs=(args.generations,) if args.transformed_input else (),
        )
        for idx, (_, sid, _, record) in enumerate(records):
            result = process_one_sample(record)
            if result is None:
                raise ValueError(f"Cannot compute HTML partitions for {sid}")
            per_sample.append(result)
            if args.verbose:
                print(
                    f"[{idx}] in_input F1={result['in_input']['f1']:.4f} "
                    f"(gold={result['gold_in_size']}) | "
                    f"not_in F1={result['not_in_input']['f1']:.4f} "
                    f"(gold={result['gold_not_in_size']}) | "
                    f"parse_failed={result['parse_failed']}"
                )

    except (ValueError, OSError, RecursionError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if not per_sample:
        print("[error] no valid samples found", file=sys.stderr)
        return 1

    aggregated = aggregate(per_sample)
    aggregated["generations_path"] = str(args.generations)
    aggregated["num_skipped"] = 0

    print(format_summary(aggregated, args.generations))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(aggregated, f, ensure_ascii=False, indent=2)
        print(f"\nSaved: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
