#!/usr/bin/env python3
"""NEST-Bench evaluation metrics.

Computes the metrics reported in the paper:
    PR     : fraction of predictions that parse as JSON
    TSF    : tree-structure F1 over field paths (value-independent)
    KVF    : F1 over exact leaf (path, value) pairs
    F1_in  : F1 over leaf values present in the input HTML (extraction)
    F1_out : F1 over leaf values absent from the input HTML (imputation)

Markdown code fences are always stripped from responses, so the same command
works for both local models and API outputs.

Usage:
    python -m depth.metrics.nest_bench <generations_file> --reference <test_split> [--skip-io] [--wandb-run NAME]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import wandb
from tqdm import tqdm

from depth.metrics.io_f1 import (  # noqa: E402
    aggregate as aggregate_io,
    process_one_sample as process_one_io_sample,
)
from depth.json_tree import f1, field_paths, kv_pairs, try_parse  # noqa: E402
from depth.responses import (
    add_reference_args,
    iter_jsonl,
    json_text,
    load_generations,
    prediction_text,
)


def _gold_obj(record: dict) -> Any:
    """Reject missing or invalid reference trees before they affect the mean."""
    gold_raw = record.get("labels")
    if gold_raw is None:
        raise ValueError("record has no 'labels' (ground truth); cannot score")
    gold_text = json_text(gold_raw)
    gold_obj, ok = try_parse(gold_text)
    if not ok or not isinstance(gold_obj, (dict, list)):
        raise ValueError("ground-truth 'labels' is null or unparseable; cannot score")
    return gold_obj


def score_record(record: dict, validator: Any | None) -> dict[str, float | int | None]:
    """Compute the canonical per-sample metrics for one generation record.

    PR/TSF/KVF reuse ``depth.json_tree``; F1_in/F1_out reuse
    ``depth.metrics.io_f1.process_one_sample`` (its own preprocessing and
    empty-set convention).
    """
    gold_obj = _gold_obj(record)
    if record.get("response") is None:
        raise ValueError("missing or null 'response' in generation")
    pred_obj, pred_ok = try_parse(prediction_text(record["response"]))

    # An overly deep reference invalidates the run. Score predictions separately.
    try:
        gold_paths = field_paths(gold_obj)
        gold_kv = kv_pairs(gold_obj)
    except RecursionError as exc:
        raise ValueError("Reference exceeds the nesting limit") from exc

    # TSF / KVF: a prediction that fails to parse scores 0 (nest_bench convention).
    if pred_ok:
        try:
            tsf = f1(field_paths(pred_obj), gold_paths)
        except RecursionError:
            tsf = f1(set(), gold_paths)
        try:
            kvf = f1(kv_pairs(pred_obj), gold_kv)
        except RecursionError:
            kvf = f1(set(), gold_kv)
    else:
        tsf = 0.0
        kvf = 0.0

    io = process_one_io_sample(record)
    if io is None:
        f1_in: float | None = None
        f1_out: float | None = None
    else:
        f1_in = io["in_input"]["f1"]
        f1_out = io["not_in_input"]["f1"]

    result: dict[str, float | int | None] = {
        "parse_ok": int(pred_ok),
        "tsf": float(tsf),
        "kvf": float(kvf),
        "f1_in": f1_in,
        "f1_out": f1_out,
    }
    if validator is not None:
        result["schema_ok"] = int(pred_ok and validator.is_valid(pred_obj))
    return result


def _iter_pairs(
    predictions: list[str], ground_truths: list[str]
) -> Iterator[tuple[Any | None, bool, Any]]:
    """Require a valid target for every prediction, including parse failures."""
    for i, (p, g) in enumerate(zip(predictions, ground_truths, strict=True), 1):
        gold_obj, gold_ok = try_parse(g)
        if not gold_ok or not isinstance(gold_obj, (dict, list)):
            raise ValueError(f"pair {i}: invalid reference JSON")
        pred_obj, pred_ok = try_parse(p)
        yield pred_obj, pred_ok, gold_obj


class Evaluator:
    """Computes PR / TSF / KVF from prediction and ground-truth JSON strings.

    F1_in / F1_out need the input HTML and are computed separately by
    ``evaluate_io_from_path()``.
    """

    def pass_rate(self, predictions: list[str]) -> float:
        """Fraction of predictions that parse as JSON."""
        if not predictions:
            return 0.0
        success = sum(
            1 for p in tqdm(predictions, desc="PR", file=sys.stderr) if try_parse(p)[1]
        )
        return success / len(predictions)

    def tree_structure_f1(
        self, predictions: list[str], ground_truths: list[str]
    ) -> float | None:
        """Mean F1 over field-path sets (object fields, independent of values).

        Invalid references stop scoring. Invalid predictions score zero.
        """
        if not predictions or not ground_truths:
            return None
        total, valid = 0.0, 0
        pairs = _iter_pairs(predictions, ground_truths)
        for pred_obj, pred_ok, gold_obj in tqdm(
            pairs, total=len(predictions), desc="TSF", file=sys.stderr
        ):
            try:
                gold_paths = field_paths(gold_obj)
            except RecursionError as exc:
                raise ValueError("Reference exceeds the nesting limit") from exc
            if not pred_ok:
                valid += 1
                continue
            try:
                pred_paths = field_paths(pred_obj)
            except RecursionError:
                pred_paths = set()
            total += f1(pred_paths, gold_paths)
            valid += 1
        return total / valid if valid > 0 else 0.0

    def key_value_f1(
        self, predictions: list[str], ground_truths: list[str]
    ) -> float | None:
        """Mean F1 over exact leaf (path, value) pairs, including array items.

        Invalid references stop scoring. Invalid predictions score zero.
        """
        if not predictions or not ground_truths:
            return None
        total, valid = 0.0, 0
        pairs = _iter_pairs(predictions, ground_truths)
        for pred_obj, pred_ok, gold_obj in tqdm(
            pairs, total=len(predictions), desc="KVF", file=sys.stderr
        ):
            try:
                gold_kv = kv_pairs(gold_obj)
            except RecursionError as exc:
                raise ValueError("Reference exceeds the nesting limit") from exc
            if not pred_ok:
                valid += 1
                continue
            try:
                pred_kv = kv_pairs(pred_obj)
            except RecursionError:
                pred_kv = set()
            total += f1(pred_kv, gold_kv)
            valid += 1
        return total / valid if valid > 0 else 0.0

    def evaluate(
        self,
        predictions: list[str],
        ground_truths: list[str] | None = None,
    ) -> dict[str, float | None]:
        """Return {PR, TSF, KVF} for the predictions.

        PR is always computed (parse rate); TSF/KVF are None when no
        ground_truths are given.
        """
        ground_truths = ground_truths or []
        return {
            "PR": self.pass_rate(predictions),
            "TSF": self.tree_structure_f1(predictions, ground_truths),
            "KVF": self.key_value_f1(predictions, ground_truths),
        }


def evaluate_io_from_path(
    generations_path: Path,
    max_samples: int | None = None,
    *,
    response_key: str = "response",
    ground_truth_key: str = "labels",
) -> tuple[dict[str, float], dict[str, Any]] | None:
    """Compute F1_in / F1_out from a generations file using the user message as HTML.

    Returns ``(metrics, meta)`` or ``None`` when no valid sample remains.
    """
    per_sample: list[dict] = []
    skipped = 0
    for record in iter_jsonl(generations_path, max_samples):
        result = process_one_io_sample(
            record, response_key=response_key, ground_truth_key=ground_truth_key
        )
        if result is None:
            skipped += 1
            continue
        per_sample.append(result)
    if not per_sample:
        return None
    agg = aggregate_io(per_sample)
    metrics = {
        "F1_in": agg["macro_f1"]["in_input"],
        "F1_out": agg["macro_f1"]["not_in_input"],
        "P_in": agg["macro_precision"]["in_input"],
        "R_in": agg["macro_recall"]["in_input"],
        "P_out": agg["macro_precision"]["not_in_input"],
        "R_out": agg["macro_recall"]["not_in_input"],
    }
    meta = {
        "io_samples": agg["num_samples"],
        "io_parse_failed": agg["num_parse_failed"],
        "io_skipped": skipped,
    }
    return metrics, meta


def _fmt_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def print_report(
    metrics: dict[str, float | None],
    samples: int,
    io_meta: dict[str, Any] | None = None,
) -> None:
    print("=" * 60)
    print("Evaluation Report")
    print("=" * 60)
    print(f"Samples: {samples}")
    print("-" * 60)
    print(f"  Pass Rate          (PR):     {_fmt_metric(metrics.get('PR'))}")
    print(f"  Tree Structure F1  (TSF):    {_fmt_metric(metrics.get('TSF'))}")
    print(f"  Key-Value F1       (KVF):    {_fmt_metric(metrics.get('KVF'))}")
    print("-" * 60)
    print(f"  F1_in  (extraction):         {_fmt_metric(metrics.get('F1_in'))}")
    print(f"  F1_out (imputation):         {_fmt_metric(metrics.get('F1_out'))}")
    if io_meta is not None:
        print(
            f"  (IO samples: {io_meta['io_samples']}, "
            f"parse_failed={io_meta['io_parse_failed']}, "
            f"skipped={io_meta['io_skipped']})"
        )
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute NEST-Bench metrics (PR / TSF / KVF / F1_in / F1_out)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "generations_file", type=Path, help="path to a generations JSONL file"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="metrics JSON output path (default: <input>.metrics.json)",
    )
    parser.add_argument("--response-key", default="response", help="model response key")
    parser.add_argument("--ground-truth-key", default="labels", help="ground-truth key")
    add_reference_args(parser)
    parser.add_argument(
        "--reference-limit",
        type=int,
        help="Check exactly the first N reference pairs (XGrammar --limit)",
    )
    parser.add_argument(
        "--skip-io",
        action="store_true",
        help="skip F1_in / F1_out (e.g. files without a messages field)",
    )
    parser.add_argument(
        "--wandb-run", default=None, help="W&B run name (logs only when set)"
    )
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "nest-bench"),
        help="W&B project name (or set $WANDB_PROJECT)",
    )
    args = parser.parse_args()

    if args.reference_limit is not None and args.reference is None:
        parser.error("--reference-limit requires --reference")
    if not args.generations_file.exists():
        print(f"error: file not found: {args.generations_file}", file=sys.stderr)
        return 1

    try:
        predictions, ground_truths = load_generations(
            args.generations_file,
            args.response_key,
            args.ground_truth_key,
            do_strip_code_block=True,
            reference=args.reference,
            validate=True,
            reference_limit=args.reference_limit,
        )
    except (ValueError, OSError, RecursionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not predictions:
        print("error: no predictions found in file", file=sys.stderr)
        return 1

    print(f"loaded {len(predictions)} predictions", file=sys.stderr)
    if not ground_truths:
        print("error: missing ground truths", file=sys.stderr)
        return 1

    try:
        metrics = Evaluator().evaluate(predictions, ground_truths or None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    io_meta: dict[str, Any] | None = None
    if not args.skip_io and ground_truths:
        io_result = evaluate_io_from_path(
            args.generations_file,
            response_key=args.response_key,
            ground_truth_key=args.ground_truth_key,
        )
        if io_result is None or io_result[1]["io_samples"] != len(predictions):
            print(
                "error: missing HTML or invalid reference for F1_in / F1_out. "
                "Use --skip-io for files without HTML.",
                file=sys.stderr,
            )
            return 1
        io_metrics, io_meta = io_result
        metrics.update(io_metrics)

    print_report(metrics, len(predictions), io_meta)

    output_path = args.output or args.generations_file.with_suffix(".metrics.json")
    metrics_to_save: dict[str, Any] = {
        k: v for k, v in metrics.items() if v is not None
    }
    meta: dict[str, Any] = {
        "samples": len(predictions),
        "ground_truths": len(ground_truths),
        "reference_checked": args.reference is not None,
    }
    if io_meta is not None:
        meta.update(io_meta)
    metrics_to_save["_meta"] = meta
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2, ensure_ascii=False)
    print(f"\nsaved metrics: {output_path}")

    if args.wandb_run:
        wandb.init(project=args.wandb_project, name=args.wandb_run, job_type="eval")
        wandb_metrics = {f"eval/{k}": v for k, v in metrics.items() if v is not None}
        wandb_metrics["eval/samples"] = len(predictions)
        wandb.log(wandb_metrics)
        artifact = wandb.Artifact(
            name=f"eval-metrics-{args.wandb_run}",
            type="evaluation",
            description="eval metrics",
        )
        artifact.add_file(str(output_path))
        wandb.log_artifact(artifact)
        wandb.finish()
        print(f"logged to W&B: {args.wandb_project}/{args.wandb_run}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
