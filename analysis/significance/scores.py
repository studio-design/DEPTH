#!/usr/bin/env python3
"""Score labeled NEST-Bench generations with the same leaf KVF as the GRPO reward.

Each run covers one generation per section. Repeat --generations for independent
runs of the same system. Pair sections by their canonical gold JSON. Supply the
original HTML with --reference. Add --transformed-input for ReaderLM-v2.
With --schema, report schema validity
separately from parse success. Use --out to save the rows for bootstrap.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

from depth.metrics.nest_bench import score_record
from depth.responses import add_reference_args, aligned_runs, case_id as case_id


def build_scores(
    generations: list[Path],
    validator: Any | None,
    reference: Path | None = None,
    *,
    transformed_input: bool = False,
) -> list[dict]:
    """Align runs before aggregating. Missing partitions invalidate a run."""
    rows = []
    for gen_id, sample_id, position, record in aligned_runs(
        generations,
        reference,
        transformed_inputs=generations if transformed_input else (),
    ):
        metrics = score_record(record, validator)
        if metrics["f1_in"] is None or metrics["f1_out"] is None:
            raise ValueError(f"Cannot compute HTML partitions for {sample_id}")
        row = {"sample_id": sample_id, "gen_id": gen_id, **metrics}
        if position is not None:
            row["reference_index"] = position
        rows.append(row)
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build canonical per-sample scores from generations.jsonl.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--system-id", required=True)
    parser.add_argument(
        "--generations",
        type=Path,
        action="append",
        required=True,
        help="generations.jsonl path; repeat once per generation (API: 5 files).",
    )
    parser.add_argument(
        "--out", type=Path, help="Optional destination for per-generation scores."
    )
    add_reference_args(parser)
    parser.add_argument(
        "--transformed-input",
        action="store_true",
        help="For transformed prompts (e.g. ReaderLM-v2), use original HTML from --reference.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="Also compute schema validity (SV) over all generations.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    validator = None
    if args.schema is not None:
        import jsonschema

        with open(args.schema, encoding="utf-8") as f:
            schema = json.load(f)
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)

    try:
        rows = build_scores(
            args.generations,
            validator,
            args.reference,
            transformed_input=args.transformed_input,
        )
    except (ValueError, OSError, RecursionError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if not rows:
        print("[error] no rows produced", file=sys.stderr)
        return 1

    if args.allow_partial:
        print("[warning] partial evaluation without a reference split", file=sys.stderr)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "system": args.system_id,
        "sections": len(rows) // len(args.generations),
        "generations_per_section": len(args.generations),
    }
    for key in ("parse_ok", "schema_ok", "tsf", "kvf", "f1_in", "f1_out"):
        if all(row.get(key) is not None for row in rows):
            label = {"parse_ok": "pr", "schema_ok": "sv"}.get(key, key)
            summary[label] = fmean(row[key] for row in rows)
    print(json.dumps(summary, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
