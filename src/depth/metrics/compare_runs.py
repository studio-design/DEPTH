#!/usr/bin/env python3
"""Compare accuracy, throughput and peak GPU memory across evaluation runs.

Each run directory supplies ``generations.metrics.json`` and ``throughput.json``.

Usage:
    python -m depth.metrics.compare_runs \\
        --label "Base=runs/base" \\
        --label "DEPTH-4B=runs/depth_4b" \\
        --baseline Base \\
        --output comparison.md

Args:
    --label NAME=PATH   Model name / eval result directory pair (repeatable)
    --baseline NAME     Label used as the ratio baseline (default: first label)
    --output PATH       Markdown output path (default: stdout)
    --csv PATH          CSV output path (optional)
    --metric-keys ...   Accuracy metric keys to show (default: PR TSF KVF F1_in F1_out)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunResult:
    """Aggregated result for a single run."""

    label: str
    metrics: dict[str, Any]
    throughput: dict[str, Any]
    run_dir: Path


DEFAULT_METRIC_KEYS = ("PR", "TSF", "KVF", "F1_in", "F1_out")


def _load_json(path: Path) -> dict[str, Any] | None:
    """Load JSON, returning None if missing so a partial table can still be built."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_run(label: str, run_dir: Path) -> RunResult:
    """Read metrics / throughput JSON from a single run directory.

    Expects metrics at ``<run_dir>/generations.metrics.json`` and
    throughput at ``<run_dir>/throughput.json``.
    """
    metrics_path = run_dir / "generations.metrics.json"
    throughput_path = run_dir / "throughput.json"

    metrics = _load_json(metrics_path) or {}
    throughput = _load_json(throughput_path) or {}

    if not metrics:
        print(
            f"[warn] {label}: {metrics_path} missing or empty (accuracy columns will be N/A)",
            file=sys.stderr,
        )
    if not throughput:
        print(
            f"[warn] {label}: {throughput_path} missing or empty (throughput columns will be N/A)",
            file=sys.stderr,
        )

    return RunResult(
        label=label,
        metrics=metrics,
        throughput=throughput,
        run_dir=run_dir,
    )


def _fmt_num(value: Any, digits: int = 4) -> str:
    """Format a number to the given digits; None or non-numeric becomes 'N/A'."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_ratio(value: float | None, baseline: float | None) -> str:
    """Return the ratio as ``(1.23x)``; empty string if baseline is invalid."""
    if value is None or baseline is None or baseline == 0:
        return ""
    try:
        return f" ({float(value) / float(baseline):.2f}x)"
    except (TypeError, ValueError):
        return ""


def build_rows(
    runs: list[RunResult],
    metric_keys: tuple[str, ...],
    baseline_label: str | None = None,
) -> tuple[list[str], list[list[str]]]:
    """Return the header and row data.

    If baseline_label is given, tok/s and req/s columns also show the ratio.
    """
    baseline = (
        next((r for r in runs if r.label == baseline_label), None)
        if baseline_label
        else None
    )
    base_tps = baseline.throughput.get("tokens_per_sec") if baseline else None
    base_req = baseline.throughput.get("req_per_sec") if baseline else None

    arrow_up = "↑"
    arrow_down = "↓"
    header = ["Model"]
    for k in metric_keys:
        header.append(f"{k}{arrow_up}")
    header += [
        f"tok/s{arrow_up}",
        f"req/s{arrow_up}",
        f"GPU Mem(GB){arrow_down}",
    ]

    rows: list[list[str]] = []
    for r in runs:
        row = [r.label]
        for k in metric_keys:
            row.append(_fmt_num(r.metrics.get(k), digits=4))

        tps = r.throughput.get("tokens_per_sec")
        req = r.throughput.get("req_per_sec")
        mem = r.throughput.get("gpu_memory_peak_gb")

        row.append(_fmt_num(tps, digits=2) + _fmt_ratio(tps, base_tps))
        row.append(_fmt_num(req, digits=4) + _fmt_ratio(req, base_req))
        row.append(_fmt_num(mem, digits=2))
        rows.append(row)

    return header, rows


def format_markdown(header: list[str], rows: list[list[str]]) -> str:
    """Format as a markdown table; each column width matches its longest cell."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]

    def _fmt_row(cells: list[str]) -> str:
        return (
            "| "
            + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))
            + " |"
        )

    separator = "|" + "|".join("-" * (w + 2) for w in widths) + "|"

    lines = [_fmt_row(header), separator]
    lines += [_fmt_row(r) for r in rows]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write CSV with the same content as the markdown table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def parse_label(arg: str) -> tuple[str, Path]:
    """Split ``NAME=PATH``; if multiple ``=`` are present, split on the first."""
    if "=" not in arg:
        raise argparse.ArgumentTypeError(
            f"--label must be in NAME=PATH format (got: {arg!r})"
        )
    name, _, path = arg.partition("=")
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError(
            f"--label has an empty NAME or PATH (got: {arg!r})"
        )
    return name, Path(path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize multiple eval runs into one comparison table",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--label",
        action="append",
        type=parse_label,
        required=True,
        help="Add a run in NAME=PATH format (repeatable)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Label name used as the ratio baseline (default: first label)",
    )
    parser.add_argument(
        "--metric-keys",
        nargs="+",
        default=list(DEFAULT_METRIC_KEYS),
        help=f"Accuracy metric keys to show (default: {' '.join(DEFAULT_METRIC_KEYS)})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Markdown output path (default: stdout)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="CSV output path (optional)",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()

    runs = [load_run(name, path) for name, path in args.label]
    baseline_label = args.baseline or runs[0].label

    header, rows = build_rows(
        runs,
        metric_keys=tuple(args.metric_keys),
        baseline_label=baseline_label,
    )

    md = format_markdown(header, rows)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
        print(f"[compare] wrote markdown to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(md)

    if args.csv:
        write_csv(args.csv, header, rows)
        print(f"[compare] wrote csv to {args.csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
