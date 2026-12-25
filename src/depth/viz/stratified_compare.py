"""Compare models on NEST-Bench metrics, stratified by tree depth and width.

For each selected metric one figure is written with a depth panel and a width
panel, overlaying a line per model. By default only the paper's Section 5.3
figures (KVF / F1_in / F1_out) are produced; pass ``--metrics`` to also emit the
diagnostic PR / TSF figures.

Usage:
    python -m depth.viz.stratified_compare \
        --reference datasets/test.jsonl \
        --label "Base=eval_results/base/generations.jsonl" \
        --label "DEPTH-4B=eval_results/depth_4b/generations.jsonl" \
        --out-dir eval_results/figures/compare

A label may list several comma-separated paths; their samples are pooled, which
averages over repeated generations (used for the API baselines).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from depth.json_tree import tree_depth_width
from depth.metrics.nest_bench import score_record
from depth.data import parse_target
from depth.responses import add_reference_args, aligned_runs, json_text

METRIC_KEYS = ("PR", "TSF", "KVF", "F1_in", "F1_out")
PAPER_FIGURE_KEYS = ("KVF", "F1_in", "F1_out")
METRIC_TITLES = {
    "PR": "Pass Rate (PR)",
    "TSF": "Tree Structure F1 (TSF)",
    "KVF": "Key-Value F1 (KVF)",
    "F1_in": "F1_in",
    "F1_out": "F1_out",
}

DEFAULT_MODEL_COLORS = {
    "base": "#7f7f7f",
    "Base": "#7f7f7f",
    "Qwen 3.5 4B(base)": "#7f7f7f",
    "Qwen 3.5 4B (base)": "#7f7f7f",
    "Qwen3.5-4B (Base)": "#7f7f7f",
    "sft": "#9467bd",
    "DEPTH": "#2ca02c",
    "DEPTH-4B": "#2ca02c",
    "Qwen 3.5 4B (DEPTH)": "#2ca02c",
    "Qwen3.5-4B (DEPTH)": "#2ca02c",
    "GPT-5.5": "#d62728",
    "Claude Opus 4.7": "#1f77b4",
    "ReaderLM-v2": "#ff7f0e",
}
FALLBACK_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _sample_metrics(record: dict) -> dict:
    """Attach depth and width to exactly the metrics used for paired comparisons."""
    gold = parse_target(json_text(record.get("labels")))
    if not isinstance(gold, dict):
        raise ValueError("Expected a SiteDOM object as the reference")
    try:
        depth, width = tree_depth_width(gold)
    except (RecursionError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid reference tree for depth/width analysis") from exc
    metrics = score_record(record, None)
    if metrics["f1_in"] is None or metrics["f1_out"] is None:
        raise ValueError("Cannot compute HTML partitions")
    return {
        "depth": depth,
        "width": width,
        "PR": metrics["parse_ok"],
        "TSF": metrics["tsf"],
        "KVF": metrics["kvf"],
        "F1_in": metrics["f1_in"],
        "F1_out": metrics["f1_out"],
    }


def collect_samples(
    path: Path,
    max_samples: int | None = None,
    *,
    reference: Path | None = None,
    transformed_input: bool = False,
) -> list[dict]:
    """Score a single run using the same alignment as the comparison CLI."""
    return [
        _sample_metrics(record)
        for _, _, _, record in aligned_runs(
            [path],
            reference,
            max_samples=max_samples,
            transformed_inputs=(path,) if transformed_input else (),
        )
    ]


def _group_mean(
    rows: list[dict], axis_key: str, value_key: str
) -> tuple[list[int], list[float]]:
    """Group rows by depth/width and return (sorted_keys, per-bucket mean of value_key)."""
    bucket: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        v = r.get(value_key)
        if v is not None:
            bucket[r[axis_key]].append(v)
    keys = sorted(bucket)
    return keys, [sum(bucket[k]) / len(bucket[k]) for k in keys]


def parse_label(spec: str) -> tuple[str, list[Path]]:
    """Parse a ``NAME=PATH[,PATH2,...]`` label spec."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"--label must be NAME=PATH[,PATH2,...]: {spec!r}"
        )
    name, paths_str = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError(f"empty NAME in --label: {spec!r}")
    paths = [Path(p.strip()) for p in paths_str.split(",") if p.strip()]
    for p in paths:
        if not p.exists():
            raise argparse.ArgumentTypeError(f"--label path does not exist: {p}")
    if not paths:
        raise argparse.ArgumentTypeError(f"no valid path in --label: {spec!r}")
    return name, paths


def assign_colors(names: list[str]) -> dict[str, str]:
    """Map each model name to a colour.

    Known names use ``DEFAULT_MODEL_COLORS``; others cycle through
    ``FALLBACK_COLORS`` in order.
    """
    colors: dict[str, str] = {}
    fallback = 0
    for name in names:
        if name in DEFAULT_MODEL_COLORS:
            colors[name] = DEFAULT_MODEL_COLORS[name]
        else:
            colors[name] = FALLBACK_COLORS[fallback % len(FALLBACK_COLORS)]
            fallback += 1
    return colors


def plot_metric(
    metric: str,
    model_rows: dict[str, list[dict]],
    colors: dict[str, str],
    out_path: Path,
) -> None:
    """Plot one metric vs. depth (left) and width (right), one line per model."""
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6), sharey=True, gridspec_kw={"wspace": 0.04}
    )
    for ax, (axis_key, axis_label) in zip(
        axes, [("depth", "Max tree depth"), ("width", "Max tree width")]
    ):
        for name, rows in model_rows.items():
            xs, ys = _group_mean(rows, axis_key, metric)
            if xs:
                ax.plot(
                    xs,
                    ys,
                    color=colors[name],
                    marker="o",
                    linewidth=2.0,
                    markersize=7,
                    label=name,
                )
        ax.set_xlabel(axis_label, fontsize=17)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", labelsize=14)
        ax.legend(loc="lower left", fontsize=15)
    axes[0].set_ylabel(f"{METRIC_TITLES[metric]} (mean)", fontsize=17)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote: {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare models on NEST-Bench metrics, stratified by depth/width",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--label",
        action="append",
        required=True,
        type=parse_label,
        metavar="NAME=PATH",
        help="model name and generations.jsonl (repeatable; comma-separate paths to pool iterations)",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="output directory for figures"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, help="process first N samples per file"
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_KEYS,
        default=list(PAPER_FIGURE_KEYS),
        help="metrics to plot (default: the paper's KVF/F1_in/F1_out; PR/TSF are diagnostic extras)",
    )
    add_reference_args(parser)
    parser.add_argument(
        "--transformed-input",
        metavar="NAME",
        action="append",
        default=[],
        help="Use original HTML from --reference for this model label only (repeatable).",
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_rows: dict[str, list[dict]] = {}
    paths = []
    owners = []
    for name, runs in args.label:
        if name in model_rows:
            parser.error(f"duplicate label: {name}")
        model_rows[name] = []
        paths.extend(runs)
        owners.extend([name] * len(runs))
    transformed = set(args.transformed_input)
    if not transformed.issubset(model_rows):
        parser.error("--transformed-input must name an existing model label")
    if args.max_samples is not None and not args.allow_partial:
        parser.error("--max-samples requires --allow-partial")
    try:
        for run, _, _, record in aligned_runs(
            paths,
            args.reference,
            max_samples=args.max_samples,
            transformed_inputs={
                p for name, runs in args.label if name in transformed for p in runs
            },
        ):
            model_rows[owners[run]].append(_sample_metrics(record))
    except (ValueError, OSError, RecursionError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    for name, runs in args.label:
        rows = model_rows[name]
        suffix = f" ({len(runs)} iters pooled)" if len(runs) > 1 else ""
        averages = " ".join(
            f"{key}={sum(row[key] for row in rows) / len(rows):.4f}"
            for key in METRIC_KEYS
        )
        print(f"{name}: n={len(rows)}{suffix} | {averages}")

    colors = assign_colors(list(model_rows))
    for metric in args.metrics:
        plot_metric(metric, model_rows, colors, args.out_dir / f"compare_{metric}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
