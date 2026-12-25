#!/usr/bin/env python3
"""Throughput (tokens/sec) measurement utility.

Re-tokenizes the response column of generations.jsonl to count total output
tokens, then computes throughput from the ratio against a given elapsed_sec.
Intended to be called from eval.sh, but can also run standalone.

Usage:
    python -m depth.metrics.throughput <generations_file> \\
        --model <name_or_path> \\
        --elapsed-sec <float> \\
        [--output <path>] \\
        [--wandb-run <name>] \\
        [--response-key response] \\
        [--strip-think] \\
        [--tokenizer-fallback <base_model>]

Output:
    Writes the summary to <generations_file parent>/throughput.json.
    Also logs to W&B under the throughput/* prefix when --wandb-run is given.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Protocol, cast

from tqdm import tqdm

from depth.responses import extract_after_think, iter_jsonl


class _Tokenizer(Protocol):
    """Minimal interface for a transformers tokenizer.

    Only requires encode(text, add_special_tokens=False) -> list[int].
    Defined as a Protocol so a fake tokenizer can be injected in tests.
    """

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


def load_responses(
    path: Path,
    response_key: str = "response",
    strip_think: bool = False,
) -> list[str]:
    """Extract response texts from generations.jsonl.

    Args:
        path: path to generations.jsonl
        response_key: key to read from each line
        strip_think: if True, remove ``<think>...</think>`` before returning

    Returns:
        One response per generation, including empty completions.
    """
    responses: list[str] = []
    for item in iter_jsonl(path):
        resp = item.get(response_key)
        if resp is None:
            raise ValueError(f"{path}: missing {response_key}")
        if not isinstance(resp, str):
            resp = json.dumps(resp, ensure_ascii=False)
        if strip_think:
            resp, _ = extract_after_think(resp)
            resp = resp.strip()
        responses.append(resp)
    return responses


def count_tokens(
    responses: list[str],
    tokenizer: _Tokenizer,
) -> tuple[int, list[int]]:
    """Tokenize each response and return ``(total, per-sample counts)``.

    Uses add_special_tokens=False to count pure generated tokens; BOS/EOS are
    fixed by the generator, so excluding them makes throughput comparisons fair.
    """
    per_sample: list[int] = []
    for resp in tqdm(responses, desc="tokenize", file=sys.stderr):
        ids = tokenizer.encode(resp, add_special_tokens=False)
        per_sample.append(len(ids))
    return sum(per_sample), per_sample


def load_tokenizer(model_name: str, fallback: str | None = None) -> _Tokenizer:
    """Load a HuggingFace AutoTokenizer; try the fallback on failure."""
    from transformers import AutoTokenizer

    try:
        return cast(
            _Tokenizer,
            AutoTokenizer.from_pretrained(model_name, trust_remote_code=True),
        )
    except Exception as e:  # noqa: BLE001 - fallback is attempted below
        if fallback is None:
            raise
        print(
            f"[throughput] failed to load tokenizer: {e}. retrying with fallback={fallback}",
            file=sys.stderr,
        )
        return cast(
            _Tokenizer, AutoTokenizer.from_pretrained(fallback, trust_remote_code=True)
        )


def compute_throughput(
    generations_file: Path,
    elapsed_sec: float,
    tokenizer: _Tokenizer,
    *,
    model_label: str,
    response_key: str = "response",
    strip_think: bool = False,
    output: Path | None = None,
    gpu_memory_peak_gb: float | None = None,
) -> dict[str, Any]:
    """Compute throughput from generations.jsonl and elapsed_sec, return as dict.

    Args:
        generations_file: JSONL output of swift infer
        elapsed_sec: wall time of swift infer (seconds)
        tokenizer: tokenizer with encode (transformers or fake)
        model_label: model identifier recorded in the result JSON (path or HF name)
        response_key: key to read from each line
        strip_think: whether to remove ``<think>...</think>`` before counting
        output: result JSON destination (None -> ``<generations>.parent/throughput.json``)
        gpu_memory_peak_gb: peak GPU memory during inference (GB), from eval.sh's
            nvidia-smi polling. Omitted from output when None.

    Returns:
        Dict of aggregated results (also written to JSON).
    """
    if elapsed_sec <= 0:
        raise ValueError(f"elapsed_sec must be positive, got {elapsed_sec}")

    responses = load_responses(generations_file, response_key, strip_think)
    if not responses:
        raise ValueError(f"no responses found in {generations_file}")

    total_tokens, _per_sample = count_tokens(responses, tokenizer)
    samples = len(responses)
    mean_tokens = total_tokens / samples if samples else 0.0
    tokens_per_sec = total_tokens / elapsed_sec
    # Continuous batching overlaps requests. Wall time per sample measures
    # amortized cost, while latency requires per-request timestamps.
    amortized_sec_per_request = elapsed_sec / samples
    req_per_sec = samples / elapsed_sec

    result: dict[str, Any] = {
        "model": model_label,
        "samples": samples,
        "total_output_tokens": total_tokens,
        "elapsed_sec": elapsed_sec,
        "tokens_per_sec": tokens_per_sec,
        "req_per_sec": req_per_sec,
        "mean_output_tokens": mean_tokens,
        "amortized_sec_per_request": amortized_sec_per_request,
        "strip_think": strip_think,
        "generations_file": str(generations_file),
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    if gpu_memory_peak_gb is not None:
        result["gpu_memory_peak_gb"] = gpu_memory_peak_gb

    if output is None:
        output = generations_file.parent / "throughput.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[throughput] wrote {output}", file=sys.stderr)
    return result


def print_report(result: dict[str, Any]) -> None:
    """Print the throughput summary to stdout for the eval report footer."""
    print("=" * 50)
    print("Throughput Report")
    print("=" * 50)
    print(f"  Model:               {result['model']}")
    print(f"  Samples:             {result['samples']}")
    print(f"  Total output tokens: {result['total_output_tokens']:,}")
    print(f"  Elapsed:             {result['elapsed_sec']:.2f} sec")
    print(f"  Tokens/sec:          {result['tokens_per_sec']:.2f}")
    print(f"  Req/sec:             {result['req_per_sec']:.4f}")
    print(f"  Mean tokens/sample:  {result['mean_output_tokens']:.1f}")
    print(f"  Amortized time/req:  {result['amortized_sec_per_request']:.2f} sec")
    if "gpu_memory_peak_gb" in result:
        print(f"  GPU memory peak:     {result['gpu_memory_peak_gb']:.2f} GB")
    print("=" * 50)


def log_to_wandb(
    result: dict[str, Any],
    *,
    wandb_run: str,
    wandb_project: str = "nest-bench",
) -> None:
    """Log metrics to W&B under the throughput/* prefix."""
    import wandb

    wandb.init(project=wandb_project, name=wandb_run, resume="allow")
    log_payload = {
        "throughput/tokens_per_sec": result["tokens_per_sec"],
        "throughput/req_per_sec": result["req_per_sec"],
        "throughput/total_tokens": result["total_output_tokens"],
        "throughput/elapsed_sec": result["elapsed_sec"],
        "throughput/samples": result["samples"],
        "throughput/mean_output_tokens": result["mean_output_tokens"],
        "throughput/amortized_sec_per_request": result["amortized_sec_per_request"],
    }
    if "gpu_memory_peak_gb" in result:
        log_payload["throughput/gpu_memory_peak_gb"] = result["gpu_memory_peak_gb"]
    wandb.log(log_payload)
    wandb.finish()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute throughput (tokens/sec) from generations.jsonl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "generations_file",
        type=Path,
        help="JSONL file produced by swift infer",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="model name or local path for loading the tokenizer",
    )
    parser.add_argument(
        "--elapsed-sec",
        type=float,
        required=True,
        help="wall time of swift infer (seconds)",
    )
    parser.add_argument(
        "--response-key",
        type=str,
        default="response",
        help="response key within the JSONL (default: response)",
    )
    parser.add_argument(
        "--strip-think",
        action="store_true",
        help="strip <think>...</think> before tokenizing (default counts them in)",
    )
    parser.add_argument(
        "--tokenizer-fallback",
        type=str,
        default=None,
        help="fallback model to try when loading the --model tokenizer fails",
    )
    parser.add_argument(
        "--gpu-memory-peak-gb",
        type=float,
        default=None,
        help="peak GPU memory during inference (GB); pass the value obtained from eval.sh's nvidia-smi polling",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="destination for the result JSON (default: <generations parent>/throughput.json)",
    )
    parser.add_argument(
        "--wandb-run",
        type=str,
        default=None,
        help="W&B run name (logs throughput/* only when specified)",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=os.environ.get("WANDB_PROJECT", "nest-bench"),
        help="W&B project name",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()

    if not args.generations_file.exists():
        print(
            f"error: generations file not found: {args.generations_file}",
            file=sys.stderr,
        )
        return 1

    try:
        tokenizer = load_tokenizer(args.model, fallback=args.tokenizer_fallback)
        result = compute_throughput(
            args.generations_file,
            args.elapsed_sec,
            tokenizer,
            model_label=args.model,
            response_key=args.response_key,
            strip_think=args.strip_think,
            output=args.output,
            gpu_memory_peak_gb=args.gpu_memory_peak_gb,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - final catch-all at the CLI layer
        print(f"error: {e.__class__.__name__}: {e}", file=sys.stderr)
        return 1

    print_report(result)

    if args.wandb_run:
        log_to_wandb(
            result,
            wandb_run=args.wandb_run,
            wandb_project=args.wandb_project,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
